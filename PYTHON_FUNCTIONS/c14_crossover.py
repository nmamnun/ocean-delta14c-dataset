"""Deep-ocean Δ14C crossover analysis (GLODAP2/GLODAP3 + CCHDO)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0
DEFAULT_MIN_DEPTH_M = 1500.0
DEFAULT_MAX_SEP_KM = 40.0
DEFAULT_MIN_OVERLAP_M = 200.0
DEFAULT_MIN_LEVELS = 3
DEFAULT_NOTABLE_THRESHOLD = 16.9
DEFAULT_EXTREME_THRESHOLD = 20.0
SOUTHERN_LAT_MAX = -40.0
ARCTIC_LAT_MIN = 66.5
ATLANTIC_LON_WEST = -80.0
ATLANTIC_LON_EAST = 20.0
INDIAN_LON_EAST = 147.0
QC_BASELINE_BASINS = frozenset({"Pacific", "Indian"})
GLODAP2_SOURCE = "GLODAPv2.2023"
GLODAP3_SOURCE = "GLODAPv3"
CCHDO_SOURCE = "CCHDO"
GLODAP_SOURCES = {GLODAP2_SOURCE, GLODAP3_SOURCE}


@dataclass(frozen=True)
class CrossoverParams:
    min_depth_m: float = DEFAULT_MIN_DEPTH_M
    max_sep_km: float = DEFAULT_MAX_SEP_KM
    min_overlap_m: float = DEFAULT_MIN_OVERLAP_M
    min_levels: int = DEFAULT_MIN_LEVELS
    notable_threshold: float = DEFAULT_NOTABLE_THRESHOLD
    extreme_threshold: float = DEFAULT_EXTREME_THRESHOLD


def expocode_year(expocode: str) -> int | None:
    """Extract a calendar year embedded in an expocode."""
    matches = re.findall(r"(19\d{2}|20\d{2})", str(expocode))
    years = [int(year) for year in matches if 1950 <= int(year) <= 2035]
    if not years:
        return None
    return years[-1]


_EXPOCODE_TOKEN = re.compile(r"\d{2,4}[A-Z]+\d{8}")
_LINE_NAME_ALIASES = {
    "P6": "P06",
    "P6E": "P06E",
    "P6W": "P06W",
}

# Explicit multi-leg / multi-year occupations → shared (line, year_label).
# These override auto keys from line+year. Legs of one occupation never pair.
OCCUPATION_BY_EXPOCODE: dict[str, tuple[str, str]] = {
    # I02 1995–96 (Dec / Jan legs)
    "316N19951202": ("I02", "1995-96"),
    "316N19951230": ("I02", "1995-96"),
    # P06 2009–10
    "318M20091121": ("P06", "2009-10"),
    "318M20100105": ("P06", "2009-10"),
    # P06 1992 (central + east legs)
    "316N19920502": ("P06", "1992"),
    "316N19920530": ("P06", "1992"),
    "316N19920713": ("P06", "1992"),
    # P06 2003 (west + east legs)
    "49NZ20030803": ("P06", "2003"),
    "49NZ20030909": ("P06", "2003"),
    # A16N 1993 (two consecutive legs)
    "33MW19930704": ("A16N", "1993"),
    "33MW19930802": ("A16N", "1993"),
    # I01W 1995
    "316N19950829": ("I01W", "1995"),
    "316N19950930": ("I01W", "1995"),
    # P03 2005
    "49NZ20051031": ("P03", "2005"),
    "49NZ20051127": ("P03", "2005"),
}

# P06E / P06W → P06 (same for I##E / I##W). Keep A16N vs A16S distinct.
_EW_LEG_SUFFIX = re.compile(r"^(P\d+|I\d+)[EW]$")
_YEAR_TOKEN = re.compile(r"\(([^)]+)\)")


def collapse_ew_leg(line: str) -> str:
    """Map east/west leg names onto the parent section for occupation grouping."""
    line = _normalize_line_name(line)
    match = _EW_LEG_SUFFIX.match(line)
    return match.group(1) if match else line


def occupation_key(
    expocode: str,
    cruise: str,
    lookup: dict[str, str],
    year_map: dict[str, int] | None = None,
) -> tuple[str, str]:
    """Return ``(line, year_label)`` identifying a hydrographic occupation.

    Explicit ``OCCUPATION_BY_EXPOCODE`` entries win; otherwise line+year with
    E/W leg suffixes collapsed (P06E/P06W → P06).
    """
    exp = str(expocode).strip()
    if exp in OCCUPATION_BY_EXPOCODE:
        return OCCUPATION_BY_EXPOCODE[exp]
    line = collapse_ew_leg(line_name(exp, cruise, lookup))
    year = (year_map or {}).get(exp, expocode_year(exp))
    year_label = str(year) if year is not None else "unknown"
    return line, year_label


def occupation_id(key: tuple[str, str]) -> str:
    """Stable string id for an occupation key."""
    return f"{key[0]}|{key[1]}"


def occupation_label(key: tuple[str, str]) -> str:
    """Display label ``Line (year)``."""
    return f"{key[0]} ({key[1]})"


def _is_line_name(value: str) -> bool:
    """True if value looks like a WOCE/GO-SHIP line name, not an expocode blob."""
    value = str(value).strip()
    if not value or value.lower() in {"nan", "none"}:
        return False
    if len(_EXPOCODE_TOKEN.findall(value)) >= 2:
        return False
    if _EXPOCODE_TOKEN.fullmatch(value):
        return False
    return True


def _normalize_line_name(name: str) -> str:
    name = str(name).strip()
    return _LINE_NAME_ALIASES.get(name, name)


def explode_concatenated_line_keys(lookup: dict[str, str]) -> dict[str, str]:
    """
    GLODAP line tables sometimes concatenate multi-leg expocodes into one key
    (e.g. ``316N19920502316N19920530316N19920713`` → ``P6E``). Expand those so
    each leg maps to the line name used in pair labels.
    """
    out: dict[str, str] = {}
    for key, value in lookup.items():
        key_s = str(key)
        value_s = str(value)
        if _is_line_name(value_s):
            value_s = _normalize_line_name(value_s)
            out[key_s] = value_s
            for part in _EXPOCODE_TOKEN.findall(key_s):
                out.setdefault(part, value_s)
        else:
            out[key_s] = value_s
    return out


def expand_line_lookup(
    lookup: dict[str, str],
    stations: pd.DataFrame,
) -> dict[str, str]:
    """Merge JSON lookup, CCHDO cruise names, and known expocode aliases."""
    out = explode_concatenated_line_keys(lookup)
    overrides = {
        "49NZ20010723": "P17N",
        "316N19920502": "P06",
        "316N19920530": "P06E",
        "316N19920713": "P06E",
        "316N19941201": "I08S",
        "316N19950829": "I01W",
        "316N19950930": "I01W",
        "316N19951202": "I02",
        "316N19951230": "I02",
        "318M20091121": "P06",
        "318M20100105": "P06",
        "318M20040615": "P02",
        "325019931005": "P10",
        "49K619990523": "P01W",
        "316N19950423": "I03",
        "325019930515": "P17N",
        "33RR20050109": "P14",
        "316N19921006": "P16A",
        "33MW19930704": "A16N",
        "33MW19930802": "A16N",
        "49NZ20030803": "P06W",
        "49NZ20030909": "P06E",
    }
    out.update(overrides)
    for _, row in stations.drop_duplicates("EXPOCODE").iterrows():
        exp = str(row["EXPOCODE"])
        existing = out.get(exp)
        if existing is not None and _is_line_name(existing):
            out[exp] = _normalize_line_name(existing)
            continue
        out[exp] = line_name(exp, str(row.get("CRUISE", "")), out)
    return out


def same_occupation(
    exp_a: str,
    exp_b: str,
    cruise_map: dict[str, str] | None = None,
    lookup: dict[str, str] | None = None,
    year_map: dict[str, int] | None = None,
) -> bool:
    """True when both expocodes belong to the same occupation."""
    cruise_map = cruise_map or {}
    lookup = lookup or {}
    return occupation_key(exp_a, cruise_map.get(str(exp_a), ""), lookup, year_map) == occupation_key(
        exp_b, cruise_map.get(str(exp_b), ""), lookup, year_map
    )


def pair_label_years_differ(pair_label: str) -> bool:
    """True when both sides of ``Line (year) vs Line (year)`` have different year labels.

    Supports single years ``(1995)`` and multi-year occupation labels ``(1995-96)``.
    """
    years = _YEAR_TOKEN.findall(str(pair_label))
    return len(years) == 2 and years[0] != years[1]


def expocode_year_map(stations: pd.DataFrame) -> dict[str, int]:
    years: dict[str, int] = {}
    for _, row in stations.drop_duplicates("EXPOCODE").iterrows():
        exp = str(row["EXPOCODE"])
        year_val = row.get("YEAR")
        if pd.notna(year_val):
            years[exp] = int(float(year_val))
            continue
        parsed = expocode_year(exp)
        if parsed is not None:
            years[exp] = parsed
    return years


def load_line_lookup(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with path.open() as handle:
        return json.load(handle)


def _source_kind(source: str) -> str:
    source = str(source).strip()
    # GLODAPv2 and GLODAPv3 are both treated as the GLODAP archive baseline.
    if source in GLODAP_SOURCES:
        return "GLODAP2"
    if source == CCHDO_SOURCE:
        return "CCHDO"
    return "LITERATURE"


def filter_crossover_bottles(df: pd.DataFrame) -> pd.DataFrame:
    """Retain synthesis-accepted bottles (DELC14QC = 2) for crossover inputs."""
    out = df.copy()
    out["DEPTH"] = pd.to_numeric(out["DEPTH"], errors="coerce")
    out["DELC14"] = pd.to_numeric(out["DELC14"], errors="coerce")
    out["DELC14UNC"] = pd.to_numeric(out["DELC14UNC"], errors="coerce")
    out["DELC14QC"] = pd.to_numeric(out["DELC14QC"], errors="coerce")
    out["LATITUDE"] = pd.to_numeric(out["LATITUDE"], errors="coerce")
    out["LONGITUDE"] = pd.to_numeric(out["LONGITUDE"], errors="coerce")

    out = out[out["DELC14"].notna() & out["DEPTH"].notna()].copy()
    out = out[out["LATITUDE"].notna() & out["LONGITUDE"].notna()].copy()
    out = out[out["DELC14QC"] == 2].copy()

    out["EXPOCODE"] = out["EXPOCODE"].astype("string").str.strip()
    out = out[out["EXPOCODE"].notna() & (out["EXPOCODE"] != "")].copy()
    for col in ("STATION", "CAST"):
        out[col] = out[col].astype("string").str.strip()

    out["SOURCE_KIND"] = out["SOURCE"].map(_source_kind)
    return out


def build_stations(df: pd.DataFrame, min_depth_m: float) -> pd.DataFrame:
    """Aggregate bottle data to station profiles."""
    deep = df[df["DEPTH"] > min_depth_m].copy()
    if deep.empty:
        return pd.DataFrame()

    station_keys = ["EXPOCODE", "STATION", "CAST", "SOURCE", "SOURCE_KIND"]
    for col in station_keys:
        deep[col] = deep[col].astype(str).str.strip()

    grouped = (
        deep.groupby(station_keys, dropna=False)
        .agg(
            LATITUDE=("LATITUDE", "mean"),
            LONGITUDE=("LONGITUDE", "mean"),
            N_DEEP=("DEPTH", "count"),
            CRUISE=("CRUISE", "first"),
            YEAR=("YEAR", "first"),
        )
        .reset_index()
    )
    grouped["EXPOCODE"] = grouped["EXPOCODE"].astype("string").str.strip()
    grouped = grouped[grouped["EXPOCODE"].notna() & (grouped["EXPOCODE"] != "")].copy()
    grouped = grouped[grouped["N_DEEP"] >= DEFAULT_MIN_LEVELS].copy()
    grouped["STATION_ID"] = (
        grouped["EXPOCODE"]
        + "|"
        + grouped["STATION"]
        + "|"
        + grouped["CAST"]
    )
    return grouped


def station_profile(df: pd.DataFrame, station_row: pd.Series, min_depth_m: float) -> pd.DataFrame:
    mask = (
        (df["EXPOCODE"].astype(str) == str(station_row["EXPOCODE"]))
        & (df["STATION"].astype(str) == str(station_row["STATION"]))
        & (df["CAST"].astype(str) == str(station_row["CAST"]))
    )
    prof = df.loc[mask, ["DEPTH", "DELC14", "DELC14UNC"]].copy()
    prof["DEPTH"] = pd.to_numeric(prof["DEPTH"], errors="coerce")
    prof = prof[prof["DEPTH"] > min_depth_m].dropna(subset=["DEPTH", "DELC14"])
    return prof.sort_values("DEPTH").drop_duplicates("DEPTH")


def assign_new_reference(
    exp_a: str,
    exp_b: str,
    kind_a: str,
    kind_b: str,
) -> tuple[str, str, str, str]:
    """Return (new_exp, ref_exp, new_kind, ref_kind)."""
    if kind_a == "CCHDO" and kind_b == "GLODAP2":
        return exp_a, exp_b, kind_a, kind_b
    if kind_a == "GLODAP2" and kind_b == "CCHDO":
        return exp_b, exp_a, kind_b, kind_a
    if kind_a == "LITERATURE" and kind_b in {"GLODAP2", "CCHDO"}:
        return exp_a, exp_b, kind_a, kind_b
    if kind_b == "LITERATURE" and kind_a in {"GLODAP2", "CCHDO"}:
        return exp_b, exp_a, kind_b, kind_a

    year_a = expocode_year(exp_a)
    year_b = expocode_year(exp_b)
    if year_a is not None and year_b is not None and year_a != year_b:
        if year_a > year_b:
            return exp_a, exp_b, kind_a, kind_b
        return exp_b, exp_a, kind_b, kind_a
    if exp_a >= exp_b:
        return exp_a, exp_b, kind_a, kind_b
    return exp_b, exp_a, kind_b, kind_a


def compare_profiles(
    prof_new: pd.DataFrame,
    prof_ref: pd.DataFrame,
    params: CrossoverParams,
) -> pd.DataFrame | None:
    if len(prof_new) < params.min_levels or len(prof_ref) < params.min_levels:
        return None

    z_lo = max(prof_new["DEPTH"].min(), prof_ref["DEPTH"].min())
    z_hi = min(prof_new["DEPTH"].max(), prof_ref["DEPTH"].max())
    if z_hi - z_lo < params.min_overlap_m:
        return None

    in_band = lambda s: (s["DEPTH"] >= z_lo) & (s["DEPTH"] <= z_hi)
    target_depths = np.unique(
        np.concatenate([prof_new.loc[in_band(prof_new), "DEPTH"].values, prof_ref.loc[in_band(prof_ref), "DEPTH"].values])
    )
    if len(target_depths) < params.min_levels:
        return None

    f_new = interp1d(
        prof_new["DEPTH"].values,
        prof_new["DELC14"].values,
        bounds_error=False,
        fill_value=np.nan,
    )
    f_ref = interp1d(
        prof_ref["DEPTH"].values,
        prof_ref["DELC14"].values,
        bounds_error=False,
        fill_value=np.nan,
    )
    unc_new = interp1d(
        prof_new["DEPTH"].values,
        prof_new["DELC14UNC"].fillna(0.0).values,
        bounds_error=False,
        fill_value=np.nan,
    )
    unc_ref = interp1d(
        prof_ref["DEPTH"].values,
        prof_ref["DELC14UNC"].fillna(0.0).values,
        bounds_error=False,
        fill_value=np.nan,
    )

    v_new = f_new(target_depths)
    v_ref = f_ref(target_depths)
    delta = v_new - v_ref
    sigma = np.sqrt(unc_new(target_depths) ** 2 + unc_ref(target_depths) ** 2)
    valid = np.isfinite(delta)
    if valid.sum() < params.min_levels:
        return None

    return pd.DataFrame(
        {
            "DEPTH": target_depths[valid],
            "DELC14_OFFSET": delta[valid],
            "SIGMA_COMBINED": sigma[valid],
        }
    )


def line_name(expocode: str, cruise: str, lookup: dict[str, str]) -> str:
    expocode = str(expocode)
    if expocode in lookup and _is_line_name(lookup[expocode]):
        return _normalize_line_name(lookup[expocode])
    cruise = str(cruise).strip()
    if cruise and cruise.lower() not in {"nan", "none"}:
        try:
            float(cruise)
        except ValueError:
            return _normalize_line_name(cruise) if _is_line_name(cruise) else cruise
    return expocode


def cruise_label(
    expocode: str,
    cruise: str,
    lookup: dict[str, str],
    year_map: dict[str, int] | None = None,
) -> str:
    return occupation_label(occupation_key(expocode, cruise, lookup, year_map))


def expocode_cruise_map(stations: pd.DataFrame) -> dict[str, str]:
    return stations.groupby("EXPOCODE")["CRUISE"].first().astype(str).to_dict()


def pair_label(
    new_exp: str,
    ref_exp: str,
    cruise_map: dict[str, str],
    lookup: dict[str, str],
    year_map: dict[str, int] | None = None,
) -> str:
    return (
        f"{cruise_label(new_exp, cruise_map.get(new_exp, ''), lookup, year_map)} vs "
        f"{cruise_label(ref_exp, cruise_map.get(ref_exp, ''), lookup, year_map)}"
    )


def occupation_sort_year(year_label: str) -> int:
    """Numeric year for ordering occupations (use end year of ranges like 2009-10)."""
    text = str(year_label)
    years = [int(y) for y in re.findall(r"(19\d{2}|20\d{2})", text)]
    if years:
        return max(years)
    # bare two-digit end year in labels like 2009-10
    m = re.search(r"-(\d{2})$", text)
    if m:
        return 2000 + int(m.group(1))
    return -1


def assign_new_reference_occupations(
    key_a: tuple[str, str],
    key_b: tuple[str, str],
    kind_a: str,
    kind_b: str,
    exp_a: str,
    exp_b: str,
) -> tuple[str, str, str, str, tuple[str, str], tuple[str, str]]:
    """Return new/ref expocodes, kinds, and occupation keys for a station pair."""
    year_a = occupation_sort_year(key_a[1])
    year_b = occupation_sort_year(key_b[1])

    if kind_a == "CCHDO" and kind_b == "GLODAP2":
        return exp_a, exp_b, kind_a, kind_b, key_a, key_b
    if kind_a == "GLODAP2" and kind_b == "CCHDO":
        return exp_b, exp_a, kind_b, kind_a, key_b, key_a
    if kind_a == "LITERATURE" and kind_b in {"GLODAP2", "CCHDO"}:
        return exp_a, exp_b, kind_a, kind_b, key_a, key_b
    if kind_b == "LITERATURE" and kind_a in {"GLODAP2", "CCHDO"}:
        return exp_b, exp_a, kind_b, kind_a, key_b, key_a

    if year_a != year_b:
        if year_a > year_b:
            return exp_a, exp_b, kind_a, kind_b, key_a, key_b
        return exp_b, exp_a, kind_b, kind_a, key_b, key_a
    if exp_a >= exp_b:
        return exp_a, exp_b, kind_a, kind_b, key_a, key_b
    return exp_b, exp_a, kind_b, kind_a, key_b, key_a


def tier_from_mean(mean_offset: float, params: CrossoverParams) -> str:
    abs_mean = abs(mean_offset)
    if abs_mean < params.notable_threshold:
        return "ok"
    if abs_mean < params.extreme_threshold:
        return "notable"
    return "extreme"


def flag_questionable_literature_pairs(
    station_summary: pd.DataFrame,
    params: CrossoverParams | None = None,
) -> pd.DataFrame:
    """Flag literature station pairs that are extreme or inconsistent within a study."""
    params = params or CrossoverParams()
    out = station_summary.copy()
    out["QUESTIONABLE"] = False

    lit_mask = (out["NEW_KIND"] == "LITERATURE") | (out["REF_KIND"] == "LITERATURE")
    lit = out.loc[lit_mask].copy()
    if lit.empty:
        return out

    study_exp = lit["NEW_EXPOCODE"].where(lit["NEW_KIND"] == "LITERATURE", lit["REF_EXPOCODE"])
    for expocode, group in lit.groupby(study_exp):
        if len(group) < 3:
            continue
        median_offset = float(group["MEAN_OFFSET"].median())
        mad = float(group["MEAN_OFFSET"].abs().median())
        spread = max(mad, 3.0)
        for idx, row in group.iterrows():
            tier = row["TIER"]
            inconsistent = abs(row["MEAN_OFFSET"] - median_offset) > 2 * spread
            if tier == "extreme" or (tier == "notable" and inconsistent):
                out.loc[idx, "QUESTIONABLE"] = True
    return out


def build_crossover_results_table(
    depth_offsets: pd.DataFrame,
    station_summary: pd.DataFrame,
    params: CrossoverParams | None = None,
) -> pd.DataFrame:
    """Merge depth-level offsets with station-pair metadata for Zenodo release."""
    if depth_offsets.empty or station_summary.empty:
        return pd.DataFrame()

    station = flag_questionable_literature_pairs(station_summary, params=params)
    station_cols = [
        "STATION_PAIR_ID",
        "NEW_KIND",
        "REF_KIND",
        "SEPARATION_KM",
        "N_LEVELS",
        "MEAN_OFFSET",
        "MEDIAN_OFFSET",
        "STD_OFFSET",
        "TIER",
        "QUESTIONABLE",
    ]
    optional_station_cols = [
        "NEW_LATITUDE",
        "NEW_LONGITUDE",
        "REF_LATITUDE",
        "REF_LONGITUDE",
        "PAIR_LATITUDE",
        "PAIR_LONGITUDE",
        "NEW_BASIN",
        "REF_BASIN",
        "BASIN",
        "QC_DOMAIN",
        "VENTILATION_SENSITIVE",
        "DOMAIN_ROLE",
    ]
    station_cols.extend(col for col in optional_station_cols if col in station.columns)
    merged = depth_offsets.merge(station[station_cols], on="STATION_PAIR_ID", how="left")
    merged = merged.rename(
        columns={
            "MEAN_OFFSET": "STATION_MEAN_OFFSET",
            "MEDIAN_OFFSET": "STATION_MEDIAN_OFFSET",
            "STD_OFFSET": "STATION_STD_OFFSET",
        }
    )

    column_order = [
        "STATION_PAIR_ID",
        "PAIR_LABEL",
        "NEW_EXPOCODE",
        "REF_EXPOCODE",
        "NEW_KIND",
        "REF_KIND",
        "SEPARATION_KM",
        "DEPTH",
        "DELC14_OFFSET",
        "SIGMA_COMBINED",
        "DEPTH_FLAG",
        "STATION_MEAN_OFFSET",
        "STATION_MEDIAN_OFFSET",
        "STATION_STD_OFFSET",
        "N_LEVELS",
        "TIER",
        "QUESTIONABLE",
    ]
    column_order.extend(col for col in optional_station_cols if col in merged.columns)
    return merged[column_order]


def parse_station_pair_id(station_pair_id: str) -> tuple[str, str, str, str, str, str]:
    """Split ``EXPOCODE|STATION|CAST|EXPOCODE|STATION|CAST`` into new/ref keys."""
    parts = str(station_pair_id).split("|")
    if len(parts) != 6:
        raise ValueError(f"Unexpected STATION_PAIR_ID: {station_pair_id!r}")
    return parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]


def longitude_180(lon: float) -> float:
    """Wrap longitude to (−180, 180]."""
    lon = float(lon)
    while lon > 180.0:
        lon -= 360.0
    while lon <= -180.0:
        lon += 360.0
    return lon


def ocean_basin(lat: float, lon: float) -> str:
    """Manuscript basin: Southern (<40°S) and Arctic (≥66.5°N) first, then longitude bands."""
    if pd.isna(lat) or pd.isna(lon):
        return "unknown"
    lat = float(lat)
    lon = longitude_180(lon)
    if lat < SOUTHERN_LAT_MAX:
        return "Southern"
    if lat >= ARCTIC_LAT_MIN:
        return "Arctic"
    if ATLANTIC_LON_WEST <= lon <= ATLANTIC_LON_EAST:
        return "Atlantic"
    if ATLANTIC_LON_EAST < lon <= INDIAN_LON_EAST:
        return "Indian"
    return "Pacific"


def is_north_atlantic(lat: float, lon: float) -> bool:
    """Atlantic basin at or north of the equator (NADW / DWBC pathways)."""
    if pd.isna(lat) or pd.isna(lon):
        return False
    return ocean_basin(lat, lon) == "Atlantic" and float(lat) >= 0.0


def in_qc_baseline_basin(lat: float, lon: float) -> bool:
    """Pacific or subtropical/tropical Indian, including the Chile P06 sector.

    The manuscript Atlantic band (80°W–20°E) puts eastern South Pacific
    stations (≈70–80°W, e.g. P06 off Chile) in the Atlantic. Those stations
    remain Pacific for the crossover QC domain.
    """
    basin = ocean_basin(lat, lon)
    if basin in QC_BASELINE_BASINS:
        return True
    if pd.isna(lat) or pd.isna(lon):
        return False
    lat = float(lat)
    lon = longitude_180(lon)
    return lat < 0.0 and -80.0 <= lon < -70.0 and basin == "Atlantic"


def station_coordinate_lookup(bottles: pd.DataFrame) -> pd.DataFrame:
    """Mean lat/lon keyed by ``EXPOCODE|STATION|CAST``."""
    df = bottles.copy()
    for col in ("EXPOCODE", "STATION", "CAST"):
        df[col] = df[col].astype("string").str.strip()
    df["LATITUDE"] = pd.to_numeric(df["LATITUDE"], errors="coerce")
    df["LONGITUDE"] = pd.to_numeric(df["LONGITUDE"], errors="coerce")
    df["STATION_ID"] = df["EXPOCODE"] + "|" + df["STATION"] + "|" + df["CAST"]
    return (
        df.dropna(subset=["LATITUDE", "LONGITUDE"])
        .groupby("STATION_ID", sort=False)
        .agg(LATITUDE=("LATITUDE", "mean"), LONGITUDE=("LONGITUDE", "mean"))
    )


def annotate_crossover_domain(
    station_summary: pd.DataFrame,
    bottles: pd.DataFrame,
) -> pd.DataFrame:
    """Flag station pairs for the Pacific + subtropical Indian QC baseline.

    North Atlantic and Southern Ocean pairs are kept in the archive as
    ventilation-sensitive (bomb 14C on NADW/DWBC and high-latitude change;
    Lester et al. 2024) and are excluded from the P95 / Figure 5 domain.
    """
    out = station_summary.copy()
    coords = station_coordinate_lookup(bottles)
    lat_map = coords["LATITUDE"]
    lon_map = coords["LONGITUDE"]

    new_ids: list[str] = []
    ref_ids: list[str] = []
    for sid in out["STATION_PAIR_ID"].astype(str):
        e_new, s_new, c_new, e_ref, s_ref, c_ref = parse_station_pair_id(sid)
        new_ids.append(f"{e_new}|{s_new}|{c_new}")
        ref_ids.append(f"{e_ref}|{s_ref}|{c_ref}")

    out["NEW_LATITUDE"] = pd.to_numeric(pd.Series(new_ids, index=out.index).map(lat_map), errors="coerce")
    out["NEW_LONGITUDE"] = pd.to_numeric(pd.Series(new_ids, index=out.index).map(lon_map), errors="coerce")
    out["REF_LATITUDE"] = pd.to_numeric(pd.Series(ref_ids, index=out.index).map(lat_map), errors="coerce")
    out["REF_LONGITUDE"] = pd.to_numeric(pd.Series(ref_ids, index=out.index).map(lon_map), errors="coerce")
    out["PAIR_LATITUDE"] = out[["NEW_LATITUDE", "REF_LATITUDE"]].mean(axis=1)
    out["PAIR_LONGITUDE"] = out[["NEW_LONGITUDE", "REF_LONGITUDE"]].mean(axis=1)

    out["NEW_BASIN"] = [
        ocean_basin(lat, lon) for lat, lon in zip(out["NEW_LATITUDE"], out["NEW_LONGITUDE"])
    ]
    out["REF_BASIN"] = [
        ocean_basin(lat, lon) for lat, lon in zip(out["REF_LATITUDE"], out["REF_LONGITUDE"])
    ]
    out["BASIN"] = np.where(
        out["NEW_BASIN"] == out["REF_BASIN"],
        out["NEW_BASIN"],
        "mixed",
    )
    out["QC_DOMAIN"] = np.array(
        [
            in_qc_baseline_basin(nlat, nlon) and in_qc_baseline_basin(rlat, rlon)
            for nlat, nlon, rlat, rlon in zip(
                out["NEW_LATITUDE"],
                out["NEW_LONGITUDE"],
                out["REF_LATITUDE"],
                out["REF_LONGITUDE"],
            )
        ],
        dtype=bool,
    )
    vent_new = [
        is_north_atlantic(lat, lon) or basin == "Southern"
        for lat, lon, basin in zip(out["NEW_LATITUDE"], out["NEW_LONGITUDE"], out["NEW_BASIN"])
    ]
    vent_ref = [
        is_north_atlantic(lat, lon) or basin == "Southern"
        for lat, lon, basin in zip(out["REF_LATITUDE"], out["REF_LONGITUDE"], out["REF_BASIN"])
    ]
    out["VENTILATION_SENSITIVE"] = np.array(vent_new) | np.array(vent_ref)
    out["DOMAIN_ROLE"] = np.select(
        [out["QC_DOMAIN"], out["VENTILATION_SENSITIVE"]],
        ["qc_baseline", "ventilation_sensitive"],
        default="other",
    )
    return out


def glodap2_baseline_stats(station_summary: pd.DataFrame) -> dict[str, float]:
    gg = station_summary[
        (station_summary["NEW_KIND"] == "GLODAP2") & (station_summary["REF_KIND"] == "GLODAP2")
    ].copy()
    offsets = gg["MEAN_OFFSET"]
    abs_mean = offsets.abs()
    return {
        "n_pairs": float(len(gg)),
        "median_offset": float(offsets.median()) if len(gg) else np.nan,
        "mad": float(abs_mean.median()) if len(gg) else np.nan,
        "p95_abs_mean": float(abs_mean.quantile(0.95)) if len(gg) else np.nan,
    }


def run_crossover_analysis(
    bottles: pd.DataFrame,
    params: CrossoverParams | None = None,
    line_lookup: dict[str, str] | None = None,
    source_kinds: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run crossover analysis (occupation-first).

    Stations are grouped into occupations ``(line, year)`` before pairing:
    multi-leg EXPOCODEs of the same occupation are pooled and never compared
    to each other. Nearest-neighbor matching is occupation A vs occupation B.

    Returns
    -------
    depth_offsets : one row per matched depth level
    station_summary : one row per accepted station crossover
    pair_summary : one row per occupation / pair label
    """
    params = params or CrossoverParams()
    line_lookup = line_lookup or {}

    data = filter_crossover_bottles(bottles)
    if source_kinds is not None:
        kinds = set(source_kinds)
        data = data[data["SOURCE_KIND"].isin(kinds)].copy()

    data = data[data["DEPTH"] > params.min_depth_m].copy()
    stations = build_stations(data, params.min_depth_m)
    if stations.empty:
        empty = pd.DataFrame()
        return empty, empty, empty

    line_lookup = expand_line_lookup(line_lookup or {}, stations)
    profile_cache: dict[str, pd.DataFrame] = {}
    cruise_map = expocode_cruise_map(stations)
    year_map = expocode_year_map(stations)

    # Occupation-first: each station belongs to one (line, year) occupation;
    # all legs of that occupation are pooled before nearest-neighbor matching.
    occ_keys: list[tuple[str, str]] = []
    for _, row in stations.iterrows():
        exp = str(row["EXPOCODE"]).strip()
        key = occupation_key(exp, cruise_map.get(exp, ""), line_lookup, year_map)
        occ_keys.append(key)
    stations = stations.copy()
    stations["OCCUPATION_KEY"] = occ_keys
    stations["OCCUPATION_ID"] = [occupation_id(k) for k in occ_keys]

    for _, station_row in stations.iterrows():
        profile_cache[station_row["STATION_ID"]] = station_profile(data, station_row, params.min_depth_m)

    depth_rows: list[dict] = []
    station_rows: list[dict] = []
    occupation_ids = sorted(stations["OCCUPATION_ID"].unique())

    for occ_a in occupation_ids:
        st_a = stations[stations["OCCUPATION_ID"] == occ_a]
        if st_a.empty:
            continue
        key_a = st_a["OCCUPATION_KEY"].iloc[0]
        for occ_b in occupation_ids:
            if occ_a >= occ_b:
                continue
            st_b = stations[stations["OCCUPATION_ID"] == occ_b]
            if st_b.empty:
                continue
            key_b = st_b["OCCUPATION_KEY"].iloc[0]

            coords_rad = np.radians(st_b[["LATITUDE", "LONGITUDE"]].values)
            tree = BallTree(coords_rad, metric="haversine")
            query_rad = np.radians(st_a[["LATITUDE", "LONGITUDE"]].values)
            dist_rad, idx = tree.query(query_rad, k=1)
            dist_km = dist_rad[:, 0] * EARTH_RADIUS_KM
            nearest_idx = idx[:, 0]

            for i, (_, row_a) in enumerate(st_a.iterrows()):
                if dist_km[i] > params.max_sep_km:
                    continue
                row_b = st_b.iloc[int(nearest_idx[i])]

                new_exp, ref_exp, new_kind, ref_kind, key_new, key_ref = assign_new_reference_occupations(
                    key_a,
                    key_b,
                    str(row_a["SOURCE_KIND"]),
                    str(row_b["SOURCE_KIND"]),
                    str(row_a["EXPOCODE"]),
                    str(row_b["EXPOCODE"]),
                )
                if new_exp == str(row_a["EXPOCODE"]):
                    row_new, row_ref = row_a, row_b
                else:
                    row_new, row_ref = row_b, row_a

                prof_new = profile_cache[row_new["STATION_ID"]]
                prof_ref = profile_cache[row_ref["STATION_ID"]]
                offsets = compare_profiles(prof_new, prof_ref, params)
                if offsets is None:
                    continue

                pair = f"{occupation_label(key_new)} vs {occupation_label(key_ref)}"
                mean_offset = float(offsets["DELC14_OFFSET"].mean())
                station_id = f"{row_new['STATION_ID']}|{row_ref['STATION_ID']}"

                station_rows.append(
                    {
                        "STATION_PAIR_ID": station_id,
                        "NEW_EXPOCODE": new_exp,
                        "REF_EXPOCODE": ref_exp,
                        "NEW_KIND": new_kind,
                        "REF_KIND": ref_kind,
                        "PAIR_LABEL": pair,
                        "NEW_OCCUPATION": occupation_id(key_new),
                        "REF_OCCUPATION": occupation_id(key_ref),
                        "SEPARATION_KM": float(dist_km[i]),
                        "N_LEVELS": int(len(offsets)),
                        "MEAN_OFFSET": mean_offset,
                        "MEDIAN_OFFSET": float(offsets["DELC14_OFFSET"].median()),
                        "STD_OFFSET": float(offsets["DELC14_OFFSET"].std(ddof=1)) if len(offsets) > 1 else 0.0,
                        "TIER": tier_from_mean(mean_offset, params),
                    }
                )

                for _, depth_row in offsets.iterrows():
                    depth_rows.append(
                        {
                            "STATION_PAIR_ID": station_id,
                            "PAIR_LABEL": pair,
                            "NEW_EXPOCODE": new_exp,
                            "REF_EXPOCODE": ref_exp,
                            "DEPTH": float(depth_row["DEPTH"]),
                            "DELC14_OFFSET": float(depth_row["DELC14_OFFSET"]),
                            "SIGMA_COMBINED": float(depth_row["SIGMA_COMBINED"]),
                            "DEPTH_FLAG": bool(abs(depth_row["DELC14_OFFSET"]) > 2 * depth_row["SIGMA_COMBINED"]),
                        }
                    )

    depth_offsets = pd.DataFrame(depth_rows)
    station_summary = pd.DataFrame(station_rows)
    if station_summary.empty:
        return depth_offsets, station_summary, pd.DataFrame()

    pair_summary = (
        station_summary.groupby(["NEW_EXPOCODE", "REF_EXPOCODE", "PAIR_LABEL"], as_index=False)
        .agg(
            N_STATION_PAIRS=("STATION_PAIR_ID", "nunique"),
            N_LEVELS=("N_LEVELS", "sum"),
            MEAN_OFFSET=("MEAN_OFFSET", "mean"),
        )
        .sort_values("N_LEVELS", ascending=False)
    )
    return depth_offsets, station_summary, pair_summary
