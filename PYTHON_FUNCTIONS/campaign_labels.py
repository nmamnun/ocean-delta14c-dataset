"""Human-readable campaign labels for the ship-based DIC Δ14C synthesis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from glodap import load_cruise_titles, load_glodap2_line_lookup

GLODAP2_SOURCE = "GLODAPv2.2023"

_METADATA_DIR = (
    Path(__file__).resolve().parent.parent / "Data" / "metadata"
)
DEFAULT_LABELS_PATH = _METADATA_DIR / "ship_campaign_labels.csv"

# WOCE-line overrides for GLODAP2 expocodes missing from glodap2_line_lookup.json
# (merged with c14_crossover.expand_line_lookup defaults).
GLODAP2_LINE_OVERRIDES: dict[str, str] = {
    "49NZ20010723": "P17N",
    "316N19920502": "P06",
    "316N19941201": "I08S",
    "318M20040615": "P02",
    "33RR20050109": "P14",
    "325019931005": "P10",
    "49K619990523": "P01W",
    "316N19950423": "I03",
    "325019930515": "P17N",
    "316N19921006": "P16A",
    "316N20030922": "A20",
    "316N20031023": "A22",
    "33RO20030604": "A16N",
    "33RO20050111": "A16S",
    "316N19950829": "I01W",
    "316N19951202": "I02E",
    "18DD19940906": "P15N",
    "316N19821201": "ATAS1",
    "33MW19930704": "A16N",
}

# Full ``Line (year)`` labels when WOCE line / alias resolution is unavailable.
GLODAP2_CAMPAIGN_OVERRIDES: dict[str, str] = {
    "06MT19810328": "TTO NAS (1981)",
    "06MT19910210": "South Atlantic NDP051 (1991)",
    "33MW19910711": "WOCE Pacific WHP (1991)",
    "35MF19850224": "Indian Ocean GEOSECS leg (1986)",
    "35MF19890730": "Indian Ocean repeat section (1989)",
    "316N19951111": "WOCE Indian Ocean I08N (1995)",
}


def _normalize_expocode(expocode) -> str:
    return str(expocode).strip()


def _normalize_source(source) -> str:
    return str(source).strip()


def load_ship_campaign_labels(path: Path | str | None = None) -> pd.DataFrame:
    """Load ``match_type, match_key, label`` rows from the metadata CSV."""
    path = DEFAULT_LABELS_PATH if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Campaign label lookup not found: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    required = {"match_type", "match_key", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    df["match_type"] = df["match_type"].str.strip().str.lower()
    df["match_key"] = df["match_key"].str.strip()
    df["label"] = df["label"].str.strip()
    dupes = df.groupby(["match_type", "match_key"]).size()
    dupes = dupes[dupes > 1]
    if not dupes.empty:
        raise ValueError(f"Duplicate campaign label keys in {path}:\n{dupes}")
    return df


def _maps_from_table(df: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    by_expocode = {}
    by_source = {}
    for _, row in df.iterrows():
        if row["match_type"] == "expocode":
            by_expocode[row["match_key"]] = row["label"]
        elif row["match_type"] == "source":
            by_source[row["match_key"]] = row["label"]
        else:
            raise ValueError(f"Unknown match_type: {row['match_type']!r}")
    return by_expocode, by_source


def _resolve_glodap2_line(expocode: str, lookup: dict[str, str]) -> str:
    expocode = _normalize_expocode(expocode)
    if expocode in GLODAP2_LINE_OVERRIDES:
        return GLODAP2_LINE_OVERRIDES[expocode]

    line = lookup.get(expocode, expocode)
    if line != expocode:
        return line

    # Prefix match against combined GLODAP2 CST keys (e.g. 316N200309 → A20).
    best_len = -1
    best_line: str | None = None
    for key, value in lookup.items():
        if not key or value == key:
            continue
        if expocode.startswith(key) or key.startswith(expocode):
            if len(key) > best_len:
                best_len = len(key)
                best_line = value
    return best_line if best_line is not None else expocode


def _is_expocode_fallback_title(expocode: str, title: str) -> bool:
    """True when ``load_cruise_titles`` could not resolve a WOCE / campaign line."""
    expocode = _normalize_expocode(expocode)
    if not title:
        return True
    line = str(title).rsplit(" (", 1)[0].strip()
    return line == expocode


def _glodap2_row_label(
    expocode: str,
    year: int | None,
    lookup: dict[str, str],
    expocode_labels: dict[str, str],
    glodap2_titles: dict[str, str],
) -> str:
    expocode = _normalize_expocode(expocode)
    title = glodap2_titles.get(expocode, "")
    if title and not _is_expocode_fallback_title(expocode, title):
        return title
    return _glodap2_campaign_label(expocode, year, lookup, expocode_labels)


def _glodap2_campaign_label(
    expocode: str,
    year: int | None,
    lookup: dict[str, str],
    expocode_labels: dict[str, str],
) -> str:
    expocode = _normalize_expocode(expocode)
    if expocode in expocode_labels:
        return expocode_labels[expocode]
    if expocode in GLODAP2_CAMPAIGN_OVERRIDES:
        return GLODAP2_CAMPAIGN_OVERRIDES[expocode]

    line = _resolve_glodap2_line(expocode, lookup)
    if year is not None:
        return f"{line} ({int(year)})"
    return line


def assign_campaign_labels(
    df: pd.DataFrame,
    *,
    labels_path: Path | str | None = None,
    glodap2_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Add a ``CAMPAIGN`` column to a ship-based Δ14C table.

  Priority:
    1. ``expocode`` rows in ``ship_campaign_labels.csv`` (CCHDO, author campaigns, etc.)
    2. ``source`` rows in ``ship_campaign_labels.csv`` (literature)
    3. GLODAP2 auto labels via WOCE line lookup + overrides
    """
    out = df.copy()
    label_table = load_ship_campaign_labels(labels_path)
    expocode_labels, source_labels = _maps_from_table(label_table)

    lookup = load_glodap2_line_lookup()
    glodap2_path = (
        Path(__file__).resolve().parent.parent
        / "Data"
        / "processed"
        / "glodap2_radiocarbon.csv"
        if glodap2_path is None
        else Path(glodap2_path)
    )
    glodap2_titles = load_cruise_titles(pd.read_csv(glodap2_path))

    expocode = out["EXPOCODE"].map(_normalize_expocode)
    source = out["SOURCE"].map(_normalize_source)
    year = pd.to_numeric(out["YEAR"], errors="coerce")

    campaign = pd.Series("", index=out.index, dtype="string")

    # Literature and other source-keyed rows.
    source_mask = source.isin(source_labels)
    campaign = campaign.mask(source_mask, source.map(source_labels))

    # Explicit expocode labels (CCHDO, author-provided, manual GLODAP2 fixes).
    exp_mask = campaign.eq("") & expocode.isin(expocode_labels)
    campaign = campaign.mask(exp_mask, expocode.map(expocode_labels))

    # GLODAP2 auto labels.
    glodap2_mask = campaign.eq("") & (source == GLODAP2_SOURCE)
    if glodap2_mask.any():
        glodap2_labels = [
            _glodap2_row_label(
                expocode.loc[idx],
                int(year.loc[idx]) if pd.notna(year.loc[idx]) else None,
                lookup,
                expocode_labels,
                glodap2_titles,
            )
            for idx in out.index[glodap2_mask]
        ]
        campaign.loc[glodap2_mask] = glodap2_labels

    # Remaining rows with expocode: try auto GLODAP2-style label (CCHDO w/o CSV row, etc.).
    remaining = campaign.eq("") & expocode.ne("")
    if remaining.any():
        fallback = [
            _glodap2_row_label(
                expocode.loc[idx],
                int(year.loc[idx]) if pd.notna(year.loc[idx]) else None,
                lookup,
                expocode_labels,
                glodap2_titles,
            )
            for idx in out.index[remaining]
        ]
        campaign.loc[remaining] = fallback

    unmapped = campaign.eq("") | campaign.isna()
    if unmapped.any():
        samples = out.loc[unmapped, ["EXPOCODE", "SOURCE", "CRUISE"]].drop_duplicates().head(20)
        raise ValueError(
            f"{unmapped.sum():,} row(s) without CAMPAIGN label. Examples:\n{samples}"
        )

    out["CAMPAIGN"] = campaign.astype(str)
    return out
