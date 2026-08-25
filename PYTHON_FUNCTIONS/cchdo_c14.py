from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import gsw
from data_export import DELC14_OUTPUT_COLUMNS

DEFAULT_DOI = "TBA"
DEFAULT_SOURCE = "CCHDO"
WOCE_MEASURED = 2
WOCE_NO_DATA = 9
SYNTHESIS_GOOD_QC = WOCE_MEASURED  # accepted for synthesis (DELC14QC)
SYNTHESIS_REVIEW_QC = 10  # review / use with caution (DELC14QC)
SYNTHESIS_QC_FLAG = 100  # synthesis exclusion (DELC14QC); not WOCE questionable (= 3)
ARCHIVE_GOOD_DELC14FLAGS = (0, SYNTHESIS_GOOD_QC)  # archive-good: treat 0 and 2 as unflagged at source


def apply_ship_synthesis_delc14qc(df, *, source_col="SOURCE", sources=None):
    """Remap DELC14QC for ship Δ14C exports (CCHDO, Castrillejo, Graven, etc.).

    If *sources* is a set of SOURCE strings, only those rows are updated; otherwise all rows.

    DELC14FLAG ∉ {0, 2}  →  DELC14QC = DELC14FLAG  (drops any manual 10/100 on archive-flagged rows)
    DELC14FLAG ∈ {0, 2} and DELC14QC ∈ {10, 100}  →  unchanged
    DELC14FLAG ∈ {0, 2} and DELC14QC = 0  →  DELC14QC = 2
    """
    out = df.copy()
    if sources is not None:
        source_set = {str(s).strip() for s in sources}
        is_target = out[source_col].astype(str).str.strip().isin(source_set)
    else:
        is_target = pd.Series(True, index=out.index)
    if not is_target.any():
        return out

    subset = out.loc[is_target]
    flag = pd.to_numeric(subset["DELC14FLAG"], errors="coerce")
    qc = pd.to_numeric(subset["DELC14QC"], errors="coerce")

    archive_other = ~flag.isin(ARCHIVE_GOOD_DELC14FLAGS)
    out.loc[flag.index[archive_other], "DELC14QC"] = flag[archive_other]

    archive_ok = flag.isin(ARCHIVE_GOOD_DELC14FLAGS)
    out.loc[flag.index[archive_ok & (qc == 0)], "DELC14QC"] = WOCE_MEASURED
    return out


def apply_cchdo_synthesis_delc14qc(df, *, source_col="SOURCE", cchdo_source=DEFAULT_SOURCE):
    """Remap DELC14QC for CCHDO rows only (see apply_ship_synthesis_delc14qc)."""
    return apply_ship_synthesis_delc14qc(df, source_col=source_col, sources={cchdo_source})

_IMPORT_NA_STRINGS = [
    "-999", "-999.0", "-999.00", "-999.0000",
    "-9999", "-9999.0", "-9999.00", "-9999.0000"
]
_IMPORT_MISSING = (-999.0, -9999.0)

_NETCDF_FIELD_ALIASES = {
    "station": ["station", "section_id", "STNNBR"],
    "cast": ["cast", "CASTNO"],
    "time": ["bottle_time", "time", "DATE"],
    "latitude": ["bottle_latitude", "latitude", "LATITUDE"],
    "longitude": ["bottle_longitude", "longitude", "LONGITUDE"],
    "bottomdepth": ["btm_depth", "DEPTH", "bottomdepth"],
    "bottle": ["bottle_number", "BTLNBR"],
    "pressure": ["pressure", "CTDPRS"],
    "temperature": ["ctd_temperature", "CTDTMP"],
    "salinity": ["ctd_salinity", "CTDSAL"],
    "c13": ["del_carbon_13_dic", "DELC13"],
    "c13flag": ["del_carbon_13_dic_flag", "DELC13F"],
    "c13qc": ["del_carbon_13_dic_qc", "DELC13QC"],
    "c14": ["del_carbon_14_dic", "DELC14"],
    "c14flag": ["del_carbon_14_dic_flag", "DELC14F"],
    "c14err": ["del_carbon_14_dic_error", "C14ERR"],
    "tcarbn": ["total_carbon", "tcarbn", "TCARBN"],
}

_EXCHANGE_FIELD_ALIASES = {
    "expocode": ["EXPOCODE"],
    "station": ["STNNBR", "station", "section_id"],
    "cast": ["CASTNO", "cast"],
    "time": ["DATE", "bottle_time", "time"],
    "latitude": ["LATITUDE", "bottle_latitude", "latitude"],
    "longitude": ["LONGITUDE", "bottle_longitude", "longitude"],
    "bottomdepth": ["bottomdepth", "btm_depth", "DEPTH"],
    "bottle": ["BTLNBR", "bottle_number"],
    "pressure": ["CTDPRS", "pressure"],
    "temperature": ["CTDTMP", "ctd_temperature"],
    "salinity": ["CTDSAL", "ctd_salinity"],
    "c13": ["DELC13", "del_carbon_13_dic"],
    "c13flag": ["DELC13F", "del_carbon_13_dic_flag"],
    "c13qc": ["DELC13QC", "del_carbon_13_dic_qc"],
    "c14": ["DELC14", "del_carbon_14_dic"],
    "c14flag": ["DELC14F", "del_carbon_14_dic_flag"],
    "c14err": ["C14ERR", "del_carbon_14_dic_error"],
    "tcarbn": ["TCARBN", "total_carbon", "tcarbn"],
}

# Large-volume / Gerard exchange (*lv*_hy1.csv): REVPRS/REVTMP stand in for CTDPRS/CTDTMP;
# bottle SALNTY is the usual salinity column (CTDSAL often absent).
_LVS_EXCHANGE_FIELD_ALIASES = {
    **_EXCHANGE_FIELD_ALIASES,
    "pressure": ["REVPRS", "CTDPRS", "pressure"],
    "temperature": ["REVTMP", "CTDTMP", "ctd_temperature"],
    "salinity": ["SALNTY", "CTDSAL", "ctd_salinity"],
}


def _sanitize_missing_values(values):
    """Replace WOCE/GLODAP2 missing sentinels (-999, -9999) with NaN."""
    arr = np.asarray(values)
    numeric = np.asarray(pd.to_numeric(arr.ravel(), errors="coerce")).reshape(arr.shape)
    for sentinel in _IMPORT_MISSING:
        numeric = np.where(numeric == sentinel, np.nan, numeric)
    return numeric


def _resolve_field_names(field, aliases, varmap=None):
    if varmap and field in varmap:
        value = varmap[field]
        return [value] if isinstance(value, str) else value
    return aliases.get(field, [field])


def _read_netcdf_field(ds, possible_names, idx=None, default=np.nan, repeat_levels=None):
    """Return a netCDF variable as a flat array, trying each alias in order."""
    for name in possible_names:
        if name in ds:
            arr = ds[name].values
            if idx is not None:
                if arr.ndim == 2:
                    arr = arr[idx]
                elif arr.ndim == 1 and repeat_levels is not None:
                    arr = np.repeat(arr, repeat_levels)
            return _sanitize_missing_values(arr)
    if idx is not None:
        return np.full(idx[0].size, default)
    return default


def _resolve_woce_flags(data, flags=None):
    """Use file flags when present; otherwise 2 (measured) or 9 (no data)."""
    data = np.asarray(data, dtype=float)
    if flags is not None:
        flags = np.asarray(flags, dtype=float)
        if flags.shape == data.shape and not np.all(np.isnan(flags)):
            return flags
    out = np.full(data.shape, WOCE_NO_DATA, dtype=float)
    out[~np.isnan(data)] = WOCE_MEASURED
    return out


def _format_glodap2_dataframe(df, doi=None, source=DEFAULT_SOURCE):
    """Attach DOI/SOURCE and enforce GLODAP2-compatible column order."""
    df = df.copy()
    df["DOI"] = doi if doi is not None else DEFAULT_DOI
    df["SOURCE"] = source
    return df[DELC14_OUTPUT_COLUMNS]


def _assign_niskin_from_pressure(df, group_cols=("STATION", "CAST")):
    out = df.sort_values([*group_cols, "PRESSURE"], ascending=[True, True, False]).copy()
    out["NISKIN"] = out.groupby(list(group_cols)).cumcount() + 1
    return out


def _exchange_header_line(csv_path):
    with open(csv_path, encoding="latin1") as f:
        for i, line in enumerate(f):
            if line.strip().startswith("EXPOCODE"):
                return i
    raise ValueError(f"No EXPOCODE header row found in {csv_path}")


def load_cchdo_hy_txt(txt_path):
    header_line = 1
    hy = pd.read_csv(
        txt_path,
        header=header_line,
        skiprows=[header_line + 1],
        sep=r"\s+",
        encoding="latin1",
        engine="python",
    )
    hy = hy[hy["STNNBR"] != "*******"]
    hy = hy.rename(columns={
        "STNNBR": "STATION",
        "CASTNO": "CAST",
        "BTLNBR": "BOTTLE",
        "CTDPRS": "PRESSURE",
        "CTDTMP": "TEMPERATURE",
        "CTDSAL": "SALINITY",
    })
    for col in ["STATION", "CAST", "BOTTLE", "PRESSURE", "TEMPERATURE", "SALINITY", "TCARBN"]:
        if col in hy.columns:
            hy[col] = pd.to_numeric(hy[col], errors="coerce")
            hy[col] = _sanitize_missing_values(hy[col].values)
    return _assign_niskin_from_pressure(hy)


def load_cchdo_hy_csv(csv_path):
    header_line = _exchange_header_line(csv_path)
    hy = pd.read_csv(
        csv_path,
        header=header_line,
        skiprows=[header_line + 1],
        encoding="latin1",
    )
    hy.columns = [c.strip() for c in hy.columns]
    hy = hy.rename(columns={
        "STNNBR": "STATION",
        "CASTNO": "CAST",
        "BTLNBR": "BOTTLE",
        "CTDPRS": "PRESSURE",
        "CTDTMP": "TEMPERATURE",
        "CTDSAL": "SALINITY",
    })
    for col in ["STATION", "CAST", "BOTTLE", "PRESSURE", "TEMPERATURE", "SALINITY", "TCARBN"]:
        if col in hy.columns:
            hy[col] = pd.to_numeric(hy[col], errors="coerce")
            hy[col] = _sanitize_missing_values(hy[col].values)
    return _assign_niskin_from_pressure(hy)


def load_cchdo_hy(hy_path):
    path = Path(hy_path)
    if path.suffix.lower() == ".csv":
        return load_cchdo_hy_csv(path)
    return load_cchdo_hy_txt(path)


def fill_a16n_bottle_geo(df, hy):
    """Fill missing bottle LAT/LON/DEPTH/BOTTOMDEPTH after A16N hydro + netCDF merge."""
    out = df.copy()
    if "STATION" not in hy.columns or "CAST" not in hy.columns:
        return out

    agg = {}
    if "LATITUDE" in hy.columns:
        agg["LATITUDE"] = ("LATITUDE", "first")
    if "LONGITUDE" in hy.columns:
        agg["LONGITUDE"] = ("LONGITUDE", "first")
    if "DEPTH" in hy.columns:
        agg["BOTTOMDEPTH"] = ("DEPTH", "max")

    if agg:
        st_geo = hy.groupby(["STATION", "CAST"], as_index=False).agg(**agg)
        out = out.merge(st_geo, on=["STATION", "CAST"], how="left", suffixes=("", "_hy"))
        for col in agg:
            hy_col = f"{col}_hy"
            if col not in out.columns:
                out[col] = out[hy_col]
            elif hy_col in out.columns:
                out[col] = out[col].fillna(out[hy_col])
            out = out.drop(columns=[hy_col], errors="ignore")

    if "DEPTH" not in out.columns:
        out["DEPTH"] = np.nan

    mask = out["DEPTH"].isna() & out["PRESSURE"].notna() & out["LATITUDE"].notna()
    if mask.any():
        out.loc[mask, "DEPTH"] = -gsw.z_from_p(
            out.loc[mask, "PRESSURE"].astype(float).values,
            out.loc[mask, "LATITUDE"].astype(float).values,
        )
    return out


def load_cchdo_netcdf(
    nc_path,
    expocode,
    doi=None,
    source=DEFAULT_SOURCE,
    varmap=None,
    field_aliases=None,
    require_isotopes=True,
):
    """
    Load a CCHDO CF netCDF file into a GLODAP2-compatible radiocarbon DataFrame.

    Args:
        nc_path: Path to bottle or CTD netCDF file.
        expocode: Cruise expocode string.
        doi: Dataset DOI; defaults to "TBA" if not provided.
        source: Value for SOURCE column (default "CCHDO").
        varmap: Map standard field names to netCDF variable names.
        field_aliases: Map standard field names to lists of possible netCDF names.
        require_isotopes: If True (default), drop rows with no DELC13 or DELC14.
            Set False when loading bottle geo for external isotope flag merges.
    """
    aliases = field_aliases or _NETCDF_FIELD_ALIASES
    names_for = lambda field: _resolve_field_names(field, aliases, varmap)

    ds = xr.open_dataset(nc_path)
    n_prof = ds.sizes.get("N_PROF")
    n_levels = ds.sizes.get("N_LEVELS")
    prof_idx, level_idx = np.meshgrid(
        np.arange(n_prof), np.arange(n_levels), indexing="ij"
    )
    flat_idx = (prof_idx.flatten(), level_idx.flatten())
    n_rows = flat_idx[0].size

    latitude = _read_netcdf_field(
        ds, names_for("latitude"), flat_idx, repeat_levels=n_levels
    )
    pressure = _read_netcdf_field(ds, names_for("pressure"), flat_idx)
    depth = -gsw.z_from_p(pressure, latitude)

    time_vals = _read_netcdf_field(
        ds, names_for("time"), flat_idx, repeat_levels=n_levels
    )
    try:
        dtimes = pd.to_datetime(time_vals)
        years, months, days = dtimes.year, dtimes.month, dtimes.day
    except Exception:
        years = months = days = np.full(n_rows, np.nan)

    delc13 = _read_netcdf_field(ds, names_for("c13"), flat_idx)
    delc14 = _read_netcdf_field(ds, names_for("c14"), flat_idx)
    delc13flag = _resolve_woce_flags(
        delc13, _read_netcdf_field(ds, names_for("c13flag"), flat_idx)
    )
    delc14flag = _resolve_woce_flags(
        delc14, _read_netcdf_field(ds, names_for("c14flag"), flat_idx)
    )
    delc13qc = _read_netcdf_field(ds, names_for("c13qc"), flat_idx)
    if isinstance(delc13qc, float) and np.isnan(delc13qc):
        delc13qc = np.zeros(n_rows, dtype=float)

    df = pd.DataFrame({
        "TYPE": "SEAWATER",
        "EXPOCODE": expocode,
        "CRUISE": np.nan,
        "STATION": _read_netcdf_field(
            ds, names_for("station"), flat_idx, repeat_levels=n_levels
        ),
        "REGION": np.nan,
        "CAST": _read_netcdf_field(
            ds, names_for("cast"), flat_idx, repeat_levels=n_levels
        ),
        "BOTTLE": _read_netcdf_field(
            ds, names_for("bottle"), flat_idx, repeat_levels=n_levels
        ),
        "YEAR": years,
        "MONTH": months,
        "DAY": days,
        "LATITUDE": latitude,
        "LONGITUDE": _read_netcdf_field(
            ds, names_for("longitude"), flat_idx, repeat_levels=n_levels
        ),
        "BOTTOMDEPTH": _read_netcdf_field(
            ds, names_for("bottomdepth"), flat_idx, repeat_levels=n_levels
        ),
        "MAXSAMPDEPTH": np.nan,
        "PRESSURE": pressure,
        "DEPTH": depth,
        "TEMPERATURE": _read_netcdf_field(ds, names_for("temperature"), flat_idx),
        "SALINITY": _read_netcdf_field(ds, names_for("salinity"), flat_idx),
        "TCARBN": _read_netcdf_field(
            ds, names_for("tcarbn"), flat_idx, repeat_levels=n_levels
        ),
        "DELC13": delc13,
        "DELC13FLAG": delc13flag,
        "DELC13QC": delc13qc,
        "DELC14": delc14,
        "DELC14UNC": _read_netcdf_field(ds, names_for("c14err"), flat_idx),
        "DELC14FLAG": delc14flag,
        "DELC14QC": 0,
    })
    if require_isotopes:
        df = df.dropna(subset=["DELC13", "DELC14"], how="all")
    return _format_glodap2_dataframe(df, doi=doi, source=source)


def load_cchdo_exchange(
    csv_path,
    doi=None,
    source=DEFAULT_SOURCE,
    expocode=None,
    field_aliases=None,
    varmap=None,
):
    """
    Load a CCHDO WHP exchange CSV into a GLODAP2-compatible radiocarbon DataFrame.

    Args:
        csv_path: Path to exchange-format CSV (e.g. *_hy1.csv).
        doi: Dataset DOI; defaults to "TBA" if not provided.
        source: Value for SOURCE column (default "CCHDO").
        expocode: Override EXPOCODE when not in the file.
        field_aliases: Map standard field names to lists of possible column names.
        varmap: Map standard field names to column names.
    """
    aliases = field_aliases or _EXCHANGE_FIELD_ALIASES
    names_for = lambda field: _resolve_field_names(field, aliases, varmap)

    header_line = 0
    with open(csv_path, encoding="latin1") as f:
        for i, line in enumerate(f):
            if line.strip().startswith("EXPOCODE"):
                header_line = i
                break

    raw = pd.read_csv(
        csv_path,
        header=header_line,
        skiprows=[header_line + 1],
        na_values=_IMPORT_NA_STRINGS,
        encoding="latin1",
    )
    for col in raw.columns:
        if pd.api.types.is_numeric_dtype(raw[col]):
            raw[col] = _sanitize_missing_values(raw[col].values)

    def first_column(colnames):
        for name in colnames:
            if name in raw.columns:
                col = raw[name]
                if pd.api.types.is_numeric_dtype(col):
                    return _sanitize_missing_values(col.values)
                return col
        return np.nan

    isotope_cols = [
        col for col in names_for("c13") + names_for("c14") if col in raw.columns
    ]
    if isotope_cols:
        raw = raw.dropna(subset=isotope_cols, how="all")

    delc13 = first_column(names_for("c13"))
    delc14 = first_column(names_for("c14"))
    delc13flag = _resolve_woce_flags(delc13, first_column(names_for("c13flag")))
    delc14flag = _resolve_woce_flags(delc14, first_column(names_for("c14flag")))

    delc13qc = first_column(names_for("c13qc"))
    if isinstance(delc13qc, float) and np.isnan(delc13qc):
        delc13qc = 0

    years, months, days = _parse_woce_exchange_dates(first_column(names_for("time")))

    expocode_col = first_column(names_for("expocode"))
    if expocode is not None:
        expocode_col = expocode
    elif isinstance(expocode_col, float) and np.isnan(expocode_col):
        raise ValueError("expocode not found in CSV; pass expocode= explicitly")

    pressure = first_column(names_for("pressure"))
    latitude = first_column(names_for("latitude"))

    df = pd.DataFrame({
        "TYPE": "SEAWATER",
        "EXPOCODE": expocode_col,
        "CRUISE": np.nan,
        "STATION": first_column(names_for("station")),
        "REGION": np.nan,
        "CAST": first_column(names_for("cast")),
        "BOTTLE": first_column(names_for("bottle")),
        "YEAR": years,
        "MONTH": months,
        "DAY": days,
        "LATITUDE": latitude,
        "LONGITUDE": first_column(names_for("longitude")),
        "BOTTOMDEPTH": first_column(names_for("bottomdepth")),
        "MAXSAMPDEPTH": np.nan,
        "PRESSURE": pressure,
        "DEPTH": -gsw.z_from_p(pressure, latitude),
        "TEMPERATURE": first_column(names_for("temperature")),
        "SALINITY": first_column(names_for("salinity")),
        "TCARBN": first_column(names_for("tcarbn")),
        "DELC13": delc13,
        "DELC13FLAG": delc13flag,
        "DELC13QC": delc13qc,
        "DELC14": delc14,
        "DELC14UNC": first_column(names_for("c14err")),
        "DELC14FLAG": delc14flag,
        "DELC14QC": 0,
    })
    df = df.dropna(subset=["DELC13", "DELC14"], how="all")
    return _format_glodap2_dataframe(df, doi=doi, source=source)


def _parse_woce_exchange_dates(values):
    """Parse WOCE exchange DATE (YYYYMMDD int/float/str) to year/month/day arrays.

    Plain ``pd.to_datetime`` on integer YYYYMMDD values treats them as nanoseconds
    since the epoch and yields 1970-01-01; try ``%Y%m%d`` first, then fall back.
    """
    if isinstance(values, float) and np.isnan(values):
        empty = np.array([], dtype=float)
        return empty, empty, empty

    series = pd.Series(np.asarray(values).ravel())
    nums = pd.to_numeric(series, errors="coerce")
    yyyymmdd = pd.Series(pd.NA, index=series.index, dtype="string")
    ok = nums.notna()
    if ok.any():
        yyyymmdd.loc[ok] = nums.loc[ok].round().astype("int64").astype(str)
    dtimes = pd.to_datetime(yyyymmdd, format="%Y%m%d", errors="coerce")
    still_na = dtimes.isna() & series.notna()
    if still_na.any():
        dtimes = dtimes.fillna(pd.to_datetime(series[still_na], errors="coerce"))
    return (
        dtimes.dt.year.to_numpy(),
        dtimes.dt.month.to_numpy(),
        dtimes.dt.day.to_numpy(),
    )


def load_cchdo_lvs_exchange(
    csv_path,
    doi=None,
    source=DEFAULT_SOURCE,
    expocode=None,
    field_aliases=None,
    varmap=None,
):
    """
    Load a CCHDO large-volume (LVS / Gerard) WHP exchange CSV.

    LVS ``*lv*_hy1.csv`` files use REVPRS and REVTMP in place of CTDPRS and
    CTDTMP. Exchange DEPTH is station bottom depth; sample DEPTH is computed
    from REVPRS via ``gsw.z_from_p``.

    Args:
        csv_path: Path to LVS exchange CSV (e.g. ``*lv*_hy1.csv``).
        doi: Dataset DOI; defaults to ``"TBA"`` if not provided.
        source: Value for SOURCE column (default ``"CCHDO"``).
        expocode: Override EXPOCODE when not in the file.
        field_aliases: Extra / overriding field → column-name aliases.
        varmap: Map standard field names to column names.
    """
    aliases = dict(_LVS_EXCHANGE_FIELD_ALIASES)
    if field_aliases:
        aliases.update(field_aliases)

    df = load_cchdo_exchange(
        csv_path,
        doi=doi,
        source=source,
        expocode=expocode,
        field_aliases=aliases,
        varmap=varmap,
    )

    # Recompute sample DEPTH from pressure (REVPRS → PRESSURE via LVS aliases).
    pressure = pd.to_numeric(df["PRESSURE"], errors="coerce")
    latitude = pd.to_numeric(df["LATITUDE"], errors="coerce")
    mask = pressure.notna() & latitude.notna()
    if mask.any():
        df = df.copy()
        df.loc[mask, "DEPTH"] = -gsw.z_from_p(
            pressure.loc[mask].to_numpy(dtype=float),
            latitude.loc[mask].to_numpy(dtype=float),
        )
    return df

