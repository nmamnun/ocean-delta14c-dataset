"""Tabular export utilities for ocean tracer datasets."""

from pathlib import Path

import pandas as pd

MISSING = -9999

DELC14_OUTPUT_COLUMNS = [
    "TYPE", "EXPOCODE", "CRUISE", "STATION", "REGION", "CAST", "BOTTLE",
    "YEAR", "MONTH", "DAY", "LATITUDE", "LONGITUDE", "BOTTOMDEPTH",
    "MAXSAMPDEPTH", "PRESSURE", "DEPTH", "TEMPERATURE", "SALINITY", "TCARBN",
    "DELC13", "DELC13FLAG", "DELC13QC", "DELC14", "DELC14UNC", "DELC14FLAG",
    "DELC14QC", "SOURCE", "DOI",
]

SHIP_DIC_COMBINED_COLUMNS = [*DELC14_OUTPUT_COLUMNS, "CAMPAIGN"]

_DELC14_STRING_COLUMNS = {
    "TYPE", "EXPOCODE", "CRUISE", "STATION", "REGION", "SOURCE", "DOI", "CAMPAIGN",
}


def _coerce_numeric_columns(df):
    """Coerce numeric columns with pd.to_numeric; leave non-numeric text columns unchanged."""
    out = df.copy()
    for col in out.columns:
        converted = pd.to_numeric(out[col], errors="coerce")
        non_null = out[col].notna()
        if not non_null.any() or converted.loc[non_null].notna().all():
            out[col] = converted.fillna(MISSING)
        else:
            out[col] = out[col].fillna(MISSING)
    return out


def export2csv(df, path, mkdir=True, index=False):
    """Write any DataFrame to CSV; numeric columns coerced, missing values set to -9999."""
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    out = _coerce_numeric_columns(df)
    out.to_csv(path, index=index)
    return path


def export_radiocarbon_csv(df, path, mkdir=True):
    """Write df to CSV; numeric columns are coerced and missing values set to -9999."""
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)

    out_cols = {}
    for col in df.columns:
        if col in _DELC14_STRING_COLUMNS:
            out_cols[col] = [
                str(v) if pd.notna(v) else ""
                for v in df[col].to_numpy()
            ]
        else:
            out_cols[col] = pd.to_numeric(df[col], errors="coerce").fillna(MISSING)

    out = pd.DataFrame(out_cols, index=df.index)
    out.to_csv(path, index=False)
    return out
