"""Literature synthesis cruise identifiers (EXPOCODE)."""

from __future__ import annotations

import re

import pandas as pd

_SOURCE_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")
_VALID_YEAR_MIN = 1800
_VALID_YEAR_MAX = 2100


def lead_author_from_source(source: str) -> str:
    """First author surname from a literature SOURCE string."""
    text = str(source).strip()
    for sep in (" et al", " and ", " ("):
        if sep in text:
            text = text.split(sep, 1)[0]
    match = re.match(r"([A-Za-z][A-Za-z'-]*)", text)
    return match.group(1) if match else "Unknown"


def slug_cruise(cruise: str, *, max_len: int = 28) -> str:
    """Compact cruise label; keeps digits, letters, and hyphens."""
    text = re.sub(r"\s+", "", str(cruise).strip())
    text = re.sub(r"[^0-9A-Za-z\-]", "", text)
    if len(text) > max_len:
        text = text[:max_len]
    return text or "Cruise"


def _valid_year(value) -> int | None:
    try:
        year = int(value)
    except (TypeError, ValueError):
        return None
    if _VALID_YEAR_MIN <= year <= _VALID_YEAR_MAX:
        return year
    return None


def _year_from_source(source: str) -> int | None:
    match = _SOURCE_YEAR_RE.search(str(source))
    return int(match.group(1)) if match else None


def _group_start_year(years: pd.Series, source: str) -> int | str:
    valid = [_valid_year(y) for y in years]
    valid = [y for y in valid if y is not None]
    if valid:
        return min(valid)
    source_year = _year_from_source(source)
    if source_year is not None:
        return source_year
    return "XXXX"


def build_literature_expocode(source: str, cruise: str, start_year: int | str) -> str:
    """Author + cruise slug + start year."""
    author = lead_author_from_source(source)
    cruise_slug = slug_cruise(cruise)
    return f"{author}_{cruise_slug}_{start_year}"


def _existing_group_expocode(group: pd.DataFrame) -> str | None:
    values = (
        group["EXPOCODE"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s != ""]
        .unique()
    )
    if len(values) == 1:
        return values[0]
    return None


def assign_literature_expocodes(df: pd.DataFrame, *, preserve_existing: bool = True) -> pd.DataFrame:
    """
    Assign literature EXPOCODE per (SOURCE, CRUISE) group.

    Format: {AuthorSurname}_{CruiseSlug}_{StartYear}.
    Non-empty group EXPOCODEs are kept when preserve_existing=True.
    """
    out = df.copy()
    group_keys = out.groupby(["SOURCE", "CRUISE"], sort=False).indices

    expocode_by_group: dict[tuple[str, str], str] = {}
    for (source, cruise), idx in group_keys.items():
        group = out.loc[idx]
        if preserve_existing:
            existing = _existing_group_expocode(group)
            if existing is not None:
                expocode_by_group[(source, cruise)] = existing
                continue
        start_year = _group_start_year(group["YEAR"], source)
        expocode_by_group[(source, cruise)] = build_literature_expocode(source, cruise, start_year)

    # Disambiguate global collisions (same code, different SOURCE/CRUISE groups).
    by_code: dict[str, list[tuple[str, str]]] = {}
    for key, code in expocode_by_group.items():
        by_code.setdefault(code, []).append(key)

    for code, keys in by_code.items():
        if len(keys) == 1:
            continue
        for n, key in enumerate(keys, start=1):
            source, cruise = key
            if n == 1:
                continue
            expocode_by_group[key] = f"{code}_{n}"

    for (source, cruise), idx in group_keys.items():
        out.loc[idx, "EXPOCODE"] = expocode_by_group[(source, cruise)]

    return out
