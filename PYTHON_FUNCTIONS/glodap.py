"""Utilities for querying processed GLODAP2 tracer exports."""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

EXPOCODE_COLUMN = "EXPOCODE"

_PROCESSED_DIR = (
    Path(__file__).resolve().parent.parent / "Data" / "processed"
)
DEFAULT_PROCESSED_C14 = _PROCESSED_DIR / "glodap2_radiocarbon.csv"
DEFAULT_LINE_LOOKUP = _PROCESSED_DIR / "glodap2_line_lookup.json"
GLODAP2_CST_URL = (
    "https://www.ncei.noaa.gov/access/ocean-carbon-acidification-data-system/"
    "oceans/GLODAPv2/cruise_table.html"
)
CCHDO_CRUISES_URL = "https://cchdo.ucsd.edu/api/v1/cruise/all?format=json"

_expocode_cache: dict[str, set[str]] = {}
_line_lookup_cache: dict[str, str] | None = None
_cruise_titles_cache: dict[str, str] | None = None
_cruise_titles_cache_key: tuple[tuple[str, int], ...] | None = None


def _normalize_expocode(expocode) -> str:
    return str(expocode).strip()


def _expocodes_from_dataframe(df: pd.DataFrame) -> set[str]:
    if EXPOCODE_COLUMN not in df.columns:
        raise KeyError(f"processed table missing {EXPOCODE_COLUMN!r} column")
    return set(df[EXPOCODE_COLUMN].astype(str).str.strip().dropna())


def _expocodes_from_csv(path: Path) -> set[str]:
    path = path.resolve()
    key = str(path)
    if key not in _expocode_cache:
        if not path.exists():
            raise FileNotFoundError(f"processed GLODAP2 export not found: {path}")
        col = pd.read_csv(path, usecols=[EXPOCODE_COLUMN], dtype=str)[EXPOCODE_COLUMN]
        _expocode_cache[key] = set(col.str.strip().dropna())
    return _expocode_cache[key]


def _expocode_in_processed(expocode, *, path: Path, df: pd.DataFrame | None = None) -> bool:
    expocode = _normalize_expocode(expocode)
    if not expocode:
        return False
    if df is not None:
        return expocode in _expocodes_from_dataframe(df)
    return expocode in _expocodes_from_csv(path)


def c14_expocode_exists(expocode, path=None, df=None) -> bool:
    """
    Return True if expocode has Δ14C rows in the processed GLODAP2 radiocarbon export.

    Args:
        expocode: Cruise expocode string (e.g. ``06AQ19840719``).
        path: Optional path to the processed CSV. Defaults to
            ``Data/processed/glodap2_radiocarbon.csv``.
        df: Optional in-memory processed radiocarbon table. When provided, ``path``
            is ignored and expocodes are read from this DataFrame instead.
    """
    processed_path = DEFAULT_PROCESSED_C14 if path is None else Path(path)
    return _expocode_in_processed(expocode, path=processed_path, df=df)


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


def _download_text(url: str, *, timeout: int = 120) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "ocean-delta14c-dataset"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_glodap2_cst(html: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return WOCE line tags and alias strings keyed by expocode."""
    line_by_exp: dict[str, str] = {}
    alias_by_exp: dict[str, str] = {}
    for chunk in html.split("<tr>")[1:]:
        cols = re.findall(r"<td[^>]*>(.*?)</td>", chunk, re.S)
        if len(cols) < 7:
            continue
        expocode = _strip_html(cols[2])
        aliases = _strip_html(cols[5])
        alias_by_exp[expocode] = aliases
        match = re.search(r"WOCE\s+([A-Z][A-Z0-9]+)", aliases)
        if match:
            line_by_exp[expocode] = match.group(1)
    return line_by_exp, alias_by_exp


def _line_from_alias(aliases: str) -> str | None:
    for part in aliases.split(","):
        token = part.strip().replace(" ", "")
        if re.fullmatch(r"[A-Z]{1,2}\d{2}[A-Z]?", token):
            return token
        match = re.search(r"WOCE\s+([A-Z][A-Z0-9]+)", part)
        if match:
            return match.group(1)
    match = re.search(r"\b([APIS]\d{2}[A-Z]?)\b", aliases)
    if match:
        return match.group(1)
    return None


def _cchdo_woce_lines_by_expocode(json_data) -> dict[str, list[str]]:
    by_expocode: dict[str, list[str]] = {}
    for cruise in json_data:
        expocode = str(cruise.get("expocode", "")).strip()
        if not expocode:
            continue
        lines = cruise.get("collections", {}).get("woce_lines") or []
        if lines:
            by_expocode[expocode] = list(lines)
    return by_expocode


def resolve_woce_line(
    expocode,
    *,
    line_by_exp: dict[str, str],
    alias_by_exp: dict[str, str],
    cchdo_lines_by_exp: dict[str, list[str]],
) -> str:
    expocode = _normalize_expocode(expocode)
    if expocode in line_by_exp:
        return line_by_exp[expocode]
    cchdo_lines = cchdo_lines_by_exp.get(expocode) or []
    if cchdo_lines:
        return cchdo_lines[0]
    alias_line = _line_from_alias(alias_by_exp.get(expocode, ""))
    if alias_line:
        return alias_line
    return expocode


def _read_line_lookup(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_line_lookup_from_web(
    *,
    cst_url: str,
    cchdo_url: str,
    use_cchdo: bool,
) -> dict[str, str]:
    cst_html = _download_text(cst_url)
    line_by_exp, alias_by_exp = _parse_glodap2_cst(cst_html)
    cchdo_lines_by_exp: dict[str, list[str]] = {}
    if use_cchdo:
        try:
            cchdo_data = json.loads(_download_text(cchdo_url))
            cchdo_lines_by_exp = _cchdo_woce_lines_by_expocode(cchdo_data)
        except (urllib.error.URLError, json.JSONDecodeError, OSError):
            cchdo_lines_by_exp = {}

    lookup: dict[str, str] = {}
    expocodes = set(line_by_exp) | set(alias_by_exp) | set(cchdo_lines_by_exp)
    for expocode in expocodes:
        lookup[expocode] = resolve_woce_line(
            expocode,
            line_by_exp=line_by_exp,
            alias_by_exp=alias_by_exp,
            cchdo_lines_by_exp=cchdo_lines_by_exp,
        )
    return lookup


def load_glodap2_line_lookup(
    *,
    path: Path | str | None = None,
    cst_url: str = GLODAP2_CST_URL,
    cchdo_url: str = CCHDO_CRUISES_URL,
    use_cchdo: bool = True,
    refresh: bool = False,
) -> dict[str, str]:
    """Map expocode to WOCE line label (e.g. ``A05``), with expocode fallback.

    Reads ``glodap2_line_lookup.json`` from the processed data directory by default.
    Set ``refresh=True`` to rebuild that file from NOAA/CCHDO (requires network).
    """
    global _line_lookup_cache
    if _line_lookup_cache is not None and not refresh:
        return _line_lookup_cache

    lookup_path = DEFAULT_LINE_LOOKUP if path is None else Path(path)
    if lookup_path.exists() and not refresh:
        _line_lookup_cache = _read_line_lookup(lookup_path)
        return _line_lookup_cache

    try:
        lookup = _build_line_lookup_from_web(
            cst_url=cst_url,
            cchdo_url=cchdo_url,
            use_cchdo=use_cchdo,
        )
    except (urllib.error.URLError, OSError) as err:
        if lookup_path.exists():
            _line_lookup_cache = _read_line_lookup(lookup_path)
            return _line_lookup_cache
        raise RuntimeError(
            f"Could not download GLODAP2 line lookup and no local file at {lookup_path}"
        ) from err

    lookup_path.parent.mkdir(parents=True, exist_ok=True)
    lookup_path.write_text(
        json.dumps(lookup, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _line_lookup_cache = lookup
    return lookup


def cruise_map_title(expocode, year, line_lookup: dict[str, str] | None = None) -> str:
    """Return a map title in ``Line (year)`` format."""
    expocode = _normalize_expocode(expocode)
    if line_lookup is None:
        line_lookup = load_glodap2_line_lookup()
    line = line_lookup.get(expocode, expocode)
    return f"{line} ({int(year)})"


def _cruise_titles_cache_fingerprint(df: pd.DataFrame) -> tuple[tuple[str, int], ...]:
    years = df.groupby(EXPOCODE_COLUMN)["YEAR"].first()
    return tuple(sorted((str(expocode), int(year)) for expocode, year in years.items()))


def load_cruise_titles(
    df: pd.DataFrame,
    *,
    line_lookup: dict[str, str] | None = None,
    refresh: bool = False,
) -> dict[str, str]:
    """Build ``Line (year)`` map titles for each expocode in *df* (cached in module)."""
    global _cruise_titles_cache, _cruise_titles_cache_key

    key = _cruise_titles_cache_fingerprint(df)
    if _cruise_titles_cache is not None and _cruise_titles_cache_key == key and not refresh:
        return _cruise_titles_cache

    if line_lookup is None:
        line_lookup = load_glodap2_line_lookup(refresh=refresh)

    years = df.groupby(EXPOCODE_COLUMN)["YEAR"].first()
    titles = {
        expocode: cruise_map_title(expocode, year, line_lookup)
        for expocode, year in years.items()
    }
    _cruise_titles_cache = titles
    _cruise_titles_cache_key = key
    return titles
