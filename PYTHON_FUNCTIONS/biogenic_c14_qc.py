"""Write QCed biogenic-carbonate ``.dat`` files from raw archives.

Primary QC notebooks call :func:`sync_raw_archives_to_processed` so every run
rewrites ``Data/processed/biogenic_carbonate/`` from ``Data/raw/`` with
``DELC14QC = 2`` (synthesis-good), then :func:`write_qced_archive` applies
notebook flag lists (10 / 100). Raw files are never modified. Secondary QC
still edits the processed copies afterward.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from cchdo_c14 import SYNTHESIS_GOOD_QC

PROVENANCE_ONLY_FILENAMES = frozenset(
    {
        "Chakraborty_Coral_22.6_70.dat",
        "Raj_Coral_13.39_93.02.dat",
    }
)

_KEY_DIGITS = 6
FlagRule = Callable[[float, float], int | None]


def _measurement_key(date: float, delc14: float) -> tuple[float, float]:
    return (round(date, _KEY_DIGITS), round(delc14, _KEY_DIGITS))


def _flag_lookup(
    flags: Mapping[tuple[float, float], int] | None,
) -> dict[tuple[float, float], int]:
    if not flags:
        return {}
    return {_measurement_key(date, delc14): int(qc) for (date, delc14), qc in flags.items()}


def write_qced_archive(
    raw_path: Path | str,
    processed_path: Path | str,
    flags: Mapping[tuple[float, float], int] | None = None,
    *,
    flag_rule: FlagRule | None = None,
    default_qc: int = SYNTHESIS_GOOD_QC,
    quiet: bool = False,
) -> dict[str, int]:
    """Copy *raw_path* to *processed_path*, setting ``DELC14QC`` from *flags*.

    Raw QC values are ignored (reset to *default_qc*, synthesis-good ``2``).
    Explicit *flags* map ``(DATE, DELC14)`` to a QC code and take precedence
    over *flag_rule*.
    """
    raw_path = Path(raw_path)
    processed_path = Path(processed_path)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw archive not found: {raw_path}")

    lookup = _flag_lookup(flags)
    unmatched = set(lookup)
    counts: dict[int, int] = {}
    out: list[str] = []

    for line in raw_path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            out.append(line)
            continue
        parts = line.split()
        try:
            date, delc14 = float(parts[0]), float(parts[1])
            unc = parts[2]
        except (ValueError, IndexError):
            out.append(line)
            continue
        key = _measurement_key(date, delc14)
        qc = default_qc
        if key in lookup:
            qc = lookup[key]
            unmatched.discard(key)
        elif flag_rule is not None:
            ruled = flag_rule(date, delc14)
            if ruled is not None:
                qc = int(ruled)
        counts[qc] = counts.get(qc, 0) + 1
        out.append(f"{parts[0]} {parts[1]} {unc} {qc}")

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed_path.write_text("\n".join(out) + "\n")

    if unmatched and not quiet:
        preview = ", ".join(f"{k[0]}/{k[1]}" for k in sorted(unmatched)[:5])
        extra = f" (e.g. {preview})" if preview else ""
        print(
            f"WARNING: {len(unmatched)} flag(s) did not match any row in "
            f"{raw_path.name}{extra}"
        )

    n_rows = sum(counts.values())
    flag_bits = ", ".join(
        f"QC={code}:{n}" for code, n in sorted(counts.items()) if code != default_qc
    )
    if not quiet:
        if flag_bits:
            print(f"Wrote {n_rows} row(s) {processed_path.name} ({flag_bits})")
        else:
            print(f"Wrote {n_rows} row(s) {processed_path.name} (QC={default_qc})")
    return {
        "n_rows": n_rows,
        "n_unmatched": len(unmatched),
        **{f"qc_{k}": v for k, v in counts.items()},
    }


def sync_raw_archives_to_processed(
    raw_dir: Path | str,
    processed_dir: Path | str,
    name_token: str,
    *,
    exclude_names: Iterable[str] | None = None,
) -> list[Path]:
    """Rewrite processed ``*.dat`` copies for every matching file in *raw_dir*.

    Files listed in *exclude_names* (default: :data:`PROVENANCE_ONLY_FILENAMES`)
    are skipped even if they still sit in *raw_dir*.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    skip = set(PROVENANCE_ONLY_FILENAMES)
    if exclude_names is not None:
        skip.update(exclude_names)

    raw_files = sorted(
        p
        for p in raw_dir.glob("*.dat")
        if name_token in p.name and p.name not in skip
    )
    written: list[Path] = []
    for raw_path in raw_files:
        dest = processed_dir / raw_path.name
        write_qced_archive(raw_path, dest, quiet=True)
        written.append(dest)
    print(
        f"Synced {len(written)} {name_token.lower()} archive(s) "
        f"{raw_dir} → {processed_dir}"
    )
    return written
