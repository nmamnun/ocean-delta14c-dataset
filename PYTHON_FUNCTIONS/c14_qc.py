"""Δ14C quality control — profile spikes, time-series spikes, and OCIM comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_export import MISSING

_OCIM_REL_PATH = Path("Data/OTHERS/OCIM/D14C_bomb_assimilated_01_2026.nc")
_DEFAULT_UNC = 2.0
_DEFAULT_SIGMA_STRUCT = 3.0
_DEFAULT_OBS_LABEL = "Carbonate record"


def _measurement_sigma(unc, *, sigma_struct=_DEFAULT_SIGMA_STRUCT, default_unc=_DEFAULT_UNC):
    unc = pd.to_numeric(unc, errors="coerce")
    unc = unc.where((unc > 0) & (unc != MISSING), default_unc)
    return np.sqrt(unc**2 + sigma_struct**2)


# ---------------------------------------------------------------------------
# Profile QC
# ---------------------------------------------------------------------------


def _depth_series(df):
    depth = pd.to_numeric(df["DEPTH"], errors="coerce")
    if depth.notna().any():
        return depth
    return pd.to_numeric(df["PRESSURE"], errors="coerce")


def _profile_keys(df):
    keys = ["EXPOCODE", "STATION"]
    if "CAST" in df.columns and df["CAST"].notna().any():
        keys.append("CAST")
    return keys


def _neighbor_bracket(z, i, *, valid):
    below = [j for j in range(i) if valid[j]]
    above = [k for k in range(i + 1, len(z)) if valid[k]]
    if not below or not above:
        return None, None
    return below[-1], above[0]


def _linear_interp(z0, c0, z1, c1, z):
    if z1 == z0:
        return np.nan
    return c0 + (c1 - c0) * (z - z0) / (z1 - z0)


def _is_extreme(c, *, delc14_min, delc14_max):
    return (c < delc14_min) | (c > delc14_max)


def _shallow_median_flags(z, c, *, shallow_max_depth, dev_min, exclude):
    """Flag shallow bottles far from the median of their immediate neighbors."""
    flagged = {}
    for i in range(1, len(z) - 1):
        if exclude[i] or z[i] > shallow_max_depth:
            continue
        expected = 0.5 * (c[i - 1] + c[i + 1])
        resid = float(c[i] - expected)
        if abs(resid) > dev_min:
            flagged[i] = (resid, np.nan)
    return flagged


def _rebound_after_spike(z, c, i, j, k, min_depth, resid_abs_min):
    """Flag rebound at i+1 only if it still deviates from a trend skipping spike *i*."""
    if c[i] >= c[j] or c[i] >= c[k]:
        return None
    n = i + 1
    if n >= len(z) or z[n] < min_depth or i < 1 or n + 1 >= len(z):
        return None
    if abs(c[n] - c[i]) <= resid_abs_min:
        return None
    if not (c[n] > c[i] and c[n] > c[n + 1]):
        return None
    expected = _linear_interp(z[i - 1], c[i - 1], z[n + 1], c[n + 1], z[n])
    if not np.isfinite(expected):
        return None
    resid = float(c[n] - expected)
    if abs(resid) <= resid_abs_min:
        return None
    return n, resid


def _spike_pass(z, c, sig, *, min_depth, resid_abs_min, z_min, exclude):
    """Return list of (index, residual, zscore) for local spikes on one profile."""
    flagged = []
    for i in range(len(z)):
        if z[i] < min_depth or exclude[i]:
            continue
        valid = ~exclude
        valid[i] = False
        j, k = _neighbor_bracket(z, i, valid=valid)
        if j is None or k is None:
            continue
        local_extremum = (
            (c[i] > c[j] and c[i] > c[k])
            or (c[i] < c[j] and c[i] < c[k])
        )
        if not local_extremum:
            continue
        expected = _linear_interp(z[j], c[j], z[k], c[k], z[i])
        if not np.isfinite(expected):
            continue
        resid = float(c[i] - expected)
        zscore = resid / sig[i] if sig[i] > 0 else np.nan
        if (
            abs(resid) > resid_abs_min
            and np.isfinite(zscore)
            and abs(zscore) > z_min
        ):
            flagged.append((i, resid, zscore))
    return flagged


def _flag_row(g, i, z, c, keys, *, resid, zscore, reason):
    row = g.iloc[i]
    out = {k: row[k] for k in keys if k in row.index}
    out.update({
        "BOTTLE": row.get("BOTTLE", np.nan),
        "PRESSURE": row.get("PRESSURE", np.nan),
        "DEPTH": row.get("DEPTH", np.nan),
        "_DEPTH_QC": z[i],
        "DELC14": c[i],
        "DELC14UNC": row.get("DELC14UNC", np.nan),
        "QC_PROF_RESID": resid,
        "QC_PROF_Z": zscore,
        "QC_PROF_FLAG": True,
        "QC_PROF_REASON": reason,
    })
    return out


def _merge_reason(existing, new):
    if existing == new or new in existing.split("|"):
        return existing
    return f"{existing}|{new}"


def detect_profile_outliers(
    df,
    *,
    min_depth=150.0,
    min_bottles=5,
    delc14_min=-300.0,
    delc14_max=200.0,
    shallow_max_depth=200.0,
    shallow_dev_min=50.0,
    resid_abs_min=15.0,
    z_min=4.0,
    sigma_struct=_DEFAULT_SIGMA_STRUCT,
    max_passes=5,
    depth_col=None,
):
    """Flag Δ14C outside [delc14_min, delc14_max] and profile spikes (review only).

    Shallow (<= shallow_max_depth): |value − median(neighbors)| > shallow_dev_min.
    Deep (>= min_depth): local extremum vs bracketing neighbors (iterative).
    """
    if depth_col is None:
        depth = _depth_series(df)
    else:
        depth = pd.to_numeric(df[depth_col], errors="coerce")

    work = df.copy()
    work["_DEPTH_QC"] = depth
    work["_DELC14"] = pd.to_numeric(work["DELC14"], errors="coerce")
    work = work[work["_DELC14"].notna() & (work["_DELC14"] != MISSING)].copy()

    keys = _profile_keys(work)
    rows = []

    for _, grp in work.groupby(keys, dropna=False):
        g = grp.sort_values("_DEPTH_QC")
        z = g["_DEPTH_QC"].to_numpy(dtype=float)
        c = g["_DELC14"].to_numpy(dtype=float)
        sig = _measurement_sigma(g["DELC14UNC"], sigma_struct=sigma_struct).to_numpy()
        extreme_mask = _is_extreme(c, delc14_min=delc14_min, delc14_max=delc14_max)

        out_by_idx = {}

        for i in np.where(extreme_mask)[0]:
            out_by_idx[i] = _flag_row(
                g, i, z, c, keys, resid=np.nan, zscore=np.nan, reason="range",
            )

        if len(g) < min_bottles:
            rows.extend(out_by_idx.values())
            continue

        exclude = extreme_mask.copy()

        for i, (resid, zscore) in _shallow_median_flags(
            z, c,
            shallow_max_depth=shallow_max_depth,
            dev_min=shallow_dev_min,
            exclude=exclude,
        ).items():
            exclude[i] = True
            if i in out_by_idx:
                out_by_idx[i]["QC_PROF_RESID"] = resid
                out_by_idx[i]["QC_PROF_REASON"] = _merge_reason(
                    out_by_idx[i]["QC_PROF_REASON"], "shallow",
                )
            else:
                out_by_idx[i] = _flag_row(
                    g, i, z, c, keys, resid=resid, zscore=zscore, reason="shallow",
                )

        for _ in range(max_passes * len(g)):
            new = _spike_pass(
                z, c, sig,
                min_depth=min_depth,
                resid_abs_min=resid_abs_min,
                z_min=z_min,
                exclude=exclude,
            )
            if not new:
                break
            i, resid, zscore = max(new, key=lambda hit: abs(hit[1]))
            if i in out_by_idx:
                out_by_idx[i]["QC_PROF_RESID"] = resid
                out_by_idx[i]["QC_PROF_Z"] = zscore
                out_by_idx[i]["QC_PROF_REASON"] = _merge_reason(
                    out_by_idx[i]["QC_PROF_REASON"], "spike",
                )
            else:
                out_by_idx[i] = _flag_row(
                    g, i, z, c, keys, resid=resid, zscore=zscore, reason="spike",
                )
            exclude[i] = True
            valid = ~exclude
            valid[i] = False
            j, k = _neighbor_bracket(z, i, valid=valid)
            if j is not None and k is not None:
                rebound = _rebound_after_spike(z, c, i, j, k, min_depth, resid_abs_min)
                if rebound is not None:
                    ridx, rresid = rebound
                    if ridx not in out_by_idx:
                        out_by_idx[ridx] = _flag_row(
                            g, ridx, z, c, keys, resid=rresid, zscore=np.nan,
                            reason="rebound",
                        )
                        exclude[ridx] = True

        rows.extend(out_by_idx.values())

    if not rows:
        return pd.DataFrame(
            columns=[
                *keys, "BOTTLE", "PRESSURE", "DEPTH", "_DEPTH_QC", "DELC14",
                "DELC14UNC", "QC_PROF_RESID", "QC_PROF_Z", "QC_PROF_FLAG", "QC_PROF_REASON",
            ]
        )
    return pd.DataFrame(rows)


def summarize_profile_qc(flags_df, expocode=None):
    """Print a short summary of flagged bottles for one cruise."""
    if flags_df.empty:
        label = expocode or "cruise"
        print(f"{label}: no profile QC flags")
        return
    label = expocode or flags_df["EXPOCODE"].iloc[0]
    print(f"{label}: {len(flags_df)} flagged bottle(s)")
    cols = ["STATION", "CAST", "BOTTLE", "_DEPTH_QC", "DELC14", "QC_PROF_RESID", "QC_PROF_Z", "QC_PROF_REASON"]
    cols = [c for c in cols if c in flags_df.columns]
    print(flags_df[cols].to_string(index=False))


# ---------------------------------------------------------------------------
# Time-series QC / OCIM comparison
# ---------------------------------------------------------------------------


def default_ocim_path():
    """Default OCIM bomb-assimilated Δ14C netCDF (local, not tracked in git)."""
    return Path(__file__).resolve().parent.parent / _OCIM_REL_PATH


def _longitude_0_360(lon):
    return float((lon + 360.0) % 360.0)


def _nearest_ocim_ocean_cell(latitude, longitude, m3d_level, lat1d, lon1d):
    """Return (ilon, ilat) for the nearest wet OCIM grid cell.

    OCIM stores geographic coordinates in ``LAT`` / ``LON`` variables; the
    ``latitude`` / ``longitude`` dimension labels are array indices only.
    """
    lat1d = np.asarray(lat1d, dtype=float)
    lon1d = np.asarray(lon1d, dtype=float)
    lon360 = _longitude_0_360(longitude)

    latg = np.radians(lat1d)
    long = np.radians(lon1d)
    latr = np.radians(latitude)
    lonr = np.radians(lon360)
    dlat = latg[None, :] - latr
    dlon = long[:, None] - lonr
    a = np.sin(dlat / 2) ** 2 + np.cos(latr) * np.cos(latg[None, :]) * np.sin(dlon / 2) ** 2
    dist = 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    ocean = np.asarray(m3d_level.values, dtype=float) > 0
    dist = np.where(ocean, dist, np.inf)
    ilon, ilat = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return ilon, ilat


def _nearest_ocim_depth_index(depth_profile, m3d_profile, target_depth_m):
    """Pick the model depth level closest to *target_depth_m* among wet cells."""
    depths = np.asarray(depth_profile, dtype=float)
    wet = np.asarray(m3d_profile, dtype=float) > 0
    candidates = np.where(wet)[0] if wet.any() else np.arange(len(depths))
    return int(candidates[np.argmin(np.abs(depths[candidates] - target_depth_m))])


def parse_biogenic_carbonate_dat(path):
    """Read metadata header and data table from a biogenic-carbonate ``.dat`` file."""
    path = Path(path)
    meta = {}
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            body = line[1:].lstrip()
            if body in ("", "DATE DELC14 DELC14UNC", "DATE DELC14 DELC14UNC DELC14QC"):
                continue
            if ": " in body:
                key, val = body.split(": ", 1)
                meta[key] = val
            continue
        if line.strip():
            parts = line.split()
            rows.append({
                "DATE": float(parts[0]),
                "DELC14": float(parts[1]),
                "DELC14UNC": float(parts[2]),
                "DELC14QC": int(parts[3]) if len(parts) > 3 else 0,
            })
    return meta, pd.DataFrame(rows)


def extract_ocim_delc14_timeseries(
    ocim_ds,
    latitude,
    longitude,
    depth_m,
    year_min,
    year_max,
    *,
    year_padding=1.0,
    var="D14C",
):
    """
    OCIM Δ14C at the nearest wet grid point and depth level.

    Returns a DataFrame with columns ``DATE`` (decimal year) and ``DELC14``,
    restricted to ``[year_min, year_max]`` ± *year_padding*.
    """
    lat1d = ocim_ds["LAT"].values
    lon1d = ocim_ds["LON"].values
    ilon, ilat = _nearest_ocim_ocean_cell(
        latitude, longitude, ocim_ds["M3d"].isel(depth=0), lat1d, lon1d
    )
    depth_profile = ocim_ds["DEPTH"].isel(longitude=ilon, latitude=ilat).values
    m3d_profile = ocim_ds["M3d"].isel(longitude=ilon, latitude=ilat).values
    idep = _nearest_ocim_depth_index(depth_profile, m3d_profile, depth_m)

    years = np.asarray(ocim_ds["years"].values, dtype=float)
    values = np.asarray(
        ocim_ds[var].isel(longitude=ilon, latitude=ilat, depth=idep).values,
        dtype=float,
    )
    lo = float(year_min) - year_padding
    hi = float(year_max) + year_padding
    mask = (years >= lo) & (years <= hi) & np.isfinite(values)
    out = pd.DataFrame({"DATE": years[mask], "DELC14": values[mask]})
    out.attrs["grid_latitude"] = float(ocim_ds["LAT"].values[ilat])
    out.attrs["grid_longitude"] = float(ocim_ds["LON"].values[ilon])
    out.attrs["grid_depth_m"] = float(depth_profile[idep])
    return out


def plot_coral_delc14_ocim_timeseries(
    coral_path_or_df,
    *,
    ocim_path=None,
    ocim_ds=None,
    year_padding=1.0,
    title=None,
    xlabel="Year (AD)",
    ylabel="Δ14C (‰)",
    figsize=(11, 5),
    y_margin=2.0,
    default_unc=2.0,
    coral_color="C0",
    ocim_color="C1",
    ms=6,
):
    """
    Coral biogenic-carbonate Δ14C (error bars) with OCIM simulation overlay.

    OCIM is sampled at the nearest wet grid point and depth to the coral
    metadata, for model years within the coral record ± *year_padding*.
    Pass an open *ocim_ds* to avoid reopening the large netCDF in loops.
    """
    if isinstance(coral_path_or_df, (str, Path)):
        meta, coral_df = parse_biogenic_carbonate_dat(coral_path_or_df)
        label = Path(coral_path_or_df).name
    else:
        coral_df = coral_path_or_df.copy()
        meta = dict(getattr(coral_path_or_df, "attrs", {}))
        label = meta.get("LABEL", "coral")

    coral_df = coral_df.dropna(subset=["DATE", "DELC14"]).sort_values("DATE")
    if coral_df.empty:
        raise ValueError(f"No coral Δ14C rows for {label}")

    latitude = float(meta["LATITUDE"])
    longitude = float(meta["LONGITUDE"])
    depth_m = abs(float(meta.get("DEPTH", 0.0)))
    year_min = float(coral_df["DATE"].min())
    year_max = float(coral_df["DATE"].max())

    close_ds = ocim_ds is None
    if close_ds:
        import xarray as xr

        path = Path(ocim_path) if ocim_path is not None else default_ocim_path()
        if not path.is_file():
            raise FileNotFoundError(f"OCIM netCDF not found:\n  {path.resolve()}")
        ocim_ds = xr.open_dataset(path)
    try:
        ocim_df = extract_ocim_delc14_timeseries(
            ocim_ds,
            latitude,
            longitude,
            depth_m,
            year_min,
            year_max,
            year_padding=year_padding,
        )
    finally:
        if close_ds:
            ocim_ds.close()

    unc = pd.to_numeric(coral_df.get("DELC14UNC"), errors="coerce")
    unc = unc.where((unc > 0) & (unc != MISSING), default_unc)

    obs_label = _DEFAULT_OBS_LABEL
    if title is None:
        source = meta.get("SOURCE", label)
        location = meta.get("LOCATION", "")
        title = f"{source} — {location}".strip(" —")

    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(
        coral_df["DATE"],
        coral_df["DELC14"],
        yerr=unc,
        fmt="o",
        ms=ms,
        capsize=3,
        elinewidth=1.2,
        markeredgewidth=0.4,
        markeredgecolor="0.3",
        alpha=0.85,
        color=coral_color,
        label=obs_label,
        zorder=3,
    )
    if not ocim_df.empty:
        grid = ocim_df.attrs
        ax.plot(
            ocim_df["DATE"],
            ocim_df["DELC14"],
            color=ocim_color,
            linewidth=1.6,
            label=(
                "OCIM "
                f"({grid['grid_latitude']:.2f}°, "
                f"{grid['grid_longitude']:.1f}°, "
                f"{grid['grid_depth_m']:.0f} m)"
            ),
            zorder=2,
        )
    ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)

    yvals = [coral_df["DELC14"] - unc, coral_df["DELC14"] + unc]
    if not ocim_df.empty:
        yvals.append(ocim_df["DELC14"])
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.set_ylim(min(v.min() for v in yvals) - y_margin, max(v.max() for v in yvals) + y_margin)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    plt.show()


def plot_archive_delc14_ocim_point(
    archive_path_or_df,
    *,
    ocim_path=None,
    ocim_ds=None,
    year_window=1.0,
    title=None,
    xlabel="Year (AD)",
    ylabel="Δ14C (‰)",
    figsize=(8, 5),
    y_margin=5.0,
    default_unc=2.0,
    obs_color="C0",
    ocim_color="C1",
    ms=8,
):
    """
    Single-measurement biogenic-carbonate archive vs OCIM at the same decimal year.

    Plots one observation (error bar) and one OCIM value (marker) interpolated
    to the archive date.  Use for archives with a single Δ14C row instead of
    :func:`plot_coral_delc14_ocim_timeseries`.
    """
    if isinstance(archive_path_or_df, (str, Path)):
        meta, archive_df = parse_biogenic_carbonate_dat(archive_path_or_df)
        label = Path(archive_path_or_df).name
    else:
        archive_df = archive_path_or_df.copy()
        meta = dict(getattr(archive_path_or_df, "attrs", {}))
        label = meta.get("LABEL", "archive")

    archive_df = archive_df.dropna(subset=["DATE", "DELC14"])
    if len(archive_df) != 1:
        raise ValueError(f"Expected 1 measurement, got {len(archive_df)} in {label}")

    row = archive_df.iloc[0]
    date = float(row["DATE"])
    delc14 = float(row["DELC14"])

    latitude = float(meta["LATITUDE"])
    longitude = float(meta["LONGITUDE"])
    depth_m = abs(float(meta.get("DEPTH", 0.0)))

    close_ds = ocim_ds is None
    if close_ds:
        import xarray as xr

        path = Path(ocim_path) if ocim_path is not None else default_ocim_path()
        if not path.is_file():
            raise FileNotFoundError(f"OCIM netCDF not found:\n  {path.resolve()}")
        ocim_ds = xr.open_dataset(path)
    try:
        ocim_df = extract_ocim_delc14_timeseries(
            ocim_ds,
            latitude,
            longitude,
            depth_m,
            date,
            date,
            year_padding=2.0,
        )
    finally:
        if close_ds:
            ocim_ds.close()

    if ocim_df.empty:
        raise ValueError(f"No OCIM values near {date} for {label}")

    ocim_delc14 = float(np.interp(date, ocim_df["DATE"], ocim_df["DELC14"]))
    grid = ocim_df.attrs

    unc = pd.to_numeric(row.get("DELC14UNC"), errors="coerce")
    unc = float(unc) if (pd.notna(unc) and unc > 0 and unc != MISSING) else default_unc

    archive_type = _DEFAULT_OBS_LABEL
    if title is None:
        source = meta.get("SOURCE", label)
        location = meta.get("LOCATION", "")
        title = f"{source} — {location}".strip(" —")

    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(
        [date],
        [delc14],
        yerr=[unc],
        fmt="o",
        ms=ms,
        capsize=3,
        elinewidth=1.2,
        markeredgewidth=0.4,
        markeredgecolor="0.3",
        alpha=0.85,
        color=obs_color,
        label=archive_type,
        zorder=3,
    )
    ax.scatter(
        [date],
        [ocim_delc14],
        s=ms**2 * 1.5,
        color=ocim_color,
        marker="s",
        label=(
            "OCIM "
            f"({grid['grid_latitude']:.2f}°, "
            f"{grid['grid_longitude']:.1f}°, "
            f"{grid['grid_depth_m']:.0f} m)"
        ),
        zorder=4,
    )
    ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)
    ax.set_xlim(date - year_window, date + year_window)
    ax.set_ylim(
        min(delc14 - unc, ocim_delc14) - y_margin,
        max(delc14 + unc, ocim_delc14) + y_margin,
    )
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    plt.show()

    resid = delc14 - ocim_delc14
    print(
        f"DATE={date:.3f}  obs={delc14:.1f}±{unc:.1f}  "
        f"OCIM={ocim_delc14:.1f}  resid={resid:.1f}"
    )


def _ts_neighbor_bracket(t, i, *, valid):
    below = [j for j in range(i) if valid[j]]
    above = [k for k in range(i + 1, len(t)) if valid[k]]
    if not below or not above:
        return None, None
    return below[-1], above[0]


def _ts_linear_interp(t0, c0, t1, c1, t):
    if t1 == t0:
        return np.nan
    return c0 + (c1 - c0) * (t - t0) / (t1 - t0)


def _ts_spike_pass(t, c, sig, *, max_neighbor_gap, resid_abs_min, z_min, exclude):
    """Return list of (index, residual, zscore) for local spikes along time."""
    flagged = []
    for i in range(len(t)):
        if exclude[i]:
            continue
        valid = ~exclude
        valid[i] = False
        j, k = _ts_neighbor_bracket(t, i, valid=valid)
        if j is None or k is None:
            continue
        if (t[i] - t[j]) > max_neighbor_gap or (t[k] - t[i]) > max_neighbor_gap:
            continue
        local_extremum = (
            (c[i] > c[j] and c[i] > c[k])
            or (c[i] < c[j] and c[i] < c[k])
        )
        if not local_extremum:
            continue
        expected = _ts_linear_interp(t[j], c[j], t[k], c[k], t[i])
        if not np.isfinite(expected):
            continue
        resid = float(c[i] - expected)
        zscore = resid / sig[i] if sig[i] > 0 else np.nan
        if (
            abs(resid) > resid_abs_min
            and np.isfinite(zscore)
            and abs(zscore) > z_min
        ):
            flagged.append((i, resid, zscore))
    return flagged


def detect_timeseries_outliers(
    df,
    *,
    date_col="DATE",
    value_col="DELC14",
    unc_col="DELC14UNC",
    min_points=5,
    delc14_min=-300.0,
    delc14_max=250.0,
    resid_abs_min=15.0,
    z_min=4.0,
    max_neighbor_gap=15.0,
    sigma_struct=_DEFAULT_SIGMA_STRUCT,
    default_unc=_DEFAULT_UNC,
    max_passes=5,
):
    """
    Flag Δ14C outside [delc14_min, delc14_max] and local spikes vs time neighbors.

    Interior points are compared to a linear interpolation between the nearest valid
    neighbors in time. A point is flagged when it is a local extremum and both
    the absolute residual and z-score exceed thresholds. Bracketing is skipped
    when either neighbor is more than *max_neighbor_gap* years away.
    """
    work = df.copy()
    work[date_col] = pd.to_numeric(work[date_col], errors="coerce")
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work[work[date_col].notna() & work[value_col].notna() & (work[value_col] != MISSING)]
    work = work.sort_values(date_col).reset_index(drop=True)

    if work.empty:
        return pd.DataFrame(
            columns=[
                date_col, value_col, unc_col, "QC_TS_RESID", "QC_TS_Z",
                "QC_TS_FLAG", "QC_TS_REASON",
            ]
        )

    t = work[date_col].to_numpy(dtype=float)
    c = work[value_col].to_numpy(dtype=float)
    sig = _measurement_sigma(
        work.get(unc_col), sigma_struct=sigma_struct, default_unc=default_unc,
    ).to_numpy(dtype=float)
    extreme_mask = (c < delc14_min) | (c > delc14_max)
    out_by_idx = {}

    for i in np.where(extreme_mask)[0]:
        row = work.iloc[i]
        out_by_idx[i] = {
            date_col: row[date_col],
            value_col: row[value_col],
            unc_col: row.get(unc_col, np.nan),
            "QC_TS_RESID": np.nan,
            "QC_TS_Z": np.nan,
            "QC_TS_FLAG": True,
            "QC_TS_REASON": "range",
        }

    if len(work) >= min_points:
        exclude = extreme_mask.copy()
        for _ in range(max_passes * len(work)):
            new = _ts_spike_pass(
                t, c, sig,
                max_neighbor_gap=max_neighbor_gap,
                resid_abs_min=resid_abs_min,
                z_min=z_min,
                exclude=exclude,
            )
            if not new:
                break
            i, resid, zscore = max(new, key=lambda hit: abs(hit[1]))
            row = work.iloc[i]
            if i in out_by_idx:
                out_by_idx[i]["QC_TS_RESID"] = resid
                out_by_idx[i]["QC_TS_Z"] = zscore
                reason = out_by_idx[i]["QC_TS_REASON"]
                if reason != "spike" and "spike" not in reason.split("|"):
                    out_by_idx[i]["QC_TS_REASON"] = f"{reason}|spike" if reason else "spike"
            else:
                out_by_idx[i] = {
                    date_col: row[date_col],
                    value_col: row[value_col],
                    unc_col: row.get(unc_col, np.nan),
                    "QC_TS_RESID": resid,
                    "QC_TS_Z": zscore,
                    "QC_TS_FLAG": True,
                    "QC_TS_REASON": "spike",
                }
            exclude[i] = True

    if not out_by_idx:
        return pd.DataFrame(
            columns=[
                date_col, value_col, unc_col, "QC_TS_RESID", "QC_TS_Z",
                "QC_TS_FLAG", "QC_TS_REASON",
            ]
        )
    return pd.DataFrame(out_by_idx.values())


def plot_coral_timeseries_outliers(
    coral_path_or_df,
    *,
    flags_df=None,
    title=None,
    xlabel="Year (AD)",
    ylabel="Δ14C (‰)",
    figsize=(11, 4),
    y_margin=2.0,
    default_unc=2.0,
    coral_color="C0",
    flag_color="C3",
    ms=6,
    flag_ms=10,
    **detect_kwargs,
):
    """
    Coral Δ14C time series with auto-detected spike/outlier points highlighted.

    Runs :func:`detect_timeseries_outliers` unless *flags_df* is supplied.
    """
    if isinstance(coral_path_or_df, (str, Path)):
        meta, coral_df = parse_biogenic_carbonate_dat(coral_path_or_df)
        label = Path(coral_path_or_df).name
    else:
        coral_df = coral_path_or_df.copy()
        meta = dict(getattr(coral_path_or_df, "attrs", {}))
        label = meta.get("LABEL", "coral")

    coral_df = coral_df.dropna(subset=["DATE", "DELC14"]).sort_values("DATE")
    if coral_df.empty:
        raise ValueError(f"No coral Δ14C rows for {label}")

    if flags_df is None:
        flags_df = detect_timeseries_outliers(coral_df, **detect_kwargs)

    unc = pd.to_numeric(coral_df.get("DELC14UNC"), errors="coerce")
    unc = unc.where((unc > 0) & (unc != MISSING), default_unc)

    obs_label = _DEFAULT_OBS_LABEL
    if title is None:
        source = meta.get("SOURCE", label)
        location = meta.get("LOCATION", "")
        base = f"{source} — {location}".strip(" —")
        n_flag = len(flags_df)
        title = f"{base} — {n_flag} QC flag(s)" if n_flag else f"{base} — no QC flags"

    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(
        coral_df["DATE"],
        coral_df["DELC14"],
        yerr=unc,
        fmt="o",
        ms=ms,
        capsize=3,
        elinewidth=1.2,
        markeredgewidth=0.4,
        markeredgecolor="0.3",
        alpha=0.85,
        color=coral_color,
        label=obs_label,
        zorder=2,
    )

    if not flags_df.empty:
        ax.scatter(
            flags_df["DATE"],
            flags_df["DELC14"],
            s=flag_ms**2,
            marker="x",
            linewidths=2.0,
            color=flag_color,
            label="QC flag",
            zorder=4,
        )
        for _, row in flags_df.iterrows():
            ax.annotate(
                f"{row['DELC14']:.0f}",
                (row["DATE"], row["DELC14"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7,
                color=flag_color,
            )

    ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)
    yvals = [coral_df["DELC14"] - unc, coral_df["DELC14"] + unc]
    if not flags_df.empty:
        yvals.append(flags_df["DELC14"])
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.set_ylim(min(v.min() for v in yvals) - y_margin, max(v.max() for v in yvals) + y_margin)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    plt.show()

    if not flags_df.empty:
        cols = [c for c in ["DATE", "DELC14", "DELC14UNC", "QC_TS_RESID", "QC_TS_Z", "QC_TS_REASON"]
                if c in flags_df.columns]
        print(flags_df[cols].to_string(index=False))


# ---------------------------------------------------------------------------
# Secondary biogenic-carbonate QC — local ship + carbonate context
# ---------------------------------------------------------------------------

from cchdo_c14 import (
    ARCHIVE_GOOD_DELC14FLAGS,
    SYNTHESIS_QC_FLAG as _SYNTHESIS_QC_FLAG,
    SYNTHESIS_REVIEW_QC,
)
_EARTH_RADIUS_KM = 6371.0
_INVALID_DEPTH = 9000.0


def _decimal_year_from_parts(year, month=None, day=None):
    y = pd.to_numeric(year, errors="coerce")
    m = pd.to_numeric(month, errors="coerce")
    d = pd.to_numeric(day, errors="coerce")
    m = m.fillna(1.0)
    d = d.fillna(1.0)
    return y + (m - 1.0) / 12.0 + (d - 1.0) / 365.25


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return _EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _valid_depth_m(depth):
    depth = pd.to_numeric(depth, errors="coerce")
    return depth.where(depth.abs() < _INVALID_DEPTH)


def _depth_within_tolerance(archive_depth_m, context_depth_m, *, tol_m=50.0):
    ad = pd.to_numeric(archive_depth_m, errors="coerce")
    if pd.isna(ad) or abs(float(ad)) >= _INVALID_DEPTH:
        a = 0.0
    else:
        a = abs(float(ad))
    c = _valid_depth_m(context_depth_m)
    return (c.abs() - a).abs() <= tol_m


def _filter_nearby_context(
    df,
    *,
    archive_lat,
    archive_lon,
    archive_depth_m,
    archive_dates,
    date_col="DATE",
    lat_col="LATITUDE",
    lon_col="LONGITUDE",
    depth_col="DEPTH",
    label_col="LABEL",
    exclude_label=None,
    radius_km=100.0,
    depth_tol_m=50.0,
    year_tol=5.0,
):
    if df.empty:
        return df.iloc[0:0].copy()

    work = df.copy()
    work[date_col] = pd.to_numeric(work[date_col], errors="coerce")
    work[lat_col] = pd.to_numeric(work[lat_col], errors="coerce")
    work[lon_col] = pd.to_numeric(work[lon_col], errors="coerce")
    work[depth_col] = _valid_depth_m(work[depth_col])
    work["DELC14"] = pd.to_numeric(work["DELC14"], errors="coerce")
    work = work.dropna(subset=[date_col, lat_col, lon_col, "DELC14"])

    if exclude_label is not None and label_col in work.columns:
        work = work[work[label_col] != exclude_label]

    dist_km = _haversine_km(archive_lat, archive_lon, work[lat_col], work[lon_col])
    depth_ok = _depth_within_tolerance(archive_depth_m, work[depth_col], tol_m=depth_tol_m)
    archive_dates = np.asarray(archive_dates, dtype=float)
    year_ok = np.min(np.abs(work[date_col].to_numpy()[:, None] - archive_dates[None, :]), axis=1) <= year_tol

    mask = (dist_km <= radius_km) & depth_ok.to_numpy() & year_ok
    return work.loc[mask].copy()


def _prepare_qc_columns(df, *, default_unc=_DEFAULT_UNC):
    out = df.copy()
    out["DELC14QC"] = pd.to_numeric(out.get("DELC14QC"), errors="coerce").fillna(0).astype(int)
    unc = pd.to_numeric(out.get("DELC14UNC"), errors="coerce")
    out["DELC14UNC"] = unc.where((unc > 0) & (unc != MISSING), default_unc)
    return out


def _plot_delc14_qc_timeseries_layer(
    ax,
    df,
    *,
    date_col="DATE",
    focus=False,
    default_unc=_DEFAULT_UNC,
    accepted_color="C0",
    accepted_label=None,
    zorder_base=2,
    ms=6,
    capsize=3,
    show_qc_legend=False,
    plot_accepted=True,
    plot_flags=True,
):
    """Plot accepted rows with error bars; QC=10 stars and QC=100 crosses in crimson."""
    if df.empty:
        return

    work = _prepare_qc_columns(df, default_unc=default_unc)
    accepted = work[work["DELC14QC"].isin(ARCHIVE_GOOD_DELC14FLAGS)]
    flagged_review = work[work["DELC14QC"] == SYNTHESIS_REVIEW_QC]
    flagged_100 = work[work["DELC14QC"] == _SYNTHESIS_QC_FLAG]

    if plot_accepted and not accepted.empty:
        ax.errorbar(
            accepted[date_col],
            accepted["DELC14"],
            yerr=accepted["DELC14UNC"],
            fmt="o",
            ms=ms if focus else max(4, ms - 1),
            capsize=capsize if focus else 2,
            elinewidth=1.2 if focus else 0.9,
            markeredgewidth=0.5 if focus else 0.6,
            markeredgecolor="0.2" if not focus else "0.3",
            alpha=0.9 if focus else 0.85,
            color=accepted_color,
            label=accepted_label,
            zorder=zorder_base + 1,
            linewidth=0,
        )

    star_ms = (ms + 4) ** 2 if focus else (ms + 1) ** 2
    x_ms = (ms + 3) ** 2 if focus else (ms + 2) ** 2
    if plot_flags and not flagged_review.empty:
        ax.scatter(
            flagged_review[date_col],
            flagged_review["DELC14"],
            marker="*",
            s=star_ms,
            color="crimson",
            label=f"DELC14QC={SYNTHESIS_REVIEW_QC}" if show_qc_legend else None,
            zorder=zorder_base + 3,
            linewidths=0,
        )
    if plot_flags and not flagged_100.empty:
        ax.scatter(
            flagged_100[date_col],
            flagged_100["DELC14"],
            marker="x",
            s=x_ms,
            color="crimson",
            linewidths=2.0 if focus else 1.5,
            label=f"DELC14QC={_SYNTHESIS_QC_FLAG}" if show_qc_legend else None,
            zorder=zorder_base + 4,
        )


def _ship_legend_key(row):
    """Repeat surveys: EXPOCODE (YEAR); literature compilations: SOURCE."""
    expocode = str(row.get("EXPOCODE", "")).strip()
    source = str(row.get("SOURCE", "")).strip()
    year = int(float(row["YEAR"]))
    if "_" in expocode:
        return source
    return f"{expocode} ({year})"


def _assign_ship_legend_keys(df):
    work = df.copy()
    work["_legend_key"] = [_ship_legend_key(row) for _, row in work.iterrows()]
    return work


# tab10 index 0 is C0 blue — reserved for the focus archive
_CONTEXT_TAB10 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 0)


def _context_group_colors(n_groups, *, offset=0):
    if offset + n_groups <= 10:
        indices = [_CONTEXT_TAB10[(offset + i) % len(_CONTEXT_TAB10)] for i in range(n_groups)]
        return [plt.cm.tab10(i) for i in indices]
    return [plt.cm.tab20((offset + i) % 20) for i in range(n_groups)]


def _plot_grouped_context_layers(
    ax,
    df,
    *,
    group_col="_legend_key",
    date_col="DATE",
    zorder_base=1,
    ms=4,
    default_unc=_DEFAULT_UNC,
    color_offset=0,
):
    if df.empty:
        return 0

    groups = list(df.groupby(group_col, sort=True))
    colors = _context_group_colors(len(groups), offset=color_offset)
    for i, (label, grp) in enumerate(groups):
        _plot_delc14_qc_timeseries_layer(
            ax,
            grp,
            date_col=date_col,
            focus=False,
            accepted_color=colors[i],
            accepted_label=str(label),
            zorder_base=zorder_base + i,
            ms=ms,
            default_unc=default_unc,
        )
    return len(groups)


def plot_biogenic_secondary_qc_timeseries(
    archive_path,
    *,
    ship_df,
    bc_df,
    ship_radius_km=250.0,
    bc_radius_km=100.0,
    depth_tol_m=50.0,
    year_tol=5.0,
    title=None,
    xlabel="Year (AD)",
    ylabel="Δ14C (‰)",
    figsize=(12, 6),
    y_margin=5.0,
    default_unc=_DEFAULT_UNC,
):
    """
    Secondary QC: archive Δ14C time series with nearby ship and biogenic-carbonate context.

    Ship context uses *ship_radius_km* (default 250 km); biogenic carbonate uses *bc_radius_km*
    (default 100 km). Depth and year windows apply to both.
    """
    archive_path = Path(archive_path)
    meta, archive_df = parse_biogenic_carbonate_dat(archive_path)
    archive_df = archive_df.dropna(subset=["DATE", "DELC14"]).sort_values("DATE")
    if archive_df.empty:
        raise ValueError(f"No archive Δ14C rows in {archive_path.name}")

    archive_lat = float(meta["LATITUDE"])
    archive_lon = float(meta["LONGITUDE"])
    archive_depth = float(meta.get("DEPTH", 0.0))
    archive_label = meta.get("LABEL")
    archive_plot_label = archive_path.stem
    archive_dates = archive_df["DATE"].to_numpy()

    nearby_ship = _filter_nearby_context(
        ship_df,
        archive_lat=archive_lat,
        archive_lon=archive_lon,
        archive_depth_m=archive_depth,
        archive_dates=archive_dates,
        exclude_label=None,
        radius_km=ship_radius_km,
        depth_tol_m=depth_tol_m,
        year_tol=year_tol,
    )
    nearby_bc = _filter_nearby_context(
        bc_df,
        archive_lat=archive_lat,
        archive_lon=archive_lon,
        archive_depth_m=archive_depth,
        archive_dates=archive_dates,
        exclude_label=archive_label,
        radius_km=bc_radius_km,
        depth_tol_m=depth_tol_m,
        year_tol=year_tol,
    )

    if not nearby_ship.empty:
        nearby_ship = _assign_ship_legend_keys(nearby_ship)
    if not nearby_bc.empty and "LABEL" in nearby_bc.columns:
        nearby_bc = nearby_bc.copy()
        nearby_bc["_legend_key"] = nearby_bc["LABEL"].astype(str)

    if title is None:
        source = meta.get("SOURCE", archive_path.stem)
        location = meta.get("LOCATION", "")
        title = f"{source} — {location}".strip(" —")

    fig, ax = plt.subplots(figsize=figsize)

    _plot_delc14_qc_timeseries_layer(
        ax,
        archive_df,
        focus=True,
        accepted_color="C0",
        accepted_label=archive_plot_label,
        zorder_base=2,
        ms=7,
        default_unc=default_unc,
        plot_accepted=True,
        plot_flags=False,
    )

    color_offset = 0
    if not nearby_ship.empty:
        color_offset += _plot_grouped_context_layers(
            ax,
            nearby_ship,
            zorder_base=10,
            ms=5,
            default_unc=default_unc,
            color_offset=color_offset,
        )

    if not nearby_bc.empty:
        color_offset += _plot_grouped_context_layers(
            ax,
            nearby_bc,
            zorder_base=30,
            ms=5,
            default_unc=default_unc,
            color_offset=color_offset,
        )

    _plot_delc14_qc_timeseries_layer(
        ax,
        archive_df,
        focus=True,
        zorder_base=50,
        ms=7,
        default_unc=default_unc,
        plot_accepted=False,
        plot_flags=True,
        show_qc_legend=True,
    )

    ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)
    ax.axvline(1955, color="red", linestyle="--", linewidth=1.0, alpha=0.6, zorder=0)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, alpha=0.3)

    date_series = [archive_df["DATE"]]
    for ctx in (nearby_ship, nearby_bc):
        if not ctx.empty:
            date_series.append(ctx["DATE"])
    all_dates = pd.concat([pd.Series(s) for s in date_series], ignore_index=True)
    xmin, xmax = float(all_dates.min()), float(all_dates.max())
    x_span = xmax - xmin
    x_pad = max(0.5, x_span * 0.06) if x_span > 0 else 1.0
    ax.set_xlim(xmin - x_pad, xmax + x_pad)

    yvals = [archive_df["DELC14"]]
    for ctx in (nearby_ship, nearby_bc):
        if not ctx.empty:
            yvals.append(ctx["DELC14"])
    ymin = min(v.min() for v in yvals) - y_margin
    ymax = max(v.max() for v in yvals) + y_margin
    ax.set_ylim(ymin, ymax)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        by_label = dict(zip(labels, handles))
        ordered = [archive_plot_label] + [k for k in by_label if k != archive_plot_label]
        ordered = [k for k in ordered if k in by_label]
        ax.legend(
            [by_label[k] for k in ordered],
            ordered,
            loc="best",
            fontsize=8,
            framealpha=0.92,
        )

    fig.tight_layout()
    plt.show()

    print(
        f"{archive_path.name}: archive n={len(archive_df)}, "
        f"nearby ship n={len(nearby_ship)} (≤{ship_radius_km:.0f} km), "
        f"nearby BC n={len(nearby_bc)} (≤{bc_radius_km:.0f} km); "
        f"±{depth_tol_m:.0f} m abs depth, ±{year_tol:.0f} yr"
    )

