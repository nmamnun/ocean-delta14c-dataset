"""Δ14C plotting helpers for radiocarbon synthesis workflows."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import griddata

from cchdo_c14 import WOCE_MEASURED, _sanitize_missing_values
from colormaps import darjeeling_limited, odv_default
from data_export import MISSING

_GEBCO_ASSET_PATH = (
    Path(__file__).resolve().parent / "assets" / "GEBCO_2024_sub_ice_topo.nc"
)
_PLOT_NUMERIC_COLS = (
    "LATITUDE", "LONGITUDE", "DEPTH", "PRESSURE", "BOTTOMDEPTH",
    "DELC14", "DELC14UNC", "DELC13",
)


def _prepare_plot_df(df):
    """Treat export sentinels (-9999) as NaN for plotting."""
    out = df.copy()
    for col in _PLOT_NUMERIC_COLS:
        if col in out.columns:
            out[col] = _sanitize_missing_values(
                pd.to_numeric(out[col], errors="coerce").values
            )
    return out


def _valid_geo_mask(df, lat_col="LATITUDE", lon_col="LONGITUDE"):
    lat = pd.to_numeric(df[lat_col], errors="coerce")
    lon = pd.to_numeric(df[lon_col], errors="coerce")
    return lat.between(-90, 90) & lon.between(-180, 180)


def _colorbar_extend(vmin, vmax):
    if vmin is not None and vmax is not None:
        return "both"
    if vmin is not None:
        return "min"
    if vmax is not None:
        return "max"
    return "neither"


_DELC14_FIGWIDTH = 10  # inches — shared width for map/scatter/hovmöller/profile plots


def _unwrap_longitude(values):
    """Return longitudes on a continuous axis when a transect crosses the dateline."""
    lon = np.asarray(values, dtype=float)
    if np.all(np.isnan(lon)):
        return lon
    raw_span = np.nanmax(lon) - np.nanmin(lon)
    if raw_span <= 180:
        return lon
    unwrapped = lon.copy()
    unwrapped[lon < 0] += 360
    if np.nanmax(unwrapped) - np.nanmin(unwrapped) < raw_span:
        return unwrapped
    shifted = lon.copy()
    shifted[lon > 0] -= 360
    if np.nanmax(shifted) - np.nanmin(shifted) < raw_span:
        return shifted
    return lon


def _longitude_was_unwrapped(values):
    lon = np.asarray(values, dtype=float)
    if lon.size == 0 or np.all(np.isnan(lon)):
        return False
    unwrapped = _unwrap_longitude(lon)
    raw_span = np.nanmax(lon) - np.nanmin(lon)
    new_span = np.nanmax(unwrapped) - np.nanmin(unwrapped)
    return new_span < raw_span - 1


def _longitude_span(values):
    lon = _unwrap_longitude(np.asarray(values, dtype=float))
    return np.nanmax(lon) - np.nanmin(lon)


def _section_axis(
    df,
    lat_col="LATITUDE",
    lon_col="LONGITUDE",
    station_col="STATION",
):
    """Pick LATITUDE or LONGITUDE as the along-track section axis from station spans."""
    plot_df = _prepare_plot_df(df)
    subset = plot_df.loc[_valid_geo_mask(plot_df, lat_col, lon_col)].dropna(
        subset=[lat_col, lon_col, station_col]
    )
    if subset.empty:
        lat_n = (
            _valid_geo_mask(plot_df, lat_col, lon_col) & plot_df[lat_col].notna()
        ).sum() if lat_col in plot_df.columns else 0
        lon_n = (
            _valid_geo_mask(plot_df, lat_col, lon_col) & plot_df[lon_col].notna()
        ).sum() if lon_col in plot_df.columns else 0
        return lon_col if lon_n > lat_n else lat_col
    stations = subset.groupby(station_col)
    lat_span = stations[lat_col].first().max() - stations[lat_col].first().min()
    lon_span = _longitude_span(stations[lon_col].first().values)
    return lat_col if lat_span >= lon_span else lon_col


def _geo_axis_label(axis_col, values=None):
    if axis_col == "LATITUDE":
        return "Latitude"
    if values is not None and _longitude_was_unwrapped(values):
        return "Longitude (°E, unwrapped)"
    return "Longitude"


def _section_coord(values, axis_col):
    """Return coordinate array for section plots, unwrapping longitude when needed."""
    if axis_col == "LONGITUDE":
        return _unwrap_longitude(values)
    return np.asarray(values, dtype=float)


def default_gebco_path():
    """Default GEBCO_2024 global grid path under PYTHON_FUNCTIONS/assets/."""
    return _GEBCO_ASSET_PATH


def _resolve_gebco_path(path=None):
    """Return path to the local GEBCO netCDF; raise if the file is missing."""
    path = Path(path) if path is not None else _GEBCO_ASSET_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"GEBCO bathymetry not found at {path}. "
            "Download GEBCO_2024_sub_ice_topo.nc into PYTHON_FUNCTIONS/assets/."
        )
    return path


def _open_gebco_elevation(path):
    """Open a GEBCO netCDF and return (dataset, elevation, lat_name, lon_name)."""
    import xarray as xr

    ds = xr.open_dataset(path)
    elev = None
    for var in ("elevation", "z", "Band1", "depth"):
        if var in ds:
            elev = ds[var]
            break
    if elev is None:
        ds.close()
        raise ValueError(f"Could not find elevation variable in {path}")

    lat_name = next((n for n in ("lat", "latitude", "y") if n in ds.coords), None)
    lon_name = next((n for n in ("lon", "longitude", "x") if n in ds.coords), None)
    if lat_name is None or lon_name is None:
        ds.close()
        raise ValueError(f"Could not find lat/lon coordinates in {path}")
    return ds, elev, lat_name, lon_name


def _lons_for_gebco_grid(lons, ds, lon_name):
    """Map geographic longitudes into the convention used by a GEBCO grid."""
    lons = np.asarray(lons, dtype=float)
    lon_max = float(ds[lon_name].max())
    if lon_max > 180:
        return np.mod(lons, 360.0)
    return ((lons + 180.0) % 360.0) - 180.0


def _sample_gebco_elevation(path, lats, lons):
    """Sample seafloor depth (m, positive down) from GEBCO at geographic lat/lon points."""
    import xarray as xr

    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    ds, elev, lat_name, lon_name = _open_gebco_elevation(path)
    try:
        lat_coord = np.asarray(ds[lat_name].values, dtype=float)
        lon_coord = np.asarray(ds[lon_name].values, dtype=float)
        lat_min, lat_max = float(lat_coord.min()), float(lat_coord.max())
        lon_min, lon_max = float(lon_coord.min()), float(lon_coord.max())
        lons = _lons_for_gebco_grid(lons, ds, lon_name)

        out = np.full(lats.shape, np.nan, dtype=float)
        in_file = (
            (lats >= lat_min) & (lats <= lat_max)
            & (lons >= lon_min) & (lons <= lon_max)
        )
        if not in_file.any():
            return out

        sampled = elev.sel(
            **{
                lat_name: xr.DataArray(lats[in_file], dims="points"),
                lon_name: xr.DataArray(lons[in_file], dims="points"),
            },
            method="nearest",
        ).values
        sampled = np.atleast_1d(np.asarray(sampled, dtype=float)).ravel()
        depths = np.where(sampled < 0, -sampled, np.nan)
        out[in_file] = depths
        return out
    finally:
        ds.close()


def _sample_gebco_at_stations(path, subset, station_col="STATION"):
    """Return {station: seafloor depth (m)} sampled from a GEBCO/ETOPO netCDF grid."""
    cols = [station_col, "LATITUDE", "LONGITUDE"]
    if not all(col in subset.columns for col in cols):
        raise ValueError(
            "GEBCO bathymetry requires STATION, LATITUDE, and LONGITUDE columns"
        )

    stn = (
        subset.dropna(subset=cols)
        .groupby(station_col, as_index=False)
        .agg({"LATITUDE": "median", "LONGITUDE": "median"})
    )
    if stn.empty:
        return {}

    depths = _sample_gebco_elevation(
        path, stn["LATITUDE"].values, stn["LONGITUDE"].values,
    )
    floors = {}
    for stn_id, depth in zip(stn[station_col].values, depths):
        depth = float(depth)
        if np.isfinite(depth) and depth > 0:
            floors[stn_id] = depth
    return floors


def _gebco_bathymetry_on_section_grid(path, subset, x_col, y_grid, station_col="STATION"):
    """GEBCO seafloor depth on the section grid: sample at stations, interpolate depth only."""
    gebco_floors = _sample_gebco_at_stations(path, subset, station_col)
    if not gebco_floors:
        return None

    cols = [station_col, x_col]
    if not all(col in subset.columns for col in cols):
        return None

    sect_y = _section_coord(subset[x_col].values, x_col)
    work = subset.assign(_sect_y=sect_y)
    x_vals = []
    depths = []
    for stn_id, grp in work.groupby(station_col):
        depth = gebco_floors.get(stn_id)
        if depth is None:
            continue
        x_vals.append(float(np.median(grp["_sect_y"].values)))
        depths.append(depth)

    if len(x_vals) < 2:
        return None
    x_vals = np.asarray(x_vals, dtype=float)
    depths = np.asarray(depths, dtype=float)
    order = np.argsort(x_vals)
    x_vals = x_vals[order]
    depths = depths[order]

    out = np.full(np.shape(y_grid), np.nan, dtype=float)
    inside = (y_grid >= x_vals.min()) & (y_grid <= x_vals.max())
    if inside.any():
        out[inside] = np.interp(y_grid[inside], x_vals, depths)
    return out


def _section_floor_depths(
    subset, x_col, gebco_floors=None, station_col="STATION",
):
    """Per-station seafloor depths for masking: BOTTOMDEPTH, else GEBCO when available."""
    if station_col not in subset.columns:
        return None, None

    gebco_floors = gebco_floors or {}

    sect_y = _section_coord(subset[x_col].values, x_col)
    work = subset.assign(_sect_y=sect_y)
    x_vals = []
    depths = []
    for stn_id, grp in work.groupby(station_col):
        floor = np.nan
        if "BOTTOMDEPTH" in grp.columns:
            bottom = _sanitize_missing_values(grp["BOTTOMDEPTH"].values.astype(float))
            if np.isfinite(bottom).any():
                floor = float(np.nanmax(bottom))
        if not np.isfinite(floor) and stn_id in gebco_floors:
            floor = gebco_floors[stn_id]
        if np.isfinite(floor) and floor > 0:
            x_vals.append(float(np.median(grp["_sect_y"].values)))
            depths.append(floor)

    if not x_vals:
        return None, None
    x_vals = np.asarray(x_vals, dtype=float)
    depths = np.asarray(depths, dtype=float)
    order = np.argsort(x_vals)
    return x_vals[order], depths[order]


def _interp_bathymetry_on_grid(y_grid, x_bathy, bathy_depth):
    """Interpolate seafloor depth onto the hovmöller horizontal grid."""
    if len(x_bathy) == 1:
        return np.full_like(y_grid, bathy_depth[0], dtype=float)
    return np.interp(
        y_grid, x_bathy, bathy_depth,
        left=bathy_depth[0], right=bathy_depth[-1],
    )


def _draw_hovmoller_bathymetry(ax, y_grid, z_max, bathy_on_grid):
    """Shade seafloor on top of a hovmöller section."""
    valid = np.isfinite(bathy_on_grid) & (bathy_on_grid > 0)
    if not valid.any():
        return
    ax.fill_between(
        y_grid, bathy_on_grid, z_max,
        where=valid,
        color="0.85",
        zorder=4,
    )


def _vertical_profile_on_grid(z_pts, c_pts, z_grid, extrapolate_to_surface=False):
    """Interpolate one station profile onto depth grid; optional flat extrapolation to 0 m."""
    order = np.argsort(z_pts)
    z_pts = z_pts[order]
    c_pts = c_pts[order]
    z_unique, inv = np.unique(z_pts, return_inverse=True)
    if len(z_unique) == 1:
        c_unique = np.array([np.mean(c_pts)])
    else:
        c_unique = np.array([np.mean(c_pts[inv == k]) for k in range(len(z_unique))])
    if len(z_unique) == 1:
        out = np.full_like(z_grid, np.nan, dtype=float)
        if extrapolate_to_surface and z_unique[0] > 0:
            out[z_grid < z_unique[0]] = c_unique[0]
        out[np.argmin(np.abs(z_grid - z_unique[0]))] = c_unique[0]
        return out
    left = c_unique[0] if extrapolate_to_surface else np.nan
    return np.interp(z_grid, z_unique, c_unique, left=left, right=np.nan)


def _station_floor_depth(grp, stn_id=None, gebco_floors=None, bathy_on_grid=None, y_stn=None):
    """Seafloor depth for one station (BOTTOMDEPTH, else GEBCO, else section floor interp)."""
    if "BOTTOMDEPTH" in grp.columns:
        bottom = _sanitize_missing_values(grp["BOTTOMDEPTH"].values.astype(float))
        if np.isfinite(bottom).any():
            return float(np.nanmax(bottom))
    if gebco_floors and stn_id is not None and stn_id in gebco_floors:
        return gebco_floors[stn_id]
    if bathy_on_grid is not None and y_stn is not None:
        return float(np.interp(y_stn, bathy_on_grid[0], bathy_on_grid[1]))
    return np.nan


def _hovmoller_values_per_station_columns(
    subset,
    y,
    z,
    c,
    y_grid,
    z_grid,
    station_col="STATION",
    mask_below_bathymetry=False,
    bathy_on_grid=None,
    gebco_floors=None,
    extrapolate_to_surface=False,
):
    """Fill hovmöller grid with vertical profiles in nearest-station columns only."""
    values = np.full((len(z_grid), len(y_grid)), np.nan, dtype=float)
    if station_col not in subset.columns:
        return values

    # Unwrap longitude (or other section axis) once for the whole section.
    sect_y = _section_coord(subset[y].values, y)
    work = subset.assign(_sect_y=sect_y)

    stations = []
    for stn_id, grp in work.groupby(station_col):
        y_stn = float(np.median(grp["_sect_y"].values))
        stations.append((y_stn, stn_id, grp))
    stations.sort(key=lambda item: item[0])
    if not stations:
        return values

    stn_y = np.array([item[0] for item in stations])
    stn_index = np.argmin(np.abs(y_grid[:, np.newaxis] - stn_y[None, :]), axis=1)
    bathy_lookup = (y_grid, bathy_on_grid) if bathy_on_grid is not None else None

    for i, (y_stn, stn_id, grp) in enumerate(stations):
        col_idx = stn_index == i
        if not col_idx.any():
            continue
        c_col = _vertical_profile_on_grid(
            grp[z].values.astype(float),
            grp[c].values.astype(float),
            z_grid,
            extrapolate_to_surface=extrapolate_to_surface,
        )
        values[:, col_idx] = c_col[:, np.newaxis]

        if mask_below_bathymetry:
            floor = _station_floor_depth(
                grp,
                stn_id=stn_id,
                gebco_floors=gebco_floors,
                bathy_on_grid=bathy_lookup,
                y_stn=y_stn,
            )
            if np.isfinite(floor) and floor > 0:
                iz = np.where(z_grid > floor)[0]
                jz = np.where(col_idx)[0]
                values[np.ix_(iz, jz)] = np.nan

    return values


_POLAR_SOUTH_LAT_BOUND = -45.0
_POLAR_NORTH_LAT_BOUND = 45.0


def _infer_polar_map_region(
    lats,
    southern_bound=_POLAR_SOUTH_LAT_BOUND,
    northern_bound=_POLAR_NORTH_LAT_BOUND,
):
    """Return 'south', 'north', or None when all points lie in one polar cap."""
    lats = np.asarray(lats, dtype=float)
    if lats.size == 0 or np.all(np.isnan(lats)):
        return None
    lat_min = float(np.nanmin(lats))
    lat_max = float(np.nanmax(lats))
    if lat_max <= southern_bound:
        return "south"
    if lat_min >= northern_bound:
        return "north"
    return None


def plot_delc14_map(
    df,
    vmin=None,
    vmax=None,
    depth_max=6000,
    central_longitude=None,
    polar=None,
    projection_type="Robin",
    cmap=None,
    source=None,
    title=None,
    extend=None,
):
    """Map Δ14C using standardized GLODAP column names.

    Points with valid DELC14 and DEPTH ≤ ``depth_max`` (or missing depth) are
    shown. When ``polar`` is None, South Polar Stereo is used only if every
    point lies at or south of 45°S; North Polar Stereo only if every point
    lies at or north of 45°N; otherwise a global projection is used.
    ``polar=True`` / ``polar=False`` force south polar / global views.
    """
    if cmap is None:
        cmap = odv_default()
    df = _prepare_plot_df(df)
    points = df[
        _valid_geo_mask(df)
        & ((df["DEPTH"] <= depth_max) | df["DEPTH"].isna())
        & df["DELC14"].notna()
    ]
    if points.empty:
        print("No valid map points (need DELC14 and LATITUDE/LONGITUDE in range).")
        return
    if source is None and "SOURCE" in df.columns:
        sources = df["SOURCE"].dropna().astype(str).str.strip().unique()
        if len(sources) == 1:
            source = sources[0]
    if central_longitude is None and not points.empty:
        lon_median = points["LONGITUDE"].median()
        central_longitude = float(lon_median) if pd.notna(lon_median) else -150.0
    elif central_longitude is None:
        central_longitude = -150.0
    if polar is True:
        polar_region = "south"
    elif polar is False:
        polar_region = None
    elif not points.empty:
        polar_region = _infer_polar_map_region(points["LATITUDE"].values)
    else:
        polar_region = None
    figsize = (6, 6) if polar_region is not None else (_DELC14_FIGWIDTH, 6)
    fig = plt.figure(figsize=figsize)
    if polar_region == "south":
        ax = plt.axes(projection=ccrs.SouthPolarStereo())
        ax.set_extent(
            [-180, 180, -90, _POLAR_SOUTH_LAT_BOUND], ccrs.PlateCarree()
        )
    elif polar_region == "north":
        ax = plt.axes(projection=ccrs.NorthPolarStereo())
        ax.set_extent(
            [-180, 180, _POLAR_NORTH_LAT_BOUND, 90], ccrs.PlateCarree()
        )
    else:
        if projection_type == "Plate":
            projection = ccrs.PlateCarree(central_longitude=central_longitude)
        elif projection_type == "Robin":
            projection = ccrs.Robinson(central_longitude=central_longitude)
        elif projection_type == "Moll":
            projection = ccrs.Mollweide(central_longitude=central_longitude)
        else:
            raise ValueError(f"Projection type '{projection_type}' is not supported.")
        ax = plt.axes(projection=projection)
        ax.set_global()
    ax.add_feature(cfeature.LAND, zorder=1)
    ax.add_feature(cfeature.COASTLINE, zorder=1)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.right_labels = True
    gl.top_labels = False
    sc = ax.scatter(
        points["LONGITUDE"],
        points["LATITUDE"],
        c=points["DELC14"],
        cmap=cmap,
        s=50,
        edgecolor="none",
        vmin=vmin,
        vmax=vmax,
        transform=ccrs.PlateCarree(),
    )
    if title is None:
        if polar_region == "south":
            polar_suffix = " — South Polar View"
        elif polar_region == "north":
            polar_suffix = " — North Polar View"
        else:
            polar_suffix = ""
        title = f"{source} Δ14C{polar_suffix}" if source else f"Δ14C{polar_suffix}"
    ax.set_title(title)
    cbar_extend = extend if extend is not None else _colorbar_extend(vmin, vmax)
    fig.colorbar(
        sc, label="permil", orientation="vertical",
        shrink=0.6, pad=0.05, extend=cbar_extend,
    )
    fig.tight_layout()
    plt.show()



def plot_delc14_scatter(
    df,
    x=None,
    y="DEPTH",
    c="DELC14",
    xlabel=None,
    ylabel="Depth (m)",
    title=None,
    vmin=None,
    vmax=None,
    cmap=None,
    clabel=None,
    extend=None,
    xlim=None,
    figsize=None,
    s=40,
    qc_col="DELC14QC",
    flag_value=None,
    flag_marker="x",
    flag_ms=9,
    flag_color="crimson",
    flag_label=None,
):
    """Scatter plot of radiocarbon fields; x defaults to the dominant transect axis."""
    if cmap is None:
        cmap = odv_default()
    df = _prepare_plot_df(df)
    if x is None:
        x = _section_axis(df)
    mask = (
        df[[c, x, y]].notna().all(axis=1)
        & _valid_geo_mask(df)
        & (df[y] >= 0)
    )
    subset = df.loc[mask]
    if subset.empty:
        print(f"No valid {c} vs {y} points to plot (need non-null {c}, {x}, {y}).")
        return
    x_vals = _section_coord(subset[x].values, x)
    if xlabel is None:
        xlabel = _geo_axis_label(x, subset[x].values)
    if figsize is None:
        figsize = (_DELC14_FIGWIDTH, 6)
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        x_vals, subset[y], c=subset[c],
        vmin=vmin, vmax=vmax, cmap=cmap, s=s, edgecolor=None,
    )
    if flag_value is not None and qc_col in subset.columns:
        flagged = subset.loc[pd.to_numeric(subset[qc_col], errors="coerce") == flag_value]
        if not flagged.empty:
            flag_x = _section_coord(flagged[x].values, x)
            ax.scatter(
                flag_x,
                flagged[y],
                s=flag_ms ** 2,
                marker=flag_marker,
                linewidths=2.0,
                color=flag_color,
                label=flag_label or f"flagged ({qc_col}={flag_value})",
                zorder=5,
            )
            ax.legend(loc="lower right")
    ax.invert_yaxis()
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    cbar_extend = extend if extend is not None else _colorbar_extend(vmin, vmax)
    fig.colorbar(sc, label=clabel or c, extend=cbar_extend)
    fig.tight_layout()
    plt.show()





def plot_delc14_hovmoller(
    df,
    y=None,
    z="DEPTH",
    c="DELC14",
    ylabel=None,
    zlabel="Depth (m)",
    title=None,
    vmin=None,
    vmax=None,
    cmap=None,
    bins_y=200,
    bins_z=200,
    method="linear",
    overlay_bathymetry=False,
    bathymetry_path=None,
    clabel=None,
    extend=None,
    xlim=None,
):
    """Hovmöller diagram; horizontal axis defaults to the dominant transect direction.

    Gridding is per-station (no horizontal interpolation). Profiles are extrapolated
    flat to the surface (0 m). Values below the deepest sample and below the seafloor
    are masked using BOTTOMDEPTH per station, with GEBCO fallback when BOTTOMDEPTH is
    missing. Requires PYTHON_FUNCTIONS/assets/GEBCO_2024_sub_ice_topo.nc (not
    auto-downloaded). Set overlay_bathymetry=True to draw the grey GEBCO seafloor fill.
    """
    if cmap is None:
        cmap = odv_default()
    df = _prepare_plot_df(df)
    if y is None:
        y = _section_axis(df)
    mask = (
        df[[c, y, z]].notna().all(axis=1)
        & _valid_geo_mask(df)
        & (df[z] >= 0)
    )
    subset = df.loc[mask]
    if subset.empty:
        print(f"No valid {c} section points to plot (need non-null {c}, {y}, {z}).")
        return
    y_vals = _section_coord(subset[y].values, y)
    if ylabel is None:
        ylabel = _geo_axis_label(y, subset[y].values)

    n_stations = subset["STATION"].nunique() if "STATION" in subset.columns else bins_y
    bins_y = max(n_stations * 4, 50, bins_y if bins_y else 0)
    y_grid = np.linspace(np.nanmin(y_vals), np.nanmax(y_vals), bins_y)
    z_grid = np.linspace(0, subset[z].max(), bins_z)

    gebco_path = _resolve_gebco_path(bathymetry_path)
    gebco_floors = _sample_gebco_at_stations(gebco_path, subset)

    x_mask, depth_mask = _section_floor_depths(subset, y, gebco_floors=gebco_floors)
    mask_on_grid = None
    if x_mask is not None and depth_mask is not None:
        mask_on_grid = _interp_bathymetry_on_grid(y_grid, x_mask, depth_mask)

    gebco_overlay = None
    if overlay_bathymetry:
        gebco_overlay = _gebco_bathymetry_on_section_grid(
            gebco_path, subset, y, y_grid,
        )

    values = _hovmoller_values_per_station_columns(
        subset,
        y,
        z,
        c,
        y_grid,
        z_grid,
        mask_below_bathymetry=True,
        bathy_on_grid=mask_on_grid,
        gebco_floors=gebco_floors or None,
        extrapolate_to_surface=True,
    )

    fig, ax = plt.subplots(figsize=(_DELC14_FIGWIDTH, 6))
    plot_cmap = cmap.copy()
    plot_cmap.set_bad("white")
    mesh = ax.pcolormesh(
        y_grid, z_grid, values, cmap=plot_cmap, vmin=vmin, vmax=vmax,
        shading="auto", zorder=3,
    )
    if overlay_bathymetry and gebco_overlay is not None:
        _draw_hovmoller_bathymetry(ax, y_grid, z_grid.max(), gebco_overlay)
    ax.invert_yaxis()
    ax.set(xlabel=ylabel, ylabel=zlabel)
    if title:
        ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    cbar_extend = extend if extend is not None else _colorbar_extend(vmin, vmax)
    fig.colorbar(mesh, label=clabel or c, extend=cbar_extend)
    fig.tight_layout()
    plt.show()


def plot_delc14_profiles(
    df,
    color_by=None,
    station_col="STATION",
    x="DELC14",
    y="DEPTH",
    title=None,
    xlabel=None,
    cmap=None,
    lw=1.2,
    marker="o",
    ms=3,
    xlim=None,
    station_vmin=None,
    station_vmax=None,
    station_extend=None,
):
    """Δ14C depth profiles by station, colored by the dominant section axis coordinate."""
    if color_by is None:
        color_by = _section_axis(df)
    if cmap is None:
        cmap = darjeeling_limited()

    df = _prepare_plot_df(df)
    profile = df.loc[_valid_geo_mask(df)].dropna(subset=[x, y, color_by, station_col]).copy()
    if profile.empty:
        print(f"No valid profile points (need non-null {x}, {y}, {color_by}, {station_col}).")
        return
    station_coord = profile.groupby(station_col)[color_by].first()
    norm_vmin = station_vmin if station_vmin is not None else station_coord.min()
    norm_vmax = station_vmax if station_vmax is not None else station_coord.max()
    norm = mcolors.Normalize(vmin=norm_vmin, vmax=norm_vmax)

    fig, ax = plt.subplots(figsize=(_DELC14_FIGWIDTH, 10))
    for station, grp in profile.groupby(station_col):
        grp = grp.sort_values(y)
        color = cmap(norm(station_coord[station]))
        ax.plot(
            grp[x], grp[y], color=color, lw=lw, alpha=0.9, marker=marker, ms=ms,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array(station_coord.values)
    station_cbar_extend = station_extend if station_extend is not None else "neither"
    fig.colorbar(
        sm,
        ax=ax,
        label=_geo_axis_label(color_by, station_coord.values),
        extend=station_cbar_extend,
    )
    ax.invert_yaxis()
    if xlabel is None:
        xlabel = "Δ14C (‰)"
    ax.set(xlabel=xlabel, ylabel="Depth (m)", title=title)
    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def _valid_delc14(values):
    vals = pd.to_numeric(values, errors="coerce")
    return vals.where((vals != MISSING) & (vals > -500) & (vals < 500)).dropna()


def _delc14_profile_xlim(df, flags_df=None, x="DELC14", pad=2.0):
    """Cruise-specific Δ14C axis limits: data min − pad, data max + pad."""
    vals = _valid_delc14(df.get(x, pd.Series(dtype=float)))
    if flags_df is not None and not flags_df.empty and x in flags_df.columns:
        vals = pd.concat([vals, _valid_delc14(flags_df[x])], ignore_index=True)
    if vals.empty:
        return None, None
    return float(vals.min() - pad), float(vals.max() + pad)


def _profile_plot_depth(frame, y="DEPTH"):
    """Depth axis for profile plots; fall back to pressure when depth is missing."""
    depth = frame[y]
    if y == "DEPTH" and depth.isna().all() and "PRESSURE" in frame.columns:
        return frame["PRESSURE"]
    return depth


def plot_delc14_profiles_qc_review(
    df,
    flags_df,
    color_by=None,
    station_col="STATION",
    x="DELC14",
    y="DEPTH",
    title=None,
    cmap=None,
    vmin=None,
    vmax=None,
    lw=1.2,
    marker="o",
    ms=3,
    flag_marker="x",
    flag_ms=9,
    flag_color="crimson",
    flag_label="QC flag",
    archive_flag_col="DELC14FLAG",
    archive_good_value=WOCE_MEASURED,
    archive_flag_marker="*",
    archive_flag_ms=100,
    archive_flag_label="DELC14FLAG≠2",
):
    """Δ14C profiles with QC-flagged bottles highlighted (review only; does not alter *df*).

    Overlays crimson stars on bottles whose archive flag (``archive_flag_col``) is not
    ``archive_good_value`` (default WOCE measured = 2), and crimson crosses on rows in
    ``flags_df`` (algorithmic profile-QC outliers).
    """
    if color_by is None:
        color_by = _section_axis(df)
    if cmap is None:
        cmap = darjeeling_limited()

    profile = df.dropna(subset=[y, color_by, station_col]).copy()
    profile[x] = pd.to_numeric(profile[x], errors="coerce")
    profile = profile[profile[x].notna() & (profile[x] != MISSING) & (profile[x] > -500)]
    if y == "DEPTH" and profile[y].isna().all() and "PRESSURE" in profile.columns:
        profile[y] = profile["PRESSURE"]

    station_coord = profile.groupby(station_col)[color_by].first()
    norm = mcolors.Normalize(vmin=station_coord.min(), vmax=station_coord.max())

    flag_y = "_DEPTH_QC" if flags_df is not None and "_DEPTH_QC" in flags_df.columns else y
    flag_x = "DELC14" if flags_df is not None and "DELC14" in flags_df.columns else x

    fig, ax = plt.subplots(figsize=(_DELC14_FIGWIDTH, 10))
    for station, grp in profile.groupby(station_col):
        grp = grp.sort_values(y)
        color = cmap(norm(station_coord[station]))
        ax.plot(grp[x], grp[y], color=color, lw=lw, alpha=0.9, marker=marker, ms=ms)

    has_legend = False
    if archive_flag_col and archive_flag_col in profile.columns:
        archive_bad = profile.loc[
            pd.to_numeric(profile[archive_flag_col], errors="coerce") != archive_good_value
        ]
        if not archive_bad.empty:
            ax.scatter(
                archive_bad[x],
                _profile_plot_depth(archive_bad, y),
                marker=archive_flag_marker,
                s=archive_flag_ms,
                color=flag_color,
                label=archive_flag_label,
                zorder=5,
                linewidths=0,
            )
            has_legend = True

    qc_n = 0
    if flags_df is not None and not flags_df.empty and flag_x in flags_df.columns and flag_y in flags_df.columns:
        qc_n = len(flags_df)
        ax.plot(
            flags_df[flag_x],
            flags_df[flag_y],
            linestyle="none",
            marker=flag_marker,
            ms=flag_ms,
            color=flag_color,
            markeredgewidth=2,
            zorder=6,
            label=flag_label,
        )
        has_legend = True
    if has_legend:
        ax.legend(loc="lower right")

    if vmin is None and vmax is None:
        vmin, vmax = _delc14_profile_xlim(profile, flags_df, x=x)
    if vmin is not None or vmax is not None:
        ax.set_xlim(left=vmin, right=vmax)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array(station_coord.values)
    fig.colorbar(sm, ax=ax, label=_geo_axis_label(color_by, station_coord.values))
    ax.invert_yaxis()
    base_title = title or ""
    suffix = f" [{qc_n} flag(s)]" if qc_n else ""
    ax.set(
        xlabel="Δ14C (‰)",
        ylabel="Depth (m)",
        title=f"{base_title}{suffix}".strip(),
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_delc14_profiles_applied_flags(
    df,
    *,
    qc_col="DELC14QC",
    flag_value=100,
    title=None,
    flag_label=None,
    **kwargs,
):
    """Plot Δ14C profiles with bottles marked where *qc_col* equals *flag_value*."""
    flagged = df.loc[pd.to_numeric(df[qc_col], errors="coerce") == flag_value].copy()
    if not flagged.empty:
        depth = flagged["DEPTH"]
        if depth.isna().all() and "PRESSURE" in flagged.columns:
            depth = flagged["PRESSURE"]
        flagged["_DEPTH_QC"] = depth
    plot_delc14_profiles_qc_review(
        df,
        flagged,
        title=title,
        flag_label=flag_label or f"{qc_col}={flag_value}",
        **kwargs,
    )


def plot_delc14_timeseries_errorbar(
    df,
    time_col,
    *,
    delc14_col="DELC14",
    unc_col="DELC14UNC",
    title=None,
    xlabel=None,
    ylabel="Δ14C (‰)",
    figsize=(11, 5),
    y_margin=2.0,
    default_unc=2.0,
    reference_line=0.0,
    ms=6,
):
    """Δ14C time series with uncertainty error bars."""
    work = df.dropna(subset=[time_col, delc14_col]).copy()
    work = work.sort_values(time_col)
    unc = pd.to_numeric(work[unc_col], errors="coerce") if unc_col in work.columns else np.nan
    unc = pd.Series(unc, index=work.index)
    unc = unc.where((unc > 0) & (unc != MISSING), default_unc)

    fig, ax = plt.subplots(figsize=figsize)
    ax.errorbar(
        work[time_col],
        work[delc14_col],
        yerr=unc,
        fmt="o",
        ms=ms,
        capsize=3,
        elinewidth=1.2,
        markeredgewidth=0.4,
        markeredgecolor="0.3",
        alpha=0.85,
        color="C0",
        zorder=3,
    )
    if reference_line is not None:
        ax.axhline(reference_line, color="0.75", linewidth=0.8, zorder=0)
    lo = (work[delc14_col] - unc).min() - y_margin
    hi = (work[delc14_col] + unc).max() + y_margin
    ax.set(
        xlabel=xlabel or time_col.replace("_", " "),
        ylabel=ylabel,
        title=title,
    )
    ax.set_ylim(lo, hi)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()
