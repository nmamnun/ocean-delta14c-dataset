
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def make_colormap_custom_rainbow(seq: list = None, name: str = "CustomMap") -> mcolors.LinearSegmentedColormap:
    """
    Create a custom rainbow LinearSegmentedColormap.

    Args:
        seq (list, optional): Sequence of floats and RGB-tuples. The floats should be increasing and in the interval (0,1).
                              If None, uses a default rainbow sequence.
        name (str, optional): Name of the colormap.

    Returns:
        matplotlib.colors.LinearSegmentedColormap: The resulting colormap.
    """
    c = mcolors.ColorConverter().to_rgb

    if seq is None:
        seq = [
            (0.10588235294117647, 0.0, 0.17647058823529413),
           (0.5098039215686274, 0.0, 0.6666666666666666), 0.125,
           (0.5098039215686274, 0.0, 0.6666666666666666),
           c('blue'), 0.25,
           c('blue'),
           c('cyan'), 0.375,
           c('cyan'),
           c('green'), 0.5,
           c('green'), (0.0, 1.0, 0.0), 0.5625, (0.0, 1.0, 0.0),
           c('yellow'), 0.625,
           c('yellow'),
           c('red'), 0.75,
           c('red'), (0.5607843137254902, 0.0, 0.2627450980392157), 0.875,
           (0.5607843137254902, 0.0, 0.2627450980392157),
            (0.23529411764705882, 0.0, 0.0)
        ]

    seq = [(None, ) * 3, 0.0] + list(seq) + [1.0, (None, ) * 3]

    cdict = {'red': [], 'green': [], 'blue': []}

    for i, item in enumerate(seq):
        if isinstance(item, float):
            r1, g1, b1 = seq[i - 1]
            r2, g2, b2 = seq[i + 1]
            cdict['red'].append([item, r1, r2])
            cdict['green'].append([item, g1, g2])
            cdict['blue'].append([item, b1, b2])

    return mcolors.LinearSegmentedColormap(name, cdict)


def custom_rainbow() -> mcolors.LinearSegmentedColormap:
    """
    Create a custom colormap based on matplotlib's 'nipy_spectral' with 255 colors.

    Returns:
        matplotlib.colors.LinearSegmentedColormap: The resulting colormap.
    """
    n_colors = 255
    name = "my_colormap"
    colors = plt.cm.nipy_spectral(np.linspace(0., 1, n_colors + 14))  # 269-255=14, keep original range
    colors = colors[:n_colors]
    return mcolors.LinearSegmentedColormap.from_list(name, colors)


def _load_rgb_colormap(
    rgb_filename: str,
    colormap_name: str | None = None,
    *,
    skiprows: int = 2,
    check_html: bool = False,
) -> mcolors.LinearSegmentedColormap:
    """Load a colormap from an RGB file in PYTHON_FUNCTIONS/assets/."""
    colormap_name = colormap_name or Path(rgb_filename).stem
    rgb_file_path = ASSETS_DIR / rgb_filename

    if not rgb_file_path.is_file():
        raise FileNotFoundError(f"RGB file not found: {rgb_file_path}")

    if check_html:
        with rgb_file_path.open() as f:
            first_line = f.readline()
            if "<html" in first_line.lower() or "<title>" in first_line.lower():
                raise ValueError(
                    f"File {rgb_file_path} appears to be an HTML error page, not an RGB file."
                )

    try:
        rgb_data = np.loadtxt(rgb_file_path, skiprows=skiprows)
        if rgb_data.ndim == 1:
            rgb_data = np.expand_dims(rgb_data, axis=0)
        if rgb_data.shape[1] != 3:
            raise ValueError(f"Expected RGB file with 3 columns, got shape {rgb_data.shape}")
        rgb_data_normalized = rgb_data / 255.0
    except Exception as e:
        raise ValueError(f"Error reading or parsing RGB file: {e}") from e

    return mcolors.LinearSegmentedColormap.from_list(colormap_name, rgb_data_normalized)


def _load_odv_pal_colormap(
    pal_filename: str,
    colormap_name: str | None = None,
    *,
    continuous_start: int = 32,
    continuous_end: int = 144,
) -> mcolors.LinearSegmentedColormap:
    """Load the continuous shading section from an ODV .pal file in assets/."""
    colormap_name = colormap_name or Path(pal_filename).stem
    pal_path = ASSETS_DIR / pal_filename

    if not pal_path.is_file():
        raise FileNotFoundError(f"ODV palette file not found: {pal_path}")

    palette_rows: dict[int, list[float]] = {}
    with pal_path.open() as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            index = int(float(parts[0]))
            rgb = [float(value) for value in parts[1:4]]
            palette_rows[index] = rgb

    missing = [idx for idx in range(continuous_start, continuous_end + 1) if idx not in palette_rows]
    if missing:
        raise ValueError(
            f"Palette {pal_path} is missing continuous colors for indices: {missing[:5]}"
            + (" ..." if len(missing) > 5 else "")
        )

    rgb_data = np.array([palette_rows[idx] for idx in range(continuous_start, continuous_end + 1)])
    if rgb_data.max() > 1.5:
        rgb_data = rgb_data / 255.0
    rgb_data = np.clip(rgb_data, 0.0, 1.0)

    return mcolors.LinearSegmentedColormap.from_list(colormap_name, rgb_data, N=len(rgb_data))


def ncview_default() -> mcolors.LinearSegmentedColormap:
    """Load colormap from ncview_default.rgb."""
    return _load_rgb_colormap("ncview_default.rgb", "ncview_default")


def ncv_jaisnd() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_jaisnd.rgb."""
    return _load_rgb_colormap("NCV_jaisnd.rgb", "NCV_jaisnd")


def ncv_jet() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_jet.rgb."""
    return _load_rgb_colormap("NCV_jet.rgb", "NCV_jet")


def ncv_banded() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_banded.rgb."""
    return _load_rgb_colormap("NCV_banded.rgb", "NCV_banded")


def ncv_blu_red() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_blu_red.rgb."""
    return _load_rgb_colormap("NCV_blu_red.rgb", "NCV_blu_red")


def ncv_blue_red() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_blue_red.rgb."""
    return _load_rgb_colormap("NCV_blue_red.rgb", "NCV_blue_red")


def ncv_bright() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_bright.rgb."""
    return _load_rgb_colormap("NCV_bright.rgb", "NCV_bright")


def ncv_gebco() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_gebco.rgb."""
    return _load_rgb_colormap("NCV_gebco.rgb", "NCV_gebco")


def ncv_manga() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_manga.rgb."""
    return _load_rgb_colormap("NCV_manga.rgb", "NCV_manga", check_html=True)


def ncv_rainbow2() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_rainbow2.rgb."""
    return _load_rgb_colormap("NCV_rainbow2.rgb", "NCV_rainbow2")


def ncv_roullet() -> mcolors.LinearSegmentedColormap:
    """Load colormap from NCV_roullet.rgb."""
    return _load_rgb_colormap("NCV_roullet.rgb", "NCV_roullet")


def odv_default() -> mcolors.LinearSegmentedColormap:
    """Load the Ocean Data View (ODV) default rainbow colormap."""
    return _load_rgb_colormap("ODV_default.rgb", "ODV_default")


def odv_465() -> mcolors.LinearSegmentedColormap:
    """Load the legacy ODV rainbow colormap (Odv_465.pal, pre-2015 default)."""
    return _load_odv_pal_colormap("Odv_465.pal", "Odv_465")


def odv_437() -> mcolors.LinearSegmentedColormap:
    """Load the legacy ODV rainbow colormap (Odv_437.pal, pre-2010 default)."""
    return _load_odv_pal_colormap("Odv_437.pal", "Odv_437")


def matlab_parula() -> mcolors.LinearSegmentedColormap:
    """Load the ODV Matlab_parula colormap (MATLAB parula, via BIDS/colormap)."""
    return _load_odv_pal_colormap("Matlab_parula.pal", "Matlab_parula")


def darjeeling_limited() -> mcolors.LinearSegmentedColormap:
    """Load Patrick Rafter's Darjeeling Limited (FWD) ODV colormap."""
    return _load_odv_pal_colormap("prafter-2018-Darjeeling-FWD.pal", "Darjeeling_Limited")


def ismr_cmap(
    vmin: float,
    vmax: float,
    change_points: np.ndarray = None
) -> mcolors.LinearSegmentedColormap:
    """
    Creates a custom colormap for ISMR (Ice Sheet Mass Balance Inter-comparison Exercise) data visualization.

    Args:
        vmin (float): The minimum value of the data range.
        vmax (float): The maximum value of the data range.
        change_points (array-like, optional): The values where the color changes.
            If None, it defaults to three evenly spaced points between vmin and vmax.

    Returns:
        matplotlib.colors.LinearSegmentedColormap: The resulting custom colormap.

    Raises:
        ValueError: If input values are invalid.
    """
    if vmin >= vmax:
        raise ValueError("vmin must be less than vmax.")

    colors = [
        (0.26, 0.45, 0.86),
        (1, 1, 1),
        (1, 0.9, 0.4),
        (0.99, 0.59, 0.18),
        (0.5, 0.0, 0.08),
        (0.96, 0.17, 0.89),
    ]

    if change_points is None:
        change_points = np.linspace(0, vmax, 4)[1:-1]
    else:
        change_points = np.asarray(change_points)
        if change_points.shape[0] != 3:
            raise ValueError('change_points must contain exactly 3 values')

    if vmin < 0:
        cmap_vals = np.concatenate(([vmin], [0], change_points, [vmax]))
        cmap_colours = colors
    else:
        cmap_vals = np.concatenate(([0], change_points, [vmax]))
        cmap_colours = colors[1:]

    norm = lambda x: (x - vmin) / (vmax - vmin)
    positions = [norm(val) for val in cmap_vals]

    return mcolors.LinearSegmentedColormap.from_list('ismr', list(zip(positions, cmap_colours)))
