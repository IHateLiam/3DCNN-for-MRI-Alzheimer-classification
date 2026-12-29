

# UTILS FILE

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import nibabel as nib

import pyvista as pv





def plot_three_slices_rgb(rgb: np.ndarray, title: str = "") -> None:
    """
    Display the central slice along each of the three spatial axes.

    Parameters
    ----------
    rgb   : float array of shape (X, Y, Z, 3), values in [0, 1]
    title : optional figure title
    """
    x, y, z, _ = rgb.shape

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(rgb[x // 2, :, :].transpose(1, 0, 2), origin="lower")
    axs[0].set_title("axis 0 (Sagittal)")

    axs[1].imshow(rgb[:, y // 2, :].transpose(1, 0, 2), origin="lower")
    axs[1].set_title("axis 1 (Coronal)")

    axs[2].imshow(rgb[:, :, z // 2].transpose(1, 0, 2), origin="lower")
    axs[2].set_title("axis 2 (Axial)")

    for ax in axs:
        ax.axis("off")

    if title:
        fig.suptitle(title)

    plt.tight_layout()
    plt.show()





# for zones_saliency_to_rgb()
def validate_inputs(
    zones: np.ndarray,
    saliency: np.ndarray,
    hues: list[float],
) -> None:
    """Raise ValueError if inputs do not meet expected constraints."""

    if zones.ndim != 3:
        raise ValueError(f"zones must be 3D, got shape {zones.shape}")

    if saliency.ndim != 3:
        raise ValueError(f"saliency must be 3D, got shape {saliency.shape}")

    if zones.shape != saliency.shape:
        raise ValueError(
            f"zones and saliency must have the same shape, "
            f"got {zones.shape} and {saliency.shape}"
        )

    n_zones = int(zones.max()) + 1
    if len(hues) < n_zones:
        raise ValueError(
            f"hues list has {len(hues)} entries but zones contains values "
            f"up to {zones.max()}, requiring at least {n_zones} hues"
        )

    if not np.issubdtype(zones.dtype, np.integer):
        raise ValueError(f"zones must have an integer dtype, got {zones.dtype}")

    if saliency.min() < 0.0 or saliency.max() > 1.0:
        raise ValueError("saliency values must be in [0, 1]")

    for i, h in enumerate(hues):
        if not (0.0 <= h <= 1.0):
            raise ValueError(f"hues[{i}] = {h} is outside [0, 1]")


# HSV channel construction
def build_hue_channel(zones: np.ndarray, hues: list[float]) -> np.ndarray:
    """
    Map each integer zone label to its corresponding hue value.

    Parameters
    ----------
    zones : 3D integer array, values in [0, n_zones)
    hues  : list of float hue values in [0, 1], one per zone

    Returns
    -------
    H : float array of the same shape as zones, values in [0, 1]
    """
    hue_lut = np.array(hues, dtype=np.float32)  # look-up table
    return hue_lut[zones]


def build_saturation_channel(saliency: np.ndarray) -> np.ndarray:
    """
    Use saliency directly as the saturation channel.

    A saliency of 0 will produce a fully desaturated (grey) voxel.
    A saliency of 1 will produce a fully saturated voxel.

    Parameters
    ----------
    saliency : float array, values in [0, 1]

    Returns
    -------
    S : float array of the same shape, values in [0, 1]
    """
    return saliency.astype(np.float32)


def build_value_channel(zones: np.ndarray) -> np.ndarray:
    """
    Return a constant value channel (all ones) for full brightness.

    Parameters
    ----------
    shape : spatial shape of the volume (X, Y, Z)

    Returns
    -------
    V : float array filled with 1.0
    """
    #return np.ones(zones.shape, dtype=np.float32)
    return np.where(zones == 0, 0.0, 1.0).astype(np.float32) # this excludes zone 0 and sets it to 0. every other zone has value 1


def build_hsv_volume(
    zones: np.ndarray,
    saliency: np.ndarray,
    hues: list[float],
) -> np.ndarray:
    """
    Stack H, S, V channels into a single (X, Y, Z, 3) HSV array.

    Parameters
    ----------
    zones    : 3D integer array
    saliency : 3D float array
    hues     : list of hue values, one per zone

    Returns
    -------
    hsv : float array of shape (X, Y, Z, 3)
    """
    H = build_hue_channel(zones, hues)
    S = build_saturation_channel(saliency)
    V = build_value_channel(zones)
    return np.stack([H, S, V], axis=-1)


# HSV -> RGB conversion
def convert_hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """
    Convert a (X, Y, Z, 3) HSV array to a (X, Y, Z, 3) RGB array.

    Uses matplotlib's hsv_to_rgb, which expects the last axis to be [H, S, V]
    with all values in [0, 1] and returns RGB values also in [0, 1].

    Parameters
    ----------
    hsv : float array of shape (..., 3)

    Returns
    -------
    rgb : float array of shape (..., 3), values in [0, 1]
    """
    return mcolors.hsv_to_rgb(hsv)


# Public API (export this)
def zones_saliency_to_rgb(
    zones: np.ndarray,
    saliency: np.ndarray,
    hues: list[float],
) -> np.ndarray:
    """
    Combine a zone label volume and a saliency volume into a single RGB volume.

    Each voxel is coloured by the hue of its zone and desaturated according
    to its saliency: high saliency → vivid colour, low saliency → grey.

    Parameters
    ----------
    zones    : 3D integer array of shape (X, Y, Z), values in [0, n_zones)
    saliency : 3D float array of shape (X, Y, Z), values in [0, 1]
    hues     : list of float hue values in [0, 1], one entry per zone label

    Returns
    -------
    rgb : float array of shape (X, Y, Z, 3), values in [0, 1]
    """
    validate_inputs(zones, saliency, hues)
    hsv = build_hsv_volume(zones, saliency, hues)
    rgb = convert_hsv_to_rgb(hsv)
    return rgb


# helper function for plot_rgb_volume
def build_atlas_contours(
    pl: pv.Plotter,
    zones: np.ndarray,
    spacing: tuple = (1.0, 1.0, 1.0),
    origin: tuple = (0.0, 0.0, 0.0),
) -> dict[int, pv.Actor]:
    """
    Extract smoothed anatomical surfaces for each atlas region and create a
    per-region silhouette contour actor (without any surface shell/patina).
    """
    EDGE_COLOR = "#555555"
    EDGE_OPACITY = 1.0
    LINE_WIDTH = 1.2

    if EDGE_OPACITY < 1.0:
        pl.enable_depth_peeling()

    unique_zones = sorted(int(z) for z in np.unique(zones) if z != 0)
    contour_actors: dict[int, pv.Actor] = {}

    tmp_grid = pv.ImageData(dimensions=zones.shape, spacing=spacing, origin=origin)

    for z_id in unique_zones:
        tmp_grid.point_data["mask"] = (zones == z_id).astype(np.uint8).flatten(order="F")
        region_surf = tmp_grid.contour_labels(smoothing=True)
        if region_surf.n_points > 0:
            contour_actors[z_id] = pl.add_silhouette(
                region_surf,
                color=EDGE_COLOR,
                opacity=EDGE_OPACITY,
                line_width=LINE_WIDTH,
            )

    return contour_actors


# helper function for plot_rgb_volume
def add_zone_checkboxes(
    pl: pv.Plotter,
    grid: pv.ImageData,
    zones: np.ndarray,
    zone_names: dict[int, str] | None = None,
    contour_actors: dict[int, pv.Actor] | None = None,
) -> None:
    """
    Attach interactive region checkboxes to the left side of a PyVista plotter.
    When contour_actors are provided, each region's silhouette contour is shown
    only when that region is active and 'Atlas contours' is checked.
    Press 'h' inside the window to hide/show the entire UI panel.
    """
    zones_flat = zones.reshape(-1, order='F')
    rgba_arr = grid.point_data['RGBA']
    base_alpha_u8 = np.array(rgba_arr[:, 3], copy=True)

    unique_zones = sorted(int(z) for z in np.unique(zones_flat) if z != 0)
    active_zones = set(unique_zones)
    contours_enabled = [bool(contour_actors)]

    all_widgets = []
    all_texts = []
    zone_widgets = {}
    updating_all = [False]
    ui_visible = [True]

    def update_visibility() -> None:
        if active_zones:
            mask = np.isin(zones_flat, list(active_zones))
            rgba_arr[:, 3] = np.where(mask, base_alpha_u8, 0)
        else:
            rgba_arr[:, 3] = 0
        grid.GetPointData().GetArray('RGBA').Modified()
        grid.Modified()

        if contour_actors:
            for z_id, actor in contour_actors.items():
                actor.SetVisibility(contours_enabled[0] and (z_id in active_zones))

        pl.render()

    _, win_h = pl.window_size
    margin_x = 12
    step_y = 22
    box_size = 15

    # Optional master toggle for atlas contours (visually separated at the top)
    if contour_actors:
        contour_y = win_h - 32

        def on_toggle_contours(state: bool) -> None:
            contours_enabled[0] = bool(state)
            for z_id, actor in contour_actors.items():
                actor.SetVisibility(contours_enabled[0] and (z_id in active_zones))
            pl.render()

        c_widget = pl.add_checkbox_button_widget(
            on_toggle_contours,
            value=True,
            position=(margin_x, contour_y),
            size=box_size,
            border_size=2,
            color_on='black',
            color_off='grey',
            background_color='white',
        )
        c_text = pl.add_text(
            "Atlas contours",
            position=(margin_x + box_size + 6, contour_y + 1),
            font_size=7,
            color='black',
        )
        all_widgets.append(c_widget)
        all_texts.append(c_text)
        start_y = win_h - 70
    else:
        start_y = win_h - 32

    # Master "All" checkbox
    def on_toggle_all(state: bool) -> None:
        updating_all[0] = True
        if state:
            active_zones.update(unique_zones)
        else:
            active_zones.clear()
        for w in zone_widgets.values():
            w.GetRepresentation().SetState(1 if state else 0)
        updating_all[0] = False
        update_visibility()

    all_widget = pl.add_checkbox_button_widget(
        on_toggle_all,
        value=True,
        position=(margin_x, start_y),
        size=box_size,
        border_size=2,
        color_on='green',
        color_off='grey',
        background_color='white',
    )
    all_text = pl.add_text(
        "All (press 'h' to hide)",
        position=(margin_x + box_size + 6, start_y + 1),
        font_size=7,
        color='black',
    )
    all_widgets.append(all_widget)
    all_texts.append(all_text)

    # Individual region checkboxes
    for idx, z_id in enumerate(unique_zones, start=1):
        y_pos = start_y - idx * step_y
        label = zone_names.get(z_id, f"Zone {z_id}") if zone_names else f"Zone {z_id}"

        def make_callback(zone_id: int):
            def _callback(state: bool) -> None:
                if updating_all[0]:
                    return
                if state:
                    active_zones.add(zone_id)
                else:
                    active_zones.discard(zone_id)
                all_widget.GetRepresentation().SetState(
                    1 if len(active_zones) == len(unique_zones) else 0
                )
                update_visibility()
            return _callback

        w = pl.add_checkbox_button_widget(
            make_callback(z_id),
            value=True,
            position=(margin_x, y_pos),
            size=box_size,
            border_size=2,
            color_on='green',
            color_off='grey',
            background_color='white',
        )
        t = pl.add_text(
            label,
            position=(margin_x + box_size + 6, y_pos + 1),
            font_size=7,
            color='black',
        )
        zone_widgets[z_id] = w
        all_widgets.append(w)
        all_texts.append(t)

    # Toggle UI visibility with 'h'
    def toggle_ui() -> None:
        ui_visible[0] = not ui_visible[0]
        for w in all_widgets:
            w.SetEnabled(int(ui_visible[0]))
        for t in all_texts:
            t.SetVisibility(ui_visible[0])
        pl.render()

    pl.add_key_event('h', toggle_ui)


def plot_rgb_volume(
    rgb: np.ndarray,
    spacing: tuple = (1.0, 1.0, 1.0),
    origin: tuple = (0.0, 0.0, 0.0),
    alpha: np.ndarray | None = None,
    show_checkboxes: bool = False,
    zones: np.ndarray | None = None,
    zone_names: dict[int, str] | None = None,
    show_atlas_edges: bool = False,
    camera_position: list | tuple | str | None = None,
):
    """
    Render a (X,Y,Z,3) RGB volume (values in [0,1] or 0..255).
    Zeros in all channels remain transparent.
    PyVista's add_volume requires exactly 4 components (RGBA) as uint8.
    A fourth alpha channel is added automatically.
    """
    x, y, z, _ = rgb.shape

    if show_checkboxes or show_atlas_edges:
        if zones is None:
            raise ValueError("zones must be provided when show_checkboxes or show_atlas_edges is True")
        if zones.shape != (x, y, z):
            raise ValueError(f"zones shape {zones.shape} does not match rgb spatial shape {(x, y, z)}")

    # Convert RGB float [0,1] -> uint8 [0,255]
    rgb_u8 = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)

    # Build alpha channel
    if alpha is None:
        alpha_u8 = np.full((x, y, z), 255, dtype=np.uint8)
    else:
        alpha_u8 = (np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)

    # Stack into (X, Y, Z, 4) RGBA, flatten in Fortran order, and keep C-contiguous for zero-copy VTK sharing
    rgba = np.concatenate([rgb_u8, alpha_u8[..., np.newaxis]], axis=-1)
    rgba_flat = np.ascontiguousarray(rgba.reshape(-1, 4, order='F'))

    # Build PyVista ImageData
    grid = pv.ImageData()
    grid.dimensions = (x, y, z)
    grid.spacing = spacing
    grid.origin = origin
    grid.point_data['RGBA'] = rgba_flat

    pl = pv.Plotter()
    pl.add_volume(grid, scalars='RGBA')

    contour_actors = build_atlas_contours(pl, zones, spacing=spacing, origin=origin) if show_atlas_edges else None

    if show_checkboxes:
        add_zone_checkboxes(
            pl,
            grid,
            zones,
            zone_names=zone_names,
            contour_actors=contour_actors,
        )
    elif contour_actors:
        _, win_h = pl.window_size

        def on_toggle_contours(state: bool) -> None:
            for actor in contour_actors.values():
                actor.SetVisibility(state)
            pl.render()

        pl.add_checkbox_button_widget(
            on_toggle_contours,
            value=True,
            position=(12, win_h - 32),
            size=15,
            border_size=2,
            color_on='black',
            color_off='grey',
            background_color='white',
        )
        pl.add_text(
            "Atlas contours",
            position=(33, win_h - 31),
            font_size=7,
            color='black',
        )

    if camera_position is not None:
        pl.camera_position = camera_position

    def print_camera() -> None:
        pos, focal, view_up = pl.camera_position
        fmt = lambda v: tuple(round(float(c), 2) for c in v)
        print(f"camera_position = [{fmt(pos)}, {fmt(focal)}, {fmt(view_up)}]")

    pl.add_key_event("c", print_camera)

    pl.show()