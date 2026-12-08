import os
import pickle
import queue
import warnings
from typing import Callable

import numpy as np
from matplotlib import pyplot as plt

from djimaging.utils.alias_utils import check_shared_alias_str
from djimaging.utils.mask_format_utils import assert_igor_format, to_igor_format
from djimaging.utils.scanm import read_h5_utils
from djimaging.utils.cellpose_utils import intersection_over_union

_ROI_FILE_FORMAT_HELP = (
    "Use file_format='numpy' for new ROI masks, or 'pickle' to access existing pickle masks."
)


def _infer_roi_file_format(path: str) -> str:
    """Infer the ROI mask file format from the file extension.

    Parameters
    ----------
    path : str
        Path ending in ``.npy`` or ``.pkl``.

    Returns
    -------
    str
        ``'numpy'`` or ``'pickle'``.

    Raises
    ------
    ValueError
        If the extension is not recognised.
    """
    if path.endswith('.npy'):
        return 'numpy'
    elif path.endswith('.pkl'):
        return 'pickle'
    else:
        raise ValueError(
            f"Cannot infer ROI mask format from path={path!r}. "
            f"Expected a .npy or .pkl file. {_ROI_FILE_FORMAT_HELP}"
        )


def _get_roi_mask_suffix(file_format: str) -> str:
    if file_format == 'numpy':
        return '_ROIs.npy'
    elif file_format == 'pickle':
        return '_ROIs.pkl'
    else:
        raise ValueError(f"Unknown file_format={file_format!r}. {_ROI_FILE_FORMAT_HELP}")


def save_roi_mask_file(path: str, roi_mask: np.ndarray, file_format: str) -> None:
    """Save an ROI mask to disk in either numpy or pickle format.

    Parameters
    ----------
    path : str
        Destination file path. Should end in ``.npy`` for numpy or ``.pkl`` for pickle.
    roi_mask : np.ndarray
        The mask array to save.
    file_format : str
        ``'numpy'`` to use ``np.save`` or ``'pickle'`` to use ``pickle.dump``.
    """
    if file_format == 'numpy':
        np.save(path, roi_mask)
    elif file_format == 'pickle':
        with open(path, 'wb') as f:
            pickle.dump(roi_mask, f)
    else:
        raise ValueError(f"Unknown file_format={file_format!r}. {_ROI_FILE_FORMAT_HELP}")


def load_roi_mask_file(path: str) -> np.ndarray:
    """Load an ROI mask from disk, inferring the format from the file extension.

    Parameters
    ----------
    path : str
        Path to a ``.npy`` (numpy) or ``.pkl`` (pickle) ROI mask file.

    Returns
    -------
    np.ndarray
        The loaded mask array.

    Raises
    ------
    ValueError
        If the file extension is not ``.npy`` or ``.pkl``.
    """
    if path.endswith('.npy'):
        return np.load(path).copy()
    elif path.endswith('.pkl'):
        with open(path, 'rb') as f:
            return pickle.load(f).copy()
    else:
        raise ValueError(
            f"Cannot infer ROI mask format from path={path!r}. "
            f"Expected a .npy or .pkl file. {_ROI_FILE_FORMAT_HELP}"
        )


def create_circular_mask(h: int, w: int, center: tuple, radius: float) -> np.ndarray:
    """Create a binary circular mask for a 2-D grid.

    Parameters
    ----------
    h : int
        Height of the grid (number of rows).
    w : int
        Width of the grid (number of columns).
    center : tuple
        ``(x, y)`` coordinates of the circle centre within the grid.
    radius : float
        Radius of the circle in pixels.

    Returns
    -------
    np.ndarray
        Boolean array of shape ``(w, h)`` that is True inside the circle.
    """
    xs, ys = np.ogrid[:w, :h]
    dist_from_center = np.sqrt((xs - center[0]) ** 2 + (ys - center[1]) ** 2)
    mask = np.asarray(dist_from_center <= radius)
    return mask


def extract_connected_mask(mask: np.ndarray, i: int, j: int) -> np.ndarray:
    """Extract the connected component containing pixel ``(i, j)`` from a binary mask.

    This code contains content from Stack Overflow
    Source: https://stackoverflow.com/a/35224850

    Stack Overflow content is licensed under CC BY-SA 3.0
    (Creative Commons Attribution-ShareAlike 3.0 Unported License)
    https://creativecommons.org/licenses/by-sa/3.0/

    Code by Stack Overflow user: https://stackoverflow.com/users/4613543/philokey
    Modified: Only minor modifications from original code

    Parameters
    ----------
    mask : np.ndarray
        2-D binary integer mask (values 0 or 1).
    i : int
        Row index of the seed pixel.
    j : int
        Column index of the seed pixel.

    Returns
    -------
    np.ndarray
        Binary mask of the same shape as `mask` containing only the connected
        component that includes pixel ``(i, j)``.
    """
    mask = mask.copy()

    nx, ny = mask.shape

    x = []
    y = []
    q = queue.Queue()

    if mask[i][j] == 1:
        q.put((i, j))

    while not q.empty():
        u, v = q.get()
        x.append(u)
        y.append(v)

        dxs = [0, 0, 1, -1]
        dys = [1, -1, 0, 0]

        for dx, dy in zip(dxs, dys):
            xx = u + dx
            yy = v + dy
            if 0 <= xx < nx and 0 <= yy < ny and mask[xx][yy] == 1:
                mask[xx][yy] = 0
                q.put((xx, yy))

    mask = np.zeros_like(mask)
    mask[x, y] = 1

    return mask


def get_mask_by_cc(seed_ix: int, seed_iy: int, data: np.ndarray,
                   seed_trace: np.ndarray | None = None, thresh: float = 0.2,
                   max_pixel_dist: int = 10, plot: bool = False) -> np.ndarray:
    """Generate an ROI mask by cross-correlating pixels with a seed trace.

    Pixels within `max_pixel_dist` of the seed whose correlation with
    `seed_trace` exceeds `thresh` are included; the result is further trimmed
    to the largest connected component containing the seed pixel.

    Parameters
    ----------
    seed_ix : int
        Row index of the seed pixel.
    seed_iy : int
        Column index of the seed pixel.
    data : np.ndarray
        3-D data array of shape ``(nx, ny, n_frames)``.
    seed_trace : np.ndarray | None, optional
        1-D reference trace. If None, the trace at ``data[seed_ix, seed_iy]``
        is used.
    thresh : float, optional
        Minimum Pearson correlation coefficient to include a pixel.
        Default is 0.2.
    max_pixel_dist : int, optional
        Maximum pixel distance from the seed to consider. Default is 10.
    plot : bool, optional
        If True, diagnostic plots are shown. Default is False.

    Returns
    -------
    np.ndarray
        Binary mask of shape ``(nx, ny)`` for the extracted ROI.
    """
    nx = data.shape[0]
    ny = data.shape[1]

    if seed_trace is None:
        seed_trace = data[seed_ix, seed_iy]

    ccs = np.zeros((nx, ny), dtype='float')

    dist_mask = create_circular_mask(w=nx, h=ny, center=(seed_ix, seed_iy), radius=max_pixel_dist)

    for ix in np.arange(0, nx):
        for iy in np.arange(0, ny):
            if dist_mask[ix, iy]:
                ccs[ix, iy] = np.corrcoef(seed_trace, data[ix, iy])[0, 1]

    mask = (ccs >= thresh) & dist_mask

    mask_connected = extract_connected_mask(mask, seed_ix, seed_iy)

    if plot and np.any(mask):
        fig, axs = plt.subplots(1, 6, figsize=(20, 3))

        ax = axs[0]
        ax.plot(seed_trace)

        ax = axs[1]
        ax.set_title('data')
        ax.imshow(data.mean(axis=2))

        ax = axs[2]
        ax.set_title('dist mask')
        ax.imshow(dist_mask)

        ax = axs[3]
        ax.set_title('mask')
        ax.imshow(mask)

        ax = axs[4]
        ax.set_title('mask_connected')
        ax.imshow(mask_connected)

        ax = axs[5]
        ax.imshow(data.mean(axis=2), cmap='Greys')
        plot_mask = mask_connected.copy().astype(float)
        plot_mask[~mask] = np.nan
        ax.imshow(plot_mask, cmap='Reds', vmin=0, vmax=1, alpha=0.5, zorder=100)

        plt.show()

    return mask_connected


def get_mask_by_bg(seed_ix: int, seed_iy: int, data: np.ndarray,
                   ref_value: float | None = None, thresh: float = 0.2,
                   max_pixel_dist: int = 10, plot: bool = False) -> np.ndarray:
    """Get mask based on background image pixel values.

    Pixels within `max_pixel_dist` of the seed whose absolute difference from
    `ref_value` is at most `thresh` are included; the result is trimmed to the
    connected component containing the seed pixel.

    Parameters
    ----------
    seed_ix : int
        Row index of the seed pixel.
    seed_iy : int
        Column index of the seed pixel.
    data : np.ndarray
        2-D background image array of shape ``(nx, ny)``.
    ref_value : float | None, optional
        Reference intensity value. If None, the value at
        ``data[seed_ix, seed_iy]`` is used.
    thresh : float, optional
        Maximum absolute difference from `ref_value` to include a pixel.
        Default is 0.2.
    max_pixel_dist : int, optional
        Maximum pixel distance from the seed to consider. Default is 10.
    plot : bool, optional
        If True, diagnostic plots are shown. Default is False.

    Returns
    -------
    np.ndarray
        Binary mask of shape ``(nx, ny)`` for the extracted ROI.
    """
    assert data.ndim == 2

    nx = data.shape[0]
    ny = data.shape[1]

    if ref_value is None:
        ref_value = data[seed_ix, seed_iy]

    value_dists = np.zeros((nx, ny), dtype='float')

    dist_mask = create_circular_mask(w=nx, h=ny, center=(seed_ix, seed_iy), radius=max_pixel_dist)

    for ix in np.arange(0, nx):
        for iy in np.arange(0, ny):
            if dist_mask[ix, iy]:
                value_dists[ix, iy] = np.abs(data[ix, iy] - ref_value)

    mask = (value_dists <= thresh) & dist_mask

    mask_connected = extract_connected_mask(mask, seed_ix, seed_iy)

    if plot and np.any(mask):
        fig, axs = plt.subplots(1, 5, figsize=(20, 3))

        ax = axs[0]
        ax.set_title('data')
        ax.imshow(data)

        ax = axs[1]
        ax.set_title('dist mask')
        ax.imshow(dist_mask)

        ax = axs[2]
        ax.set_title('mask')
        ax.imshow(mask)

        ax = axs[3]
        ax.set_title('mask_connected')
        ax.imshow(mask_connected)

        ax = axs[4]
        ax.imshow(data, cmap='Greys')
        plot_mask = mask_connected.copy().astype(float)
        plot_mask[~mask] = np.nan
        ax.imshow(plot_mask, cmap='Reds', vmin=0, vmax=1, alpha=0.5, zorder=100)

        plt.show()

    return mask_connected


def relabel_mask(mask: np.ndarray, connectivity: int,
                 return_num: bool = False) -> np.ndarray | tuple[np.ndarray, int]:
    """Relabel connected components of a mask using ``skimage.measure.label``.

    Parameters
    ----------
    mask : np.ndarray
        2-D integer mask to relabel.
    connectivity : int
        Pixel connectivity: 1 for NSEW neighbours only, 2 to include diagonals.
    return_num : bool, optional
        If True, also return the number of connected components. Default is False.

    Returns
    -------
    np.ndarray
        Relabelled mask array.
    tuple[np.ndarray, int]
        ``(relabelled_mask, n_components)`` when `return_num` is True.
    """
    from skimage.measure import label

    if return_num:
        new_mask, num = label(mask.T, connectivity=connectivity, return_num=True)
        return new_mask.T, num
    else:
        return label(mask.T, connectivity=connectivity).T


def fix_disconnected_rois(mask: np.ndarray, connectivity: int = 2,
                          verbose: bool = True,
                          return_num: bool = False) -> np.ndarray | tuple[np.ndarray, int]:
    """Re-label a mask so that each connected component gets a unique label.

    Uses ``skimage.measure.label()``; all connected pixels with the same
    value receive the same label.

    connectivity=1: only NSEW neighbors count as connections
    connectivity=2: NSEW neighbors and diagonal neighbors count as connections

    Parameters
    ----------
    mask : np.ndarray
        2-D integer ROI mask to process.
    connectivity : int, optional
        Pixel connectivity. Default is 2 (8-connected).
    verbose : bool, optional
        If True, prints information about disconnected ROIs. Default is True.
    return_num : bool, optional
        If True, also return the total number of connected components.
        Default is False.

    Returns
    -------
    np.ndarray
        Relabelled mask.
    tuple[np.ndarray, int]
        ``(relabelled_mask, n_components)`` when `return_num` is True.
    """
    if return_num:
        mask_new, n_comps = relabel_mask(mask, connectivity=connectivity, return_num=return_num)
    else:
        n_comps = None
        mask_new = relabel_mask(mask, connectivity=connectivity)

    if verbose:
        roi_ids_orig = np.unique(mask)
        for roi_id in roi_ids_orig:
            roi_orig_idx = mask == roi_id
            roi_parts, roi_part_sizes = np.unique(mask_new[roi_orig_idx], return_counts=True)
            n_rois_in_old_area = len(roi_parts)
            if n_rois_in_old_area > 1:
                print(f'ROI#{roi_id} is disconnected into {n_rois_in_old_area} parts of sizes {roi_part_sizes}.')

    if return_num:
        return mask_new, n_comps
    else:
        return mask_new


def find_disconnected_rois(mask: np.ndarray, connectivity: int = 2) -> dict[int, list[int]]:
    """Find ROIs that consist of more than one connected component.

    Such ROIs are usually two cells under one label, e.g. from the ROI canvas bug (fixed 2026-12) where "Clean mask"
    followed by a save merged two ROIs.

    Parameters
    ----------
    mask : np.ndarray
        2-D integer ROI mask in Python format (0 = background, ROI ids > 0).
    connectivity : int, optional
        1: only NSEW neighbours are connected, 2: diagonal neighbours too (as in the ROI canvas). Default is 2.

    Returns
    -------
    dict[int, list[int]]
        ROI id -> pixel counts of its parts (largest first), for every disconnected ROI. Empty if there is none.
    """
    from skimage.measure import label

    mask = np.asarray(mask)
    disconnected = dict()
    for roi_id in np.unique(mask[mask > 0]):
        parts, n_parts = label(mask == roi_id, connectivity=connectivity, return_num=True)
        if n_parts > 1:
            disconnected[int(roi_id)] = sorted(np.bincount(parts.ravel())[1:].tolist(), reverse=True)
    return disconnected


def remove_small_rois(mask: np.ndarray, min_size: int = 3, verbose: bool = True) -> np.ndarray:
    """Remove all ROIs below the minimum pixel count from the mask.

    Parameters
    ----------
    mask : np.ndarray
        2-D integer ROI mask (0 = background).
    min_size : int, optional
        Minimum number of pixels required to keep an ROI. Default is 3.
    verbose : bool, optional
        If True, the number of removed ROIs is printed. Default is True.

    Returns
    -------
    np.ndarray
        Modified mask with small ROIs replaced by background (0).
    """
    mask = mask.copy()
    roi_ids, roi_sizes = np.unique(mask, return_counts=True)
    small_roi_ids = roi_ids[roi_sizes < min_size]
    small_roi_locations = np.isin(mask, small_roi_ids)
    if verbose and small_roi_ids.size > 0:
        print(f'{len(small_roi_ids)} ROIs <{min_size}px removed.')
    mask[small_roi_locations] = 0

    return mask


def shrink_light_artifact_rois(mask: np.ndarray, n_artifact: int, verbose: bool = True) -> np.ndarray:
    """Set the top `n_artifact` rows of a mask to background to remove light-artifact ROIs.

    Parameters
    ----------
    mask : np.ndarray
        2-D integer ROI mask.
    n_artifact : int
        Number of rows at the top of the mask that form the light-artifact
        region.
    verbose : bool, optional
        If True, prints how many ROIs were affected. Default is True.

    Returns
    -------
    np.ndarray
        Mask with the artifact region set to 0.
    """
    mask = mask.copy()

    if verbose:
        light_artifact_mask = mask[:n_artifact, :]
        n_rois_in_artifact = len(np.unique(light_artifact_mask)) - 1  # to ignore background
        if n_rois_in_artifact:
            print(f'{n_rois_in_artifact} ROIs in light artifact region. ' +
                  f'Setting all artifact region pixel labels to background.')
    mask[:n_artifact, :] = 0
    return mask


SHRINK_STATUS = ('unchanged', 'shrunk', 'low_signal', 'too_small', 'too_many', 'split')
# Sensitive parameters of shrink_rois_to_fit for one ROI the user picked as suspicious (ROI canvas, 'Shrink ROI'). The
# defaults are strict (batch use: changes ~2 % of the ROIs of the xy-RGCs test data, most fields none).
SHRINK_SENSITIVE = dict(margin=0.15, min_rel_corr=0.2, min_group=1, bright_excess=1.)


def _zscored_highpass(traces: np.ndarray, highpass_frames: float) -> np.ndarray:
    """High-pass (minus a Gaussian-smoothed copy) and z-score traces (n, t) along time."""
    from scipy import ndimage
    traces = np.asarray(traces, dtype=np.float64)
    if highpass_frames is not None and highpass_frames > 0:
        traces = traces - ndimage.gaussian_filter1d(traces, highpass_frames, axis=1, mode='nearest')
    traces = traces - traces.mean(axis=1, keepdims=True)
    sd = traces.std(axis=1, keepdims=True)
    return np.divide(traces, sd, out=np.zeros_like(traces), where=sd > 0)


def _corr_with(z: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Pearson correlation of z-scored rows ``z`` (n, t) with the rows of ``others`` (n, t), row by row."""
    others = others - others.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(others, axis=1) * np.sqrt(z.shape[1])
    return np.divide(np.sum(z * others, axis=1), norm, out=np.zeros(z.shape[0]), where=norm > 0)


def _bright_border_pixels(roi: np.ndarray, mean_img: np.ndarray, inside: np.ndarray, min_excess: float,
                          layer_frac: float) -> np.ndarray:
    """Border pixels of one ROI that get brighter towards the outside (crop arrays, see shrink_rois_to_fit).

    The brightness of a cell falls off from its centre to its border. A border pixel that is brighter than all its
    inner 8-neighbours by more than ``min_excess`` times the brightness spread of the ROI (MAD of its pixels), and
    has an outer 8-neighbour that is brighter still, gets its light from outside the ROI (typically a bright
    neighbouring cell).

    Args:
        roi: Boolean ROI mask.
        mean_img: Time-averaged brightness, same shape; must include the pixels around the ROI.
        inside: Pixels that do not count as outside of the ROI (the ROI, the field edge, light artifact rows), same
            shape; the border is where the ROI meets the rest of the image, not where the image or the artifact ends.
        min_excess: Brightness above the brightest inner neighbour, in units of the ROI's brightness MAD.
        layer_frac: Border layers checked = max(1, round(layer_frac * sqrt(n_px / pi))), as a fraction of the
            radius of a disc with the ROI's area (0.5: 1 layer for most ROIs, 2 from 29 px).

    Returns:
        Boolean mask of the pixels to remove: only pixels connected (4-neighbourhood) through removed pixels to the
        outermost layer, so that no holes are cut.
    """
    from scipy import ndimage

    n_px = int(roi.sum())
    flagged = np.zeros_like(roi)
    b = mean_img[roi]
    med = np.median(b)
    mad = 1.4826 * np.median(np.abs(b - med))
    if not mad > 0:
        return flagged
    n_layers = max(1, int(np.floor(layer_frac * np.sqrt(n_px / np.pi) + 0.5)))
    depth = ndimage.distance_transform_cdt(inside, metric='taxicab')  # 1: 4-neighbour outside the ROI
    depth[~roi] = 0
    outside = ~inside
    nx, ny = roi.shape
    for layer in range(n_layers, 0, -1):  # inside out, so that the inner of two bright pixels does not shield the outer
        for x, y in zip(*np.nonzero(depth == layer)):
            x0, x1, y0, y1 = max(x - 1, 0), min(x + 2, nx), max(y - 1, 0), min(y + 2, ny)
            win, dwin = mean_img[x0:x1, y0:y1], depth[x0:x1, y0:y1]
            inner = (dwin > layer) & ~flagged[x0:x1, y0:y1]
            outer = outside[x0:x1, y0:y1] | ((dwin > 0) & (dwin < layer))
            if not (inner.any() and outer.any()):
                continue
            if mean_img[x, y] - win[inner].max() > min_excess * mad and win[outer].max() > mean_img[x, y]:
                flagged[x, y] = True
    if n_layers > 1 and flagged.any():
        groups, _ = ndimage.label(flagged, structure=ndimage.generate_binary_structure(2, 1))
        flagged &= np.isin(groups, np.unique(groups[flagged & (depth == 1)]))
    return flagged


def shrink_rois_to_fit(
        roi_mask: np.ndarray, stack: np.ndarray, n_artifact: int = 0, roi_ids=None, highpass_frames: float = 40.,
        margin: float = 0.3, min_rel_corr: float = 0.0, min_ref_corr: float = 0.2, min_size: int = 6,
        min_keep_frac: float = 0.6, local_px: int = 2, min_group: int = 2, bright_excess: float | None = 5.,
        bright_layer_frac: float = 0.5) -> tuple[np.ndarray, dict]:
    """Remove border pixels that do not belong to the ROI, e.g. of an ROI drawn one pixel too large.

    Conservative by design: most ROIs are left unchanged. Per ROI (python format, labels > 0):

    1. Traces of all pixels are high-passed (``highpass_frames``, removes bleaching / slow drift) and z-scored.
    2. Each pixel is correlated with the mean of the other pixels of the ROI (``corr_in``, leave one out) and with
       the mean of the pixels outside the ROI within ``local_px`` of it (``corr_out``: neighbouring cell or
       neuropil; light artifact rows excluded).
    3. The reference is the median ``corr_in`` of the core (pixels without a 4-neighbour outside the ROI; all pixels
       if the core has fewer than 3). ROIs with a reference below ``min_ref_corr`` have too little signal to judge by
       correlation (``low_signal``; only the brightness gate 5 applies). ROIs with fewer than ``min_size`` pixels are
       left unchanged (``too_small``).
    4. Correlation gates: a *border* pixel does not fit if it belongs to its surround, ``corr_out > corr_in + margin``
       (e.g. part of a neighbouring cell), or has no signal of the ROI at all, ``corr_in < min_rel_corr * reference``
       (e.g. a dark gap or vessel). Border pixels of the cell itself keep part of its signal (optical blur), also when
       dim, and are kept: pixels just outside a cell still correlate with it, so a ROI that is one pixel too large is
       only changed where that pixel clearly belongs elsewhere. Only connected groups (8-neighbourhood) of at least
       ``min_group`` such pixels are removed: an ROI drawn too large has a whole edge that does not fit, single pixels
       are mostly noise. Pixels exactly between two touching cells are mixed (optical blur) and often not detected.
    5. Brightness gate (independent of 4 and of ``min_group``): the brightness of a cell falls off from its centre to
       its border. A border pixel (time-averaged stack) that is brighter than all its inner neighbours by more than
       ``bright_excess`` times the ROI's brightness MAD, with an outer neighbour brighter still, takes its light from
       outside the ROI, typically a bright neighbouring cell whose activity it adds to the ROI trace. Large ROIs get
       more than one layer checked (``bright_layer_frac``, see ``_bright_border_pixels``). The field edge and the
       light artifact rows do not count as border (a cell cut off there is brightest at the cut). Also applied to
       ``low_signal`` ROIs. ``bright_excess=None`` disables the gate.
    6. The ROI is left unchanged if it would keep fewer than ``min_keep_frac`` of its pixels (``too_many``) or split
       into several parts (``split``). Pixels are never added, ROI labels are kept.

    Defaults are strict, so that most ROIs and most fields are left unchanged (validation in ``docs/motion_qc.md``).
    ``SHRINK_SENSITIVE`` is for a single ROI that looks wrong.

    Args:
        roi_mask: Label mask in python format (0 background, ROI labels > 0), shape (x, y).
        stack: Recording (x, y, t) the mask belongs to (e.g. the presentation the mask was drawn on).
        n_artifact: Number of light artifact rows (excluded from the surround).
        roi_ids: Labels of the ROIs to check. Default: all.

    Returns:
        The shrunk mask (python format) and a dict label -> dict(status, n_px, n_removed, n_bright, ref_corr,
        removed (list of (x, y)), removed_bright (the part of removed flagged by the brightness gate)).
    """
    from scipy import ndimage

    roi_mask = np.asarray(roi_mask).astype(int)
    if np.any(roi_mask < 0):
        raise ValueError('roi_mask must be in python format (labels > 0), see to_python_format')
    if stack.shape[:2] != roi_mask.shape:
        raise ValueError(f'stack shape {stack.shape[:2]} does not match roi_mask shape {roi_mask.shape}')

    nx, ny = roi_mask.shape
    valid = np.ones_like(roi_mask, dtype=bool)
    valid[:n_artifact, :] = False  # light artifact rows, see shrink_light_artifact_rois
    labels = np.unique(roi_mask[roi_mask > 0]) if roi_ids is None else np.asarray(roi_ids, dtype=int)
    out_mask, info = roi_mask.copy(), dict()
    four = ndimage.generate_binary_structure(2, 1)
    # High-passed, z-scored traces of all pixels that can be used (ROIs to check and their surround)
    used = ndimage.binary_dilation(np.isin(roi_mask, labels), iterations=max(local_px, 1)) \
        if len(labels) else roi_mask > 0
    raw = stack[used]
    zs = np.zeros(roi_mask.shape + (stack.shape[2],))
    zs[used] = _zscored_highpass(raw, highpass_frames)
    mean_img = np.full(roi_mask.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN pixels
        mean_img[used] = np.nanmean(raw, axis=1)
    del raw

    for label in labels:
        roi = roi_mask == label
        n_px = int(roi.sum())
        d = dict(status='unchanged', n_px=n_px, n_removed=0, n_bright=0, ref_corr=np.nan, removed=[],
                 removed_bright=[])
        info[int(label)] = d
        if n_px < min_size:
            d['status'] = 'too_small'
            continue

        xs, ys = np.nonzero(roi)
        z = zs[xs, ys]
        corr_in = _corr_with(z, z.sum(axis=0, keepdims=True) - z)
        border = (roi & ~ndimage.binary_erosion(roi, structure=four, border_value=0))[xs, ys]
        core = ~border
        ref = float(np.median(corr_in[core] if core.sum() >= 3 else corr_in))
        d['ref_corr'] = ref

        bright = set()
        if bright_excess is not None:
            # Crop with one free pixel around the ROI; beyond the field edge counts as inside (not a cell border)
            x0, x1, y0, y1 = max(xs.min() - 1, 0), min(xs.max() + 2, nx), max(ys.min() - 1, 0), min(ys.max() + 2, ny)
            edge = ((int(x0 == 0), int(x1 == nx)), (int(y0 == 0), int(y1 == ny)))
            inside = np.pad(roi[x0:x1, y0:y1] | ~valid[x0:x1, y0:y1], 1, constant_values=0)
            for axis, (lo, hi) in enumerate(edge):
                sl = [slice(None), slice(None)]
                if lo:
                    sl[axis] = 0
                    inside[tuple(sl)] = True
                if hi:
                    sl[axis] = -1
                    inside[tuple(sl)] = True
            mean_crop = np.pad(np.nan_to_num(mean_img[x0:x1, y0:y1]), 1)
            flagged = _bright_border_pixels(np.pad(roi[x0:x1, y0:y1], 1), mean_crop, inside, bright_excess,
                                            bright_layer_frac)
            fx, fy = np.nonzero(flagged)
            bright = {int(np.flatnonzero((xs == x + x0 - 1) & (ys == y + y0 - 1))[0]) for x, y in zip(fx, fy)}

        remove = []
        if not ref >= min_ref_corr:
            d['status'] = 'low_signal'  # too little signal for the correlation gates
        else:
            for i in np.flatnonzero(border):
                if corr_in[i] < min_rel_corr * ref:
                    remove.append(i)
                    continue
                x0, x1 = max(xs[i] - local_px, 0), min(xs[i] + local_px + 1, nx)
                y0, y1 = max(ys[i] - local_px, 0), min(ys[i] + local_px + 1, ny)
                surround = ~roi[x0:x1, y0:y1] & valid[x0:x1, y0:y1]
                if surround.sum() < 2:
                    continue
                out_mean = zs[x0:x1, y0:y1][surround].mean(axis=0, keepdims=True)
                if _corr_with(z[i:i + 1], out_mean)[0] > corr_in[i] + margin:
                    remove.append(i)

            if len(remove) > 0 and min_group > 1:
                flagged = np.zeros_like(roi)
                flagged[xs[remove], ys[remove]] = True
                groups, _ = ndimage.label(flagged, structure=np.ones((3, 3)))
                sizes = np.bincount(groups.ravel())
                remove = [i for i in remove if sizes[groups[xs[i], ys[i]]] >= min_group]
        remove = sorted(set(remove) | bright)
        if len(remove) == 0:
            continue
        new_roi = roi.copy()
        new_roi[xs[remove], ys[remove]] = False
        if new_roi.sum() < min_keep_frac * n_px:
            d['status'] = 'too_many'
            continue
        if ndimage.label(new_roi, structure=np.ones((3, 3)))[1] > 1:
            d['status'] = 'split'
            continue
        out_mask[roi & ~new_roi] = 0
        d.update(status='shrunk', n_removed=len(remove), n_bright=len(bright),
                 removed=[(int(xs[i]), int(ys[i])) for i in remove],
                 removed_bright=[(int(xs[i]), int(ys[i])) for i in sorted(bright)])

    return out_mask, info


def clean_rois(mask: np.ndarray, n_artifact: int, min_size: int = 3,
               connectivity: int = 2, verbose: bool = True) -> np.ndarray:
    """Clean an ROI mask by removing artifacts, splitting disconnected ROIs, and removing small ROIs.

    First, all light artifact regions (top `n_artifact` pixels) are set to background.
    Then splits all disconnected ROIs (according to connectivity rule).
    Then removes ROIs below the minimum size.

    connectivity=1: only NSEW neighbors count as connections
    connectivity=2: NSEW neighbors and diagnonal neighbors count as connections

    Parameters
    ----------
    mask : np.ndarray
        2-D integer ROI mask to clean.
    n_artifact : int
        Number of rows at the top of the mask forming the light-artifact region.
    min_size : int, optional
        Minimum pixel count to keep an ROI. Default is 3.
    connectivity : int, optional
        Pixel connectivity used for splitting and relabelling. Default is 2.
    verbose : bool, optional
        If True, processing messages are printed/warned. Default is True.

    Returns
    -------
    np.ndarray
        Cleaned and relabelled ROI mask.
    """
    mask_new = shrink_light_artifact_rois(mask, n_artifact=n_artifact, verbose=verbose)
    mask_new = fix_disconnected_rois(mask_new, connectivity=connectivity, verbose=verbose)
    mask_new = remove_small_rois(mask_new, min_size=min_size, verbose=verbose)
    mask_new = relabel_mask(mask_new, connectivity=connectivity)  # re-label to fix ROI numbering after cleaning

    return mask_new


def _robust_z(img: np.ndarray, n_artifact: int = 0) -> np.ndarray:
    """Z-score an image with the median and MAD of the pixels outside the light artifact."""
    valid = img[n_artifact:]
    med = np.nanmedian(valid)
    mad = 1.4826 * np.nanmedian(np.abs(valid - med))
    if not mad > 0:
        mad = np.nanstd(valid)
    if not mad > 0:
        return np.zeros_like(img, dtype=float)
    return (img - med) / mad


def estimate_vessel_mask(alt_img: np.ndarray, main_img: np.ndarray, n_artifact: int = 0,
                         alt_z: float = 50., smooth_sigma: float = 0.7) -> np.ndarray:
    """Estimate blood vessel pixels by comparing the alternative channel (e.g. SR101) to the main channel.

    Cells can be bright in both channels (bleed-through), but only vessels (and astrocytes) stand out in the
    alternative channel alone. Both images are z-scored robustly (median and MAD outside the light artifact), the
    alternative channel is predicted from the main channel with one non-negative slope (fitted with iterative
    outlier clipping, so vessels do not bias it), and pixels whose robust z-score of the remaining residual exceeds
    `alt_z` are vessels. Fields without vessels yield (almost) no vessel pixels.

    Parameters
    ----------
    alt_img : np.ndarray
        2-D time-average of the alternative channel.
    main_img : np.ndarray
        2-D time-average of the main (ROI) channel, same shape.
    n_artifact : int, optional
        Number of rows at the top that form the light-artifact region, ignored for the statistics and never vessel.
    alt_z : float, optional
        Robust z-score of the residual above which a pixel is a vessel. Lower values find more. Default is 50.
    smooth_sigma : float, optional
        Sigma in pixels of the Gaussian smoothing applied before thresholding. Default is 0.7.

    Returns
    -------
    np.ndarray
        2-D boolean array, True for vessel pixels.
    """
    from scipy import ndimage

    alt_img = np.asarray(alt_img, dtype=float)
    main_img = np.asarray(main_img, dtype=float)
    if alt_img.shape != main_img.shape:
        raise ValueError(f'alt_img {alt_img.shape} and main_img {main_img.shape} must have the same shape')

    if smooth_sigma > 0:
        alt_img = ndimage.gaussian_filter(alt_img, smooth_sigma)
        main_img = ndimage.gaussian_filter(main_img, smooth_sigma)

    alt_zs, main_zs = _robust_z(alt_img, n_artifact), _robust_z(main_img, n_artifact)
    valid = np.zeros(alt_img.shape, dtype=bool)
    valid[n_artifact:] = True

    fit = valid.copy()
    slope = 0.
    for _ in range(5):
        denom = np.sum(main_zs[fit] ** 2)
        slope = float(np.clip(np.sum(alt_zs[fit] * main_zs[fit]) / denom, 0., 1.)) if denom > 0 else 0.
        residual = alt_zs - slope * main_zs
        residual_z = _robust_z(residual, n_artifact)
        fit = valid & (residual_z < 3.)

    return valid & (residual_z > alt_z)


def remove_vessel_rois(mask: np.ndarray, vessel_mask: np.ndarray, max_overlap: float = 0.2,
                       connectivity: int = 2, verbose: bool = True) -> np.ndarray:
    """Remove ROIs that overlap with blood vessels, see `estimate_vessel_mask`.

    Parameters
    ----------
    mask : np.ndarray
        2-D integer ROI mask in Python format (background 0, ROIs positive).
    vessel_mask : np.ndarray
        2-D boolean array of vessel pixels, same shape as `mask`.
    max_overlap : float, optional
        Largest allowed fraction of a ROI's pixels on vessel pixels. Default is 0.2.
    connectivity : int, optional
        Pixel connectivity used for relabelling. Default is 2.
    verbose : bool, optional
        If True, print the number of removed ROIs. Default is True.

    Returns
    -------
    np.ndarray
        Relabelled ROI mask without the vessel ROIs.
    """
    mask = np.asarray(mask)
    vessel_mask = np.asarray(vessel_mask, dtype=bool)
    if vessel_mask.shape != mask.shape:
        raise ValueError(f'vessel_mask {vessel_mask.shape} and mask {mask.shape} must have the same shape')

    mask_new = mask.copy()
    n_removed = 0
    for roi_id in np.unique(mask[mask > 0]):
        roi_pixels = mask == roi_id
        if vessel_mask[roi_pixels].mean() > max_overlap:
            mask_new[roi_pixels] = 0
            n_removed += 1

    if verbose and n_removed:
        print(f'Removed {n_removed} ROIs that overlap with blood vessels.')
    return relabel_mask(mask_new, connectivity=connectivity)


def find_neighbor_labels(x: int, y: int, labels: np.ndarray) -> np.ndarray:
    """Return the NSEW neighbour labels for a given pixel in a 2-D label image.

    Parameters
    ----------
    x : int
        Column index of the pixel.
    y : int
        Row index of the pixel.
    labels : np.ndarray
        2-D integer label array of shape ``(height, width)``.

    Returns
    -------
    np.ndarray
        1-D integer array ``[north, south, east, west]`` containing the label
        values of the four cardinal neighbours (0 for out-of-bounds).
    """
    ymax, xmax = labels.shape

    if y == ymax - 1:
        north_neighbor = 0
    else:
        north_neighbor = labels[y + 1, x]

    if y == 0:
        south_neighbor = 0
    else:
        south_neighbor = labels[y - 1, x]

    if x == xmax - 1:
        east_neighbor = 0
    else:
        east_neighbor = labels[y, x + 1]

    if x == 0:
        west_neighbor = 0
    else:
        west_neighbor = labels[y, x - 1]

    return np.array([north_neighbor, south_neighbor, east_neighbor, west_neighbor])


def add_rois(rois_to_add: np.ndarray, rois: np.ndarray, connectivity: int = 2,
             plot: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Add new ROIs from `rois_to_add` into an existing ROI mask `rois`.

    For each new ROI in `rois_to_add`, add to the existing ones in `rois` by
    performing the following steps:
        *check for intersections with existing ROIs
        *if any, remove from new ROI
        *check if the new ROI touches any existing ROI
         (NSEW neighbors count as touching)
        *if any, remove touching pixels from new ROI
        *check if after these steps, the new ROI is still connected
         (diagonal neighbors/`connectivity=2` count as connected by default)
        *if not, split into separate component
        *check if after these steps, the new ROI(s) are still large enough
        *if not, ignore all ROIs that are too small
        *add remaining ROIs to existing and continue

    Parameters
    ----------
    rois_to_add : np.ndarray
        2-D integer mask containing proposed new ROIs to be merged.
    rois : np.ndarray
        2-D integer mask of existing ROIs (0 = background).
    connectivity : int, optional
        Pixel connectivity for connected-component analysis. Default is 2.
    plot : bool, optional
        If True, show diagnostic plots whenever a proposed ROI is altered
        before being added. Default is False.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(output_labeled, output_new_labeled)`` where ``output_labeled``
        contains all ROIs (old + newly added) and ``output_new_labeled``
        contains only the ROIs added by this function.
    """
    orig_roi_ids = np.unique(rois)
    new_rois_ids = np.unique(rois_to_add)
    new_rois_ids = new_rois_ids[new_rois_ids > 0]  # remove background
    n_output_rois_expected = len(orig_roi_ids) - 1  # -1 to ignore original ROI background label

    # make sure no index is used twice when adding ROIs
    new_roi_id_after_adding = np.max(orig_roi_ids)

    output_rois = rois.copy()
    output_rois_new = np.zeros_like(output_rois)
    for new_roi_id in new_rois_ids:
        suggested_roi = rois_to_add == new_roi_id
        new_rois_no_pruning = (output_rois.copy() > 0).astype(int)
        new_rois_no_pruning[suggested_roi] = 2  # 0:bg 1:old rois 2:new roi

        # find intersection pixels with existing true ROIs
        intersection_pixel = (output_rois > 0) & suggested_roi
        y_int, x_int = np.where(intersection_pixel)
        # if there is an intersection, remove from suggested ROI
        if np.sum(intersection_pixel) > 0:
            suggested_roi[intersection_pixel] = 0
        new_rois_intersection_removed = (output_rois.copy() > 0).astype(int)
        new_rois_intersection_removed[suggested_roi] = 2  # 0:bg 1:old rois 2:new roi

        # if the new ROI touches existing ROI, remove those pixels from the suggestion
        x_remove = []
        y_remove = []
        y_sug, x_sug = np.where(suggested_roi)
        for x, y in zip(x_sug, y_sug):
            side_neighbor_labels = find_neighbor_labels(x, y, new_rois_intersection_removed)
            if any(side_neighbor_labels == 1):  # label 1: old rois
                x_remove.append(x)
                y_remove.append(y)
        suggested_roi[y_remove, x_remove] = 0
        new_rois_touching_removed = (output_rois.copy() > 0).astype(int)
        new_rois_touching_removed[suggested_roi] = 2  # 0:bg 1:old rois 2:new roi

        # split suggested ROI into connected components
        connected_comps, n_comps = fix_disconnected_rois(suggested_roi.astype(int) * new_roi_id,
                                                         connectivity=connectivity, return_num=True)
        # filter small ROIs
        connected_large_comps = remove_small_rois(connected_comps, verbose=False)
        comp_ids = np.unique(connected_large_comps)
        comp_ids = comp_ids[comp_ids > 0]  # ignore background
        for comp_id in comp_ids:
            comp_idx = connected_large_comps == comp_id
            new_roi_id_after_adding += 1
            n_output_rois_expected += 1
            output_rois[comp_idx] = new_roi_id_after_adding
            output_rois_new[comp_idx] = new_roi_id_after_adding

        # only plot if requested AND we alter the suggested ROI in any way before adding
        if plot and (np.sum(intersection_pixel) > 0 or n_comps > 1 or x_remove):
            plt.figure(figsize=(30, 5))
            plt.subplot(171)
            plt.title('new/old ROI overlap')
            plt.imshow(new_rois_no_pruning)
            plt.scatter(x_int, y_int, marker='.', c='tab:red')
            plt.subplot(172)
            plt.title('overlap pixels removed')
            plt.imshow(new_rois_intersection_removed)
            plt.subplot(173)
            plt.title('new/old ROIs touching')
            plt.imshow(new_rois_intersection_removed)
            plt.plot(x_remove, y_remove, '.', c='tab:red')
            plt.subplot(174)
            plt.title('touching pixels removed')
            plt.imshow(new_rois_touching_removed)
            plt.subplot(175)
            plt.title(f'new ROI after pruning\n{n_comps} connected area(s)')
            plt.imshow(connected_comps)
            plt.subplot(176)
            plt.imshow(connected_large_comps)
            plt.title(f'new ROI after size filter')

    # re-label output
    output_labeled, n_output_rois = relabel_mask(output_rois, return_num=True, connectivity=connectivity)
    output_new_labeled = relabel_mask(output_rois_new, connectivity=connectivity)

    if n_output_rois_expected != n_output_rois:
        warnings.warn(f"Expected {n_output_rois_expected} ROIs, obtained {n_output_rois} ROIs")

    return output_labeled, output_new_labeled


def generate_roi_suggestions(mask_pred: np.ndarray, mask_true: np.ndarray, n_artifact: int,
                              threshold: float = 0.1, verbose: bool = False) -> np.ndarray:
    """Generate suggested new ROIs from a predicted mask that are absent in the true mask.

    Each predicted ROI that does not have IoU > `threshold` with any true ROI
    is considered a suggestion ROI. Returns a mask with only the suggestion
    ROIs. Light artifact region of the mask is set to background label.

    Parameters
    ----------
    mask_pred : np.ndarray
        2-D integer mask of predicted ROIs.
    mask_true : np.ndarray
        2-D integer mask of ground-truth ROIs.
    n_artifact : int
        Number of rows at the top of the mask forming the light-artifact region.
    threshold : float, optional
        IoU threshold below which a predicted ROI is considered a false positive
        (suggestion). Default is 0.1.
    verbose : bool, optional
        If True, verbose output is passed to :func:`clean_rois`. Default is False.

    Returns
    -------
    np.ndarray
        Mask containing only the suggested (false-positive) ROIs; background is 0.
    """
    mask_pred = clean_rois(mask_pred, n_artifact=n_artifact, verbose=verbose)
    iou_matrix = intersection_over_union(mask_true, mask_pred)[1:, 1:]  # `[1:,1:]` to exclude background
    pred_mask_ids = np.unique(mask_pred[mask_pred > 0])  # `mask_pred>0` to exclude background
    # find "false positive" ROI ids
    is_fp = np.max(iou_matrix, axis=0, initial=0.) < threshold  # initial: no true ROIs means IoU 0
    # if not np.any(is_fp):
    #     return None

    fp_ids = pred_mask_ids[is_fp]
    # make mask only of FPs
    fp_locations = np.isin(mask_pred, fp_ids)
    rois_to_add = np.zeros_like(mask_pred)
    rois_to_add[fp_locations] = mask_pred[fp_locations]

    # rois_to_add = clean_rois(rois_to_add,n_artifact)

    return rois_to_add


FIELD_ROI_MASK_SUFFIX = '_FieldROIs.npy'


def to_field_roi_mask_file(data_file: str, roi_mask_dir: str | None = None, old_prefix: str | None = None,
                           new_prefix: str | None = None) -> str:
    """File of a field ROI mask (motion mode): one mask per field, named after the data file of the presentation it
    belongs to (``<stem>_FieldROIs.npy``). Unlike presentation mask files (``<stem>_ROIs.npy``), it is not loaded as
    the mask of that presentation, see ``RoiMaskTemplate``."""
    return to_roi_mask_file(data_file, new_suffix=FIELD_ROI_MASK_SUFFIX, roi_mask_dir=roi_mask_dir,
                            old_prefix=old_prefix, new_prefix=new_prefix)


def to_roi_mask_file(data_file: str, old_suffix: str | None = None, new_suffix: str = '_ROIs.npy',
                     roi_mask_dir: str | None = None, old_prefix: str | None = None,
                     new_prefix: str | None = None, file_format: str | None = None) -> str:
    """Derive the ROI mask file path from a data file path.

    Parameters
    ----------
    data_file : str
        Full path to the data file.
    old_suffix : str | None, optional
        Suffix to strip from the filename. If None, the existing file extension
        is used.
    new_suffix : str, optional
        Suffix to append after stripping `old_suffix`. Default is ``'_ROIs.npy'``.
    roi_mask_dir : str | None, optional
        Subdirectory name where the mask file should be located. If None, the
        same directory as `data_file` is used.
    old_prefix : str | None, optional
        Prefix to strip from the filename before constructing the mask path.
    new_prefix : str | None, optional
        Prefix to prepend to the mask filename.

    Returns
    -------
    str
        Full path to the corresponding ROI mask file.
    """
    if file_format is not None:
        new_suffix = _get_roi_mask_suffix(file_format)

    f_path, f_name = os.path.split(data_file)
    f_root, f_dir = os.path.split(f_path)

    # Change suffix?
    if old_suffix is None:
        old_suffix = f_name.split('.')[-1]

    if not old_suffix.endswith('.'):
        old_suffix = '.' + old_suffix

    f_name = f_name.replace(old_suffix, '') + new_suffix

    # Change prefix?
    if old_prefix is not None:
        if f_name.startswith(old_prefix):
            f_name = f_name[len(old_prefix):]

    if new_prefix is not None:
        if not f_name.startswith(new_prefix):
            f_name = new_prefix + f_name

    # Change dir?
    if roi_mask_dir is None:
        roi_mask_dir = f_dir

    # Combine, use same root
    roi_mask_file = os.path.join(f_root, roi_mask_dir, f_name)

    return roi_mask_file


def sort_roi_mask_files(files: list, mask_alias: str = '', highres_alias: str = '',
                        as_index: bool = False) -> np.ndarray:
    """Sort files by their relevance for the ROI masks given by the user.

    Parameters
    ----------
    files : list
        List of file paths to sort.
    mask_alias : str, optional
        Underscore-separated alias string that identifies preferred mask files.
        Tokens earlier in the string receive lower (better) penalty scores.
    highres_alias : str, optional
        Alias string for high-resolution files, which receive a higher penalty
        (lower preference) than regular mask files.
    as_index : bool, optional
        If True, return the sort index array instead of the sorted file list.
        Default is False.

    Returns
    -------
    np.ndarray
        Sorted array of file paths, or integer sort-index array if `as_index`
        is True.
    """
    files_base = np.array([os.path.splitext(os.path.basename(f))[0].lower()
                           for f in files])

    penalties = np.full(files_base.size, len(mask_alias.split('_')), dtype=float)

    for i, file in enumerate(files_base):
        if check_shared_alias_str(highres_alias, file):
            penalties[i] = len(mask_alias.split('_')) + 1

        else:
            for penalty, alias in enumerate(mask_alias.split('_')):
                if alias in file.split('_'):
                    penalties[i] = penalty

    penalties += np.argsort(np.argsort(files_base)) * 0.01  # alphabetical rank breaks ties

    # Penalize non control conditions
    for i, file in enumerate(files_base):
        is_control = ('_control' in file) or ('_ctrl' in file) or ('_c1' in file)
        if not is_control:
            penalties[i] += 100

    sort_idxs = np.argsort(penalties)
    if as_index:
        return sort_idxs
    else:
        return np.asarray(files)[sort_idxs]


def load_preferred_roi_mask_igor(files: list, mask_alias: str = '',
                                  highres_alias: str = '') -> tuple[np.ndarray | None, str | None]:
    """Load the most preferred ROI mask from a list of HDF5 files (Igor format).

    Parameters
    ----------
    files : list
        List of file paths to search.
    mask_alias : str, optional
        Alias string used to rank mask file preference.
    highres_alias : str, optional
        Alias string for high-resolution files (lower preference).

    Returns
    -------
    tuple[np.ndarray | None, str | None]
        ``(roi_mask, filepath)`` of the first successfully loaded mask, or
        ``(None, None)`` if no valid mask is found.
    """
    sorted_files = sort_roi_mask_files(files, mask_alias=mask_alias, highres_alias=highres_alias)
    for file in sorted_files:
        file = str(file)  # may be a Path
        if os.path.isfile(file) and file.endswith('.h5'):
            roi_mask = read_h5_utils.load_roi_mask(filepath=file, ignore_not_found=True)
            if roi_mask is not None:
                return roi_mask, file
    else:
        return None, None


def load_preferred_roi_mask_file(files: list, mask_alias: str = '', highres_alias: str = '',
                                   roi_mask_dir: str | None = None, old_prefix: str | None = None,
                                   new_prefix: str | None = None,
                                   file_format: str = 'numpy') -> tuple[np.ndarray | None, str | None]:
    """Load the most preferred ROI mask from a list of files (Igor format).

    Parameters
    ----------
    files : list
        List of data file paths used to derive ROI mask file paths.
    mask_alias : str, optional
        Alias string used to rank mask file preference.
    highres_alias : str, optional
        Alias string for high-resolution files (lower preference).
    roi_mask_dir : str | None, optional
        Subdirectory override for locating mask files.
    old_prefix : str | None, optional
        Prefix to strip when deriving the mask file name.
    new_prefix : str | None, optional
        Prefix to prepend when deriving the mask file name.
    file_format : str | None, optional
        ``'numpy'`` to look for ``.npy`` files, ``'pickle'`` to look for
        ``.pkl`` files. Defaults to ``'numpy'``.

    Returns
    -------
    tuple[np.ndarray | None, str | None]
        ``(roi_mask, filepath)`` in Igor format for the first found mask, or
        ``(None, None)`` if no mask is found.

    Raises
    ------
    ValueError
        If ``file_format`` is None.
    """
    if file_format is None:
        raise ValueError(
            f"file_format is not set. {_ROI_FILE_FORMAT_HELP} "
            f"If you were using pickle files before, set file_format='pickle'."
        )
    sorted_files = sort_roi_mask_files(files, mask_alias=mask_alias, highres_alias=highres_alias)
    for file in sorted_files:
        roimask_file = to_roi_mask_file(
            file, roi_mask_dir=roi_mask_dir, old_prefix=old_prefix, new_prefix=new_prefix,
            file_format=file_format)
        if os.path.isfile(roimask_file):
            roi_mask = load_roi_mask_file(roimask_file).astype(np.int32)
            roi_mask = to_igor_format(roi_mask)
            return roi_mask, roimask_file
    else:
        return None, None


def shift_array(img: np.ndarray, shift: tuple, inplace: bool = False,
                cval: float | Callable = np.min, n_artifact: int = 0) -> np.ndarray:
    """Shift a ≥2-D array in x and/or y, filling borders with a constant value.

    Parameters
    ----------
    img : np.ndarray
        Input array to shift (at least 2-D). First two axes are spatial.
    shift : tuple
        ``(shift_axis0, shift_axis1)`` integer shift amounts. Positive values
        shift the content towards higher indices.
    inplace : bool, optional
        If False (default), a copy of `img` is modified. If True, `img` is
        modified in place.
    cval : float | callable, optional
        Fill value for the newly exposed border pixels. If callable, it is
        called with `img` as argument to determine the value. Default is
        ``np.min``.
    n_artifact : int, optional
        Number of rows at the top of the array to set to `cval` before
        shifting (light-artifact region). Default is 0.

    Returns
    -------
    np.ndarray
        Shifted array of the same shape as `img`.
    """
    if not inplace:
        img = img.copy()
    img = target = np.asarray(img)

    if callable(cval):
        _cval = cval(img)
    else:
        _cval = cval

    img[:n_artifact, :] = _cval  # set light artifact region to background before shifting

    shift_ax0, shift_ax1 = shift
    img = np.roll(np.roll(img, shift_ax0, axis=0), shift_ax1, axis=1)

    if shift_ax0 > 0:
        img[:shift_ax0 + n_artifact, :] = _cval
    elif shift_ax0 < 0:
        img[shift_ax0:, :] = _cval
    if shift_ax1 > 0:
        img[:, :shift_ax1] = _cval
    elif shift_ax1 < 0:
        img[:, shift_ax1:] = _cval
    if inplace:
        target[...] = img  # np.roll returns a new array
        return target
    return img


def compare_roi_masks(roi_mask: np.ndarray, ref_roi_mask: np.ndarray,
                      max_shift: int = 5, bg_val: int = 1) -> tuple[str, tuple]:
    """Test whether two Igor-format ROI masks are the same, allowing for small shifts.

    Parameters
    ----------
    roi_mask : np.ndarray
        2-D ROI mask to compare (Igor format).
    ref_roi_mask : np.ndarray
        2-D reference ROI mask (Igor format).
    max_shift : int, optional
        Maximum pixel shift (in each axis) to try when testing for shifts.
        Default is 5.
    bg_val : int, optional
        Background pixel value used when filling shifted borders. Default is 1.

    Returns
    -------
    tuple[str, tuple]
        ``(status, (dx, dy))`` where ``status`` is one of ``'same'``,
        ``'shifted'``, or ``'different'``, and ``(dx, dy)`` is the detected
        shift (0, 0) when the masks are identical or different.

    Raises
    ------
    AssertionError
        If either mask fails the Igor-format assertion.
    """
    assert_igor_format(roi_mask)
    assert_igor_format(ref_roi_mask)

    if roi_mask.shape != ref_roi_mask.shape:
        return 'different', (0, 0)
    if np.all(roi_mask == ref_roi_mask):
        return 'same', (0, 0)

    max_shift_x = np.minimum(max_shift, roi_mask.shape[0] - 2)
    max_shift_y = np.minimum(max_shift, roi_mask.shape[1] - 2)

    for dx in range(-max_shift_x, max_shift_x + 1):
        for dy in range(-max_shift_y, max_shift_y + 1):
            shifted_roi_mask = shift_array(roi_mask, shift=(dx, dy), cval=bg_val)
            # ROI pixels missing in the shifted mask are accepted (shifted out of the field or deleted ROIs), so a
            # shift that leaves no ROI pixel would match any reference: it is no evidence for a shifted copy.
            if not np.any(shifted_roi_mask != bg_val):
                continue
            if np.all((shifted_roi_mask == ref_roi_mask) | ((shifted_roi_mask == bg_val) & (ref_roi_mask != bg_val))):
                return 'shifted', (dx, dy)

    return 'different', (0, 0)


def _fit_image(img: np.ndarray, n_artifact: int = 0, highpass_sigma: float = 6.) -> np.ndarray:
    """High-passed, robustly z-scored mean image; light artifact rows are NaN.

    Pixel noise is negligible in mean images of typical recordings (< 0.1 % of the variance of the high-passed image
    even for 40 frames), so fits of short and long recordings are comparable without noise correction.
    """
    from scipy.ndimage import gaussian_filter
    img = np.asarray(img, dtype=float)
    hp = _robust_z(img - gaussian_filter(img, highpass_sigma, mode='nearest'), n_artifact=n_artifact)
    hp[:n_artifact] = np.nan
    return hp


def _roi_and_ring_indices(roi_mask: np.ndarray, ring_px: int = 2) -> list:
    """Flat pixel indices of each ROI (Igor format) and of the ring of background pixels around it."""
    from scipy.ndimage import binary_dilation
    occupied = roi_mask < 0
    out = []
    for roi_id in np.unique(roi_mask[occupied]):
        inner = roi_mask == roi_id
        ring = binary_dilation(inner, iterations=ring_px) & ~occupied
        if ring.sum() > 3:
            out.append((np.flatnonzero(inner), np.flatnonzero(ring)))
    return out


def _offset_image(img: np.ndarray, offset: tuple) -> np.ndarray:
    """``out[p] = img[p - offset]`` with NaN outside: scoring a mask on ``out`` equals scoring the mask shifted by
    ``offset`` (``shift_array(mask, offset)``) on ``img``, inverted."""
    dx, dy = int(offset[0]), int(offset[1])
    out = np.full_like(img, np.nan)
    nx, ny = img.shape
    out[max(dx, 0):nx + min(dx, 0), max(dy, 0):ny + min(dy, 0)] = \
        img[max(-dx, 0):nx + min(-dx, 0), max(-dy, 0):ny + min(-dy, 0)]
    return out


def _fit_score(indices: list, fit_img: np.ndarray) -> float:
    flat = fit_img.ravel()
    vals = []
    for inner, ring in indices:
        vi, vr = flat[inner], flat[ring]
        if np.mean(np.isfinite(vi)) < 0.5 or np.mean(np.isfinite(vr)) < 0.5:
            continue
        vals.append(np.nanmean(vi) - np.nanmean(vr))
    return float(np.median(vals)) if len(vals) > 0 else np.nan


def mask_fit_score(roi_mask: np.ndarray, img: np.ndarray, n_artifact: int = 0, ring_px: int = 2,
                   highpass_sigma: float = 6.) -> float:
    """How well an ROI mask (Igor format) fits a mean image.

    Median over ROIs of the mean of the high-passed, robustly z-scored image inside the ROI minus the mean in a ring
    of ``ring_px`` background pixels around it. ROIs drawn on cell bodies give positive values; a mask that is
    misaligned or belongs to a different image gives values close to zero.
    """
    assert_igor_format(roi_mask)
    return _fit_score(_roi_and_ring_indices(roi_mask, ring_px=ring_px),
                      _fit_image(img, n_artifact=n_artifact, highpass_sigma=highpass_sigma))


def best_mask_offset(roi_mask: np.ndarray, img: np.ndarray, max_offset: int = 2, n_artifact: int = 0,
                     min_gain: float = 0.1, ring_px: int = 2, highpass_sigma: float = 6.) -> dict:
    """Integer offset that aligns an ROI mask (Igor format) to a mean image.

    All offsets within ``max_offset`` px are scored with ``mask_fit_score``. The best one is only accepted if it
    improves the score by more than ``min_gain`` (relative to the score without offset), so that noise alone does
    not shift a mask. Apply it with ``shift_array(roi_mask, offset, cval=1)``.

    Returns:
        dict with ``offset`` (accepted offset), ``score`` (score at the accepted offset), ``score0`` (score without
        offset), and ``best_offset`` / ``best_score`` (best offset before the ``min_gain`` check).
    """
    assert_igor_format(roi_mask)
    indices = _roi_and_ring_indices(roi_mask, ring_px=ring_px)
    fit_img = _fit_image(img, n_artifact=n_artifact, highpass_sigma=highpass_sigma)
    scores = {}
    for dx in range(-max_offset, max_offset + 1):
        for dy in range(-max_offset, max_offset + 1):
            # Shifting the mask by (dx, dy) is equivalent to shifting the image by (-dx, -dy)
            scores[(dx, dy)] = _fit_score(indices, _offset_image(fit_img, (-dx, -dy)))
    score0 = scores[(0, 0)]
    finite = {k: v for k, v in scores.items() if np.isfinite(v)}
    if len(finite) == 0:
        return dict(offset=(0, 0), score=score0, score0=score0, best_offset=(0, 0), best_score=score0)
    best_offset = max(finite, key=lambda k: (finite[k], -abs(k[0]) - abs(k[1])))
    best_score = finite[best_offset]
    accept = best_offset != (0, 0) and (not np.isfinite(score0) or best_score > score0 + min_gain * abs(score0))
    offset = best_offset if accept else (0, 0)
    return dict(offset=offset, score=scores[offset], score0=score0, best_offset=best_offset, best_score=best_score)


def select_field_roi_mask(roi_masks: list, images: list, preferred_idx: int = 0, has_stack_ave: list | None = None,
                          n_artifact: int = 0, max_offset: int = 2, max_copy_shift: int = 5, tol: float = 0.05,
                          min_gain: float = 0.1) -> dict:
    """Choose the presentation an ROI mask was drawn on, and align the mask to its mean image.

    In Igor, the ROI mask is drawn on one presentation of a field and copied (possibly with an integer shift) to the
    other presentations. Which presentation it was drawn on is not stored. Here every presentation whose mask is a
    copy of the preferred mask (``compare_roi_masks``: same or shifted) is a candidate. Its own mask is aligned to its
    own mean image (``best_mask_offset``), and the candidate with the best fit is chosen. Candidates within ``tol``
    (relative) of the best fit count as equally good; among those, a presentation with a ``Stack_ave`` (written by
    Igor's ROI drawing) is preferred, then the preferred presentation (``mask_alias`` order), then the best fit.

    Args:
        roi_masks: ROI mask (Igor format) of each presentation.
        images: Mean image of the ROI channel of each presentation (same shape as the masks).
        preferred_idx: Index of the presentation preferred by ``mask_alias``.
        has_stack_ave: Whether each presentation file contains a ``Stack_ave``.
        n_artifact: Number of light artifact rows.
        max_offset: Maximum offset [px] for aligning the mask to the chosen presentation.
        max_copy_shift: Maximum shift for detecting copied masks, see ``compare_roi_masks``.
        tol: Relative tolerance for treating fits as equal.
        min_gain: See ``best_mask_offset``.

    Returns:
        dict with ``idx`` (chosen presentation), ``roi_mask`` (its mask, aligned), ``offset`` (alignment offset
        applied with ``shift_array(roi_masks[idx], offset, cval=1)``), ``score`` (fit of the aligned mask),
        ``selection`` ('fit', or 'alias' if no candidate fits, i.e. no positive score), ``scores`` (best fit per
        presentation, NaN for non-candidates) and ``n_different`` (presentations with a different, not copied mask).
    """
    n = len(roi_masks)
    if len(images) != n:
        raise ValueError(f'Got {n} ROI masks but {len(images)} images.')
    has_stack_ave = [False] * n if has_stack_ave is None else list(has_stack_ave)

    ref = roi_masks[preferred_idx]
    is_copy = [i == preferred_idx or compare_roi_masks(m, ref, max_shift=max_copy_shift)[0] != 'different'
               for i, m in enumerate(roi_masks)]

    fits = [best_mask_offset(m, img, max_offset=max_offset, n_artifact=n_artifact, min_gain=min_gain)
            if c else None for m, img, c in zip(roi_masks, images, is_copy)]
    scores = np.array([f['score'] if f is not None else np.nan for f in fits], dtype=float)

    finite = np.isfinite(scores)
    if not np.any(finite) or np.nanmax(scores) <= 0:
        idx, selection = preferred_idx, 'alias'
    else:
        best = np.nanmax(scores)
        close = [i for i in range(n) if finite[i] and scores[i] >= best - tol * abs(best)]
        idx = max(close, key=lambda i: (has_stack_ave[i], i == preferred_idx, scores[i]))
        selection = 'fit'

    fit = fits[idx]
    offset = tuple(int(v) for v in fit['offset'])
    roi_mask = roi_masks[idx] if offset == (0, 0) else shift_array(roi_masks[idx], offset, cval=1)
    return dict(idx=int(idx), roi_mask=roi_mask, offset=offset, score=float(fit['score']), selection=selection,
                scores=scores, n_different=int(n - np.sum(is_copy)))
