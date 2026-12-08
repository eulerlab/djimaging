import os.path
import warnings
from collections import deque
from datetime import datetime
from typing import Callable, Optional, Dict

import numpy as np
from IPython.display import clear_output
from matplotlib import pyplot as plt
from matplotlib.colors import rgb2hex, hex2color

from djimaging.autorois.autoshift_utils import compute_corr_map, compute_corr_map_match_indexes, extract_best_shift
from djimaging.utils import image_utils, mask_utils, math_utils

_widgets_import_error = None
try:
    from ipywidgets import HTML, Dropdown, FloatSlider, Button, HBox, VBox, Checkbox, IntSlider, BoundedIntText, \
        IntProgress, FloatProgress, Layout, Output
except ImportError as exc:
    _widgets_import_error = exc

_canvas_import_error = None
try:
    from ipycanvas import MultiCanvas, hold_canvas
except ImportError as exc:
    _canvas_import_error = exc


def _resolve_stacks(ch0_stacks, ch1_stacks, stacks) -> Dict[str, list]:
    """Get the stacks as dict (channel name -> list of stacks, one per presentation).

    Either pass `stacks`, or the legacy `ch0_stacks` and `ch1_stacks`, which are named 'ch0' and 'ch1'.
    """
    if stacks is not None:
        if ch0_stacks is not None or ch1_stacks is not None:
            raise ValueError('Pass either stacks or ch0_stacks/ch1_stacks, not both')
        stacks = {str(name): list(ch_stacks) for name, ch_stacks in stacks.items()}
    else:
        if ch0_stacks is None:
            raise ValueError('Either stacks or ch0_stacks must be provided')
        stacks = {'ch0': list(ch0_stacks)}
        if ch1_stacks is not None:
            stacks['ch1'] = list(ch1_stacks)

    if len(stacks) == 0:
        raise ValueError('No stacks provided')
    return stacks


class RoiCanvas:

    def __init__(
            self,
            ch0_stacks=None,
            ch1_stacks=None,
            pres_names=None,
            bg_dict=None,
            shifts=None,
            initial_roi_mask=None,
            main_stim_idx: int = 0,
            n_artifact: int = 0,
            upscale: int = 5,  # If negative, will downscale by this factor
            autorois_models: Optional[Dict] = None,
            output_files=None,
            pixel_size_um=(1., 1.),
            stacks: Optional[Dict[str, list]] = None,
            primary_channel: Optional[str] = None,
            allow_shifts: bool = True,
            view_masks: Optional[list] = None,
    ):
        """ROI canvas to draw ROIs

        Parameters
        ----------
        ch0_stacks, ch1_stacks : list of np.ndarray, optional
            Stacks (x, y, t) of the first and second channel, one per presentation. Shortcut for
            ``stacks={'ch0': ch0_stacks, 'ch1': ch1_stacks}``.
        stacks : dict, optional
            Channel name -> list of stacks (x, y, t), one per presentation. Any number of channels.
            All channels are available as background.
        primary_channel : str, optional
            Name of the channel that is the target of ROI detection: it is used by the cc tool, the diagnostics,
            auto shift and as the first input of the AutoROIs models. Defaults to the first channel.
            The first other channel is passed as second input to the AutoROIs models. Multi-color AutoROIs are
            not supported.
        allow_shifts : bool, optional
            If False, the presentations have no shifts relative to the main presentation (``main_stim_idx``) and
            all presentations get the same mask when saved. Used in motion mode, where the mask is drawn on the main
            presentation and the presentation masks are computed by the motion tables (``MotionRoiMask``).
            The other presentations are then view only, see ``get_displayed_roi_masks``.
        view_masks : list, optional
            Only with ``allow_shifts=False``: one ROI mask (python format) or None per presentation, shown on the other
            presentations (view only) as long as the mask was not edited, e.g. the presentation masks of
            ``MotionRoiMask``. Presentations without one show a preview (mask moved by the auto shift).
        """
        self.stacks = _resolve_stacks(ch0_stacks, ch1_stacks, stacks)
        self.ch_names = list(self.stacks)

        if primary_channel is None:
            primary_channel = self.ch_names[0]
        if primary_channel not in self.stacks:
            raise ValueError(f'primary_channel={primary_channel!r} not in channels {self.ch_names}')
        self.primary_channel = primary_channel

        n_stacks = len(self.stacks[self.primary_channel])
        shape_xy = self.stacks[self.primary_channel][0].shape[:2]
        for ch_name, ch_stacks in self.stacks.items():
            if len(ch_stacks) != n_stacks:
                raise ValueError(f'Incompatible number of stacks in channel {ch_name}')
            if any(stack.shape[:2] != shape_xy for stack in ch_stacks):
                raise ValueError('Incompatible shapes between stacks')

        if initial_roi_mask is not None and initial_roi_mask.shape != shape_xy:
            raise ValueError('Incompatible shapes between stacks and provided roi_mask')

        self.other_bgs_dict = bg_dict if bg_dict is not None else dict()

        if shifts is None:
            shifts = np.array([np.array([0, 0], dtype=int) for _ in range(n_stacks)])
        self.shifts = np.asarray(shifts)

        if self.shifts.shape[0] != n_stacks:
            raise ValueError('Incompatible shapes between shifts and stacks')
        self.allow_shifts = allow_shifts
        if not allow_shifts and np.any(self.shifts != 0):
            raise ValueError('allow_shifts=False requires zero shifts')
        if not 0 <= main_stim_idx < n_stacks:
            raise ValueError(f'main_stim_idx={main_stim_idx} out of range for {n_stacks} presentations')
        if view_masks is not None:
            if allow_shifts:
                raise ValueError('view_masks are only used with allow_shifts=False')
            if len(view_masks) != n_stacks or any(m is not None and m.shape != shape_xy for m in view_masks):
                raise ValueError('view_masks needs one mask (or None) of the stack shape per presentation')
        self._preview_shifts = dict()  # presentation index -> auto shift, for the preview of view-only presentations
        self._view_source = None

        if pres_names is None:
            pres_names = [f"stim{i + 1}" for i in range(n_stacks)]
        self.pres_names = pres_names
        self.main_stim_idx = main_stim_idx
        self.output_files = output_files

        self.n_artifact = n_artifact
        self.nx = shape_xy[0]
        self.ny = shape_xy[1]

        self.upscale = upscale
        self.rescale = self.upscale if self.upscale > 0 else 1 / abs(self.upscale)
        self.npx = int(self.nx * self.rescale)
        self.npy = int(self.ny * self.rescale)
        self.pixel_size_um = pixel_size_um

        if autorois_models is not None:
            self.autorois_models = autorois_models
        else:
            self.autorois_models = {'none': None}

        colors = [rgb2hex(rgba[:3]) for rgba in plt.get_cmap('jet')(np.linspace(0, 1, 300))]
        np.random.seed(42)
        np.random.shuffle(colors)
        self.colors = colors

        # Arrays
        self.bg_img = np.zeros((self.nx, self.ny, 4), dtype=int)

        self.current_mask = np.zeros((self.nx, self.ny), dtype=bool)
        self.current_delete_mask = np.zeros((self.nx, self.ny), dtype=bool)
        self.current_mask_img = np.zeros((self.nx, self.ny, 4), dtype=int)

        self.roi_masks = np.zeros((self.nx, self.ny), dtype=int)
        self.roi_masks_backup = self.roi_masks.copy()
        self.roi_mask_img = np.zeros((self.nx, self.ny, 4), dtype=int)

        # Selection: start on the main presentation, the one the mask belongs to
        self._selected_stim_idx = main_stim_idx
        self._selected_bg = f'stack: {self.primary_channel}[mean]'
        self._selected_cmap = 'gray'
        self._selected_gamma = 0.33
        self._selected_roi = 1
        self._selected_view = 'highlight'
        self._selected_tool = 'draw' if initial_roi_mask is None else 'select'
        self._selected_size = 1
        self._selected_thresh = 0.3

        self.alpha_bg = 200. / 255
        self.alpha_hl = 150. / 255
        self.alpha_ft = 50. / 255

        self.backgrounds = self.compute_backgrounds()
        self.output_file = self.output_files[self._selected_stim_idx]

        self.ref_corr_map = None

        # Initialize roi_mask
        if initial_roi_mask is not None:
            self._initial_roi_mask = initial_roi_mask.copy()
            self.init_roi_mask(self._initial_roi_mask)
        else:
            self._initial_roi_mask = None
        self._roi_masks_at_init = self.roi_masks.copy()
        self.view_masks = None if view_masks is None else [
            None if m is None else self._to_canvas_labels(m) for m in view_masks]

        self.clean_min_size = 3
        self.clean_connectivity = 2

    def __repr__(self):
        return f"RoiCanvas({self.nx}x{self.ny})"

    @property
    def secondary_channel(self) -> Optional[str]:
        """First channel that is not the primary channel, passed as second input to AutoROIs models."""
        others = [ch_name for ch_name in self.ch_names if ch_name != self.primary_channel]
        return others[0] if len(others) > 0 else None

    @property
    def ch0_stacks(self):
        """Stacks of the primary channel, the target of ROI detection."""
        return self.stacks[self.primary_channel]

    @property
    def ch1_stacks(self):
        """Stacks of the secondary channel, or None for single-channel data."""
        return self.stacks[self.secondary_channel] if self.secondary_channel is not None else None

    def set_primary_channel(self, ch_name):
        """Set the target channel for ROI detection."""
        if ch_name not in self.stacks:
            raise ValueError(f'Unknown channel {ch_name!r}, choose from {self.ch_names}')
        self.primary_channel = ch_name
        self.ref_corr_map = None  # Computed from the primary channel
        self._preview_shifts = dict()

    @property
    def is_view_only(self) -> bool:
        """Without shifts (motion mode), only the main presentation can be edited."""
        return not self.allow_shifts and self._selected_stim_idx != self.main_stim_idx

    def _to_canvas_labels(self, mask):
        """Relabel a mask with the labels of the initial mask (as given) to the labels of the canvas, which relabels
        the initial mask (``init_roi_mask``), so that a ROI has the same color in all presentations."""
        mask = np.asarray(mask).astype(int)
        if self._initial_roi_mask is None:
            return mask
        out = np.zeros_like(mask)
        for label in np.unique(mask[mask > 0]):
            canvas_labels = self._roi_masks_at_init[(self._initial_roi_mask == label) & (self._roi_masks_at_init > 0)]
            if canvas_labels.size > 0:
                out[mask == label] = np.bincount(canvas_labels).argmax()
        return out

    def get_displayed_roi_masks(self):
        """ROI masks shown for the selected presentation.

        Editable presentations show the mask itself. View-only presentations (``allow_shifts=False``) show their
        ``view_masks`` entry (e.g. the presentation mask of MotionRoiMask) if there is one and the mask was not edited,
        else a preview: the mask moved by the auto shift of the presentation relative to the main presentation.
        The source is stored in ``_view_source``.
        """
        if not self.is_view_only:
            self._view_source = None
            return self.roi_masks
        idx = self._selected_stim_idx
        if self.view_masks is not None and self.view_masks[idx] is not None \
                and np.array_equal(self.roi_masks, self._roi_masks_at_init):
            self._view_source = 'MotionRoiMask'
            return self.view_masks[idx]
        if idx not in self._preview_shifts:
            self._preview_shifts[idx] = self.compute_autoshift(shift_max=getattr(self, 'max_shift', 5))
        dx, dy = self._preview_shifts[idx]
        self._view_source = f'preview (global shift {dx}, {dy})'
        # Same convention as the files: the mask in raw coordinates of a presentation with shift (dx, dy)
        return mask_utils.shift_array(img=self.roi_masks.copy(), shift=(-dx, -dy), cval=0)

    def compute_bg(self, stack, shift, proj_fun):
        background = proj_fun(stack, axis=2).astype(np.float32)
        background = mask_utils.shift_array(background, shift, n_artifact=self.n_artifact, cval=np.nan)
        return background

    def compute_backgrounds(self):
        stim_idx = self._selected_stim_idx
        shift = self.shifts[stim_idx]

        backgrounds = dict()
        for ch_name, ch_stacks in self.stacks.items():
            backgrounds[f'stack: {ch_name}[mean]'] = self.compute_bg(ch_stacks[stim_idx], shift, proj_fun=np.mean)
            backgrounds[f'stack: {ch_name}[std]'] = self.compute_bg(ch_stacks[stim_idx], shift, proj_fun=np.std)
        backgrounds['other: none'] = np.full((self.nx, self.ny), 255)

        if self.other_bgs_dict is not None:
            for key, bg in self.other_bgs_dict.items():
                backgrounds[f"other: {key}"] = bg

        return backgrounds

    def update_backgrounds(self):
        self.backgrounds = self.compute_backgrounds()

    def reset_current_mask(self):
        """Set current mask and the respective image to zero"""
        self.current_mask[:] = False
        self.current_mask_img[:] = 0

    def reset_current_delete_mask(self):
        """Set current delete mask to zero"""
        self.current_delete_mask[:] = False

    def reset_roi_masks(self):
        """Set all masks and the respective image to zero"""
        self.roi_masks[:] = 0
        self.roi_mask_img[:] = 0

    def init_roi_mask(self, roi_mask):
        self.reset_roi_masks()
        for roi_idx in np.unique(roi_mask[roi_mask > 0]):
            self._selected_roi = roi_idx
            self.reset_current_mask()
            self.add_to_current_mask(np.asarray(roi_mask == roi_idx))
            self.add_current_mask_to_roi_masks()

        self.set_roi_masks(roi_masks=mask_utils.relabel_mask(self.roi_masks, connectivity=2))

    def set_roi_masks(self, roi_masks):
        if np.any(roi_masks != self.roi_masks):
            self.update_roi_masks_backup()
            self.roi_masks = roi_masks

    def update_roi_masks_backup(self):
        self.roi_masks_backup = self.roi_masks.copy()

    def restore_roi_masks_backup(self):
        self.roi_masks = self.roi_masks_backup.copy()

    def add_to_current_mask(self, mask):
        """Add a mask to the current mask"""
        self.current_mask |= mask.astype(bool)

    def add_to_current_mask_at_loc(self, mask, ix, iy):
        """Add a potentially smaller mask to the current mask at location ix, iy"""
        w, h = mask.shape
        i_l = ix - w // 2
        i_r = ix + w // 2 + 1
        i_b = iy - h // 2
        i_t = iy + h // 2 + 1

        if i_l > 0 and i_r < self.nx and i_b > 0 and i_t < self.ny:
            self.current_mask[i_l:i_r, i_b:i_t] |= mask.astype(bool)
        else:
            # Edge cases
            rm_l = abs(min(0, i_l))
            rm_r = abs(min(0, self.nx - i_r))
            rm_b = abs(min(0, i_b))
            rm_t = abs(min(0, self.ny - i_t))

            self.current_mask[i_l + rm_l:i_r - rm_r, i_b + rm_b:i_t - rm_t] |= (
                mask[rm_l:mask.shape[0] - rm_r, rm_b:mask.shape[1] - rm_t].astype(bool))

    def add_to_current_delete_mask(self, mask):
        """Add a mask to the current delete mask"""
        self.current_delete_mask |= mask.astype(bool)

    def add_to_current_delete_mask_at_loc(self, mask, ix, iy):
        """Add a potentially smaller mask to the current delete mask at location ix, iy"""
        w, h = mask.shape
        i_l = ix - w // 2
        i_r = ix + w // 2 + 1
        i_b = iy - h // 2
        i_t = iy + h // 2 + 1

        if i_l > 0 and i_r < self.nx and i_b > 0 and i_t < self.ny:
            self.current_delete_mask[i_l:i_r, i_b:i_t] |= mask.astype(bool)
        else:
            rm_l = abs(min(0, i_l))
            rm_r = abs(min(0, self.nx - i_r))
            rm_b = abs(min(0, i_b))
            rm_t = abs(min(0, self.ny - i_t))
            self.current_delete_mask[i_l + rm_l:i_r - rm_r, i_b + rm_b:i_t - rm_t] |= (
                mask[rm_l:mask.shape[0] - rm_r, rm_b:mask.shape[1] - rm_t].astype(bool))

    def load_current_mask(self):
        """Load current mask from all masks"""
        self.reset_current_mask()
        self.current_mask[self.roi_masks == self._selected_roi] = self.roi_masks[self.roi_masks == self._selected_roi]

    def _get_roi_rgb255(self, roi):
        """Get color for ROI"""
        return (255 * np.array(hex2color(self.colors[roi % len(self.colors)]))).astype(int)

    def _get_roi_alpha255(self, roi):
        """Get alpha for ROI"""
        if self._selected_view == 'all' or (
                self._selected_view in ['highlight', 'selected'] and roi == self._selected_roi):
            return int(self.alpha_hl * 255)
        elif self._selected_view == 'selected' and roi != self._selected_roi:
            return 0
        else:
            return int(self.alpha_ft * 255)

    def _get_roi_rgba255(self, roi):
        """Get color and alpha for ROI"""
        rgb = self._get_roi_rgb255(roi)
        a = self._get_roi_alpha255(roi)
        return np.append(rgb, a)

    def update_current_mask_img(self):
        """Update current mask image based on current mask"""
        self.current_mask_img[:] = 0
        if self._selected_view == 'none':
            return

        ys, xs = np.where(self.current_mask)
        self.current_mask_img[ys, xs, :] = self._get_roi_rgba255(self._selected_roi)

        r_xs, r_ys = np.where(self.current_delete_mask)
        self.current_mask_img[r_xs, r_ys, :] = np.array([0, 0, 0, 255])

    def update_bg_img(self):
        bg = self.backgrounds[self._selected_bg]
        self.bg_img = image_utils.color_image(
            bg, cmap=self._selected_cmap, gamma=self._selected_gamma, alpha=int(self.alpha_bg * 255))

    def erase_from_masks(self, x, y, mask):
        """Remove pixels from current mask and all masks"""
        roi_masks = self.roi_masks.copy()
        roi_masks[mask] = 0
        self.set_roi_masks(roi_masks)

    def add_current_mask_to_roi_masks(self):
        """Add the current mask to all masks and reset current mask"""
        roi_masks = self.roi_masks.copy()
        roi_masks[self.current_mask] = self._selected_roi
        self.set_roi_masks(roi_masks)
        self.reset_current_mask()

    def remove_current_delete_mask_from_roi_masks(self):
        """Remove the current delete mask from all masks and reset current delete mask"""
        self.current_mask[self.current_delete_mask] = False

        roi_masks = self.roi_masks.copy()
        roi_masks[self.current_delete_mask] = 0

        self.set_roi_masks(roi_masks)
        self.reset_current_delete_mask()

    def get_selected_stack(self):
        """Get selected stack"""
        return self.ch0_stacks[self._selected_stim_idx]

    def get_ref_stack(self):
        """Get reference stack"""
        return self.ch0_stacks[self.main_stim_idx]

    def compute_autoshift(self, shift_max=5, fun_progress=None):
        self.ref_corr_map = self.ref_corr_map if self.ref_corr_map is not None \
            else compute_corr_map(self.get_ref_stack())
        corr_map = compute_corr_map(self.get_selected_stack())
        match_indexes = compute_corr_map_match_indexes(
            corr_map, self.ref_corr_map, shift_max=shift_max, fun_progress=fun_progress)
        shift_x, shift_y = extract_best_shift(match_indexes)
        return -shift_x, -shift_y  # Flip sign to get from field to roi mask shift

    def update_roi_mask_img(self):
        """Update ROI masks image"""
        self.roi_mask_img[:] = 0

        if self._selected_view == 'none':
            return

        roi_masks = self.get_displayed_roi_masks()
        unique_rois = np.unique(roi_masks)[1:]  # skip background label 0
        if unique_rois.size == 0:
            return

        # Build a per-label RGBA lookup table; index 0 = background (stays 0)
        max_label = int(roi_masks.max())
        lut = np.zeros((max_label + 1, 4), dtype=int)
        for roi in unique_rois:
            lut[roi] = self._get_roi_rgba255(roi)

        # Single vectorized index: no per-label np.where needed
        self.roi_mask_img[:] = lut[roi_masks]

    def print_state(self):
        print('bg'.ljust(15), self._selected_bg)
        print('roi'.ljust(15), self._selected_roi)
        print('view'.ljust(15), self._selected_view)
        print('tool'.ljust(15), self._selected_tool)
        print('size'.ljust(15), self._selected_size)
        print('cc'.ljust(15), self._selected_thresh)

    def plot_layers(self):
        """Plot all data layers. For debugging mostly."""
        fig, axs = plt.subplots(4, 1, figsize=(8, 8))

        axs[0].set_title('current_mask')
        _current_mask = self.current_mask.copy().astype(float)
        _current_mask[_current_mask == 0] = np.nan
        im = axs[0].imshow(_current_mask, vmin=-0.5, vmax=9.5, cmap='tab10', interpolation='none')
        plt.colorbar(im, ax=axs[0])

        axs[1].set_title('current_mask_img')
        axs[1].imshow(self.current_mask_img)

        axs[2].set_title('roi_masks')
        _roi_masks = self.roi_masks.copy().astype(float)
        _roi_masks[_roi_masks == 0] = np.nan
        im = axs[2].imshow(_roi_masks, vmin=-0.5, vmax=9.5, cmap='tab10', interpolation='none')
        plt.colorbar(im, ax=axs[2])

        axs[3].set_title('roi_mask_img')
        axs[3].imshow(self.roi_mask_img, interpolation='none')

        plt.tight_layout()
        plt.show()


class InteractiveRoiCanvas(RoiCanvas):

    def __init__(
            self,
            ch0_stacks=None,
            ch1_stacks=None,
            pres_names=None,
            bg_dict=None,
            main_stim_idx=0,
            initial_roi_mask=None,
            shifts=None,
            n_artifact=0,
            upscale=4,
            canvas_width=50,
            autorois_models: Optional[Dict] = None,
            output_files=None,
            pixel_size_um=(1., 1.),
            max_shift=5,
            show_diagnostics=False,
            swap_channels=False,
            stacks: Optional[Dict[str, list]] = None,
            primary_channel: Optional[str] = None,
            deploy_callback: Optional[Callable[[], object]] = None,
            allow_shifts: bool = True,
            view_masks: Optional[list] = None,
    ):
        """Interactive ROI canvas, see `RoiCanvas` for the stacks and the primary (target) channel.

        The primary channel can be changed in the GUI. `swap_channels=True` is a shortcut for choosing the
        second channel as primary channel.

        If `deploy_callback` is given, the GUI has a 'Deploy to database' button (enabled in the dangerzone). It
        first saves the masks of all presentations to `output_files` and then calls `deploy_callback()`, which is
        expected to replace the database entry with the saved masks, see `RoiMaskTemplate.deploy_roi_mask`.

        With `allow_shifts=False` (motion mode) the shift widgets and auto shift are disabled: the mask is drawn and
        edited on the main presentation (`main_stim_idx`) only, and only its mask is saved ('Save all to file' writes
        `output_files[main_stim_idx]`). The other presentations are view only and show `view_masks` or a preview,
        see `RoiCanvas.get_displayed_roi_masks`.
        """
        if _widgets_import_error is not None:
            raise ImportError('InteractiveRoiCanvas requires ipywidgets; install djimaging[autorois].') \
                from _widgets_import_error
        if _canvas_import_error is not None:
            raise ImportError('InteractiveRoiCanvas requires ipycanvas; install djimaging[autorois].') \
                from _canvas_import_error

        stacks = _resolve_stacks(ch0_stacks, ch1_stacks, stacks)
        if swap_channels and primary_channel is None:
            if len(stacks) < 2:
                raise ValueError('swap_channels requires at least two channels')
            primary_channel = list(stacks)[1]

        super().__init__(stacks=stacks, primary_channel=primary_channel,
                         pres_names=pres_names, bg_dict=bg_dict, n_artifact=n_artifact,
                         initial_roi_mask=initial_roi_mask, shifts=shifts, main_stim_idx=main_stim_idx,
                         upscale=upscale, autorois_models=autorois_models,
                         output_files=output_files, pixel_size_um=pixel_size_um, allow_shifts=allow_shifts,
                         view_masks=view_masks)
        self.debug_mode = False
        self.deploy_callback = deploy_callback
        # Parameters of mask_utils.shrink_rois_to_fit: sensitive for 'Shrink ROI' (one ROI picked as suspicious),
        # strict defaults for 'Shrink all ROIs'
        self.shrink_roi_kws = dict(mask_utils.SHRINK_SENSITIVE)
        self.shrink_all_kws = dict()

        # Pause all drawing
        self.draw_updates = False

        # Save size
        self.max_shift = max_shift
        self.canvas_width = canvas_width

        # Create output widget
        self.log_messages = deque(maxlen=26)
        self.log_counter = 0
        self.log_widget = Output()

        # Create menu elements
        self.current_traces = np.array([])
        self.current_cc = np.array([])
        self.widget_progress = self.create_widget_progress()

        self.show_diagnostics = show_diagnostics
        self.widget_show_diagnostics = self.create_widget_show_diagnostics(self.show_diagnostics)
        self.widget_diagnostics = self.create_widget_diagnostics()
        self.diagnostics_fig = None

        self.widget_pause_draw = self.create_widget_pause_draw()

        self.widget_primary_channel = self.create_widget_primary_channel()
        self.widget_bg = self.create_widget_bg()
        self.widget_cmap = self.create_widget_cmap()

        self.widget_roi = self.create_widget_roi()
        self.widget_roi_next = self.create_widget_roi_next()
        self.widget_roi_prev = self.create_widget_roi_prev()

        self.widget_view = self.create_widget_view()
        self.widget_alpha_bg = self.create_widget_alpha_bg()
        self.widget_alpha_hl = self.create_widget_alpha_hl()
        self.widget_alpha_ft = self.create_widget_alpha_ft()

        self.widget_gamma = self.create_widget_gamma()
        self.widget_tool = self.create_widget_tool()
        self.widget_size = self.create_widget_size()
        self.widget_thresh = self.create_widget_thresh()
        self.widget_shift_dx = self.create_widget_shift(axis='x')
        self.widget_shift_dy = self.create_widget_shift(axis='y')
        self.widget_auto_shift = self.create_widget_auto_shift()

        self.widget_sel_stim = self.create_widget_sel_stim()
        self.widget_stim_next = self.create_widget_stim_next()
        self.widget_stim_prev = self.create_widget_stim_prev()

        self.widget_sel_autorois = self.create_widget_sel_autorois()
        self.widget_exec_autorois = self.create_widget_exec_autorois()
        self.widget_exec_autorois_all_stacks = self.create_widget_exec_autorois_all_stacks()
        self.widget_exec_autorois_missing = self.create_widget_exec_autorois_missing()

        self.widget_save_and_new = self.create_widget_save_and_new()
        self.widget_undo = self.create_widget_undo()

        self.widget_save = self.create_widget_save()
        self.widget_info = self.create_widget_info()
        self.widget_clean = self.create_widget_clean()
        self.widget_shrink_roi = self.create_widget_shrink_roi()
        self.widget_shrink_all = self.create_widget_shrink_all()
        self.widget_kill_roi = self.create_widget_kill_roi()
        self.widget_kill_all = self.create_widget_kill_all()
        self.widget_reset_all = self.create_widget_reset_all()
        self.widget_save_to_file = self.create_widget_save_to_file()
        self.widget_save_all_to_file = self.create_widget_save_all_to_file()
        self.widget_deploy = self.create_widget_deploy()
        self.widget_save_info = self.create_widget_save_info()

        self.widget_read_only = self.create_widget_read_only()
        self.widget_dangerzone = self.create_widget_dangerzone()

        # Create canvas
        self.img = self.create_widget_canvas()

        self.canvas_k = self.img[0]
        self.canvas_k.fill_rect(x=0, y=0, width=self.npx, height=self.npy)
        self.canvas_bg = self.img[1]
        self.canvas_masks = self.img[2]
        self.canvas = self.img[3]

        self.drawing = False
        self.last_mouse_pos_xy = (-1, -1)
        self.brush_mask = compute_brush_mask(self._selected_size)

        self.canvas.on_mouse_down(self.on_mouse_down)
        self.canvas.on_mouse_move(self.on_mouse_move)
        self.canvas.on_mouse_up(self.on_mouse_up)
        self.last_update_time = datetime.now()

        if self._initial_roi_mask is not None:
            self.set_read_only(True)

        self.update_all()

        self.draw_updates = True
        self.draw_all(update=True)

    def log(self, message):
        if not self.debug_mode:
            return

        self.log_counter += 1
        self.log_messages.appendleft(f"{self.log_counter}: {message}")
        with self.log_widget:
            self.log_widget.clear_output(wait=True)
            for msg in self.log_messages:
                print(msg)

    def create_widget_canvas(self):
        widget = MultiCanvas(n_canvases=4, width=self.npx, height=self.npy)
        widget.layout.width = '100%'
        widget.layout.height = 'auto'
        widget.sync_image_data = True
        return widget

    def start_gui(self):
        w_outputs = VBox((self.img, self.widget_info), layout=Layout(width=f'{self.canvas_width}%'))

        w_tools = VBox((
            HBox((self.widget_read_only, self.widget_dangerzone,)),
            HBox((self.widget_exec_autorois, self.widget_exec_autorois_missing,
                  self.widget_exec_autorois_all_stacks, self.widget_sel_autorois)),
            HBox((self.widget_stim_prev, self.widget_stim_next, self.widget_sel_stim)),
            HBox((self.widget_roi_prev, self.widget_roi_next, self.widget_roi)),
            HBox((self.widget_save_and_new, self.widget_save, self.widget_undo, self.widget_kill_roi,
                  self.widget_shrink_roi)),
            HBox((self.widget_tool, self.widget_size, self.widget_thresh)),
            HBox((self.widget_view, self.widget_alpha_bg, self.widget_alpha_hl, self.widget_alpha_ft)),
            HBox((self.widget_primary_channel, self.widget_bg, self.widget_gamma, self.widget_cmap)),
            HBox((self.widget_auto_shift, self.widget_shift_dx, self.widget_shift_dy)),
            self.widget_progress,
        ), layout=Layout(width=f'{100 - self.canvas_width}%'))

        w_other_tools = VBox((
            HBox((self.widget_clean, self.widget_save_all_to_file, self.widget_save_to_file)),
            self.widget_save_info,
            HBox((self.widget_kill_all, self.widget_reset_all, self.widget_shrink_all, self.widget_deploy)),
        ))

        w_main = VBox((HBox((w_outputs, VBox((w_tools, self.log_widget)))),
                       HBox((self.widget_show_diagnostics, self.widget_pause_draw)),
                       self.widget_diagnostics, w_other_tools))

        return w_main

    def set_selected_cmap(self, value):
        self.widget_cmap.value = value
        self._selected_cmap = value
        self.draw_bg()

    def create_widget_cmap(self):
        """Create and return button"""
        options = ['Greys_r', 'bone', 'gray', 'viridis', 'jet', 'plasma', 'inferno', 'magma', 'cividis']
        widget = Dropdown(options=options, value=self._selected_cmap, description='Cmap:', disabled=False)

        def change(value):
            self.set_selected_cmap(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_primary_channel(self, ch_name):
        """Set the target channel for ROI detection (cc tool, diagnostics, auto shift, AutoROIs) and show it."""
        self.log(f'Setting primary channel: {ch_name}')
        super().set_primary_channel(ch_name)

        if self.widget_primary_channel.value != ch_name:
            self.widget_primary_channel.value = ch_name  # Triggers this method again with the widget in sync
            return

        self.update_info()
        self.set_selected_bg(f'stack: {ch_name}[mean]')

    def create_widget_primary_channel(self):
        """Create and return dropdown for the target channel of ROI detection"""
        widget = Dropdown(options=self.ch_names, value=self.primary_channel, description='Target:',
                          disabled=len(self.ch_names) < 2, layout=Layout(width='200px'))

        def change(value):
            self.set_primary_channel(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_bg(self, value):
        self.widget_bg.value = value
        self._selected_bg = value
        self.draw_bg()

    def create_widget_bg(self):
        """Create and return button"""
        options = list(self.backgrounds.keys())
        widget = Dropdown(options=options, value=self._selected_bg, description='BG:', disabled=False)

        def change(value):
            self.set_selected_bg(value['new'])

        widget.observe(change, names='value')
        return widget

    def create_widget_alpha_bg(self):
        widget = FloatSlider(min=0, max=1, step=0.1, value=self.alpha_bg, description='α[BG]:',
                             disabled=False, continuous_update=False, orientation='horizontal', readout=True,
                             readout_format='.2f', layout=Layout(width='250px'))

        def change(value):
            self.set_selected_alpha_bg(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_alpha_bg(self, value):
        self.widget_alpha_bg.value = value
        self.alpha_bg = value
        self.draw_bg(update=True)

    def create_widget_alpha_hl(self):
        widget = FloatSlider(min=0, max=1, step=0.01, value=self.alpha_hl, description='α[HL]:',
                             disabled=False, continuous_update=False, orientation='horizontal', readout=True,
                             readout_format='.2f', layout=Layout(width='250px'))

        def change(value):
            self.set_selected_alpha_hl(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_alpha_hl(self, value):
        self.widget_alpha_hl.value = value
        self.alpha_hl = value
        self.draw_current_mask_img(update=True)

    def create_widget_alpha_ft(self):
        widget = FloatSlider(min=0, max=1, step=0.01, value=self.alpha_ft, description='α[FA]:',
                             disabled=False, continuous_update=False, orientation='horizontal', readout=True,
                             readout_format='.2f', layout=Layout(width='250px'))

        def change(value):
            self.set_selected_alpha_ft(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_alpha_ft(self, value):
        self.widget_alpha_ft.value = value
        self.alpha_ft = value
        self.draw_roi_masks_img(update=True)

    def create_widget_dangerzone(self):
        widget = Checkbox(value=False, description='Dangerzone', disabled=False)

        def change(state):
            self.set_dangerzone(state['new'])

        widget.observe(change, names='value')
        return widget

    def set_dangerzone(self, dangerzone):
        if dangerzone:
            self.set_read_only(False)

        self.widget_dangerzone.value = dangerzone
        self.widget_exec_autorois.disabled = not dangerzone
        self.widget_exec_autorois_all_stacks.disabled = not dangerzone
        self.widget_exec_autorois_missing.disabled = not dangerzone
        self.widget_kill_all.disabled = not dangerzone
        self.widget_reset_all.disabled = not dangerzone
        self.widget_shrink_all.disabled = not dangerzone
        self.widget_deploy.disabled = not dangerzone or self.deploy_callback is None
        self._disable_editing_if_view_only()

    def create_widget_read_only(self):
        widget = Checkbox(value=False, description='Read only', disabled=False)

        def change(state):
            self.set_read_only(state['new'])

        widget.observe(change, names='value')
        return widget

    def set_read_only(self, read_only):
        self.widget_read_only.value = read_only
        self.widget_save.disabled = read_only
        self.widget_save_and_new.disabled = read_only
        self.widget_undo.disabled = read_only
        self.widget_kill_roi.disabled = read_only
        self.widget_tool.disabled = read_only
        self.widget_clean.disabled = read_only
        self.widget_shrink_roi.disabled = read_only

        if read_only:
            self.set_selected_tool('select')
            self.set_dangerzone(False)

        self.update_shift_widget()
        self._disable_editing_if_view_only()

    def _disable_editing_if_view_only(self):
        """Without shifts (motion mode), the presentations other than the main one can not be edited or saved."""
        if self.allow_shifts:
            return
        view_only = self.is_view_only
        self.widget_save_to_file.disabled = view_only
        if not view_only:
            return
        for widget in (self.widget_save, self.widget_save_and_new, self.widget_undo, self.widget_kill_roi,
                       self.widget_tool, self.widget_clean, self.widget_exec_autorois,
                       self.widget_exec_autorois_all_stacks, self.widget_exec_autorois_missing,
                       self.widget_kill_all, self.widget_reset_all, self.widget_shrink_roi, self.widget_shrink_all):
            widget.disabled = True
        if self._selected_tool != 'select':
            self.set_selected_tool('select')

    def set_busy(self):
        self.set_read_only(read_only=True)
        self.widget_read_only.disabled = True
        self.widget_dangerzone.disabled = True

    def set_idle(self):
        self.set_read_only(read_only=False)
        self.widget_read_only.disabled = False
        self.widget_dangerzone.disabled = False

    def create_widget_progress(self):
        widget = FloatProgress(
            value=100,
            min=0,
            max=100,
            description='Progress:',
            bar_style='success',
            orientation='horizontal'
        )
        return widget

    def create_widget_sel_stim(self):
        widget = Dropdown(options=self.pres_names, value=self.pres_names[self._selected_stim_idx],
                          description='File:', disabled=False)

        def change(value):
            self.set_selected_stim(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_stim(self, value):
        self.log(f'Setting stim: {value}')

        self.widget_sel_stim.value = value
        self._selected_stim_idx = self.pres_names.index(value)

        self.update_roi_masks_backup()
        self.output_file = self.output_files[self._selected_stim_idx]
        self.widget_save_info.value = f'{self.output_file}'
        self.update_backgrounds()
        self.update_shift_widget()
        self.update_info()
        self.draw_bg(update=True)

        if not self.allow_shifts:  # Motion mode: other presentations are view only and show another mask
            self.set_dangerzone(self.widget_dangerzone.value)
            self.set_read_only(self.widget_read_only.value)
            self.draw_roi_masks_img(update=True)
            if self.is_view_only:
                self.widget_save_info.value = f'View only, ROI mask: {self._view_source}. Edit on ' \
                                              f'{self.pres_names[self.main_stim_idx]}; saved to {self.output_file}'

    def update_shift_widget(self):
        self.log(f'Updating shift widget')

        if self._selected_stim_idx == self.main_stim_idx or not self.allow_shifts:
            self.widget_shift_dx.disabled = True
            self.widget_shift_dy.disabled = True
            self.widget_auto_shift.disabled = True
        else:
            self.widget_shift_dx.disabled = self.widget_read_only.value
            self.widget_shift_dy.disabled = self.widget_read_only.value
            self.widget_auto_shift.disabled = self.widget_read_only.value

        self.widget_shift_dx.value, self.widget_shift_dy.value = self.shifts[self._selected_stim_idx]

    def create_widget_sel_autorois(self):
        """Create and return button"""
        options = list(self.autorois_models)
        widget = Dropdown(options=options, value=options[0], description='AutoROIs:', disabled=False)

        def change(value):
            new_value = value["new"]
            self.widget_sel_autorois.value = new_value

        widget.observe(change, names='value')
        return widget

    def create_widget_exec_autorois(self):
        widget_exec_autorois = Button(description='AutoROIs', disabled=False, button_style='success')
        widget_exec_autorois.on_click(self.exec_autorois_all)
        return widget_exec_autorois

    def create_widget_exec_autorois_all_stacks(self):
        widget_exec_autorois = Button(description='AR all stacks', disabled=False, button_style='success')
        widget_exec_autorois.on_click(self.exec_autorois_all_stacks)
        return widget_exec_autorois

    def exec_autorois_all(self, button=None):
        self.log(f'Executing autorois for current stacks')
        self._exec_autorois(missing_only=False, all_stimuli=False)

    def exec_autorois_all_stacks(self, button=None):
        self.log(f'Executing autorois for all stacks')
        self._exec_autorois(missing_only=False, all_stimuli=True)

    def _exec_autorois(self, missing_only=False, all_stimuli=False):
        self.log(f'Executing autorois with {missing_only=}, {all_stimuli=}')
        current_model = self.widget_sel_autorois.value
        model = self.autorois_models[current_model]
        if model is not None:
            self.update_progress(0)
            self.set_busy()

            try:
                if not all_stimuli:
                    roi_mask_new = model.create_mask_from_data(
                        ch0_stack=self.ch0_stacks[self._selected_stim_idx],
                        ch1_stack=self.ch1_stacks[self._selected_stim_idx],
                        n_artifact=self.n_artifact,
                        pixel_size_um=self.pixel_size_um,
                    )
                else:
                    roi_mask_new = model.create_mask_from_data(
                        ch0_stack=self.ch0_stacks,
                        ch1_stack=self.ch1_stacks,
                        n_artifact=self.n_artifact,
                        pixel_size_um=self.pixel_size_um,
                        multiple_stacks=True,
                    )
            except Exception as e:
                self.log(f'Error in autorois: {e}')
                self.set_idle()
                return

            if missing_only:
                roi_mask_old = self.roi_masks.copy()
                roi_mask_new, new_labels = mask_utils.add_rois(roi_mask_new, roi_mask_old, connectivity=2, plot=False)

            self.update_progress(50)

            self.init_roi_mask(roi_mask_new)
            self.update_info()
            self.update_roi_options()
            self.draw_current_mask_img(update=True)
            self.draw_roi_masks_img(update=True)
            self.set_dangerzone(False)
            self.set_selected_tool('select')

            self.update_progress(100)
            self.set_idle()

    def create_widget_exec_autorois_missing(self):
        widget = Button(description='AR fill', disabled=False, button_style='success')
        widget.on_click(self.exec_autorois_missing)
        return widget

    def exec_autorois_missing(self, button=None):
        self.log(f'Executing autorois for missing ROIs')
        self._exec_autorois(missing_only=True)

    def set_new_roi_mask(self, roi_mask):
        self.log(f'Setting new roi mask')
        self.init_roi_mask(roi_mask)
        self.update_info()
        self.update_roi_options()
        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)

    def set_selected_roi(self, value, update_if_same=False, draw=True):
        if value == self._selected_roi and not update_if_same:
            return

        self.log(f'Setting selected roi: {value} (previous: {self._selected_roi})')

        self._selected_roi = value
        self.widget_roi.value = value
        self.update_roi_masks_backup()

        self.load_current_mask()
        self.update_info()
        if draw:
            self.draw_current_mask_img(update=True)
            self.draw_roi_masks_img(update=True)

    def create_widget_roi(self):
        """Create and return button"""
        options = np.unique(np.append(self.roi_masks[self.roi_masks > 0].flatten(), self._selected_roi))

        widget = Dropdown(options=options, value=self._selected_roi, description='ROI:', disabled=False)

        def change(value):
            self.set_selected_roi(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_view(self, value):  # TODO: Add border view
        self.log(f'Setting selected view: {value}')
        self._selected_view = value
        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)

    def create_widget_view(self):
        """Create and return button"""
        options = ['highlight', 'all', 'selected', 'faint', 'none']
        widget = Dropdown(options=options, value=self._selected_view, description='View:', disabled=False)

        def change(value):
            self.set_selected_view(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_tool(self, value):
        self.log(f'Setting selected tool: {value}')

        self._selected_tool = value

        if self.widget_tool.value != value:
            self.widget_tool.value = value

        if self._selected_tool == 'select':
            self.widget_thresh.disabled = True
            self.widget_size.disabled = True
        elif self._selected_tool == 'bg':
            self.widget_thresh.disabled = False
            self.widget_size.disabled = False
            self.set_selected_thresh(0.9)
        elif self._selected_tool == 'cc':
            self.widget_thresh.disabled = False
            self.widget_size.disabled = False
            self.set_selected_thresh(0.3)
        else:
            self.widget_thresh.disabled = True
            self.widget_size.disabled = False

    def create_widget_tool(self):
        """Create and return button"""
        options = ['draw', 'erase', 'cc', 'select', 'bg']
        widget = Dropdown(options=options, value=self._selected_tool, description='Tool:', disabled=False)

        def change(value):
            self.set_selected_tool(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_size(self, value):
        self.log(f'Setting selected size: {value}')

        value = np.maximum(1, int(value))
        self._selected_size = value
        self.brush_mask = compute_brush_mask(value)

    def create_widget_size(self):
        """Create and return button"""
        widget = IntSlider(min=1, max=50, value=self._selected_size,
                           description='Size:', disabled=False, continuous_update=False, orientation='horizontal',
                           readout=True)

        def change(value):
            self.set_selected_size(value['new'])

        widget.observe(change, names='value')
        return widget

    def get_shift(self, axis):
        if axis == 'x':
            return self.shifts[self._selected_stim_idx, 0]
        else:
            return self.shifts[self._selected_stim_idx, 1]

    def set_shift(self, value, axis, update=True):
        self.log(f'Setting shift {axis}: {value}')
        if not self.allow_shifts and value != 0:
            raise ValueError('Shifts are disabled (allow_shifts=False, motion mode)')

        if axis == 'x':
            self.widget_shift_dx.value = value
            self.shifts[self._selected_stim_idx, 0] = value
        else:
            self.widget_shift_dy.value = value
            self.shifts[self._selected_stim_idx, 1] = value

        disable_ar = self.widget_shift_dx.value != 0 or self.widget_shift_dy.value != 0
        self.widget_exec_autorois.disabled = disable_ar
        self.widget_exec_autorois_all_stacks.disabled = disable_ar
        self.widget_exec_autorois_missing.disabled = disable_ar

        if update:
            self.update_backgrounds()
            self.update_info()
            self.draw_bg(update=True)

    def create_widget_shift(self, axis):
        value = self.get_shift(axis=axis)

        widget = BoundedIntText(
            value=value, min=-self.max_shift, max=self.max_shift, step=1,
            description=f'shift_d{axis}:', disabled=False,
            continuous_update=False,
            layout=Layout(width='150px'),
        )

        def change(value):
            self.set_shift(value['new'], axis=axis)

        widget.observe(change, names='value')
        return widget

    def create_widget_auto_shift(self):
        widget = Button(description='Auto shift', disabled=False, button_style='success')
        widget.on_click(self.exec_auto_shift)
        return widget

    def update_progress(self, percent):
        assert 0 <= percent <= 100
        self.widget_progress.value = percent

    def exec_auto_shift(self, button=None):
        self.log('Executing auto shift')

        self.set_busy()
        shift_x, shift_y = self.compute_autoshift(fun_progress=self.update_progress)
        self.set_shift(value=shift_x, axis='x', update=False)
        self.set_shift(value=shift_y, axis='y', update=True)
        self.set_idle()

    def set_selected_thresh(self, value):
        self.log(f'Setting selected thresh: {value}')
        self._selected_thresh = value

    def create_widget_thresh(self):
        """Create and return button"""
        widget = FloatSlider(min=0.0, max=1.0, step=0.01, value=self._selected_thresh,
                             description='Thresh:', disabled=self._selected_tool not in ['cc', 'bg'],
                             continuous_update=False, orientation='horizontal',
                             readout=True, readout_format='.2f')

        def change(value):
            self.set_selected_thresh(value['new'])

        widget.observe(change, names='value')
        return widget

    def set_selected_gamma(self, value):
        self.log(f'Setting selected gamma: {value}')
        self._selected_gamma = value
        self.draw_bg(update=True)

    def create_widget_gamma(self):
        """Create and return button"""
        widget = FloatSlider(min=0.1, max=1.0, step=0.01, value=self._selected_gamma,
                             description='Gamma:',
                             continuous_update=False, orientation='horizontal',
                             readout=True, readout_format='.2f')

        def change(value):
            self.set_selected_gamma(value['new'])

        widget.observe(change, names='value')
        return widget

    def exec_undo(self, button=None):
        self.log('Executing undo')
        self.reset_current_mask()
        self.reset_current_delete_mask()
        self.restore_roi_masks_backup()
        self.set_selected_roi(self._selected_roi, update_if_same=True)
        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)
        self.update_info()

    def create_widget_undo(self):
        widget_undo = Button(description='Undo', disabled=False, button_style='warning')
        widget_undo.on_click(self.exec_undo)
        return widget_undo

    def exec_save_current_roi(self, button=None):
        self.log(f'Executing save current roi = {self._selected_roi}')

        self.add_current_mask_to_roi_masks()
        self.update_roi_masks_backup()
        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)

    def create_widget_save(self):
        widget_save = Button(description='Save ROI', disabled=False, button_style='success')
        widget_save.on_click(self.exec_save_current_roi)
        return widget_save

    def create_new_roi(self, button=None):
        self.add_current_mask_to_roi_masks()
        self.update_roi_options(draw=False)
        self.set_selected_roi(self.widget_roi.options[-1], update_if_same=True, draw=False)
        self.load_current_mask()

    def exec_save_and_new(self, button=None):
        self.log(f'Executing save and new for roi = {self._selected_roi}')

        self.create_new_roi()
        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)

    def create_widget_save_and_new(self):
        widget_save_and_new = Button(description='New ROI', disabled=False, button_style='success')
        widget_save_and_new.on_click(self.exec_save_and_new)
        return widget_save_and_new

    def exec_clean(self, button=None):
        self.log('Executing clean')
        self.set_busy()
        self.exec_save_and_new()  # Commit the ROI being drawn
        self.reset_current_mask()
        self.set_roi_masks(mask_utils.clean_rois(
            self.roi_masks, self.n_artifact, min_size=self.clean_min_size, connectivity=self.clean_connectivity,
            verbose=False))
        # Select only after cleaning: cleaning relabels the ROIs, and a ROI loaded into the current mask before would
        # be written back under its old label by the next save (merging two ROIs)
        self.update_roi_options(draw=False)
        self.set_selected_roi(value=1, update_if_same=True, draw=False)
        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)
        self.set_idle()

    def create_widget_clean(self):
        widget = Button(description='Clean mask', disabled=False, button_style='success')
        widget.on_click(self.exec_clean)
        return widget

    def exec_kill_roi(self, button=None):
        self.log('Executing kill roi')
        self.reset_current_mask()
        roi_masks = self.roi_masks.copy()
        roi_masks[roi_masks == self._selected_roi] = 0
        self.set_roi_masks(roi_masks)
        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)

    def create_widget_shrink_roi(self):
        widget = Button(description='Shrink ROI', disabled=False, button_style='warning',
                        tooltip='Remove border pixels of the selected ROI that do not fit its activity or are lit '
                                'by a brighter neighbour (shrink_rois_to_fit). Undo restores them.')
        widget.on_click(self.exec_shrink_roi)
        return widget

    def create_widget_shrink_all(self):
        widget = Button(description='Shrink all ROIs', disabled=True, button_style='danger',
                        tooltip='Shrink to fit for all ROIs (shrink_rois_to_fit). Undo restores them.')
        widget.on_click(self.exec_shrink_all)
        return widget

    def exec_shrink_roi(self, button=None):
        self.log(f'Executing shrink for roi = {self._selected_roi}')
        return self._exec_shrink(roi_ids=[self._selected_roi], shrink_kws=self.shrink_roi_kws)

    def exec_shrink_all(self, button=None):
        self.log('Executing shrink for all rois')
        info = self._exec_shrink(roi_ids=None, shrink_kws=self.shrink_all_kws)
        self.set_dangerzone(False)
        return info

    def _exec_shrink(self, roi_ids=None, shrink_kws=None):
        """Remove border pixels that do not fit the activity of their ROI, on the stack of the selected presentation
        (target channel), see ``mask_utils.shrink_rois_to_fit``. Undo restores the mask."""
        if self.is_view_only:
            raise RuntimeError('This presentation is view only, shrink on the main presentation.')
        self.exec_save_current_roi()
        stack = np.nan_to_num(self.get_current_stack())  # shifted like the background; pixels shifted in are 0
        new_masks, info = mask_utils.shrink_rois_to_fit(
            self.roi_masks, stack, n_artifact=self.n_artifact, roi_ids=roi_ids, **(shrink_kws or dict()))
        shrunk = {label: d for label, d in info.items() if d['status'] == 'shrunk'}
        if len(shrunk) > 0:
            self.set_roi_masks(new_masks)  # keeps a backup for undo
            self.reset_current_mask()
            self.load_current_mask()
            self.draw_current_mask_img(update=True)
            self.draw_roi_masks_img(update=True)
            self.update_info()
        if roi_ids is not None and len(roi_ids) == 1:
            d = info.get(int(roi_ids[0]), dict(status='unknown ROI', n_removed=0))
            msg = f"ROI {roi_ids[0]}: {d['status']}" + (f", {d['n_removed']} px removed" if d['n_removed'] else '') + \
                (f" ({d['n_bright']} too bright)" if d.get('n_bright') else '')
        else:
            msg = f"{len(shrunk)} of {len(info)} ROIs shrunk, {sum(d['n_removed'] for d in shrunk.values())} px removed"
        self.widget_info.value = f"n_px={np.sum(self.current_mask)} | shrink: {msg}"
        return info

    def create_widget_kill_roi(self):
        widget_kill_roi = Button(description='Kill selected ROI', disabled=False, button_style='warning')
        widget_kill_roi.on_click(self.exec_kill_roi)
        return widget_kill_roi

    def exec_kill_all_rois(self, button=None):
        self.log('Executing kill all rois')
        self.reset_roi_masks()
        self.update_roi_options()
        self.set_dangerzone(False)

    def create_widget_kill_all(self):
        widget_kill_all = Button(description='Kill ALL ROIs', disabled=True, button_style='danger')
        widget_kill_all.on_click(self.exec_kill_all_rois)
        return widget_kill_all

    def create_widget_reset_all(self):
        widget = Button(description='Reset ALL ROIs', disabled=True, button_style='danger')
        widget.on_click(self.exec_reset_all_rois)
        return widget

    def exec_reset_all_rois(self, button=None):
        self.log('Executing reset all rois')
        if self._initial_roi_mask is not None:
            self.set_new_roi_mask(self._initial_roi_mask)
            self.set_dangerzone(False)

    def create_widget_save_to_file(self):
        widget = Button(description='Save to file', disabled=False, button_style='warning')
        widget.on_click(self.exec_save_to_file)
        return widget

    def prep_roi_mask_for_file(self):
        self.exec_save_current_roi()
        roi_mask = self.roi_masks.copy()
        roi_shift = self.shifts[self._selected_stim_idx]
        # Negate: shift_array moves content in the opposite direction to the acquisition shift
        inv_roi_shift = (-roi_shift[0], -roi_shift[1])
        roi_mask = mask_utils.shift_array(img=roi_mask, shift=inv_roi_shift, inplace=True, cval=0)
        return roi_mask

    def _prep_save_to_file(self):
        roi_mask = self.prep_roi_mask_for_file()

        # Never create root dir, but create sub dir if necessary
        f_path, f_name = os.path.split(self.output_file)
        f_root, f_dir = os.path.split(f_path)

        if not os.path.isdir(f_root):
            raise FileNotFoundError(f'Could not find directory {f_root}')

        if not os.path.isdir(os.path.join(f_root, f_dir)):
            os.mkdir(os.path.join(f_root, f_dir))

        return roi_mask, self.output_file

    def exec_save_to_file(self, botton=None):
        if self.is_view_only:
            raise RuntimeError('This presentation is view only, save on the main presentation.')
        self.log(f'Saving to file: {self.output_file}')

        roi_mask, output_file = self._prep_save_to_file()

        mask_utils.save_roi_mask_file(self.output_file, roi_mask,
                                      mask_utils._infer_roi_file_format(self.output_file))

        success = os.path.isfile(self.output_file)
        if success:
            self.widget_save_info.description = 'Success!'.ljust(20)
        else:
            self.widget_save_info.description = 'Error!'.ljust(20)

    def create_widget_save_all_to_file(self):
        widget = Button(description='Save all to file', disabled=False, button_style='success')
        widget.on_click(self.exec_save_all_to_file)
        return widget

    def exec_save_all_to_file(self, button=None, raise_error=False):
        self.log('Saving all to file')
        self.update_progress(0)

        roi_masks, output_files = [], []

        # Without shifts (motion mode) only the mask of the main presentation is saved (one field mask file)
        stims = self.pres_names if self.allow_shifts else [self.pres_names[self.main_stim_idx]]
        for i, stim in enumerate(stims, start=1):
            self.set_selected_stim(stim)
            try:
                roi_mask, output_file = self._prep_save_to_file()
                roi_masks.append(roi_mask)
                output_files.append(output_file)
            except (OSError, FileNotFoundError) as e:
                if raise_error:
                    raise e
                self.widget_save_info.description = 'Error!'.ljust(20)
                warnings.warn(f'Error saving {stim}: {e}')

            self.update_progress(100 * i / len(stims))

        for roi_mask, output_file in zip(roi_masks, output_files):
            mask_utils.save_roi_mask_file(output_file, roi_mask,
                                          mask_utils._infer_roi_file_format(output_file))

        success = all(os.path.isfile(f) for f in output_files)
        if success:
            self.widget_save_info.description = 'Success!'.ljust(20)
        else:
            self.widget_save_info.description = 'Error!'.ljust(20)

    def create_widget_deploy(self):
        widget = Button(description='Deploy to database', disabled=True, button_style='danger',
                        tooltip='Save masks of all presentations to file, then replace the database entry '
                                '(deletes all downstream entries of this field)')
        widget.on_click(self.exec_deploy)
        return widget

    def exec_deploy(self, button=None):
        """Save all masks to file and replace the database entry of the field with them."""
        if self.deploy_callback is None:
            raise RuntimeError('No deploy_callback was set.')

        self.log('Deploying to database')
        self.set_busy()
        try:
            self.exec_save_all_to_file(raise_error=True)
            self.deploy_callback()
            self.widget_save_info.description = 'Deployed!'.ljust(20)
        except Exception as e:
            self.widget_save_info.description = 'Deploy error!'.ljust(20)
            warnings.warn(f'Deploying to the database failed: {e}')
            raise
        finally:
            self.set_idle()

    def create_widget_save_info(self):
        widget = HTML(value=f'{self.output_file}', placeholder='output_file', description=''.ljust(20))
        return widget

    def get_current_stack(self):
        dx, dy = self.get_shift('x'), self.get_shift('y')
        current_stack = mask_utils.shift_array(self.ch0_stacks[self._selected_stim_idx].astype(np.float32), (dx, dy),
                                               n_artifact=self.n_artifact, cval=np.nan)

        return current_stack

    def get_current_selected_roi_mask(self):
        if self.is_view_only:  # Motion mode: the displayed mask of this presentation
            return self.get_displayed_roi_masks() == self._selected_roi
        return (self.roi_masks == self._selected_roi) | (self.current_mask > 0)

    def update_info(self):
        self.log('Updating info')
        self.update_npix()

        if not self.show_diagnostics:
            return

        self.current_traces = self._compute_traces()
        self.current_cc = self._compute_cc(self.current_traces)

        self.update_diagnostics(update=False)

    def _compute_traces(self):
        mask = self.get_current_selected_roi_mask()
        return self.get_current_stack()[mask]

    def _compute_cc(self, traces):
        if len(traces) <= 1:
            return None
        return np.corrcoef(traces)

    def update_diagnostics(self, update=True):
        if not self.show_diagnostics:
            return
        self.log('Updating diagnostics')

        with self.widget_diagnostics:
            clear_output(wait=True)

            if self.diagnostics_fig is not None:
                plt.close(self.diagnostics_fig)

            mask = self.get_current_selected_roi_mask()

            if np.any(self.current_mask):
                traces = self._compute_traces() if update else self.current_traces
                cc = self._compute_cc(traces) if update else self.current_cc
                mask_xs, mask_ys = np.where(mask)
            else:
                traces, cc, mask_xs, mask_ys = None, None, None, None

            self.diagnostics_fig, axs = plot_diagnostics(mask, traces, cc, mask_xs, mask_ys)
            plt.show()

    def update_npix(self):
        self.widget_info.value = f"n_px={np.sum(self.current_mask)}"

    @staticmethod
    def create_widget_info():
        widget_info = HTML(value="--", placeholder='ROI cc:', description='ROI cc')
        return widget_info

    def update_roi_options(self, draw=True):
        self.log('Updating roi options')

        max_roi = np.max(np.unique(self.roi_masks)) + 1
        draw_updates = self.draw_updates
        self.draw_updates = False
        self.widget_roi.disabled = True
        self.widget_roi.options = tuple(np.unique(self.roi_masks)[1:]) + (max_roi,)
        new_roi = self._selected_roi if self._selected_roi in self.widget_roi.options else self.widget_roi.options[0]
        self.widget_roi.disabled = False
        self.draw_updates = draw_updates
        self.set_selected_roi(new_roi, update_if_same=True, draw=draw)

    def _apply_tool(self, x, y, down):
        """Apply tool. Down means mouse down event"""

        ix = int(x / self.rescale)
        iy = self.ny - int(y / self.rescale) - 1  # Flip ud

        self.log(f'Apply tool={self._selected_tool} at x={x}, y={y}, ix={ix}, iy={iy}')

        if self.is_view_only:  # Motion mode: only select ROIs on the other presentations
            if self._selected_tool == 'select' and down:
                roi_masks = self.get_displayed_roi_masks()
                if 0 <= ix < self.nx and 0 <= iy < self.ny and roi_masks[ix, iy] > 0:
                    self.set_selected_roi(roi_masks[ix, iy])
            return

        # TODO: Make draw mask computation more efficient

        if self._selected_tool == 'draw':
            self.add_to_current_mask_at_loc(self.brush_mask, ix, iy)
        elif self._selected_tool == 'erase':
            self.log(f'Erasing from mask at x={x}, y={y}, ix={ix}, iy={iy}')
            self.add_to_current_delete_mask_at_loc(self.brush_mask, ix, iy)
        elif self._selected_tool == 'cc':
            mask = mask_utils.get_mask_by_cc(
                seed_ix=ix, seed_iy=iy, data=self.ch0_stacks[self._selected_stim_idx],
                plot=False, thresh=self._selected_thresh, max_pixel_dist=self._selected_size)
            self.add_to_current_mask(mask=mask)
        elif self._selected_tool == 'bg':
            with warnings.catch_warnings():  # NaN frames must not turn the whole image to NaN
                warnings.simplefilter('ignore', RuntimeWarning)
                img = math_utils.normalize_zero_one(np.nanmean(self.bg_img, axis=2))
            if self.bg_img.shape[0] != self.nx or self.bg_img.shape[1] != self.ny:
                img = image_utils.resize_image(img, output_shape=(self.nx, self.ny))
            mask = mask_utils.get_mask_by_bg(
                seed_ix=ix, seed_iy=iy,
                data=img, plot=False, thresh=1. - self._selected_thresh,
                max_pixel_dist=self._selected_size)
            self.add_to_current_mask(mask=mask)
        elif self._selected_tool == 'select' and down:
            if self.roi_masks[ix, iy] > 0:
                self.set_selected_roi(self.roi_masks[ix, iy])

    def on_mouse_down(self, x, y):
        """React to mouse done on canvas, e.g. by drawing on canvas"""
        self.drawing = True

        self._apply_tool(x, y, down=True)
        self.last_mouse_pos_xy = (int(x / self.rescale), int(y / self.rescale))

        self.draw_current_mask_img(update=True)
        self.last_update_time = datetime.now()

    def on_mouse_move(self, x, y):
        if not self.drawing:
            return

        if self.last_mouse_pos_xy == (int(x / self.rescale), int(y / self.rescale)):
            return

        self.last_mouse_pos_xy = (int(x / self.rescale), int(y / self.rescale))
        self._apply_tool(x, y, down=False)

        if (datetime.now() - self.last_update_time).total_seconds() > 1. / 20:
            self.draw_current_mask_img(update=True)
            self.last_update_time = datetime.now()

    def on_mouse_up(self, x, y):
        self.last_mouse_pos_xy = (-1, -1)
        self.drawing = False
        if self._selected_tool != 'select':
            self.update_info()
        if self._selected_tool == 'erase':
            self.remove_current_delete_mask_from_roi_masks()

        self.draw_current_mask_img(update=True)
        self.draw_roi_masks_img(update=True)
        self.last_update_time = datetime.now()

    # Draw functions
    def draw_current_mask_img(self, update=True):
        if not self.draw_updates:
            return

        if update:
            self.update_current_mask_img()

        any_pixels = np.any(self.current_mask_img)

        self.log(f'Drawing current mask img, update={update}, any_pixels={any_pixels}')

        with hold_canvas():
            self.canvas.clear()

        if not any_pixels:
            return

        img = image_utils.int_rescale_image(self.current_mask_img, scale=self.upscale)
        img = np.flipud(np.swapaxes(img, 0, 1))

        with hold_canvas():
            self.canvas.put_image_data(img, 0, 0)

    def draw_roi_masks_img(self, update=True):
        if not self.draw_updates:
            return
        self.log(f'Drawing roi masks img, update={update}')

        if update:
            self.update_roi_mask_img()

        img = image_utils.int_rescale_image(self.roi_mask_img, scale=self.upscale)
        img = np.flipud(np.swapaxes(img, 0, 1))

        with hold_canvas():
            self.canvas_masks.clear()
            self.canvas_masks.put_image_data(img, 0, 0)

    def draw_bg(self, update=True):
        self.log(f'Drawing background image, update={update}')

        if update:
            self.update_bg_img()

        if self.bg_img.shape[:2] == (self.nx, self.ny):
            self.log('Upscaling background image')
            img = image_utils.int_rescale_image(self.bg_img, scale=self.upscale)
        else:
            if self.bg_img.shape[:2] == (int(self.nx * self.rescale), int(self.ny * self.rescale)):
                self.log('Not upscaling background image')
                img = self.bg_img
            else:
                x_scale = (self.nx * self.rescale) / self.bg_img.shape[0]
                y_scale = (self.ny * self.rescale) / self.bg_img.shape[1]
                bg_scale = np.mean([x_scale, y_scale])
                self.log(f'Resizing background image by factor {bg_scale}')

                if int(bg_scale) == bg_scale:
                    img = image_utils.int_rescale_image(self.bg_img, bg_scale)
                else:
                    img = image_utils.rescale_image(self.bg_img, bg_scale)

        img = np.flipud(np.swapaxes(img, 0, 1))

        with hold_canvas():
            self.canvas_bg.clear()
            self.canvas_bg.put_image_data(img, 0, 0)

    def update_all(self):
        self.update_shift_widget()
        self.update_roi_options()
        self.update_info()

    def draw_all(self, update=True):
        self.draw_bg()
        self.draw_current_mask_img(update=update)
        self.draw_roi_masks_img(update=update)

    @staticmethod
    def split_name(stim_condition):
        stim = stim_condition.split('(')[0]
        condition = stim_condition.split('(')[1].split(')')[0]
        return stim, condition

    def create_widget_roi_next(self):
        widget = Button(description='>>', disabled=False, button_style='success',
                        layout=Layout(width='50px'))
        widget.on_click(self.exec_roi_next)
        return widget

    def exec_roi_next(self, button=None):
        next_roi = self.widget_roi.options[(self.widget_roi.index + 1) % len(self.widget_roi.options)]
        self.set_selected_roi(next_roi)

    def create_widget_roi_prev(self):
        widget = Button(description='<<', disabled=False, button_style='success',
                        layout=Layout(width='50px'))
        widget.on_click(self.exec_roi_prev)
        return widget

    def exec_roi_prev(self, button=None):
        prev_roi = self.widget_roi.options[(self.widget_roi.index - 1) % len(self.widget_roi.options)]
        self.set_selected_roi(prev_roi)

    def create_widget_show_diagnostics(self, default=False):
        widget = Checkbox(value=default, description='Plots', disabled=False)

        def change(state):
            if state['new']:
                self.show_diagnostics = True
                self.widget_diagnostics.layout.width = '80%'
                self.update_diagnostics(update=True)
                self.update_info()
            else:
                self.show_diagnostics = False
                self.widget_diagnostics.layout.width = '1%'
                self.widget_diagnostics.clear_output()

        widget.observe(change, names='value')
        return widget

    def create_widget_pause_draw(self, default=True):
        widget = Checkbox(value=default, description='Draw', disabled=False)

        def change(state):
            self.draw_updates = state['new']
            if state['new']:
                self.draw_current_mask_img(update=True)
                self.draw_roi_masks_img(update=True)

        widget.observe(change, names='value')
        return widget

    def create_widget_diagnostics(self):
        widget = Output()
        widget.layout.width = '80%'
        widget.layout.height = 'auto'
        return widget

    def create_widget_stim_next(self):
        widget = Button(description='>>', disabled=False, button_style='success',
                        layout=Layout(width='50px'))
        widget.on_click(self.exec_stim_next)
        return widget

    def exec_stim_next(self, button=None):
        self.set_selected_stim(self.pres_names[(self._selected_stim_idx + 1) % len(self.pres_names)])

    def create_widget_stim_prev(self):
        widget = Button(description='<<', disabled=False, button_style='success',
                        layout=Layout(width='50px'))
        widget.on_click(self.exec_stim_prev)
        return widget

    def exec_stim_prev(self, button=None):
        self.set_selected_stim(self.pres_names[(self._selected_stim_idx - 1) % len(self.pres_names)])


def plot_diagnostics(mask, traces, cc, mask_xs, mask_ys):
    fig, axs = plt.subplots(1, 4, figsize=(10, 1.5), width_ratios=(4, 1, 1, 1))

    ax = axs[0]
    if traces is not None:
        ax.set(title='traces')
        ax.plot(traces.T, c='dimgray', lw=0.2)
        ax.plot(np.mean(traces, axis=0), c='k', lw=1)
    else:
        ax.axis('off')

    ax = axs[1]
    if traces is not None:
        # Plot mean values of pixels
        mean_mask = np.full(mask.shape, np.nan, dtype=np.float32)
        mean_mask[mask_xs, mask_ys] = np.nanmean(traces, axis=1)

        ax.set(title='mean')
        im = ax.imshow(mean_mask.T, origin='lower', cmap='viridis', interpolation='none')
        plt.colorbar(im, ax=ax)
        ax.set(xlim=(np.min(mask_xs) - 3, np.max(mask_xs) + 3),
               ylim=(np.min(mask_ys) - 3, np.max(mask_ys) + 3))
    else:
        ax.axis('off')

    if cc is not None and cc.shape[0] > 1:
        cc_off_diag = cc[np.triu_indices_from(cc, k=1)]
    else:
        cc_off_diag = None

    if cc_off_diag is not None and np.any(np.isfinite(cc_off_diag)):
        vabsmax = np.nanmax([0.1, np.nanmax(np.abs(cc_off_diag))])

        ax = axs[2]
        ax.set(title='corr')
        ax.hist(cc_off_diag)
        ax.set(xlim=(-vabsmax * 1.05, vabsmax * 1.05))

        # map cc values onto mask
        cc_mask = np.full(mask.shape, np.nan, dtype=np.float32)

        cc = cc.copy()
        cc[np.diag_indices_from(cc)] = np.nan
        cc_mask[mask_xs, mask_ys] = np.nanmean(cc, axis=0)

        vabsmax = np.maximum(0.1, np.nanmax(np.abs(cc_mask)))

        ax = axs[3]
        ax.set(title='corr')
        im = ax.imshow(cc_mask.T, origin='lower', cmap='coolwarm', vmin=-vabsmax, vmax=vabsmax,
                       interpolation='none')
        plt.colorbar(im, ax=ax)
        ax.set(xlim=(np.min(mask_xs) - 3, np.max(mask_xs) + 3),
               ylim=(np.min(mask_ys) - 3, np.max(mask_ys) + 3))
    else:
        for ax in axs[2:]:
            ax.axis('off')

    plt.tight_layout(pad=0.1, w_pad=0.5, h_pad=0.5)
    return fig, axs


def compute_brush_mask(rad):
    rad = np.maximum(1, int(rad))
    brush_mask = mask_utils.create_circular_mask(
        w=rad * 2 - 1, h=rad * 2 - 1, center=(rad - 1, rad - 1), radius=rad - 1)
    return brush_mask
