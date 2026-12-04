from __future__ import annotations

import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt

from djimaging.tables.core.preprocesstraces import gui_clip_trace
from djimaging.utils.scanm.traces_and_triggers_utils import (
    roi2trace_from_stack, roi2trace_from_stack_motion, check_valid_triggers_rel_to_tracetime)
from djimaging.utils.scanm.read_h5_utils import load_roi2trace
from djimaging.utils import plot_utils, math_utils, trace_utils
from djimaging.utils.dj_storage import load_array, local_path
from djimaging.utils.dj_utils import get_primary_key, key_restriction, has_restriction_title
from djimaging.utils.plot_utils import plot_trace_and_trigger


def _rewarn_with_key(caught: list, key: dict, ch_name: str) -> None:
    """Re-emit warnings recorded during trace extraction; those about NaN traces get the presentation key, since
    the extraction functions do not know it."""
    for w in caught:
        message = w.message
        if str(message).startswith('NaN trace'):
            message = w.category(f'{message} Presentation: {key}, channel {ch_name}.')
        warnings.warn_explicit(message, w.category, w.filename, w.lineno)


class TracesTemplate(dj.Computed):
    database = ""

    # Multiple functional channels. If True, traces are extracted for every functional channel in `channel_table`
    # and `ch_id` becomes part of the primary key. Changes the key structure, so it requires a new/repopulated table.
    # If False, there has to be exactly one functional channel (see `UserInfoTemplate.get_functional_ch_names`).
    _use_channels = False

    # Motion mode (see djimaging.tables.motion_correction): traces are extracted from the slowly registered stack with
    # the presentation ROI weights of `motion_roi_mask_table` (which replaces RoiMask.RoiMaskPresentation), and the
    # motion parameter set becomes part of the primary key.
    _include_motion_correction = False

    @property
    def definition(self):
        definition = """
        # Raw Traces for each roi under a specific presentation
        -> self.presentation_table
        -> self.roi_table
        -> self.raw_params_table
        """
        if self._include_motion_correction:
            definition += """
        -> self.motion_roi_mask_table
        """
        if self._use_channels:
            definition += """
        -> self.channel_table
        """
        definition += """
        ---
        trace          :<blob>              # array of raw trace
        trace_t0       :float32                 # numerical array of trace times
        trace_dt       :float32                 # time between frames
        trace_valid    :bool      # Are values in trace correct (1) or not (0)?
        trigger_valid  :bool      # Are triggertimes inside trace_times (1) or not (0)?
        """
        return definition

    @property
    @abstractmethod
    def raw_params_table(self) -> dj.Table:
        """Return the raw data parameters lookup table."""
        pass

    @property
    @abstractmethod
    def presentation_table(self) -> dj.Table:
        """Return the presentation table."""
        pass

    @property
    @abstractmethod
    def roi_mask_table(self) -> dj.Table:
        """Return the ROI mask table."""
        pass

    @property
    @abstractmethod
    def roi_table(self) -> dj.Table:
        """Return the ROI table."""
        pass

    @property
    @abstractmethod
    def userinfo_table(self) -> dj.Table:
        """Return the user info table."""
        pass

    @property
    def channel_table(self) -> dj.Table:
        """Return the channel table. Required when `_use_channels` is True."""
        raise NotImplementedError("Set `channel_table` (a ChannelTemplate) when using `_use_channels=True`")

    @property
    def motion_roi_mask_table(self) -> dj.Table:
        """Return the motion ROI mask table (``MotionRoiMaskTemplate``). Required when `_include_motion_correction`."""
        raise NotImplementedError("Set `motion_roi_mask_table` when using `_include_motion_correction=True`")

    @property
    def key_source(self):
        """Return the key source combining presentation, ROI, params, and mask tables."""
        try:
            key_source = (self.presentation_table.proj() & self.roi_table.proj()) * self.raw_params_table.proj()
            if self._include_motion_correction:
                return key_source * self.motion_roi_mask_table.proj()
            return key_source * self.roi_mask_table.RoiMaskPresentation.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key: dict, verboselvl: int = 0) -> None:
        """Extract and insert raw traces for all ROIs in the given presentation.

        Args:
            key: Primary key dict identifying the presentation to populate.
            verboselvl: Verbosity level controlling diagnostic output.
        """
        include_artifacts, compute_from_stack, trace_precision, from_raw_data = (self.raw_params_table & key).fetch1(
            "include_artifacts", "compute_from_stack", "trace_precision", "from_raw_data")

        if self._include_motion_correction and not compute_from_stack:
            raise ValueError("Motion correction only supported for compute_from_stack")
        if from_raw_data and not compute_from_stack:
            raise ValueError("from_raw_data=True only supported for compute_from_stack=True")
        if self._use_channels and not compute_from_stack:
            raise ValueError("Multiple channels only supported for compute_from_stack=True")

        filepath_ref = (self.presentation_table & key).fetch1("pres_data_file")
        triggertimes = load_array((self.presentation_table & key).fetch1("triggertimes"))
        roi_ids = (self.roi_table & key).to_arrays("roi_id")

        if self._use_channels:
            channels_name_id = self.channel_table().get_functional_channels()
        else:
            data_stack_names = self.userinfo_table().get_functional_ch_names(key)
            if len(data_stack_names) != 1:
                raise ValueError(f"Expected exactly one functional channel, found {data_stack_names}. "
                                 f"Set `_use_channels = True` to extract traces from several channels.")
            channels_name_id = [(data_stack_names[0], None)]

        with local_path(filepath_ref, self.presentation_table._filepath_store) as filepath:
            for ch_name, ch_id in channels_name_id:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    if compute_from_stack:
                        roi2trace, frame_dt = self._compute_roi2trace_from_stack(
                            key, filepath, roi_ids, trace_precision, from_raw_data,
                            data_stack_name=ch_name,
                            verboselvl=verboselvl)
                    else:
                        roi2trace, frame_dt = load_roi2trace(filepath, roi_ids)
                _rewarn_with_key(caught, key, ch_name)

                for roi_id, roi_data in roi2trace.items():
                    if not include_artifacts and roi_data.get('incl_artifact', False):
                        continue

                    assert roi_id in roi_ids, f"ROI ID {roi_id} not found in ROI IDs for key {key}"

                    try:
                        trace_key = key.copy()
                        trace_key['roi_id'] = roi_id
                        trace_key['trace'] = roi_data['trace']
                        trace_key['trace_t0'] = roi_data['trace_times'][0]
                        trace_key['trace_dt'] = frame_dt
                        trace_key['trace_valid'] = roi_data['trace_valid']
                        trace_key['trigger_valid'] = check_valid_triggers_rel_to_tracetime(
                            trace_valid=roi_data['trace_valid'], trace_times=roi_data['trace_times'],
                            triggertimes=triggertimes)

                        if ch_id is not None:
                            trace_key['ch_id'] = ch_id

                        self.insert1(trace_key)
                    except Exception as e:
                        if roi_data['trace_valid']:
                            raise e
                        else:
                            warnings.warn(f"Skipping invalid trace for {key} and roi_id={roi_id}")

    def _compute_roi2trace_from_stack(
            self,
            key: dict,
            filepath: str,
            roi_ids: np.ndarray,
            trace_precision: str,
            from_raw_data: bool,
            data_stack_name: str,
            verboselvl: int = 0,
    ) -> tuple[dict, float]:
        """Compute ROI traces from the imaging stack for one presentation.

        Args:
            key: Primary key dict for the presentation.
            filepath: Absolute path to the ScanM recording file.
            roi_ids: Array of ROI integer IDs to extract traces for.
            trace_precision: Precision mode, either 'line' or 'pixel'.
            from_raw_data: If True, read from raw ScanM files instead of h5.
            data_stack_name: Imaging channel stack to extract traces from.
            verboselvl: Verbosity level controlling diagnostic output.

        Returns:
            A 2-tuple of (roi2trace, frame_dt) where roi2trace is a dict
            mapping roi_id to a dict of trace data, and frame_dt is the
            inter-frame interval in seconds.
        """
        n_artifact = (self.presentation_table & key).fetch1("npixartifact")

        if self._include_motion_correction:
            # Registered stack (slow displacement) + presentation ROI weights (per-ROI shift + mild reshape)
            mask_tab = self.motion_roi_mask_table
            # Light artifact: decided on the field mask as drawn (as without motion mode). The presentation label mask
            # never contains artifact pixels (they are dropped from the weights), so it would never flag an ROI.
            roi_mask = mask_tab().get_field_mask(key)
            weight_roi_ids, roi_weights, _ = mask_tab().get_weights(key)
            disp_frames = mask_tab.motion_detection_table().get_motion(key).slow_frames
            roi2trace, frame_dt = roi2trace_from_stack_motion(
                filepath=filepath, roi_ids=roi_ids, roi_weights=roi_weights, weight_roi_ids=weight_roi_ids,
                disp_frames=disp_frames, data_stack_name=data_stack_name, precision=trace_precision,
                from_raw_data=from_raw_data)
        else:
            roi_mask, as_field_mask = (self.roi_mask_table.RoiMaskPresentation & key).fetch1(
                "roi_mask", "as_field_mask")
            roi_mask = load_array(roi_mask)
            if as_field_mask == 'different':
                raise ValueError(f'Tried to populate traces with inconsistent roi mask for key=\n{key}\n' +
                                 'Compare ROI mask of Field and Presentation.')
            roi2trace, frame_dt = roi2trace_from_stack(
                filepath=filepath, roi_ids=roi_ids, roi_mask=roi_mask,
                data_stack_name=data_stack_name, precision=trace_precision, from_raw_data=from_raw_data,
                accept_missing_rois=as_field_mask != 'same')

        for roi_id, roi_data in roi2trace.items():
            if np.any(-roi_mask[:n_artifact, :] == roi_id):
                if verboselvl > 0:
                    print('Found light artifact in :', key, roi_id)
            roi2trace[roi_id]['incl_artifact'] = np.any(-roi_mask[:n_artifact, :] == roi_id)

        return roi2trace, frame_dt

    def gui_clip_trace(self, key: dict) -> None:
        """Launch an interactive GUI for clipping a raw trace.

        Note that this can not be easily undone for now.

        Args:
            key: Primary key identifying the trace to clip.
        """
        trace, trace_t0, trace_dt, valid_trace, valid_trigger = (self & key).fetch1(
            'trace', 'trace_t0', 'trace_dt', 'trace_valid', 'trigger_valid')
        trace = load_array(trace)

        def save_clip(i0: int, i1: int) -> None:
            self.add_or_update(
                key, trace=trace[i0:i1], trace_t0=trace_t0 + i0 * trace_dt, trace_dt=trace_dt,
                valid_trace=valid_trace, valid_trigger=valid_trigger)

        gui_clip_trace(trace, trace_t0, trace_dt, key, save_clip)

    def add_or_update(
            self,
            key: dict,
            trace: np.ndarray,
            trace_t0: float,
            trace_dt: float,
            valid_trace: int,
            valid_trigger: int,
    ) -> None:
        """Update an existing trace entry with new trace data.

        Args:
            key: Primary key dict identifying the trace entry.
            trace: Updated raw trace array.
            trace_t0: Start time of the updated trace in seconds.
            trace_dt: Sampling interval of the updated trace in seconds.
            valid_trace: 1 if trace values are valid, 0 otherwise.
            valid_trigger: 1 if trigger times are inside trace times, 0 otherwise.
        """
        entry = dict(**key, trace=trace, trace_t0=trace_t0, trace_dt=trace_dt,
                     trace_valid=valid_trace, trigger_valid=valid_trigger)
        self.update1(entry)

    def _get_ch_ids(self, restriction: dict | None = None) -> list:
        """Channel ids present for the restriction; [None] for single-channel tables."""
        if not self._use_channels:
            return [None]
        ch_ids = [int(ch_id) for ch_id in np.unique((self & restriction).to_arrays('ch_id'))]
        if len(ch_ids) == 0:
            raise ValueError(f"No traces found for {restriction}")
        return ch_ids

    def plot1(self, key: dict = None, xlim: tuple = None, ylim: tuple = None) -> None:
        """Plot the raw trace with trigger times for one ROI presentation.

        Args:
            key: Primary key identifying the entry to plot. If None, the first
                available key is used.
            xlim: x-axis limits.
            ylim: y-axis limits.
        """
        key = get_primary_key(table=self, key=key)

        key.pop('ch_id', None)
        ch_ids = self._get_ch_ids(key)
        n_chs = len(ch_ids)

        fig, axs = plt.subplots(n_chs, 1, figsize=(10, 2 * n_chs), squeeze=False, sharex=True)

        plot_utils.set_long_title(fig=fig, title=str(key), fontsize=8)

        for i, ch_id in enumerate(ch_ids):
            ax = axs.flat[i]
            if ch_id is not None:
                key['ch_id'] = ch_id
            trace_t0, trace_dt, trace = (self & key).fetch1("trace_t0", "trace_dt", "trace")
            trace = load_array(trace)
            triggertimes = load_array((self.presentation_table() & key).fetch1("triggertimes"))
            trace_times = np.arange(len(trace)) * trace_dt + trace_t0

            ax = plot_trace_and_trigger(
                ax=ax, time=trace_times, trace=trace, triggertimes=triggertimes)

            ax.set(xlim=xlim, ylim=ylim, title=f'trace[{ch_id=}]' if ch_id is not None else 'trace')
        plt.tight_layout()

    def plot(self, restriction: dict = None, sort: bool = True) -> None:
        """Plot a heatmap of all raw traces matching the restriction.

        Args:
            restriction: Restriction applied before fetching traces. Default
                is None (all entries).
            sort: Whether to sort traces before plotting. Default is True.
        """
        restriction = key_restriction(restriction)

        ch_ids = self._get_ch_ids(restriction)
        n_chs = len(ch_ids)

        # Align channels on the remaining primary key, so that row i is the same ROI in every channel.
        pk = [k for k in self.primary_key if k != 'ch_id']
        ch_rows = {}
        for ch_id in ch_ids:
            rows = (self & restriction & ({} if ch_id is None else dict(ch_id=ch_id))).to_dicts()
            ch_rows[ch_id] = {tuple(row[k] for k in pk): row['trace'] for row in rows}

        common_keys = [k for k in ch_rows[ch_ids[0]] if all(k in ch_rows[ch_id] for ch_id in ch_ids)]
        if len(common_keys) < max(len(rows) for rows in ch_rows.values()):
            warnings.warn("Not all ROIs have traces in all channels. Only plotting ROIs with traces in all channels.")

        traces = {ch_id: math_utils.padded_vstack([load_array(ch_rows[ch_id][k]) for k in common_keys], cval=np.nan)
                  for ch_id in ch_ids}

        n = len(common_keys)
        sort_idxs = trace_utils.argsort_traces(traces[ch_ids[0]], ignore_nan=True) if sort else np.arange(n)

        fig, axs = plt.subplots(1, n_chs, figsize=(10, 1 + np.minimum(n * 0.1, 10)),
                                squeeze=False, sharey=True)
        if has_restriction_title(restriction):
            plot_utils.set_long_title(fig=fig, title=restriction)

        for i, ax in enumerate(axs.flat):
            ch_id = ch_ids[i]
            ax.set_title(f'traces[{ch_id=}]' if ch_id is not None else 'traces')
            plot_utils.plot_signals_heatmap(ax=ax, signals=traces[ch_id][sort_idxs, :], symmetric=False)
        plt.show()
