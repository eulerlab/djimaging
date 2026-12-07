"""
Tables for spike estimation using the Cascade toolbox.

Example usage:

from djimaging.tables import spike_estimation

@schema
class CascadeTraceParams(spike_estimation.CascadeTracesParamsTemplate):
    stimulus_table = Stimulus

@schema
class CascadeTraces(spike_estimation.CascadeTracesTemplate):
    cascadetraces_params_table = CascadeTraceParams
    presentation_table = Presentation
    traces_table = Traces

@schema
class CascadeParams(spike_estimation.CascadeParamsTemplate):
    pass

@schema
class CascadeSpikes(spike_estimation.CascadeSpikesTemplate):
    presentation_table = Presentation
    cascadetraces_params_table = CascadeTraceParams
    cascadetraces_table = CascadeTraces
    cascade_params_table = CascadeParams
"""

import gc
import importlib
import inspect
import re
import subprocess
import warnings

import os
import sys
from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt

from djimaging.utils import math_utils, plot_utils, trace_utils, filter_utils
from djimaging.utils.dj_storage import load_array

from djimaging.utils.dj_utils import get_primary_key, suppress_output, key_restriction, has_restriction_title

from djimaging.tables.core.preprocesstraces import detrend_trace, drop_left_and_right
from djimaging.utils.plot_utils import plot_trace_and_trigger
from djimaging.utils.trace_utils import get_mean_dt

# Cascade commit that fixed predictions being shifted by one frame (HelmchenLabSoftware/Cascade issue #90)
CASCADE_OFF_BY_ONE_FIX_COMMIT = 'bcc00141a6a89c03402b0352d0b9be08baedd636'


class CascadeTracesParamsTemplate(dj.Lookup):
    database = ""

    @property
    def definition(self):
        definition = """
        -> self.stimulus_table
        cas_params_id:    int32       # unique param set id
        ---
        window_length:       int32       # window length for SavGol filter in seconds
        poly_order:          int32       # order of polynomial for savgol filter
        q_lower:             float32     # lower percentile for dF/F computation
        q_upper:             float32     # upper percentile for dF/F computation
        f_cutoff:            float32     # cutoff frequency for lowpass filter, only applied when > 0.
        fs_resample = 0 :    float32     # Resampling frequency, only applied when > 0.
        """
        return definition

    @property
    @abstractmethod
    def stimulus_table(self):
        pass

    def add_default(self, stim_names=None, cas_params_id=1, window_length=60, poly_order=3,
                    q_lower=2.5, q_upper=80., f_cutoff=None, fs_resample=None, skip_duplicates=False):
        assert q_lower < q_upper, f'q_lower={q_lower} must be smaller than q_upper={q_upper}'
        assert 0 <= q_lower <= 100, f'q_lower={q_lower} must be between 0 and 100'
        assert 0 <= q_upper <= 100, f'q_upper={q_upper} must be between 0 and 100'

        if stim_names is None:
            stim_names = (self.stimulus_table()).to_arrays('stim_name')

        key = dict(
            cas_params_id=cas_params_id,
            window_length=window_length,
            poly_order=int(poly_order),
            q_lower=q_lower, q_upper=q_upper,
            fs_resample=fs_resample if fs_resample is not None else 0,
            f_cutoff=f_cutoff if f_cutoff is not None else 0,
        )

        for stim_name in stim_names:
            """Add default preprocess parameter to table"""
            stim_key = key.copy()
            stim_key['stim_name'] = stim_name
            self.insert1(stim_key, skip_duplicates=skip_duplicates)


class CascadeTracesTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = """
        # performs basic preprocessing on raw traces
        -> self.traces_table
        -> self.cascadetraces_params_table
        ---
        pp_trace:      <blob>    # preprocessed trace
        pp_trace_t0:   float32      # start time of trace
        pp_trace_dt:   float32      # time step of trace
        """
        return definition

    @property
    @abstractmethod
    def presentation_table(self):
        pass

    @property
    @abstractmethod
    def traces_table(self):
        pass

    @property
    @abstractmethod
    def cascadetraces_params_table(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.traces_table() & 'trace_valid=1' & 'trigger_valid=1').proj() * \
                self.cascadetraces_params_table().proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        window_len_seconds, poly_order, q_lower, q_upper, f_cutoff, fs_resample = \
            (self.cascadetraces_params_table() & key).fetch1(
                'window_length', 'poly_order', 'q_lower', 'q_upper', 'f_cutoff', 'fs_resample')

        if fs_resample > 0:
            warnings.warn("fs_resample is not implemented yet.")

        trace_t0, trace_dt, trace = (self.traces_table() & key).fetch1('trace_t0', 'trace_dt', 'trace')
        trace = load_array(trace)
        triggertimes = load_array((self.presentation_table() & key).fetch1('triggertimes'))
        stim_start = triggertimes[0]

        if stim_start is not None:
            if stim_start < trace_t0:
                raise ValueError(f"stim_start={stim_start:.1g}, trace_start={trace_t0:.1g}")

        pp_trace = compute_cascade_firing_rate(
            trace, trace_dt=trace_dt, window_len_seconds=window_len_seconds, poly_order=poly_order,
            q_lower=q_lower, q_upper=q_upper, f_cutoff=f_cutoff)

        self.insert1(dict(key, pp_trace=pp_trace.astype(np.float32), pp_trace_t0=trace_t0, pp_trace_dt=trace_dt))

    def plot1(self, key=None, xlim=None, ylim=None):
        key = get_primary_key(self, key)

        pp_trace_t0, pp_trace_dt, pp_trace = (self & key).fetch1("pp_trace_t0", "pp_trace_dt", "pp_trace")
        trace_t0, trace_dt, trace = (self.traces_table() & key).fetch1("trace_t0", "trace_dt", "trace")
        pp_trace, trace = load_array(pp_trace), load_array(trace)
        triggertimes = load_array((self.presentation_table() & key).fetch1("triggertimes"))

        trace_times = np.arange(len(trace)) * trace_dt + trace_t0
        rate_times = np.arange(len(pp_trace)) * pp_trace_dt + pp_trace_t0

        fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex='all')

        ax = axs[0]
        plot_trace_and_trigger(time=trace_times, trace=trace, triggertimes=triggertimes, ax=ax, title=str(key))
        ax.set(ylabel='mean subtracted\nraw trace')

        ax = axs[1]
        plot_trace_and_trigger(time=rate_times, trace=pp_trace, triggertimes=triggertimes, ax=ax)
        ax.set(ylabel='preprocessed\ntrace')

        ax.set(xlim=xlim, ylim=ylim)

        plt.show()

    def plot(self, restriction=None, sort=True):
        restriction = key_restriction(restriction)

        cascade_traces = (self & restriction).to_arrays("pp_trace")
        cascade_traces = math_utils.padded_vstack(cascade_traces, cval=np.nan)
        n = cascade_traces.shape[0]

        fig, ax = plt.subplots(1, 1, figsize=(10, 1 + np.minimum(n * 0.1, 10)))
        if has_restriction_title(restriction):
            plot_utils.set_long_title(fig=fig, title=restriction)

        sort_idxs = trace_utils.argsort_traces(cascade_traces, ignore_nan=True) if sort else np.arange(n)

        ax.set_title('cascade_traces')
        plot_utils.plot_signals_heatmap(ax=ax, signals=cascade_traces[sort_idxs, :], symmetric=False)
        plt.show()


class CascadeParamsTemplate(dj.Lookup):
    database = ""

    @property
    def definition(self):
        definition = """
        cascade_params_id: int32 # unique param set id
        ---
        model_name : varchar(191)
        cascade_model_subfolder : varchar(191)
        cascade_folder : varchar(191)
        """
        return definition

    def add_default(self, model_name, cascade_params_id=1,
                    cascade_folder='/gpfs01/euler/data/Resources/GitHub/external_repos/Cascade/',
                    cascade_model_subfolder='Pretrained_models', skip_duplicates=False):
        """Add default preprocess parameter to table"""

        key = dict(
            cascade_params_id=cascade_params_id,
            model_name=model_name,
            cascade_folder=cascade_folder,
            cascade_model_subfolder=cascade_model_subfolder,
        )

        self.insert1(key, skip_duplicates=skip_duplicates)


class CascadeSpikesTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        return """
        # performs basic preprocessing on raw traces
        -> self.cascadetraces_table
        -> self.cascade_params_table
        ---
        spike_prob:       <blob>
        cascade_commit = "" : varchar(40)  # git commit of the Cascade checkout used, "" if unknown
        """

    @property
    @abstractmethod
    def presentation_table(self): pass

    @property
    @abstractmethod
    def cascadetraces_params_table(self): pass

    @property
    @abstractmethod
    def cascadetraces_table(self): pass

    @property
    @abstractmethod
    def cascade_params_table(self): pass

    @property
    def key_source(self):
        try:
            # One job per set of CascadeTraces that differ only in roi_id: all ROIs of a presentation are predicted
            # together. Taken from CascadeTraces (not Presentation), so that extra primary attributes of Traces, e.g.
            # motion_params_id in motion mode, are part of the key.
            # dj.U(...).aggr, not dj.U(...) & table: DataJoint 2 drops the DISTINCT of the latter in a join, which
            # would give one job per ROI.
            pk = [k for k in self.cascadetraces_table().primary_key if k != 'roi_id']
            return dj.U(*pk).aggr(self.cascadetraces_table()) * self.cascade_params_table().proj()
        except (AttributeError, TypeError):
            return None

    def populate(self, *restrictions, make_kwargs=None, **populate_kwargs):
        # Validate make_kwargs once
        make_kwargs = dict(make_kwargs) if make_kwargs else {}
        for reserved in ('cascade', 'cascade_models_path', 'cascade_commit'):
            if reserved in make_kwargs:
                raise ValueError(f"{reserved} cannot be passed as make_kwargs.")

        # Fetch only the columns we need, once
        params_table = self.cascade_params_table()
        query = params_table & restrictions if restrictions else params_table
        rows = query.proj('cascade_folder', 'cascade_model_subfolder').to_dicts()

        # Cache imports across params_ids that share a folder
        cascade_cache = {}

        for row in rows:
            cascade_folder = row['cascade_folder']
            cascade_model_subfolder = row['cascade_model_subfolder']

            if cascade_folder not in cascade_cache:
                if cascade_folder not in sys.path:
                    assert os.path.isdir(cascade_folder)
                    print(f'Adding {cascade_folder} to sys.path')
                    sys.path.insert(0, cascade_folder)
                enable_tensorflow_memory_growth()
                try:
                    from cascade2p import checks, cascade
                except ImportError as e:
                    raise ImportError(f'Failed to import cascade from folder {cascade_folder}: {e!r}. '
                                      f'Are its dependencies installed (extra "cascade")?') from e
                checks.check_packages()
                cascade_commit = get_cascade_commit(cascade_folder)
                if cascade_has_off_by_one_bug() is True:
                    warnings.warn(
                        f'The Cascade version in {cascade_folder} (commit {cascade_commit or "unknown"}) predates the '
                        f'fix of Cascade issue #90 (commit {CASCADE_OFF_BY_ONE_FIX_COMMIT[:7]}): its spike '
                        f'probabilities are shifted by one frame. Update the Cascade checkout.')
                cascade_cache[cascade_folder] = (cascade, cascade_commit)

            cascade, cascade_commit = cascade_cache[cascade_folder]

            call_kwargs = {
                **make_kwargs,
                'cascade': cascade,
                'cascade_models_path': os.path.join(cascade_folder, cascade_model_subfolder),
                'cascade_commit': cascade_commit,
            }

            super().populate(
                *restrictions,
                {'cascade_params_id': row['cascade_params_id']},
                make_kwargs=call_kwargs,
                **populate_kwargs,
            )

    def make(self, key, cascade_models_path, cascade, cascade_commit=None, verboselvl=0):
        pp_traces, roi_ids = (self.cascadetraces_table & key).to_arrays('pp_trace', 'roi_id')
        if len(pp_traces) == 0:
            return

        model_name = (self.cascade_params_table & key).fetch1('model_name')
        pp_traces = np.stack(pp_traces) if len(pp_traces) > 1 else np.asarray(pp_traces)

        try:
            with suppress_output(condition=verboselvl == 0):
                spike_probs = cascade.predict(
                    model_name, pp_traces,
                    verbosity=verboselvl,
                    model_folder=cascade_models_path,
                )
        finally:
            # cascade.predict loads its models anew for every call; without clearing the Keras session they pile up
            # on the GPU until it runs out of memory
            clear_keras_session()

        spike_probs = spike_probs.astype(np.float32, copy=False)
        self.insert(
            [{**key, 'spike_prob': sp, 'roi_id': rid, 'cascade_commit': cascade_commit or ''}
             for sp, rid in zip(spike_probs, roi_ids)]
        )

    def plot1(self, key=None, xlim=None):
        key = get_primary_key(self, key)

        spike_prob = (self & key).fetch1("spike_prob")
        pp_trace_t0, pp_trace_dt, pp_trace = (self.cascadetraces_table & key).fetch1(
            "pp_trace_t0", "pp_trace_dt", "pp_trace")
        spike_prob, pp_trace = load_array(spike_prob), load_array(pp_trace)

        trace_times = np.arange(len(pp_trace)) * pp_trace_dt + pp_trace_t0

        fig, ax = plt.subplots(1, 1, figsize=(10, 3))
        ax.plot(trace_times, pp_trace, 'k', label='trace')
        ax.legend(loc='upper left')
        ax = ax.twinx()
        ax.plot(trace_times, spike_prob, 'r', label='spike_prob')
        ax.legend(loc='upper right')
        ax.set(xlim=xlim)
        plt.show()

    def plot(self, restriction=None, sort=True):
        restriction = key_restriction(restriction)

        spike_prob = (self & restriction).to_arrays("spike_prob")
        spike_prob = math_utils.padded_vstack(spike_prob, cval=np.nan)
        n = spike_prob.shape[0]

        fig, ax = plt.subplots(1, 1, figsize=(10, 1 + np.minimum(n * 0.1, 10)))
        if has_restriction_title(restriction):
            plot_utils.set_long_title(fig=fig, title=restriction)

        sort_idxs = trace_utils.argsort_traces(spike_prob, ignore_nan=True) if sort else np.arange(n)

        ax.set_title('spike_prob')
        plot_utils.plot_signals_heatmap(ax=ax, signals=spike_prob[sort_idxs, :], symmetric=False)
        plt.show()


def get_cascade_commit(cascade_folder) -> str | None:
    """Git commit (HEAD) of the Cascade checkout in `cascade_folder`, None if it is not a git checkout."""
    try:
        res = subprocess.run(['git', '-C', str(cascade_folder), 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    commit = res.stdout.strip()
    return commit if res.returncode == 0 and re.fullmatch(r'[0-9a-f]{40}', commit) else None


def enable_tensorflow_memory_growth():
    """Let TensorFlow allocate GPU memory as needed instead of reserving almost all of it at start-up.

    Only possible before TensorFlow has initialized the GPUs; afterward the setting is left as it is.
    """
    try:
        import tensorflow as tf
    except ImportError:
        return
    for gpu in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:  # GPUs already initialized in this process
            pass


def clear_keras_session():
    """Free the Keras models and graph state that Cascade's predict leaves behind, then collect garbage."""
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except (ImportError, AttributeError):
        pass
    gc.collect()


def cascade_has_off_by_one_bug() -> bool | None:
    """Whether the imported cascade2p predates the fix of Cascade issue #90, None if it cannot be determined.

    Before the fix, cascade2p.utils.preprocess_traces started the input window at
    `before_frac * window_size - 1`, which shifted all predicted spike probabilities by one frame.
    The package version (1.0) did not change with the fix, so the source code is checked instead.
    """
    try:
        source = inspect.getsource(importlib.import_module('cascade2p.utils').preprocess_traces)
    except (ImportError, AttributeError, OSError, TypeError):
        return None
    return re.search(r'before_frac\s*\*\s*window_size\s*-\s*1\b', source) is not None


def compute_cascade_firing_rate(trace, trace_dt, window_len_seconds, poly_order, q_lower=2.5, q_upper=80,
                                f_cutoff=None):
    """Preprocess trace for cascade toolbox. Includes detrending, lowpass filtering and dF/F computation."""
    trace = np.asarray(trace).copy()

    trace = drop_left_and_right(trace, drop_nmin_lr=(0, 0), drop_nmax_lr=(3, 3), inplace=True)
    trace, smoothed_trace = detrend_trace(trace, window_len_seconds, 1. / trace_dt, poly_order)

    if (f_cutoff is not None) and (f_cutoff > 0):
        trace = filter_utils.lowpass_filter_trace(trace=trace, fs=1. / trace_dt, f_cutoff=f_cutoff)

    trace = compute_dff(trace, q_lower=q_lower, q_upper=q_upper)

    return trace


def compute_dff(trace, q_lower=2.5, q_upper=80.):
    """Compute dF/F proxy from trace."""
    trace = np.asarray(trace).copy()

    trace_lower = np.percentile(trace, q_lower)
    trace_upper = np.percentile(trace, q_upper)

    # Compute the change in fluorescence (ΔF)
    trace = trace - trace_lower

    # Compute ΔF/F
    if trace_upper - trace_lower > 0.:
        trace = trace / float(trace_upper - trace_lower)

    return trace
