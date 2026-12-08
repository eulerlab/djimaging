"""
Preprocess chirp traces like the training data of the RGC classifier (Baden et al. 2016), version 3.

What the training chirps are (measured on the raw files of Baden et al. 2016, see `classifier/README.md`, section
"Recomputing like the export"): per ROI the trace is detrended slowly (like the Savitzky-Golay detrend, 60 s, order 3,
used here), each repetition is cut from the frame that contains the (raw) trigger as 249 whole frames (0.128 s per
frame), the median of its first 8 samples is subtracted, the **median** over repetitions is taken and normalized to
max |x| = 1. No stimulator delay was applied. Recomputing the Baden 2016 traces like this gives r = 0.925 with the
published traces (fields that reproduce), against 0.88 with the mean over repetitions and interpolated samples; with
the mean, fields with one bad repetition fail completely.

Two modes, chosen per row by `_baden16_restriction`:

- 'new' (`preprocess_chirp_v3`): recordings with the modern chirp. As `preprocess_chirp_v2` (same detrend, baseline
  and time mapping onto the 2014-15 Baden display timing), but with the median over repetitions.
- 'baden16' (`preprocess_chirp_baden16`): the Baden et al. 2016 recordings themselves (old QDS2 chirp, the training
  stimulus). No time mapping; the export is reproduced: raw trigger times (the stimulator delay that Presentation
  adds is removed again), whole frames from the trigger frame, median over repetitions. Needs 7.8125 Hz frames.
  These cells are training data of the shipped classifier, so its predictions for them are in-sample.

The moving bar features come from OsDsIndexes as in V2.

Example usage:

@schema
class Baden16TracesV3(classifier_v2.Baden16TracesV3Template):
    _stim_name_chirp = 'gChirp'
    _stim_name_bar = 'movingbar'
    _baden16_restriction = "experimenter='Franke_Baden16'"  # rows processed in 'baden16' mode; None: none

    traces_table = Traces
    presentation_table = Presentation
    stimulus_table = Stimulus
    osds_table = OsDsIndexes
    experiment_stimulator_table = ExperimentStimulator  # stimulator delay, needed for the 'baden16' mode
"""
from abc import abstractmethod

import numpy as np
from scipy.interpolate import interp1d

from djimaging.tables.classifier_v2.baden16_traces_v2 import (
    BADEN16_DT, Baden16TracesV2Template, check_bar_features_match_classifier, preprocess_bar_v2, preprocess_trace)
from djimaging.tables.core.averages import compute_upsampled_average
from djimaging.tables.core.preprocesstraces import process_trace
from djimaging.utils.dj_storage import load_array
from djimaging.utils.math_utils import normalize_amp_one

BADEN16_N_CHIRP = 249  # samples of the training chirp
BADEN16_N_BASELINE = 8  # samples of the per-repetition baseline (median)
PREPROC_MODES = ('new', 'baden16')


def baden16like_times() -> np.ndarray:
    """Light time (relative to the trigger + 0.128 s) at which each of the 249 Baden samples is read for new data:
    0.128 s steps, but 1 / 7.5 Hz steps for samples 80-159 to match the 2014-15 Baden display timing of the frequency
    chirp (as in V2)."""
    d1, d2 = BADEN16_DT, 1. / 7.5
    ts1 = np.arange(0, 80) * d1
    ts2 = ts1[-1] + np.arange(1, 1 + 80) * d2
    ts3 = ts2[-1] + np.arange(1, 1 + BADEN16_N_CHIRP - len(ts1) - len(ts2)) * d1
    return np.concatenate([ts1, ts2, ts3])


def chirp_qi(snippets: np.ndarray) -> float:
    """Response quality index of Baden et al. 2016, snippets (n_time, n_reps)."""
    return float(np.var(np.mean(snippets, axis=1)) / np.mean(np.var(snippets, axis=0)))


def preprocess_chirp_v3(trace, t0, dt, triggertimes, ntrigger_rep=2, poly_order=3, window_len_seconds=60):
    """Chirp of a recording with the modern chirp -> Baden 2016 training chirp (mode 'new').

    As `preprocess_chirp_v2`, but the repetitions are combined by their median instead of their mean (as in the
    training data). triggertimes are in light time (stimulator delay included), as stored by Presentation.
    Returns (qi, chirp) with chirp of 249 samples, max |x| = 1.
    """
    snippets, snippets_times, triggertimes_snippets, _ = preprocess_trace(
        trace, t0, dt, triggertimes, dt_baseline=BADEN16_N_BASELINE * BADEN16_DT,
        ntrigger_rep=ntrigger_rep, poly_order=poly_order, window_len_seconds=window_len_seconds, delay=0)
    qi = chirp_qi(snippets)

    _, average_times, snippets_resampled = compute_upsampled_average(
        snippets, snippets_times, triggertimes_snippets, f_resample=1. / BADEN16_DT)
    average = normalize_amp_one(np.median(snippets_resampled, axis=1))

    baden16like_average = interp1d(
        average_times + BADEN16_DT, average, assume_sorted=True, bounds_error=False,
        fill_value=(average[0], average[-1]))(baden16like_times())
    return qi, normalize_amp_one(baden16like_average)


def preprocess_chirp_baden16(trace, t0, dt, triggertimes, stimulator_delay, ntrigger_rep=2, poly_order=3,
                             window_len_seconds=60):
    """Chirp of a Baden et al. 2016 recording -> as in the published export / training data (mode 'baden16').

    trace: one value per frame (trace index k = frame k, frame k starts at k * dt on the clock of the triggers;
    t0 = time of the ROI within frame 0). triggertimes as stored by Presentation, i.e. raw trigger + stimulator_delay.
    Each repetition is the 249 frames from the frame that contains the raw trigger; per repetition the median of the
    first 8 samples is subtracted; median over repetitions; max |x| = 1. Returns (qi, chirp).
    """
    if not np.isclose(dt, BADEN16_DT, rtol=1e-3):
        raise ValueError(f"Trace dt={dt}, but the 'baden16' mode needs whole frames of {BADEN16_DT} s (7.8125 Hz).")

    pp_trace, _, _ = process_trace(
        trace=trace, trace_t0=t0, trace_dt=dt, stim_start=triggertimes[0], poly_order=poly_order,
        window_len_seconds=window_len_seconds, subtract_baseline=True, standardize=1, non_negative=False,
        f_cutoff=None, fs_resample=None, baseline_max_dt=3)

    raw_triggers = np.asarray(triggertimes)[::ntrigger_rep] - stimulator_delay
    first_frames = np.floor(raw_triggers / dt).astype(int) - int(np.floor(t0 / dt))
    first_frames = first_frames[(first_frames >= 0) & (first_frames + BADEN16_N_CHIRP <= pp_trace.size)]
    if first_frames.size == 0:
        raise ValueError('No complete chirp repetition in the trace.')
    snippets = np.stack([pp_trace[f:f + BADEN16_N_CHIRP] for f in first_frames], axis=1)  # (n_time, n_reps)
    snippets = snippets - np.median(snippets[:BADEN16_N_BASELINE], axis=0)

    qi = chirp_qi(snippets)
    return qi, normalize_amp_one(np.median(snippets, axis=1))


class Baden16TracesV3Template(Baden16TracesV2Template):
    """As Baden16TracesV2Template, with the chirp preprocessing of V3 (median over repetitions) and a 'baden16' mode
    for the Baden et al. 2016 recordings (see module docstring)."""

    _baden16_restriction = None  # Restriction of key_source processed in 'baden16' mode, e.g. "experimenter='...'"
    experiment_stimulator_table = None  # ExperimentStimulator; stimulator delay for the 'baden16' mode

    @property
    @abstractmethod
    def traces_table(self):
        pass

    @property
    @abstractmethod
    def presentation_table(self):
        pass

    @property
    @abstractmethod
    def stimulus_table(self):
        pass

    @property
    @abstractmethod
    def osds_table(self):
        """OsDsIndexes table (moving bar time component and DS p-value)."""
        pass

    @property
    def definition(self):
        definition = """
        # Process traces to match Baden 2016 format (V3: median over repetitions; 'baden16' mode), for the classifier.
        -> self.traces_table().proj(chirp_stim_name='stim_name')
        -> self.osds_table().proj(bar_stim_name='stim_name')
        ---
        preproc_mode:  enum('new', 'baden16')  # 'new': modern chirp mapped to Baden time; 'baden16': Baden 2016 data
        preproc_chirp: <blob>  # preprocessed chirp trace (249 samples, median over repetitions, max abs 1)
        preproc_bar:   <blob>  # moving bar time component of OsDsIndexes (first 32 samples, normalized)
        ds_pvalue:     float32 # DS p-value of OsDsIndexes, classifier feature
        chirp_qi:      float32 # quality index of the chirp snippets used
        """
        return definition

    def get_preproc_mode(self, key) -> str:
        if self._baden16_restriction is None:
            return 'new'
        return 'baden16' if len(self.key_source & self._baden16_restriction & key) > 0 else 'new'

    def get_stimulator_delay(self, key) -> float:
        if self.experiment_stimulator_table is None:
            raise ValueError("The 'baden16' mode needs `experiment_stimulator_table` (ExperimentStimulator) to remove "
                             "the stimulator delay from the trigger times.")
        return self.experiment_stimulator_table().get_stimulator_delay_s(key)

    def make(self, key):
        mode = self.get_preproc_mode(key)

        chirp_ntrigger_rep = (self.stimulus_table() & dict(stim_name=self._stim_name_chirp)).fetch1('ntrigger_rep')
        chirp_triggertimes = (self.presentation_table & dict(stim_name=self._stim_name_chirp) & key).fetch1(
            'triggertimes')
        chirp_trace, chirp_t0, chirp_dt = (self.traces_table & dict(stim_name=self._stim_name_chirp) & key).fetch1(
            'trace', 'trace_t0', 'trace_dt')
        chirp_triggertimes, chirp_trace = load_array(chirp_triggertimes), load_array(chirp_trace)

        if mode == 'baden16':
            qi, chirp = preprocess_chirp_baden16(chirp_trace, chirp_t0, chirp_dt, chirp_triggertimes,
                                                 stimulator_delay=self.get_stimulator_delay(key),
                                                 ntrigger_rep=chirp_ntrigger_rep)
        else:
            qi, chirp = preprocess_chirp_v3(chirp_trace, chirp_t0, chirp_dt, chirp_triggertimes, chirp_ntrigger_rep)

        if not (np.isfinite(qi) and np.all(np.isfinite(chirp))):
            raise ValueError(f"Chirp ({mode} mode) is not finite for {key}: {np.sum(~np.isfinite(chirp_trace))} of "
                             f"{chirp_trace.size} trace samples are not finite, qi={qi}.")

        bar_snippet_base_dt, bar_stim_dict = (self.stimulus_table() & dict(stim_name=self._stim_name_bar)).fetch1(
            'snippet_base_dt', 'stim_dict')
        time_component, time_component_dt, ds_pvalue = (
                self.osds_table & dict(stim_name=self._stim_name_bar) & key).fetch1(
            'time_component', 'time_component_dt', 'ds_pvalue')
        check_bar_features_match_classifier(
            n_shuffles=self.osds_table._n_shuffles, snippet_base_dt=bar_snippet_base_dt, dt=time_component_dt,
            trigger_delay=(bar_stim_dict or dict()).get('trigger_delay', 0.))

        self.insert1(dict(key, preproc_mode=mode, preproc_chirp=chirp,
                          preproc_bar=preprocess_bar_v2(load_array(time_component)), ds_pvalue=ds_pvalue,
                          chirp_qi=qi))
