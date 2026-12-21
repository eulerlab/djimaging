"""Receptive fields from movies (e.g. mouse cam natural movies) with a held-out test sequence.

For movies with correlated pixels and frames, the STA is dominated by the stimulus correlations. These tables fit the
RF on a separable B-spline basis (time x y x x x color, few weights, smooth RFs) with a penalty, and select the penalty
by the prediction of the responses to the repeats of a test sequence:

- ``method='ridge'``: linear model with a ridge penalty, i.e. the STA whitened with the regularized inverse stimulus
  covariance (as ``whiten`` of `FastStaParamsTemplate`, but on the basis). Fast: one eigendecomposition per stimulus,
  all penalties and ROIs at once.
- ``method='group_lasso'``: GLM ``relu(X w + b)`` with a group-lasso penalty, the colors of each basis function form one
  group (green and UV weights are kept or zeroed together). Sparse RFs. Needs JAX (``rf`` extra), much faster on a GPU.

The stimulus must have the movie in ``stim_trace`` ``(n_frames, ny, nx[, n_colors])`` and in ``stim_dict``:
``nframes_per_trigger`` (movie frames per trigger), ``trigger_blocks`` (``{name: (first_trigger, end_trigger)}``,
names starting with ``test`` are repeats of the test sequence, all others are training data) and, for the sRF fits,
``pix_scale_x_um`` / ``pix_scale_y_um``. ``framerate`` of the stimulus is the trigger rate. For mouse cam movies, see
`djimaging.utils.stimulator.load_mouse_cam_movie` and `mouse_cam_stim_dict`, and `attach_movie`.

The penalty is selected on the test data, so the test correlation of the selected penalty (``best_cc``) is slightly
optimistic. ``response_reliability`` (correlation between the response repeats) is an independent quality measure.

Penalty selection (``alpha_selection``): ``'roi'`` takes the best penalty of each ROI; ``'field'`` one penalty per
presentation, the best test correlation averaged over its ROIs. On a natural movie, the test correlation of one ROI
hardly changes with the penalty, so its maximum is a poor guide for the RF shape; the field average is much less
noisy. Optional spatial smoothness penalty (``smooth_s``): squared second differences of the basis weights in y and
x, relative to the mean feature variance. In simulations on the mouse cam movie (RF centers sized like EM RGC
dendritic fields), the spatial RFs were recovered best by the group lasso with ``smooth_s=0.1`` and
``alpha_selection='field'`` (sRF correlation with the truth 0.79, ridge 0.70; per-ROI selection 0.53 and 0.67); the
defaults of `MovieRfParamsTemplate.add_default` follow this.

Example usage:
@schema
class MovieRfParams(receptivefield.MovieRfParamsTemplate):
    stimulus_table = Stimulus

@schema
class MovieRf(receptivefield.MovieRfTemplate):
    params_table = MovieRfParams
    stimulus_table = Stimulus
    presentation_table = Presentation
    traces_table = PreprocessTraces

@schema
class SplitMovieRfParams(receptivefield.SplitRFParamsTemplate):
    _color_idxs = (0, 1)  # one per color of the movie

@schema
class SplitMovieRf(receptivefield.SplitRFTemplate):
    rf_table = MovieRf
    split_rf_params_table = SplitMovieRfParams
"""
from __future__ import annotations

import time
import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt

from djimaging.tables.receptivefield.fast_sta import _FetchedData, _table_name, per_presentation_key_source
from djimaging.utils.dj_storage import load_array
from djimaging.utils.dj_utils import get_primary_key
from djimaging.utils.receptive_fields import movie_rf_utils as mru
from djimaging.utils.receptive_fields.preprocess_rf_utils import preprocess_trace
from djimaging.utils.trace_utils import align_trace_to_stim

# Ridge needs the eigendecomposition of the n_features x n_features covariance: refuse more features (use a basis).
MAX_FEATURES_RIDGE = 20_000

DEFAULT_ALPHAS = dict(ridge=np.logspace(-3, 2, 11), group_lasso=np.logspace(-4, 0, 9))
DEFAULT_SMOOTH_S = dict(ridge=0., group_lasso=0.1)
DEFAULT_SOLVER_KW = dict(group_lasso=dict(num_iters=5000, gtol=1e-3, tolerance=3, precondition='jacobi',
                                          eps_mean=1e-3))

# Features of the last stimulus and parameter set, reused for all presentations of the stimulus (see `_get_movie`).
_MOVIE_CACHE = {}


def attach_movie(stimulus_table, stim_name: str, movie: np.ndarray, stim_dict_update: dict,
                 trigger_rate: float | None = None, movie_file: str | None = None, overwrite: bool = False) -> bool:
    """Store a movie in `stim_trace` of a stimulus and update its `stim_dict`, as needed by `MovieRfTemplate`.

    Parameters
    ----------
    stimulus_table
        The Stimulus table (class or instance).
    stim_name : str
        Name of the stimulus.
    movie : np.ndarray
        Movie ``(n_frames, ny, nx[, n_colors])``.
    stim_dict_update : dict
        Entries added to the `stim_dict` of the stimulus, at least ``nframes_per_trigger`` and ``trigger_blocks``,
        e.g. from `djimaging.utils.stimulator.mouse_cam_stim_dict`.
    trigger_rate : float or None
        Triggers per second, stored as `framerate` of the stimulus (e.g. 0.2 for one trigger per 5 s clip).
    movie_file : str or None
        File the movie was read from, stored as ``stim_dict['movie_file']`` (not as `stim_path`, which must be in the
        file store of the Stimulus table).
    overwrite : bool
        Replace a movie that is already attached. Otherwise such stimuli are skipped.

    Returns
    -------
    bool
        True if the movie was attached.
    """
    stim_key = dict(stim_name=stim_name)
    if not overwrite and (stimulus_table() & stim_key).fetch1('stim_trace') is not None:
        return False
    missing = {'nframes_per_trigger', 'trigger_blocks'} - set(stim_dict_update)
    if missing:
        raise ValueError(f'stim_dict_update misses {missing}.')
    stim_dict = dict((stimulus_table() & stim_key).fetch1('stim_dict') or {})
    stim_dict.update(stim_dict_update)
    if movie_file is not None:
        stim_dict['movie_file'] = str(movie_file)
    entry = dict(stim_key, stim_trace=np.ascontiguousarray(movie), stim_dict=stim_dict)
    if trigger_rate is not None:
        entry['framerate'] = float(trigger_rate)
    stimulus_table().update1(entry)
    return True


class MovieRfParamsTemplate(dj.Lookup):
    database = ""

    @property
    def definition(self):
        definition = """
        # Parameters of RFs from movies, see djimaging.tables.receptivefield.movie_rf
        -> self.stimulus_table
        movie_rf_params_id: int32  # unique param set id
        ---
        method: varchar(63)  # 'ridge' (linear, whitened STA) or 'group_lasso' (GLM with ReLU, group lasso over colors)
        fit_kind: varchar(63)  # Response: 'gradient' (positive derivative of the trace), 'trace' or 'events'
        fupsample_trace: int32  # Upsampling of the trace before it is averaged per movie frame
        stim_downsample: int32  # Average this many consecutive movie frames (e.g. 2: 30 Hz -> 15 Hz)
        filter_dur_s_past: float32  # RF duration into the past in seconds
        filter_dur_s_future: float32  # RF duration into the future in seconds
        df_t: int32  # B-spline basis functions in time, 0: one weight per frame
        df_s: int32  # B-spline basis functions in x and in y, 0: one weight per pixel
        alphas: <blob>  # Penalties: ridge relative to the mean eigenvalue of the feature covariance, group lasso relative to the smallest penalty with all-zero weights
        solver_kw: <blob>  # Settings of the group-lasso solver (FISTA), see group_lasso_glm.fit_group_lasso_path
        smooth_s = 0: float32  # Spatial smoothness penalty (2nd differences in y, x) per mean feature variance
        alpha_selection = "roi": varchar(15)  # 'roi': best penalty per ROI, 'field': best mean over the ROIs
        """
        return definition

    @property
    @abstractmethod
    def stimulus_table(self):
        pass

    def add_default(
            self, stim_names: list | None = None, stim_family: str = 'mouse_cam', movie_rf_params_id: int = 1,
            method: str = 'ridge', fit_kind: str = 'gradient', fupsample_trace: int = 4, stim_downsample: int = 2,
            filter_dur_s_past: float = 1.2, filter_dur_s_future: float = 0.3, df_t: int = 10, df_s: int = 14,
            alphas=None, solver_kw: dict | None = None, smooth_s: float | None = None, alpha_selection: str = 'field',
            skip_duplicates: bool = False) -> None:
        """Add a parameter set for the movie stimuli.

        Parameters
        ----------
        stim_names : list or None
            Stimuli to add the parameters for. Default: all stimuli of `stim_family`.
        stim_family : str
            Stimulus family used if `stim_names` is None. Default 'mouse_cam'.
        movie_rf_params_id : int
            Parameter set id. Default 1.
        method : str
            'ridge' (default) or 'group_lasso', see the module docstring.
        fit_kind : str
            Response used: 'gradient' (default), 'trace' or 'events', as in `FastStaParamsTemplate`.
        fupsample_trace : int
            Upsampling of the trace before it is averaged per (downsampled) movie frame. The trace must have at
            least one sample per frame. Default 4.
        stim_downsample : int
            Number of consecutive movie frames that are averaged. Must divide the frames per trigger. Default 2
            (30 Hz -> 15 Hz).
        filter_dur_s_past, filter_dur_s_future : float
            RF duration into the past and the future in seconds. Default 1.2 and 0.3.
        df_t, df_s : int
            Number of B-spline basis functions in time and in x and y; 0 (or at least the number of frames / pixels)
            for one weight per frame / pixel. Default 10 and 14.
        alphas : array-like or None
            Penalties. Default: `DEFAULT_ALPHAS` of the method.
        solver_kw : dict or None
            Settings of the group-lasso solver. Default: `DEFAULT_SOLVER_KW`.
        smooth_s : float or None
            Spatial smoothness penalty relative to the mean feature variance. Default: `DEFAULT_SMOOTH_S` of the
            method (group lasso 0.1, ridge 0).
        alpha_selection : str
            'field' (default): one penalty per presentation; 'roi': the best penalty per ROI. See the module docstring.
        skip_duplicates : bool
            Skip existing entries.
        """
        if method not in mru.METHODS:
            raise ValueError(f'Unknown method {method!r}, use one of {mru.METHODS}.')
        if alpha_selection not in mru.ALPHA_SELECTIONS:
            raise ValueError(f'Unknown alpha_selection {alpha_selection!r}, use one of {mru.ALPHA_SELECTIONS}.')
        smooth_s = float(DEFAULT_SMOOTH_S[method] if smooth_s is None else smooth_s)
        if smooth_s < 0:
            raise ValueError(f'smooth_s must be >= 0, got {smooth_s}.')
        if stim_names is None:
            stim_names = (self.stimulus_table() & dict(stim_family=stim_family)).to_arrays('stim_name')
        alphas = np.asarray(DEFAULT_ALPHAS[method] if alphas is None else alphas, dtype=float)
        if solver_kw is None:
            solver_kw = dict(DEFAULT_SOLVER_KW.get(method, {}))

        for stim_name in stim_names:
            key = dict(stim_name=stim_name, movie_rf_params_id=movie_rf_params_id)
            if skip_duplicates and len(self & key) > 0:
                continue
            self.insert1(dict(
                key, method=method, fit_kind=fit_kind, fupsample_trace=fupsample_trace,
                stim_downsample=stim_downsample, filter_dur_s_past=filter_dur_s_past,
                filter_dur_s_future=filter_dur_s_future, df_t=df_t, df_s=df_s, alphas=alphas, solver_kw=solver_kw,
                smooth_s=smooth_s, alpha_selection=alpha_selection),
                skip_duplicates=skip_duplicates)


class MovieRfTemplate(dj.Computed):
    database = ""
    _traces_prefix = 'pp_'

    @property
    def definition(self):
        definition = """
        # Spatio-temporal RF from a movie, at the penalty selected by the prediction of the test repeats
        -> self.params_table
        -> self.traces_table
        ---
        rf: <npy@processed>  # STRF (n_t, ny, nx[, n_colors]), response in units of its std per stimulus std
        rf_time: <blob>  # Time of the RF frames relative to the response in seconds
        intercept = NULL: float32  # Intercept of the model at the best penalty
        best_alpha_idx: int32  # Index of the selected penalty in `alphas` of the params (see alpha_selection)
        best_alpha = NULL: float32  # Selected penalty
        best_cc = NULL: float32  # Mean test correlation of prediction and response at the selected penalty
        test_cc: <blob>  # Test correlation per penalty and test repeat (n_alphas, n_repeats)
        test_mse: <blob>  # Test MSE per penalty and test repeat (n_alphas, n_repeats), response in units of its std
        frac_nonzero: <blob>  # Fraction of non-zero weights per penalty
        response_reliability = NULL: float32  # Mean correlation between the response repeats to the test sequence
        fit_info: <blob>  # Solver info per penalty (group lasso: n_iter, converged, res)
        """
        return definition

    @property
    @abstractmethod
    def params_table(self):
        pass

    @property
    @abstractmethod
    def stimulus_table(self):
        pass

    @property
    @abstractmethod
    def presentation_table(self):
        pass

    @property
    @abstractmethod
    def traces_table(self):
        pass

    @property
    def key_source(self):
        try:
            return per_presentation_key_source(self.params_table, self.traces_table)
        except (AttributeError, TypeError):
            pass

    # Tripartite make (as FastStaTemplate): the computation runs outside of the database transaction.

    def make_fetch(self, key: dict) -> tuple:
        """Fetch the trigger times and the traces of all ROIs of a presentation."""
        triggertimes = load_array((self.presentation_table() & key).fetch1('triggertimes'))
        rf_keys, trace_t0s, trace_dts, traces = (self.traces_table() & key).to_arrays(
            self._traces_prefix + 'trace_t0', self._traces_prefix + 'trace_dt', self._traces_prefix + 'trace',
            include_key=True, order_by='KEY')
        return _FetchedData(triggertimes=triggertimes, rf_keys=list(rf_keys), trace_t0s=trace_t0s,
                            trace_dts=trace_dts, traces=list(traces)),

    def make_compute(self, key: dict, fetched: _FetchedData) -> tuple:
        """Fit the RFs of all ROIs of a presentation."""
        data = fetched.data
        if len(data['rf_keys']) == 0:
            return [],

        params = self._fetch_params(key)
        movie = self._get_movie(key, params)
        npt, n_trig_movie = movie['nframes_per_trigger'], movie['n_triggers']

        triggertimes = np.asarray(data['triggertimes'], dtype=float)
        if triggertimes.size > n_trig_movie:
            warnings.warn(f'{key}: {triggertimes.size} triggers, but the movie has {n_trig_movie}: using the first.')
        n_trig = min(triggertimes.size, n_trig_movie)
        frame_times = mru.get_frame_times(triggertimes[:n_trig], npt)
        train_mask, test_frames = mru.get_block_frames(movie['trigger_blocks'], n_trig, npt)
        if len(test_frames) == 0:
            raise ValueError(f'{key}: no complete test block recorded ({n_trig} of {n_trig_movie} triggers).')

        responses = np.stack([
            self._prepare_response(np.arange(trace.size) * dt + t0, trace, frame_times, params)
            for trace, t0, dt in zip(data['traces'], data['trace_t0s'], data['trace_dts'])], axis=1)

        t_start = time.time()
        res = mru.fit_movie_rfs(
            movie['features'][:frame_times.size], responses, train_mask, test_frames, method=params['method'],
            alphas_rel=params['alphas'], n_eval_skip=movie['n_eval_skip'], group_size=movie['n_colors'],
            solver_kw=params['solver_kw'] if params['method'] == 'group_lasso' else None,
            cache=movie['ridge_cache'], smooth_rel=float(params.get('smooth_s') or 0.),
            basis_shape=tuple(b.shape[1] for b in movie['bases']) + (movie['n_colors'],),
            alpha_selection=params.get('alpha_selection') or 'roi')
        fit_time_s = time.time() - t_start

        alphas = np.asarray(params['alphas'], dtype=float)
        entries = []
        for i, rf_key in enumerate(data['rf_keys']):
            best = int(res['best_idx'][i])
            if best < 0:
                print(f"Skipping {rf_key}: no penalty with a valid test correlation (e.g. constant response).")
                continue
            strf = mru.basis_to_strf(res['weights'][i, [best]], *movie['bases'])[0]
            if movie['n_colors'] == 1:
                strf = strf[..., 0]
            infos = res['infos'][i]
            fit_info = dict(fit_time_s=fit_time_s, n_rois=len(data['rf_keys']), n_train_frames=int(train_mask.sum()))
            if infos:
                fit_info.update({k: np.array([d[k] for d in infos]) for k in ('n_iter', 'converged', 'res')})
            entries.append(dict(
                **{**key, **rf_key}, rf=strf.astype(np.float32), rf_time=movie['rf_time'],
                intercept=_finite_or_none(res['intercepts'][i, best]), best_alpha_idx=best,
                best_alpha=float(alphas[best]), best_cc=_finite_or_none(np.nanmean(res['test_cc'][i, best])),
                test_cc=res['test_cc'][i].astype(np.float32), test_mse=res['test_mse'][i].astype(np.float32),
                frac_nonzero=res['frac_nonzero'][i].astype(np.float32),
                response_reliability=_finite_or_none(res['reliability'][i]),
                fit_info=fit_info))
        return entries,

    def make_insert(self, key: dict, rf_entries: list) -> None:
        if rf_entries:
            self.insert(rf_entries)

    def _fetch_params(self, key: dict) -> dict:
        params = (self.params_table() & key).fetch1()
        params['alphas'] = np.atleast_1d(np.asarray(load_array(params['alphas']), dtype=float))
        return params

    def _get_movie(self, key: dict, params: dict) -> dict:
        """Preprocessed movie and its features on the STRF basis, cached for the presentations of the same stimulus
        and parameters (the stimulus does not change)."""
        cache_key = (_table_name(self.stimulus_table), key['stim_name'], key['movie_rf_params_id'],
                     tuple(sorted((k, repr(v)) for k, v in params.items())))
        if cache_key in _MOVIE_CACHE:
            return _MOVIE_CACHE[cache_key]
        _MOVIE_CACHE.clear()  # One movie at a time

        stim, stim_dict, trigger_rate = (self.stimulus_table() & dict(stim_name=key['stim_name'])).fetch1(
            'stim_trace', 'stim_dict', 'framerate')
        if stim is None:
            raise ValueError(f"Stimulus {key['stim_name']} has no movie in stim_trace, see `attach_movie`.")
        stim_dict = stim_dict or {}
        for k in ('nframes_per_trigger', 'trigger_blocks'):
            if k not in stim_dict:
                raise ValueError(f"stim_dict of {key['stim_name']} misses {k!r}, see `attach_movie`.")
        if not trigger_rate or trigger_rate <= 0:
            raise ValueError(f"Stimulus {key['stim_name']} needs its trigger rate as framerate.")

        stim = mru.as_color_movie(load_array(stim))
        stim, npt = mru.downsample_movie(stim, int(stim_dict['nframes_per_trigger']), params['stim_downsample'])
        n_triggers = stim.shape[0] // npt
        dt = 1. / (trigger_rate * npt)
        shifts, rf_time = mru.get_rf_shifts(dt, params['filter_dur_s_past'], params['filter_dur_s_future'])

        train_mask, _ = mru.get_block_frames(stim_dict['trigger_blocks'], n_triggers, npt)
        stim = mru.standardize_movie(stim[:n_triggers * npt], train_mask)
        bases = (mru.bspline_basis(shifts.size, params['df_t']), mru.bspline_basis(stim.shape[1], params['df_s']),
                 mru.bspline_basis(stim.shape[2], params['df_s']))
        n_features = int(np.prod([b.shape[1] for b in bases]) * stim.shape[3])
        if params['method'] == 'ridge' and n_features > MAX_FEATURES_RIDGE:
            raise ValueError(f'{n_features} features are too many for ridge (max {MAX_FEATURES_RIDGE}): use fewer '
                             f'basis functions (df_t, df_s) or bin the movie.')

        movie = dict(features=mru.compute_basis_features(stim, shifts, *bases), bases=bases,
                     rf_time=rf_time.astype(np.float32), nframes_per_trigger=npt, n_triggers=n_triggers,
                     trigger_blocks=stim_dict['trigger_blocks'], n_colors=stim.shape[3],
                     n_eval_skip=int(np.sum(rf_time <= 0)), ridge_cache={})
        _MOVIE_CACHE[cache_key] = movie
        return movie

    @staticmethod
    def _prepare_response(tracetime: np.ndarray, trace: np.ndarray, frame_times: np.ndarray, params: dict):
        """Response (e.g. positive gradient of the trace) averaged per movie frame; NaN where the trace does not
        cover a frame."""
        tracetime, trace = preprocess_trace(tracetime, trace, fupsample_trace=params['fupsample_trace'],
                                            fit_kind=params['fit_kind'])
        aligned, _, _, _ = align_trace_to_stim(stimtime=frame_times, trace=trace, tracetime=tracetime)
        return aligned

    def plot1(self, key: dict | None = None) -> None:
        """Spatial RF at the peak of each color, temporal RF at the peak pixel, and test correlation vs. penalty."""
        key = get_primary_key(table=self, key=key)
        rf, rf_time, test_cc, best = (self & key).fetch1('rf', 'rf_time', 'test_cc', 'best_alpha_idx')
        rf, rf_time, test_cc = mru.as_color_movie(load_array(rf)), load_array(rf_time), load_array(test_cc)
        alphas = self._fetch_params(key)['alphas']

        n_colors = rf.shape[3]
        fig, axs = plt.subplots(1, n_colors + 2, figsize=(3 * (n_colors + 2), 3))
        vabsmax = np.nanmax(np.abs(rf)) if np.any(np.isfinite(rf)) else 1.
        for c in range(n_colors):
            t, y, x = np.unravel_index(np.nanargmax(np.abs(rf[..., c])), rf.shape[:3]) \
                if np.any(np.isfinite(rf[..., c])) else (0, 0, 0)
            axs[c].imshow(rf[t, :, :, c], cmap='RdBu_r', vmin=-vabsmax, vmax=vabsmax, origin='lower')
            axs[c].set_title(f'color {c}, t={rf_time[t]:.2f} s')
            axs[n_colors].plot(rf_time, rf[:, y, x, c], label=f'color {c}')
        axs[n_colors].axvline(0, c='k', lw=0.5)
        axs[n_colors].set(xlabel='Time (s)', title='tRF at peak pixel')
        axs[n_colors].legend()
        ax = axs[n_colors + 1]
        ax.semilogx(alphas, test_cc, c='gray', alpha=0.5)
        ax.semilogx(alphas, np.nanmean(test_cc, axis=1), c='k')
        if best >= 0:
            ax.axvline(alphas[best], c='r', ls='--')
        ax.set(xlabel='alpha', ylabel='test cc', title='Penalty')
        plt.tight_layout()
        plt.show()

    def plot(self, restriction=None) -> None:
        """Histograms of the test correlation and of the response reliability."""
        best_cc, reliability = (self & (restriction or {})).to_arrays('best_cc', 'response_reliability')
        fig, axs = plt.subplots(1, 3, figsize=(10, 3))
        best_cc, reliability = np.asarray(best_cc, dtype=float), np.asarray(reliability, dtype=float)
        axs[0].hist(best_cc[np.isfinite(best_cc)], bins=30)
        axs[0].set(xlabel='best test cc')
        axs[1].hist(reliability[np.isfinite(reliability)], bins=30)
        axs[1].set(xlabel='response reliability')
        axs[2].scatter(reliability, best_cc, s=3)
        axs[2].set(xlabel='response reliability', ylabel='best test cc')
        plt.tight_layout()
        plt.show()


def _finite_or_none(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None
