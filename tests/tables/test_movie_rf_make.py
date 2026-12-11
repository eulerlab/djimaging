import inspect

import numpy as np
import pytest

from djimaging.tables.receptivefield import movie_rf
from djimaging.tables.receptivefield.movie_rf import MovieRfTemplate
from djimaging.utils.receptive_fields import movie_rf_utils as mru
from tests.tables._fake_dj import FakeRel

TRIGGER_BLOCKS = {'test1': (0, 2), 'train1': (2, 10), 'test2': (10, 12), 'train2': (12, 20), 'test3': (20, 22)}
N_CLIPS, NPT, CLIP_S = 22, 90, 3.  # 90 frames per 3 s clip: 30 Hz


def _params(**kwargs):
    params = dict(stim_name='mc', movie_rf_params_id=1, method='ridge', fit_kind='gradient', fupsample_trace=2,
                  stim_downsample=2, filter_dur_s_past=0.4, filter_dur_s_future=0.1, df_t=0, df_s=5,
                  alphas=np.logspace(-3, 2, 6), solver_kw=dict(num_iters=1000))
    params.update(kwargs)
    return params


def _simulate(rng, n_rois=3):
    """Movie with repeated test clips, and traces whose positive gradient follows a known RF."""
    from scipy.ndimage import gaussian_filter
    clips = gaussian_filter(rng.normal(size=(N_CLIPS, NPT, 10, 10, 2)), sigma=(0, 1, 1.5, 1.5, 0))
    clips[10:12] = clips[0:2]  # test repeats
    clips[20:22] = clips[0:2]
    movie = clips.reshape(-1, 10, 10, 2).astype(np.float32)

    # Response at 15 Hz from the downsampled, standardized movie and an RF centered at pixel (4, 6) with 2 frames lag
    stim, npt = mru.downsample_movie(movie, NPT, 2)
    stim = mru.standardize_movie(stim)
    yy, xx = np.mgrid[:10, :10]
    srf = np.exp(-((yy - 4) ** 2 + (xx - 6) ** 2) / 4.)
    drive = np.zeros(stim.shape[0])
    drive[2:] = np.einsum('tyxc,yx,c->t', stim[:-2], srf, [1., 0.5])
    drive = np.maximum(drive, 0)

    # Trace sampled at 30 Hz from 1 s before to 1 s after the stimulus: its gradient is the drive (plus noise)
    dt = 1 / 30.
    t_frames = np.arange(stim.shape[0]) / 15.
    tracetime = np.arange(-1., N_CLIPS * CLIP_S + 1., dt)
    traces = []
    for _ in range(n_rois):
        rate = np.interp(tracetime, t_frames, drive) + 0.3 * rng.normal(size=tracetime.size) ** 2
        traces.append(np.cumsum(rate).astype(np.float32))
    return movie, traces, tracetime


class _Table(MovieRfTemplate):
    params_table = None
    stimulus_table = None
    presentation_table = None
    traces_table = None


def _make_table(movie, params, trigger_rate=1. / CLIP_S):
    table = object.__new__(_Table)
    table.params_table = FakeRel(row=params)
    table.stimulus_table = FakeRel(row=dict(
        stim_trace=movie, framerate=trigger_rate,
        stim_dict=dict(nframes_per_trigger=NPT, trigger_blocks=TRIGGER_BLOCKS, pix_scale_x_um=25.,
                       pix_scale_y_um=25.)))
    return table


def _fetched(traces, tracetime, triggertimes):
    return movie_rf._FetchedData(
        triggertimes=triggertimes, rf_keys=[dict(roi_id=i + 1) for i in range(len(traces))],
        trace_t0s=np.full(len(traces), tracetime[0]), trace_dts=np.full(len(traces), tracetime[1] - tracetime[0]),
        traces=traces)


def test_make_is_tripartite():
    assert 'make' not in vars(MovieRfTemplate)
    assert inspect.isgeneratorfunction(MovieRfTemplate.make)


@pytest.mark.parametrize('method', ['ridge', 'group_lasso'])
def test_make_compute_recovers_rf(method):
    if method == 'group_lasso':
        pytest.importorskip('jax')
    rng = np.random.default_rng(0)
    movie, traces, tracetime = _simulate(rng)
    movie_rf._MOVIE_CACHE.clear()
    params = _params(method=method, alphas=np.logspace(-3, 2, 6) if method == 'ridge' else np.logspace(-2, 0, 4))
    table = _make_table(movie, params)
    key = dict(stim_name='mc', movie_rf_params_id=1, field_id=1)
    triggertimes = np.arange(N_CLIPS) * CLIP_S + 0.002

    entries, = table.make_compute(key, _fetched(traces, tracetime, triggertimes))
    assert len(entries) == len(traces)
    for entry in entries:
        assert entry['rf'].shape == (9, 10, 10, 2)  # 0.4 s past + 0.1 s future at 15 Hz: 6 + 1 + 2 frames
        np.testing.assert_allclose(entry['rf_time'], np.arange(-6, 3) / 15., atol=1e-6)
        assert entry['test_cc'].shape == (params['alphas'].size, 3)
        assert entry['best_cc'] > 0.5
        assert entry['response_reliability'] > 0.5
        # RF peak at the simulated position and lag, green stronger than UV
        t, y, x, c = np.unravel_index(np.argmax(np.abs(entry['rf'])), entry['rf'].shape)
        # The lag is within one frame: the simulated trace samples at frame borders are averaged into the
        # preceding frame (align_trace_to_stim, as for FastSta), which shifts the response by up to one frame.
        # The peak pixel is within one pixel: 5 splines over 10 pixels (knots 2.5 pixels apart).
        assert abs(int(y) - 4) <= 1 and abs(int(x) - 6) <= 1 and int(c) == 0
        assert -2 / 15. - 1e-6 <= entry['rf_time'][t] <= -1 / 15. + 1e-6
        if method == 'group_lasso':
            assert entry['fit_info']['n_iter'].shape == (4,)

    # The movie features are cached for further presentations of the stimulus
    assert len(movie_rf._MOVIE_CACHE) == 1


def test_make_compute_with_truncated_recording():
    rng = np.random.default_rng(1)
    movie, traces, tracetime = _simulate(rng, n_rois=1)
    movie_rf._MOVIE_CACHE.clear()
    table = _make_table(movie, _params())
    key = dict(stim_name='mc', movie_rf_params_id=1, field_id=1)
    # Only 15 clips recorded: test3 is missing, train2 truncated
    entries, = table.make_compute(key, _fetched(traces, tracetime, np.arange(15) * CLIP_S))
    assert entries[0]['test_cc'].shape == (6, 2)

    # Without a complete test block, the presentation fails
    with pytest.raises(ValueError, match='no complete test block'):
        table.make_compute(key, _fetched(traces, tracetime, np.arange(1) * CLIP_S))


def test_movie_without_blocks_is_rejected():
    movie_rf._MOVIE_CACHE.clear()
    table = _make_table(np.zeros((NPT * 4, 10, 10, 2), np.float32), _params())
    table.stimulus_table.rows[0]['stim_dict'] = dict(nframes_per_trigger=NPT)
    with pytest.raises(ValueError, match='trigger_blocks'):
        table._get_movie(dict(stim_name='mc', movie_rf_params_id=1), table._fetch_params({}))


def test_ridge_refuses_too_many_features():
    movie_rf._MOVIE_CACHE.clear()
    table = _make_table(np.zeros((NPT * 22, 10, 10, 2), np.float32), _params(df_s=0, filter_dur_s_past=50.))
    with pytest.raises(ValueError, match='too many for ridge'):
        table._get_movie(dict(stim_name='mc', movie_rf_params_id=1), table._fetch_params({}))


class _FakeStimulus(FakeRel):
    def update1(self, entry):
        self.updated = entry


def test_attach_movie():
    from djimaging.utils.stimulator import mouse_cam_stim_dict
    stimulus = _FakeStimulus(row=dict(stim_trace=None, stim_dict=dict(stim_name_list=['MouseCam_Right'])))
    movie = np.zeros((6, 2, 2, 2), np.float32)
    assert movie_rf.attach_movie(stimulus, 'mc02', movie, mouse_cam_stim_dict(bin_xy=2), trigger_rate=0.2,
                                 movie_file='/data/MC2.npy')
    entry = stimulus.updated
    assert entry['stim_name'] == 'mc02' and entry['framerate'] == 0.2 and entry['stim_trace'] is not None
    assert entry['stim_dict']['stim_name_list'] == ['MouseCam_Right']  # existing entries are kept
    assert entry['stim_dict']['movie_file'] == '/data/MC2.npy' and entry['stim_dict']['pix_scale_x_um'] == 25.
    assert 'stim_path' not in entry

    # An attached movie is only replaced with overwrite
    stimulus = _FakeStimulus(row=dict(stim_trace=movie, stim_dict={}))
    assert not movie_rf.attach_movie(stimulus, 'mc02', movie, mouse_cam_stim_dict())
    with pytest.raises(ValueError, match='misses'):
        movie_rf.attach_movie(stimulus, 'mc02', movie, dict(nframes_per_trigger=150), overwrite=True)


@pytest.mark.parametrize('method', ['ridge', 'group_lasso'])
def test_make_compute_field_selection_and_smoothness(method):
    if method == 'group_lasso':
        pytest.importorskip('jax')
    rng = np.random.default_rng(2)
    movie, traces, tracetime = _simulate(rng)
    movie_rf._MOVIE_CACHE.clear()
    alphas = np.logspace(-3, 2, 6) if method == 'ridge' else np.logspace(-3, 0, 4)
    params = _params(method=method, alphas=alphas, smooth_s=0.1, alpha_selection='field')
    table = _make_table(movie, params)
    key = dict(stim_name='mc', movie_rf_params_id=1, field_id=1)
    entries, = table.make_compute(key, _fetched(traces, tracetime, np.arange(N_CLIPS) * CLIP_S + 0.002))
    best = {e['best_alpha_idx'] for e in entries}
    assert len(best) == 1  # one penalty for the presentation
    # Undefined test cc (constant prediction, e.g. all weights zero) counts as 0
    mean_cc = np.mean([np.nan_to_num(np.nanmean(e['test_cc'], axis=1), nan=0.) for e in entries], axis=0)
    assert best == {int(np.argmax(mean_cc))}
    for entry in entries:
        t, y, x, c = np.unravel_index(np.argmax(np.abs(entry['rf'])), entry['rf'].shape)
        assert abs(int(y) - 4) <= 1 and abs(int(x) - 6) <= 1 and int(c) == 0


def test_add_default_smoothness_and_selection_defaults():
    class _Params(movie_rf.MovieRfParamsTemplate):
        stimulus_table = None

    inserted = []
    params = object.__new__(_Params)
    params.insert1 = lambda row, **kw: inserted.append(row)
    params.add_default(stim_names=['mc'], method='group_lasso')
    params.add_default(stim_names=['mc'], method='ridge', alpha_selection='roi')
    assert inserted[0]['smooth_s'] == 0.1 and inserted[0]['alpha_selection'] == 'field'
    assert inserted[1]['smooth_s'] == 0. and inserted[1]['alpha_selection'] == 'roi'
    with pytest.raises(ValueError, match='alpha_selection'):
        params.add_default(stim_names=['mc'], alpha_selection='best')
