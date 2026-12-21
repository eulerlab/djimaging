"""FastSta tables without a database: parameter preparation, the STA computation in make_compute and the quality."""
import numpy as np
import pytest

from djimaging.tables.receptivefield.fast_sta import FastStaParamsTemplate, FastStaQualityTemplate, \
    FastStaTemplate, _FetchedData
from djimaging.utils.receptive_fields.fit_rf_utils import compute_whitening_matrix
from djimaging.utils.receptive_fields.preprocess_rf_utils import preprocess_stimulus
from tests.tables._fake_dj import FakeRel, InsertRecorder, make_fake

FRAME_DT = 0.05  # Duration of one stimulus frame
STIM_T0 = 1.0  # Time of the first trigger


def _noise_stim(n_frames, n_pix=6, seed=0):
    return np.random.default_rng(seed).integers(0, 2, size=(n_frames, n_pix)).astype(float)


def _sta_params(stim, triggertimes, nframes_per_trigger=1, fupsample_stim=1, filter_dur_s_past=0.5,
                fit_kind='trace', fupsample_trace=1):
    """As `FastStaTemplate.prepare_sta_params` returns them for a params entry made by `add_default`."""
    x_stimulus, rf_time, dims, burn_in, shift, dt, _ = FastStaParamsTemplate.prepare_stimulus(
        stim=stim, triggertimes=triggertimes, nframes_per_trigger=nframes_per_trigger,
        fupsample_stim=fupsample_stim, filter_dur_s_past=filter_dur_s_past, filter_dur_s_future=0.)
    return dict(
        x_stimulus=np.ascontiguousarray(x_stimulus.astype(np.float32)), rf_time=rf_time, burn_in=burn_in,
        shift=shift, dims=dims, dt=dt, fupsample_trace=fupsample_trace, fupsample_stim=fupsample_stim,
        nframes_per_trigger=nframes_per_trigger, fit_kind=fit_kind, lowpass_cutoff=0.,
        pre_blur_sigma_s=0., post_blur_sigma_s=0., whitening_matrix=None)


def _response(stim, tracetime, pixel, lag_s, offset=0.5):
    """Response that copies `pixel` of the stimulus frame shown `lag_s` earlier (zero outside the stimulus)."""
    frame = np.floor((tracetime - lag_s - STIM_T0) / FRAME_DT).astype(int)
    valid = (frame >= 0) & (frame < stim.shape[0])
    return offset + np.where(valid, stim[np.clip(frame, 0, stim.shape[0] - 1), pixel], 0.)


def _fetched(triggertimes, traces, trace_t0s, trace_dt, sta_params, n_jobs=2):
    return _FetchedData(
        triggertimes=triggertimes, rf_keys=[dict(roi_id=i + 1) for i in range(len(traces))],
        trace_t0s=np.asarray(trace_t0s, dtype=float), trace_dts=np.full(len(traces), trace_dt), traces=traces,
        unhashed=dict(sta_params=sta_params, n_jobs=n_jobs))


def _sta_table(**attrs):
    table = make_fake(FastStaTemplate, ['make_fetch', 'make_compute', 'make_insert', '_compute_entries',
                                        '_select_params', 'prepare_sta_params'], _traces_prefix='pp_', **attrs)
    # Static methods, set on the instance so that they are not bound.
    table._get_stimtime = FastStaTemplate._get_stimtime
    table._prepare_trace = FastStaTemplate._prepare_trace
    return table


# make_compute: recovery of a known filter
@pytest.mark.parametrize('nframes_per_trigger, fupsample_stim', [(1, 1), (2, 1), (1, 3), (2, 2)])
def test_make_compute_recovers_lag_and_pixel(nframes_per_trigger, fupsample_stim):
    n_frames, pixel, lag_s = 1200, 2, 3 * FRAME_DT
    stim = _noise_stim(n_frames)
    triggertimes = STIM_T0 + np.arange(n_frames // nframes_per_trigger) * FRAME_DT * nframes_per_trigger
    sta_params = _sta_params(stim, triggertimes, nframes_per_trigger, fupsample_stim)

    trace_dt = 0.005
    tracetime = np.arange(-0.4, n_frames * FRAME_DT + 1.5, trace_dt) + 0.0012
    trace = _response(stim, tracetime, pixel, lag_s).astype(np.float32)
    fetched = _fetched(triggertimes, [trace], [tracetime[0]], trace_dt, sta_params)

    (entries,) = _sta_table().make_compute(dict(field_id=1), fetched)

    assert len(entries) == 1
    entry = entries[0]
    assert entry['field_id'] == 1 and entry['roi_id'] == 1
    rf = entry['rf']
    assert rf.shape == sta_params['dims'] == (sta_params['rf_time'].size, 6)
    i_t, i_pix = np.unravel_index(np.argmax(np.abs(rf)), rf.shape)
    assert i_pix == pixel
    assert sta_params['rf_time'][i_t] == pytest.approx(-lag_s, abs=1e-6)
    # Binary stimulus in {-1, 1}, response 0.5 + (x + 1) / 2: STA = E[x y] / E[y] = 0.5 at the true lag.
    assert rf[i_t, i_pix] == pytest.approx(0.5, abs=0.05)
    other = np.delete(rf, pixel, axis=1)
    assert np.max(np.abs(other)) < 0.2


def test_make_compute_trace_onset_shifts_with_t0():
    """Traces with different t0 (e.g. scan line offsets) are aligned with their own time."""
    n_frames, pixel, lag_s = 1000, 4, 5 * FRAME_DT
    stim = _noise_stim(n_frames, seed=1)
    triggertimes = STIM_T0 + np.arange(n_frames) * FRAME_DT
    sta_params = _sta_params(stim, triggertimes)
    trace_dt = 0.01
    base = np.arange(0, n_frames * FRAME_DT + 1.0, trace_dt) + 0.0031
    traces, t0s = [], []
    for t0 in (0.5, 0.52):
        traces.append(_response(stim, base + t0, pixel, lag_s).astype(np.float32))
        t0s.append(t0)

    (entries,) = _sta_table().make_compute(dict(field_id=1), _fetched(triggertimes, traces, t0s, trace_dt, sta_params))

    assert [e['roi_id'] for e in entries] == [1, 2]
    for entry in entries:
        i_t, i_pix = np.unravel_index(np.argmax(np.abs(entry['rf'])), entry['rf'].shape)
        assert (i_pix, sta_params['rf_time'][i_t]) == (pixel, pytest.approx(-lag_s))


def test_make_compute_skips_rfs_with_nans(capsys):
    n_frames = 400
    stim = _noise_stim(n_frames)
    triggertimes = STIM_T0 + np.arange(n_frames) * FRAME_DT
    sta_params = _sta_params(stim, triggertimes)
    trace_dt = 0.01
    tracetime = np.arange(0, n_frames * FRAME_DT + 1.0, trace_dt) + 0.5
    good = _response(stim, tracetime, 0, FRAME_DT).astype(np.float32)
    # The second trace starts 5 s after the first one: early stimulus frames have no trace sample (NaN).
    fetched = _fetched(triggertimes, [good, good.copy()], [tracetime[0], tracetime[0] + 5.], trace_dt, sta_params)

    (entries,) = _sta_table().make_compute(dict(field_id=1), fetched)

    assert [e['roi_id'] for e in entries] == [1]
    assert 'RF contains NaNs' in capsys.readouterr().out


def test_make_compute_all_nan_and_no_traces(capsys):
    n_frames = 200
    stim = _noise_stim(n_frames)
    triggertimes = STIM_T0 + np.arange(n_frames) * FRAME_DT
    sta_params = _sta_params(stim, triggertimes)
    trace = np.ones(300, dtype=np.float32)
    table = _sta_table()

    (entries,) = table.make_compute(dict(field_id=1), _fetched(triggertimes, [trace], [100.], 0.01, sta_params))
    assert entries == []
    assert 'All RFs contain NaNs' in capsys.readouterr().out

    (entries,) = table.make_compute(dict(field_id=1), _fetched(triggertimes, [], [], 0.01, sta_params))
    assert entries == []


def test_make_compute_prepares_params_if_not_precomputed():
    n_frames = 300
    stim = _noise_stim(n_frames)
    triggertimes = STIM_T0 + np.arange(n_frames) * FRAME_DT
    sta_params = _sta_params(stim, triggertimes)
    calls = []

    def prepare_sta_params(*restrictions):
        calls.append(restrictions)
        return sta_params

    tracetime = np.arange(0, n_frames * FRAME_DT + 1., 0.01) + 0.5
    trace = _response(stim, tracetime, 1, FRAME_DT).astype(np.float32)
    table = _sta_table()
    table.prepare_sta_params = prepare_sta_params
    (entries,) = table.make_compute(
        dict(field_id=3), _fetched(triggertimes, [trace], [tracetime[0]], 0.01, sta_params=None))
    assert calls == [(dict(field_id=3),)]
    assert len(entries) == 1


@pytest.mark.parametrize('nframes_per_trigger, fupsample_stim', [(1, 1), (3, 1), (1, 4), (2, 3)])
def test_get_stimtime_matches_design_matrix_frames(nframes_per_trigger, fupsample_stim):
    """The frame times in make_compute must be those of the rows of the design matrix (`preprocess_stimulus`)."""
    n_trig = 50
    triggertimes = 2. + np.arange(n_trig) * 0.2
    stim = _noise_stim(n_trig * nframes_per_trigger)
    stimtime_params, stim_up = preprocess_stimulus(stim, triggertimes, nframes_per_trigger, fupsample_stim)
    sta_params = dict(x_stimulus=np.zeros((stim_up.shape[0], 3)), nframes_per_trigger=nframes_per_trigger,
                      fupsample_stim=fupsample_stim)

    stimtime = FastStaTemplate._get_stimtime(triggertimes, sta_params, dict())

    np.testing.assert_allclose(stimtime, stimtime_params, atol=1e-9)


def test_get_stimtime_warns_and_truncates_if_more_triggers_than_frames():
    triggertimes = np.arange(30) * 0.1
    sta_params = dict(x_stimulus=np.zeros((20, 3)), nframes_per_trigger=1, fupsample_stim=1)
    with pytest.warns(UserWarning, match='differs from the design matrix'):
        stimtime = FastStaTemplate._get_stimtime(triggertimes, sta_params, dict())
    np.testing.assert_allclose(stimtime, triggertimes[:20])


def test_prepare_trace_rejects_trace_longer_than_design_matrix():
    stimtime = np.arange(100) * 0.1
    tracetime = np.arange(0, 10, 0.02)
    trace = np.random.default_rng(0).random(tracetime.size)
    aligned = FastStaTemplate._prepare_trace(tracetime, trace, stimtime, 100, 1, 'trace', 0, 0, 0)
    assert aligned.dtype == np.float32 and aligned.size == 100
    with pytest.raises(AssertionError):
        FastStaTemplate._prepare_trace(tracetime, trace, stimtime, 99, 1, 'trace', 0, 0, 0)


# make_fetch / make_insert
def test_make_fetch_collects_presentation_data():
    triggertimes = np.arange(10.)
    traces_rows = [dict(field_id=1, roi_id=i, pp_trace_t0=0.1 * i, pp_trace_dt=0.01, pp_trace=np.full(5, i, float))
                   for i in (1, 2)]
    table = _sta_table(presentation_table=FakeRel(row=dict(triggertimes=triggertimes)),
                       traces_table=FakeRel(rows=traces_rows, primary_key=['field_id', 'roi_id']))

    (fetched,) = table.make_fetch(dict(field_id=1), sta_params='params', n_jobs=4)

    assert isinstance(fetched, _FetchedData)
    data = fetched.data
    np.testing.assert_array_equal(data['triggertimes'], triggertimes)
    assert data['rf_keys'] == [dict(field_id=1, roi_id=1), dict(field_id=1, roi_id=2)]
    np.testing.assert_allclose(data['trace_t0s'], [0.1, 0.2])
    np.testing.assert_allclose(data['trace_dts'], [0.01, 0.01])
    assert isinstance(data['traces'], list) and len(data['traces']) == 2
    assert data['sta_params'] == 'params' and data['n_jobs'] == 4


def test_make_insert_only_if_entries():
    inserted = []
    table = _sta_table()
    table.insert = inserted.append
    table.make_insert(dict(), [])
    assert inserted == []
    table.make_insert(dict(), [dict(roi_id=1)])
    assert inserted == [[dict(roi_id=1)]]


# prepare_sta_params
def _params_row(x_stimulus, whiten=0, whiten_reg=1e-3):
    return dict(x_stimulus=x_stimulus, dt=0.05, rf_time=np.arange(-3, 1) * 0.05, burn_in=4, shift=0, dims=(4, 3),
                fupsample_stim=1, fupsample_trace=10, fit_kind='gradient', lowpass_cutoff=0., pre_blur_sigma_s=0.,
                post_blur_sigma_s=0., whiten=whiten, whiten_reg=whiten_reg)


@pytest.mark.parametrize('whiten', [0, 1])
def test_prepare_sta_params(whiten):
    x_stimulus = np.random.default_rng(0).normal(size=(100, 12))  # float64, as stored
    params_table = FakeRel(row=_params_row(x_stimulus, whiten=whiten, whiten_reg=0.1),
                           stimulus_table=FakeRel(row=dict(stim_dict=dict(nframes_per_trigger=np.int64(2)))))
    table = _sta_table(params_table=params_table, key_source=FakeRel())

    sta_params = table.prepare_sta_params(dict(field_id=1))

    x = sta_params['x_stimulus']
    assert x.dtype == np.float32 and x.flags['C_CONTIGUOUS']
    np.testing.assert_allclose(x, x_stimulus, rtol=1e-6)
    assert sta_params['nframes_per_trigger'] == 2 and type(sta_params['nframes_per_trigger']) is int
    assert sta_params['dims'] == (4, 3) and sta_params['fit_kind'] == 'gradient'
    if whiten:
        np.testing.assert_allclose(sta_params['whitening_matrix'], compute_whitening_matrix(x, reg=0.1), rtol=1e-5)
    else:
        assert sta_params['whitening_matrix'] is None


def test_prepare_sta_params_default_nframes_per_trigger():
    params_table = FakeRel(row=_params_row(np.zeros((10, 12))), stimulus_table=FakeRel(row=dict(stim_dict=dict())))
    table = _sta_table(params_table=params_table, key_source=FakeRel())
    assert table.prepare_sta_params()['nframes_per_trigger'] == 1


def test_select_params_requires_single_param_set():
    params_table = FakeRel(rows=[dict(dnoise_params_id=1), dict(dnoise_params_id=2)])
    table = _sta_table(params_table=params_table, key_source=FakeRel())
    with pytest.raises(NotImplementedError, match='Only one parameter set supported, but the restrictions select 2'):
        table.prepare_sta_params()


class _RestrictableRel(FakeRel):
    """Relation whose restriction by the key source (`empty_rel`) is empty, e.g. a params table without traces."""

    def __init__(self, rows, empty_rel):
        super().__init__(rows=rows)
        self.empty_rel = empty_rel

    def __and__(self, other):
        return FakeRel(rows=[]) if other is self.empty_rel else self


def test_select_params_no_input_traces():
    """A parameter set exists, but no presentation with input traces: not reported as several parameter sets."""
    key_source = FakeRel(rows=[])
    params_table = _RestrictableRel(rows=[dict(dnoise_params_id=1)], empty_rel=key_source)
    table = _sta_table(params_table=params_table, key_source=key_source, traces_table=FakeRel())
    with pytest.raises(ValueError, match='No input traces found'):
        table.prepare_sta_params(dict(dnoise_params_id=1))


def test_select_params_no_param_set():
    table = _sta_table(params_table=FakeRel(rows=[]), key_source=FakeRel(rows=[]), traces_table=FakeRel())
    with pytest.raises(ValueError, match='No parameter set'):
        table.prepare_sta_params(dict(dnoise_params_id=3))


def test_populate_without_input_traces_warns_and_does_nothing():
    key_source = FakeRel(rows=[])
    params_table = _RestrictableRel(rows=[dict(dnoise_params_id=1)], empty_rel=key_source)
    table = make_fake(FastStaTemplate, ['populate'], params_table=params_table, key_source=key_source,
                      traces_table=FakeRel())
    with pytest.warns(UserWarning, match='no input traces found'):
        result = table.populate(dict(dnoise_params_id=1))
    assert result == {"success_count": 0, "error_list": []}


# FastStaParams.add_default
class _FakeParams(InsertRecorder):
    add_default = FastStaParamsTemplate.add_default
    prepare_stimulus = staticmethod(FastStaParamsTemplate.prepare_stimulus)
    primary_key = ['stim_name', 'dnoise_params_id']

    def __init__(self, stim_row, presentation_rows=(), existing=()):
        super().__init__()
        self.stimulus_table = FakeRel(row=dict(stim_name='noise', **stim_row))
        self.presentation_table = FakeRel(rows=list(presentation_rows))
        self.existing = list(existing)

    def __and__(self, restriction):
        return FakeRel(rows=[r for r in self.existing if all(r.get(k) == v for k, v in restriction.items())])


def _stim_row(n_frames, framerate=20., stim_dict=None, ntrigger_rep=1, isrepeated=0):
    return dict(stim_trace=_noise_stim(n_frames, n_pix=4).reshape(n_frames, 2, 2), stim_dict=stim_dict or dict(),
                ntrigger_rep=ntrigger_rep, isrepeated=isrepeated, framerate=framerate)


def test_add_default_framerate_and_ntrigger_tot():
    stim_row = _stim_row(120, framerate=20., stim_dict=dict(ntrigger_tot=100))
    table = _FakeParams(stim_row)

    table.add_default(fupsample_stim=2, filter_dur_s_past=0.5, whiten=True, verbose=False, extra_param=7)

    (row,) = table.inserted
    assert row['stim_name'] == 'noise' and row['dnoise_params_id'] == 1 and row['extra_param'] == 7
    assert row['whiten'] == 1 and type(row['whiten']) is int
    assert row['dt'] == pytest.approx(FRAME_DT / 2)
    dim_t = int(np.ceil(0.5 / (FRAME_DT / 2)))
    assert row['dims'] == (dim_t, 2, 2)
    assert row['x_stimulus'].shape == (200, dim_t * 4)  # 100 triggers, upsampled 2x; extra stimulus frames dropped
    assert row['rf_time'].size == dim_t and row['rf_time'][-1] == 0.
    assert row['shift'] == 0 and row['burn_in'] == dim_t

    x_expected = FastStaParamsTemplate.prepare_stimulus(
        stim_row['stim_trace'][:100], np.arange(100) * FRAME_DT, 1, 2, 0.5, 0.)[0]
    np.testing.assert_array_equal(row['x_stimulus'], x_expected)


def test_add_default_infers_trigger_rate_and_count_from_presentations():
    presentation_rows = [dict(triggertimes=3. + np.arange(n) * 0.1) for n in (80, 79, 80)]
    table = _FakeParams(_stim_row(100, framerate=0.), presentation_rows=presentation_rows)

    table.add_default(stim_names=['noise'], fupsample_stim=1, filter_dur_s_past=0.25, verbose=False)

    (row,) = table.inserted
    assert row['dt'] == pytest.approx(0.1)
    assert row['x_stimulus'].shape == (80, 3 * 4)


def test_add_default_not_repeated_uses_ntrigger_rep():
    table = _FakeParams(_stim_row(100, framerate=10., ntrigger_rep=60, isrepeated=0))
    table.add_default(stim_names=['noise'], fupsample_stim=1, filter_dur_s_past=0.25, verbose=False)
    (row,) = table.inserted
    assert row['x_stimulus'].shape == (60, 3 * 4)


def test_add_default_nframes_per_trigger():
    stim_row = _stim_row(100, framerate=10., stim_dict=dict(ntrigger_tot=50, nframes_per_trigger=2))
    table = _FakeParams(stim_row)
    table.add_default(fupsample_stim=1, filter_dur_s_past=0.2, verbose=False)
    (row,) = table.inserted
    assert row['dt'] == pytest.approx(0.05)
    assert row['x_stimulus'].shape == (100, 4 * 4)


def test_add_default_skip_duplicates():
    table = _FakeParams(_stim_row(100, stim_dict=dict(ntrigger_tot=100)),
                        existing=[dict(stim_name='noise', dnoise_params_id=1)])
    table.add_default(skip_duplicates=True, verbose=False)
    assert table.inserted == []
    table.add_default(dnoise_params_id=2, skip_duplicates=True, verbose=False, fupsample_stim=1)
    assert [r['dnoise_params_id'] for r in table.inserted] == [2]


# FastStaQuality
def _quality(rf, rf_time, baseline_dur_s=0.1):
    sta_table = FakeRel(row=dict(rf=rf), params_table=FakeRel(row=dict(rf_time=rf_time)))
    table = make_fake(FastStaQualityTemplate, ['make'], sta_table=sta_table, _baseline_dur_s=baseline_dur_s)
    table.make(dict(roi_id=1))
    (row,) = table.inserted
    assert row['roi_id'] == 1
    return row


def test_quality_known_values():
    rf_time = np.arange(-17, 3) * 0.05  # two acausal lags
    rf = np.zeros((20, 3))
    rf[5, 1] = -5.
    rf[-2:] = [[1, -1, 1], [-1, 1, -1]]  # baseline: last 0.1 s = 2 bins, std 1

    row = _quality(rf, rf_time)

    assert row['n_baseline_frames'] == 2
    assert row['noise_std'] == pytest.approx(1.)
    assert row['peak_amplitude'] == pytest.approx(5.)
    assert row['peak_z'] == pytest.approx(5.)
    assert row['snr'] == pytest.approx(5. / np.sqrt(2 * np.log(60)))


def test_quality_without_noise_has_no_snr():
    rf = np.zeros((10, 2))
    rf[3, 0] = 1.
    row = _quality(rf, np.arange(-7, 3) * 0.05)
    assert row['noise_std'] == 0.
    assert row['snr'] is None and row['peak_z'] is None
    assert row['peak_amplitude'] == 1.


def test_quality_baseline_leaves_one_signal_frame():
    rf = np.array([[3.], [1.], [-1.]])
    row = _quality(rf, np.array([0.05, 0.1, 0.15]), baseline_dur_s=1.)
    assert row['n_baseline_frames'] == 2
    assert row['noise_std'] == pytest.approx(1.)
    assert row['peak_z'] == pytest.approx(3.)


@pytest.mark.parametrize('shape', [(40,), (40, 5), (40, 3, 4)])
def test_quality_accepts_any_spatial_shape(shape):
    rf = np.random.default_rng(0).normal(size=shape)
    row = _quality(rf, np.arange(-29, 11) * 0.01)
    n_pix = int(np.prod(shape[1:]))
    assert row['n_baseline_frames'] == 10
    assert row['noise_std'] == pytest.approx(np.std(rf.reshape(40, -1)[-10:]))
    assert row['snr'] == pytest.approx(row['peak_z'] / np.sqrt(2 * np.log(40 * n_pix)))


@pytest.mark.parametrize('n_pix', [1, 400])
def test_quality_snr_of_pure_noise_is_about_one(n_pix):
    """The SNR is normalized by the expected peak of noise, so it is about 1 for noise of any size."""
    rng = np.random.default_rng(1)
    snrs = [_quality(rng.normal(size=(200, n_pix)), np.arange(-179, 21) * 0.005)['snr'] for _ in range(30)]
    assert 0.7 < np.median(snrs) < 1.4


def test_quality_baseline_uses_only_acausal_lags():
    rf = np.zeros((20, 2))
    rf[-1] = [1., -1.]  # the only acausal lag; a causal response at lag 0 must not enter the baseline
    rf[-2] = [50., 50.]
    row = _quality(rf, np.arange(-18, 2) * 0.05, baseline_dur_s=0.5)
    assert row['n_baseline_frames'] == 1
    assert row['noise_std'] == pytest.approx(1.)


@pytest.mark.parametrize('rf_time', [np.arange(-9, 1) * 0.05, np.array([0.])])
def test_quality_without_acausal_lags_has_no_baseline(rf_time):
    """With filter_dur_s_future=0 there is no baseline (also for a single time bin): NULL, not a causal window."""
    rf = np.random.default_rng(3).normal(size=(rf_time.size, 4))
    with pytest.warns(UserWarning, match='No acausal lags'):
        row = _quality(rf, rf_time)
    assert row['n_baseline_frames'] == 0
    assert row['noise_std'] is None and row['peak_z'] is None and row['snr'] is None
    assert row['peak_amplitude'] == pytest.approx(np.max(np.abs(rf)))


def test_quality_snr_of_strong_rf_is_large():
    rng = np.random.default_rng(2)
    rf = rng.normal(size=(100, 10, 10))
    rf[50:60, 4:6, 4:6] += 20.
    row = _quality(rf, np.arange(-89, 11) * 0.01)
    assert row['snr'] > 3


def test_plot1_unknown_kind():
    with pytest.raises(NotImplementedError):
        FastStaTemplate.plot1(object(), kind='unknown')


def test_add_default_verbose(capsys):
    table = _FakeParams(_stim_row(100, stim_dict=dict(ntrigger_tot=100)))
    table.add_default(fupsample_stim=1, verbose=True)
    assert 'design matrix' in capsys.readouterr().out


# ---------------------------------------------------------------- key_source

def test_key_source_one_job_per_presentation_incl_extra_trace_keys(monkeypatch):
    """All primary attributes of the traces table except roi_id (e.g. preprocess_id) are in the key, so a
    preprocess_id restriction in populate selects the traces of make."""
    from djimaging.tables.receptivefield import fast_sta as fast_sta_mod
    from djimaging.tables.receptivefield.movie_rf import MovieRfTemplate
    calls = []

    class FakeU:
        def __init__(self, *attrs):
            calls.append(attrs)

        def aggr(self, group):
            return 'per_presentation'

    class FakeParams:
        def proj(self):
            return self

        def __mul__(self, other):
            return ('key_source', other)

    class FakeTraces:
        primary_key = ['field', 'stim_name', 'roi_id', 'preprocess_id']

    monkeypatch.setattr(fast_sta_mod.dj, 'U', FakeU)
    for template in (FastStaTemplate, MovieRfTemplate):
        calls.clear()
        table = make_fake(template, [], params_table=FakeParams, traces_table=FakeTraces)
        assert vars(template)['key_source'].fget(table) == ('key_source', 'per_presentation')
        assert calls == [('field', 'stim_name', 'preprocess_id')]


def test_key_source_unbound_is_none():
    table = make_fake(FastStaTemplate, [], params_table=None, traces_table=None)
    assert vars(FastStaTemplate)['key_source'].fget(table) is None
