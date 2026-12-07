"""Tests for the V3 chirp preprocessing of the RGC classifier (modes 'new' and 'baden16') and its table make."""
import numpy as np
import pytest

from djimaging.tables.classifier_v2.baden16_traces_v2 import BADEN16_DT, preprocess_chirp_v2
from djimaging.tables.classifier_v2.baden16_traces_v3 import (
    BADEN16_N_CHIRP, Baden16TracesV3Template, preprocess_chirp_baden16, preprocess_chirp_v3)
from djimaging.tables.core.stimulus import MOVINGBAR_SNIPPET_BASE_DT, MOVINGBAR_TRIGGER_DELAY
from tests.tables._fake_dj import FakeRel, KeyedRel, make_fake


def _response(rel):
    step = np.where((rel >= 2) & (rel < 5), 1., 0.)
    return step + np.where((rel >= 10) & (rel < 18), 0.5 * np.sin(2 * np.pi * rel), 0.)


def _chirp_trace(n_reps=5, rep_len=258 * BADEN16_DT, t_start=80 * BADEN16_DT, noise=0., bad_rep=None, seed=0):
    """Frame-rate trace (dt 0.128 s) with identical responses per repetition; optionally one repetition with a large
    slow deflection. Returns trace, t0, dt, triggertimes (two per repetition)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int((t_start + n_reps * rep_len + 5) / BADEN16_DT)) * BADEN16_DT
    starts = t_start + np.arange(n_reps) * rep_len
    trace = sum(_response(t - s) for s in starts) + noise * rng.normal(size=t.size)
    if bad_rep is not None:
        rel = t - starts[bad_rep]
        trace = trace + np.where((rel >= 20) & (rel < 26), 5., 0.)
    triggertimes = np.sort(np.concatenate([starts, starts + 32.]))
    return trace, t[0], BADEN16_DT, triggertimes


# ---------------------------------------------------------------- mode 'new'

def test_v3_close_to_v2_for_identical_repetitions():
    """Same time mapping; mean and median differ only by the detrend edge effects."""
    trace, t0, dt, triggertimes = _chirp_trace()
    qi2, avg2 = preprocess_chirp_v2(trace, t0, dt, triggertimes)
    qi3, avg3 = preprocess_chirp_v3(trace, t0, dt, triggertimes)
    assert qi3 == pytest.approx(qi2)
    assert np.corrcoef(avg3, avg2)[0, 1] > 0.999
    np.testing.assert_allclose(avg3, avg2, atol=0.05)


def test_v3_robust_to_one_bad_repetition():
    clean = preprocess_chirp_v3(*_chirp_trace())[1]
    v2 = preprocess_chirp_v2(*_chirp_trace(bad_rep=2))[1]
    v3 = preprocess_chirp_v3(*_chirp_trace(bad_rep=2))[1]
    assert np.corrcoef(v3, clean)[0, 1] > 0.97
    assert np.corrcoef(v2, clean)[0, 1] < 0.7


# ---------------------------------------------------------------- mode 'baden16'

def _one_frame_trace(frame=300, n=2000):
    trace = 1e-3 * np.random.default_rng(0).normal(size=n)
    trace[frame] = 1.
    return trace


def test_baden16_takes_whole_frames_from_the_raw_trigger_frame():
    trace = _one_frame_trace()  # one frame
    raw_trigger = 290 * BADEN16_DT + 0.05  # inside frame 290
    delay = 0.027
    triggertimes = np.array([raw_trigger, raw_trigger + 32.]) + delay
    _, chirp = preprocess_chirp_baden16(trace, t0=0.01, dt=BADEN16_DT, triggertimes=triggertimes,
                                        stimulator_delay=delay, window_len_seconds=0)
    assert chirp.shape == (BADEN16_N_CHIRP,)
    assert np.argmax(np.abs(chirp)) == 10  # frame 300 = sample 10 after the trigger frame 290


def test_baden16_delay_moves_trigger_frame():
    """Without removing the delay a trigger near the end of a frame lands in the next frame."""
    trace = _one_frame_trace()
    raw_trigger = 290 * BADEN16_DT + 0.12
    triggertimes = np.array([raw_trigger, raw_trigger + 32.]) + 0.027
    _, removed = preprocess_chirp_baden16(trace, 0., BADEN16_DT, triggertimes, stimulator_delay=0.027,
                                          window_len_seconds=0)
    _, kept = preprocess_chirp_baden16(trace, 0., BADEN16_DT, triggertimes, stimulator_delay=0.,
                                       window_len_seconds=0)
    assert np.argmax(np.abs(removed)) == 10
    assert np.argmax(np.abs(kept)) == 9


def test_baden16_median_robust_to_one_bad_repetition():
    clean = preprocess_chirp_baden16(*_chirp_trace(), stimulator_delay=0.)[1]
    bad = preprocess_chirp_baden16(*_chirp_trace(bad_rep=2), stimulator_delay=0.)[1]
    assert np.max(np.abs(clean)) == pytest.approx(1.)
    assert np.corrcoef(bad, clean)[0, 1] > 0.97


def test_baden16_rejects_other_frame_rates():
    trace, t0, _, triggertimes = _chirp_trace()
    with pytest.raises(ValueError, match='7.8125'):
        preprocess_chirp_baden16(trace, t0, 1 / 15.625, triggertimes, stimulator_delay=0.)


# ---------------------------------------------------------------- table make

def _make_table(baden16: bool, delay=0.027):
    trace, t0, dt, triggertimes = _chirp_trace()
    stimulus_table = KeyedRel('stim_name', {
        'gChirp': FakeRel(dict(stim_dict=dict(), ntrigger_rep=2)),
        'movingbar': FakeRel(dict(snippet_base_dt=MOVINGBAR_SNIPPET_BASE_DT,
                                  stim_dict=dict(trigger_delay=MOVINGBAR_TRIGGER_DELAY))),
    })
    osds_table = FakeRel(dict(time_component=np.arange(1., 41.), time_component_dt=BADEN16_DT, ds_pvalue=0.01),
                         _n_shuffles=1000)
    stim_tab = FakeRel(dict(), get_stimulator_delay_s=lambda key: delay)
    return make_fake(Baden16TracesV3Template, ['make', 'get_preproc_mode', 'get_stimulator_delay'],
                     _stim_name_chirp='gChirp', _stim_name_bar='movingbar',
                     _baden16_restriction="experimenter='Franke_Baden16'" if baden16 else None,
                     key_source=FakeRel(dict()), stimulus_table=lambda: stimulus_table,
                     presentation_table=FakeRel(dict(triggertimes=triggertimes + delay)),
                     traces_table=FakeRel(dict(trace=trace, trace_t0=t0, trace_dt=dt)), osds_table=osds_table,
                     experiment_stimulator_table=lambda: stim_tab)


@pytest.mark.parametrize('baden16', [False, True])
def test_baden16_traces_v3_make(baden16):
    table = _make_table(baden16)
    table.make(dict(roi_id=1))
    entry = table.inserted[0]
    assert entry['preproc_mode'] == ('baden16' if baden16 else 'new')
    assert entry['preproc_chirp'].shape == (BADEN16_N_CHIRP,)
    assert np.max(np.abs(entry['preproc_chirp'])) == pytest.approx(1.)
    assert entry['chirp_qi'] == pytest.approx(1., abs=0.02)
    assert entry['ds_pvalue'] == 0.01


def test_baden16_traces_v3_make_needs_stimulator_table():
    table = _make_table(baden16=True)
    table.experiment_stimulator_table = None
    with pytest.raises(ValueError, match='experiment_stimulator_table'):
        table.make(dict(roi_id=1))


def test_baden16_traces_v3_make_rejects_nan_trace():
    table = _make_table(baden16=False)
    row = table.traces_table.rows[0]
    row['trace'] = np.where(np.arange(row['trace'].size) > 900, np.nan, row['trace'])
    with pytest.raises(ValueError, match='not finite'):
        table.make(dict(roi_id=1))
