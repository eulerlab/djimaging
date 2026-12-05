import numpy as np
import pandas as pd
import pytest

from djimaging.utils import stim_offset

DIRS = np.array([0, 180, 45, 225, 90, 270, 135, 315], dtype=float)


def _bar_snippets(p_um, dirs_deg, n_reps=3, speed=1000., dt=0.128, noise=0., seed=0, jitter_t0=True):
    """Snippets (time, trials) of a cell at `p_um` (relative to the stimulus center) that responds to the bar edge."""
    rng = np.random.default_rng(seed)
    n_trials = len(dirs_deg) * n_reps
    trial_dirs = np.tile(dirs_deg, n_reps)
    triggers = np.arange(n_trials) * 4. + 10.
    t0 = triggers + 0.512 + (rng.uniform(0, dt, n_trials) if jitter_t0 else 0.)  # frame-resolution start
    n_t = 28
    snippets = np.empty((n_t, n_trials))
    for k, d in enumerate(trial_dirs):
        u = np.array([np.cos(np.deg2rad(d)), np.sin(np.deg2rad(d))])
        t_resp = triggers[k] + 2. + p_um @ u / speed + 0.1  # center crossing at 2 s, 100 ms latency
        t = t0[k] + np.arange(n_t) * dt
        snippets[:, k] = np.exp(-0.5 * ((t - t_resp) / 0.15) ** 2) + noise * rng.normal(size=n_t)
    return snippets, t0, triggers, dt


@pytest.mark.parametrize('p_um', [(0., 0.), (40., -25.), (-60., 80.)])
def test_mb_rf_center_recovers_position(p_um):
    p_um = np.array(p_um)
    snippets, t0, triggers, dt = _bar_snippets(p_um, DIRS)
    res = stim_offset.mb_rf_center(snippets, t0, triggers, dt, DIRS, speed_um_s=1000.)
    assert res['n_reps'] == 3
    assert res['relx_um'] == pytest.approx(p_um[0], abs=8)
    assert res['rely_um'] == pytest.approx(p_um[1], abs=8)
    assert res['rep_sd_um'] < 10


def test_mb_rf_center_axes_follow_directions():
    """Directions rotated by 90 degrees (e.g. another stimulator) rotate the estimate with them."""
    p_um = np.array([50., 0.])
    snippets, t0, triggers, dt = _bar_snippets(p_um, DIRS)
    res = stim_offset.mb_rf_center(snippets, t0, triggers, dt, (DIRS + 90.) % 360, speed_um_s=1000.)
    assert res['relx_um'] == pytest.approx(0., abs=8)
    assert res['rely_um'] == pytest.approx(50., abs=8)  # angles +90: positions rotate by +90 too


def test_mb_rf_center_noise_increases_rep_sd():
    snippets, t0, triggers, dt = _bar_snippets(np.array([20., 20.]), DIRS, noise=0.3, seed=1)
    res = stim_offset.mb_rf_center(snippets, t0, triggers, dt, DIRS, speed_um_s=1000.)
    assert np.isfinite(res['rep_sd_um']) and res['rep_sd_um'] > 0


def test_mb_rf_center_no_response():
    snippets = np.zeros((28, 24))
    res = stim_offset.mb_rf_center(snippets, np.arange(24) * 4. + 0.5, np.arange(24) * 4., 0.128, DIRS, 1000.)
    assert np.isnan(res['relx_um']) and np.isnan(res['rely_um'])


def test_mb_rf_center_rejects_partial_repetition():
    with pytest.raises(ValueError):
        stim_offset.mb_rf_center(np.zeros((28, 20)), np.zeros(20), np.zeros(20), 0.128, DIRS, 1000.)


def test_summarize_offsets():
    s = stim_offset.summarize_offsets([1., 3.], [-2., -4.])
    assert s['n_rois'] == 2 and s['rf_roi_relx_um'] == 2. and s['rf_roi_rely_um'] == -3.
    assert s['sem_relx_um'] == pytest.approx(1.)
    empty = stim_offset.summarize_offsets([], [])
    assert empty['n_rois'] == 0 and empty['rf_roi_relx_um'] is None and empty['sem_relx_um'] is None


def test_stimulator_offset_estimates():
    rng = np.random.default_rng(0)
    rows = []
    for stim_id, mean, n in [('a', (20., -10.), 15), ('b', (0., 0.), 15), ('c', (30., 0.), 3)]:
        for i in range(n):
            rows.append(dict(stimulator_id=stim_id, setupid='3', date=f'2020-01-{i + 1:02d}', n_rois=10,
                             rf_roi_relx_um=mean[0] + rng.normal(0, 2), rf_roi_rely_um=mean[1] + rng.normal(0, 2),
                             offset_relx_um=5., offset_rely_um=0.))
    rows.append(dict(stimulator_id='b', setupid='3', date='2020-02-01', n_rois=0, rf_roi_relx_um=None,
                     rf_roi_rely_um=None, offset_relx_um=5., offset_rely_um=0.))
    est = stim_offset.stimulator_offset_estimates(pd.DataFrame(rows)).set_index('stimulator_id')
    assert est.loc['a', 'ok'] and not est.loc['b', 'ok'] and not est.loc['c', 'ok']  # c: too few fields
    assert est.loc['b', 'n_fields'] == 15  # presentation without ROIs ignored
    assert est.loc['a', 'proposed_relx_um'] == pytest.approx(5. - est.loc['a', 'rf_roi_relx_um'])
    assert est.loc['a', 'proposed_rely_um'] == pytest.approx(-est.loc['a', 'rf_roi_rely_um'])
