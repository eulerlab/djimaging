from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from djimaging.utils import exposure_history as eh
from djimaging.utils import light_exposure as le
from tests.utils.test_exposure_history import T0, _recordings, _stims

S1 = dict(stimulator_color_map='R:none, G:green, B:UV', stimulator_screen_x_axis='+x', stimulator_screen_y_axis='-y',
          stimulator_offset_relx_um=0., stimulator_offset_rely_um=0., stimulator_confidence='high')
S3 = {**S1, 'stimulator_color_map': 'R:UV, G:green, B:none', 'stimulator_screen_x_axis': '-x'}


def test_maps_and_levels_are_consistent():
    maps, bin_um = le.load_light_maps()
    assert bin_um == le.MAP_BIN_UM and set(le.MAP_SOURCES) <= set(maps)
    assert all(m.shape == (24, 24, 3) for m in maps.values())
    levels = le.load_light_levels()
    used = {m for cell in levels['maps'] for m in cell.split(';') if m}
    assert used <= set(maps)
    assert maps['chirp_1000'][12, 12, 1] == pytest.approx(108.5, abs=0.1)  # time-averaged chirp (QDSpy export)
    assert maps['default'][12, 12].tolist() == [127.5] * 3 and maps['default'][0, 0].sum() == 0


@pytest.mark.parametrize('file_name, stim_name, logged, stimulus, source', [
    ('RGC_MovingBar', 'movingbar', True, 'movingbar', 'export'),
    ('MB', 'movingbar', False, 'movingbar', 'export'),
    ('Chirp', None, False, 'chirp_1000', 'export'),
    ('chirp', 'chirp', False, 'chirp_1000', 'export'),  # file name first
    ('XYZ', 'chirp', False, 'chirp_file_name', 'export_similar'),
    ('MC04', 'mc04', False, 'mousecam_stim', 'export_similar'),
    ('nostim', None, False, 'no_stimulus', 'none'),
    ('GCL0', None, False, 'not_a_stimulus', 'unclear'),
    ('GCL0', None, True, None, 'default'),  # logged: a stimulus was shown
    ('opticflow_y10vel', None, True, 'opticflow', 'compiled'),
    ('MEIs', None, True, None, 'default'),  # logged, not in the table
    ('OJB35', None, False, 'ojb_checkerboard', 'compiled'),  # abbreviation (QDSpy logs)
    ('XYZ35', None, False, None, 'default'),  # stimulus part of a response recording: a stimulus, unknown levels
    ('gratings2_075sflash_45sbreak', None, True, 'gratings_flash', 'compiled'),
    ('ojb-grating-5conditions', None, True, 'ojb_movie_similar', 'export_similar'),
])
def test_match_stimulus(file_name, stim_name, logged, stimulus, source):
    m = le.match_stimulus(le.load_light_levels(), file_name, stim_name, logged=logged)
    assert (m['stimulus'], m['level_source']) == (stimulus, source)


def test_color_map():
    assert le.parse_color_map('R:none, G:green, B:UV') == [{'uv': [2], 'green': [1]}]
    assert le.parse_color_map('R:UV, G:green, B:none') == [{'uv': [0], 'green': [1]}]
    assert len(le.parse_color_map(None)) == 2  # unknown: setup 1 and setup 3


def test_sample_map_orientation():
    """Map columns are screen +x, rows screen -y; the stimulator matrix maps screen to field."""
    m = np.zeros((24, 24))
    m[12, 16] = 1.  # screen +x of the center (200 um)
    m[8, 12] = 2.  # screen +y of the center (200 um)
    setup1 = le.screen_matrices('+x', '-y')[0]  # screen +x -> +XCoord, screen +y -> -YCoord
    assert le.sample_map(m, 50., np.array([210.]), np.array([0.]), setup1)[0] == 1.
    assert le.sample_map(m, 50., np.array([0.]), np.array([-190.]), setup1)[0] == 2.
    setup3 = le.screen_matrices('-x', '-y')[0]
    assert le.sample_map(m, 50., np.array([-210.]), np.array([0.]), setup3)[0] == 1.
    assert len(le.screen_matrices(None, None)) == 8


def test_stimulus_levels_bounds():
    levels = le.load_light_levels()
    chirp = le.match_stimulus(levels, 'RGC_Chirp')
    dx = np.array([0., 480., 700.])
    v = le.stimulus_levels_at(dx, np.zeros(3), chirp, 'simultaneous_recording', S1['stimulator_color_map'],
                              '+x', '-y')
    assert v['uv_est'][0] == pytest.approx(108.5, abs=0.1) and v['green_est'][0] == v['uv_est'][0]
    assert v['uv_est'][2] == 0 and v['uv_hi'][2] == 0  # outside the 1000 um disk
    assert (v['uv_lo'] <= v['uv_est']).all() and (v['uv_est'] <= v['uv_hi']).all()
    assert v['uv_lo'][1] < v['uv_hi'][1]  # at the edge: the position uncertainty matters
    nxt = le.stimulus_levels_at(dx, np.zeros(3), chirp, 'next_recording', S1['stimulator_color_map'], '+x', '-y')
    assert (nxt['uv_lo'] == 0).all() and nxt['uv_est'][0] == v['uv_est'][0]
    default = le.stimulus_levels_at(np.array([0., 450.]), np.zeros(2), le.match_stimulus(levels, 'unknown_stim'),
                                    'simultaneous_recording', None, None, None)
    assert default['uv_est'].tolist() == [127.5, 0.] and default['uv_lo'].tolist() == [0., 0.]
    assert default['uv_hi'].tolist() == [255., 255.]


def test_orientation_invariance_and_geometry_bounds():
    assert le.orientation_invariant(['chirp_1000']) and le.orientation_invariant(['movingbar'])
    assert le.orientation_invariant(['default'])
    assert not le.orientation_invariant(['noise'])  # rectangle, not square
    noise = le.match_stimulus(le.load_light_levels(), 'Noise_RGC')
    maps, bin_um = le.load_light_maps()
    m = maps['noise'][..., 1]
    # a point inside the noise rectangle along one axis but outside along the other
    rows, cols = np.nonzero(m > 0)
    half_x, half_y = (cols.max() - cols.min() + 1) * bin_um / 2, (rows.max() - rows.min() + 1) * bin_um / 2
    assert half_x != half_y
    d = (min(half_x, half_y) + max(half_x, half_y)) / 2
    args = (np.array([d, 0.]), np.array([0., d]), noise, 'simultaneous_recording', S1['stimulator_color_map'],
            '+x', '-y')
    sure = le.stimulus_levels_at(*args, geometry='high')
    unsure = le.stimulus_levels_at(*args, geometry='medium')
    assert np.array_equal(sure['green_est'], unsure['green_est'])  # the estimate keeps the stimulator orientation
    assert (unsure['green_lo'] <= sure['green_lo']).all() and (unsure['green_hi'] >= sure['green_hi']).all()
    assert (unsure['green_hi'] - unsure['green_lo']).sum() > (sure['green_hi'] - sure['green_lo']).sum()


def test_geometry_confidence_only_for_asymmetric_stimuli(events, rois):
    seg = le.roi_segments(events, rois, {**S1, 'stimulator_confidence': 'medium'}, roi_cols=['roi'])
    led = seg[(seg['event'] == 'led_stimulus') & (seg['roi'] == 'a')]
    chirp = led[led['stimulus'] == 'RGC_Chirp'].iloc[0]
    assert chirp['geometry_source'] == 'symmetric' and chirp['confidence'] == 'high'
    assert (seg.loc[seg['event'] == 'laser_scan', 'geometry_source'] == 'n/a').all()


def test_green_only_stimulus_by_setup():
    green = le.match_stimulus(le.load_light_levels(), 'GreenCS_5Hz_smaller')
    for meta in (S1, S3):
        v = le.stimulus_levels_at(np.zeros(1), np.zeros(1), green, 'simultaneous_recording',
                                  meta['stimulator_color_map'], meta['stimulator_screen_x_axis'], '-y')
        assert v['uv_hi'][0] == 0 and v['green_est'][0] > 100


def test_laser_levels():
    dx = np.array([0., 40., 0., 300.])
    dz = np.array([0., 0., 50., 0.])
    v = le.laser_levels_at(dx, np.zeros(4), dz, 'xy', 100., 100., None, True)
    assert v['laser_est'].tolist() == [1., 1., 0., 0.]  # center, inside, other plane, outside
    assert v['laser_hi'].tolist() == [1., 1., 1., 0.]
    assert v['laser_lo'].tolist() == [1., 1., 0., 0.]
    stack = le.laser_levels_at(np.zeros(1), np.zeros(1), np.array([30.]), 'xyz', 100., 100., 80., True)
    assert stack['laser_est'][0] == 1.
    xz = le.laser_levels_at(np.zeros(1), np.zeros(1), np.zeros(1), 'xz', 100., None, 60., True)
    assert xz['laser_est'][0] == 0. and xz['laser_hi'][0] == 1.


@pytest.fixture
def events():
    return eh.build_events(_recordings(), _stims(), clock_offset_s=60.)


@pytest.fixture
def rois():
    # GCL0 at (0, 0), GCL1 at (200, 0); one ROI far away
    return pd.DataFrame(dict(roi='a b c'.split(), x_um=[0., 210., 2000.], y_um=[0., 0., 0.], z_um=[35., 35., 35.]))


def test_roi_segments(events, rois):
    seg = le.roi_segments(events, rois, S1, roi_cols=['roi'])
    assert set(seg['roi']) == {'a', 'b'}  # nothing reaches c
    a = seg[seg['roi'] == 'a']
    chirp = a[(a['event'] == 'led_stimulus') & (a['stimulus'] == 'RGC_Chirp')].iloc[0]
    assert chirp['uv_est'] == pytest.approx(108.5, abs=0.1) and chirp['level_source'] == 'export'
    assert chirp['confidence'] == 'high'
    # the chirp at GCL0 also reaches the ROI of GCL1 (210 um away), the laser scan of GCL0 does not
    b = seg[seg['roi'] == 'b']
    assert (b['rec_name'] == 'SMP_GCL0_chirp').any()
    assert b[(b['event'] == 'laser_scan') & (b['rec_name'] == 'SMP_GCL0_chirp')]['laser_hi'].sum() == 0
    adapt = a[a['stimulus'] == 'noise_adapt'].iloc[0]  # logged, unknown script, position from the next recording
    assert adapt['level_source'] == 'default' and adapt['position_source'] == 'next_recording'
    assert adapt['uv_lo'] == 0 and adapt['confidence'] == 'low'
    for c in le.CHANNELS:
        assert (seg[f'{c}_lo'] <= seg[f'{c}_est']).all() and (seg[f'{c}_est'] <= seg[f'{c}_hi']).all()


def test_prior_exposure_and_timeline(events, rois):
    seg = le.roi_segments(events, rois, S1, roi_cols=['roi'])
    t = T0 + timedelta(minutes=10)  # start of the GCL1 chirp
    prior = le.prior_roi_exposure(seg, pd.DataFrame(dict(roi=['a', 'b', 'c'], t_start=[t] * 3)), ['roi'],
                                  windows_s=[300.])
    a = prior.set_index('roi').loc['a']
    a_seg = seg[(seg['roi'] == 'a') & (pd.to_datetime(seg['t_start']) < t)]
    assert a['prior_uv_dose_est'] == pytest.approx((a_seg['uv_est'] * a_seg['dur_s']).sum())
    assert a['prior_laser_dose_est'] == pytest.approx(3. + 30. + 60.)  # outline, chirp, wip scans of GCL0
    assert a['prior_uv_dose_300s_est'] == 0.  # nothing in the last 5 minutes
    assert a['prior_uv_dose_lo'] <= a['prior_uv_dose_est'] <= a['prior_uv_dose_hi']
    assert a['t_since_laser_s'] == pytest.approx(10 * 60 - 2 * 60 - 60.)
    c = prior.set_index('roi').loc['c']
    assert c['prior_uv_dose_hi'] == 0 and np.isnan(c['t_since_led_s'])

    steps = le.roi_timeline(seg[seg['roi'] == 'a'])
    binned = le.roi_timeline(seg[seg['roi'] == 'a'], as_='binned', bin_s=60.)
    dur = steps['t_end_rel_s'] - steps['t_start_rel_s']
    assert (binned['uv_est'] * 60.).sum() == pytest.approx((steps['uv_est'] * dur).sum())
    assert (steps['t_end_rel_s'] > steps['t_start_rel_s']).all()


def test_event_light_levels(events):
    out = le.event_light_levels(events, S1)
    chirp = out[out['stimulus'] == 'RGC_Chirp'].iloc[0]
    assert chirp['level_source'] == 'export' and chirp['mean_uv'] == pytest.approx(108.5, abs=0.1)
    assert 'light_levels' not in chirp['incomplete'] and chirp['extent_x_um'] == pytest.approx(1000., abs=60)
    adapt = out[out['stimulus'] == 'noise_adapt'].iloc[0]
    assert adapt['level_source'] == 'default' and np.isnan(adapt['mean_uv'])
    assert 'light_levels' in adapt['incomplete']
    prior = eh.summarize_prior_exposure(out)
    assert prior.set_index('rec_name').loc['SMP_GCL1_chirp', 'prior_led_uv_dose'] > 0


def test_roi_stage_positions():
    from djimaging.utils.exposure_history_dj import ROI_POSITION_COLUMNS, roi_stage_positions
    df = pd.DataFrame(dict(field=['F1', 'F1', 'F2'], roi_id=[1, 2, 1], absx=[100., 100., -50.], absy=[0., 0., 20.],
                           absz=[5., 5., 5.], relx_wrt_field=[10., np.nan, 3.], rely_wrt_field=[-4., np.nan, 2.]))
    pos = roi_stage_positions(df, ['field', 'roi_id'])  # relz_wrt_field missing: in the plane of the field center
    assert pos.columns.tolist() == ['field', 'roi_id'] + ROI_POSITION_COLUMNS
    assert pos['x_um'].tolist() == [110., 100., -47.] and pos['y_um'].tolist() == [-4., 0., 22.]
    assert pos['z_um'].tolist() == [5., 5., 5.]
    assert pos['roi_position_source'].tolist() == ['roi', 'field_center', 'roi']
