"""MovingBarVersion / MbDirectionMap / MbRetinalPrefDir table methods with fake relations (no database): which QDSpy
log entry (and so which moving bar version) is picked, field and retinal angles in [0, 360) with the documented setup
geometry, left/right eye mirroring, unknown eye / orientation, confidence and reason propagation, NaN -> NULL and the
optional optic-disc location. The module-level computations are tested in test_stimulator_tables.py."""
import re

import matplotlib
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.stimulator.mb_direction import (
    MbDirectionMapTemplate, MbRetinalPrefDirTemplate, MovingBarVersionTemplate, compute_retinal_pref_dir,
    fetch_stim_log)
from djimaging.utils import stimulator as st
from tests.tables._fake_dj import FakeRel, FilterRel, make_fake

matplotlib.use('Agg')

EXP = dict(experimenter='x', date='2020-01-01', exp_num=1)
KEY = dict(EXP, field='GCL1', stim_name='movingbar', condition='c1')  # stimulator_id is secondary in ExpStimulator
MD5_RGC = 'a574d90497d97ff9b93381f6b2eb207d'
MD5_DS = '00bdaae87a8a50500c2063a68bfb3c1e'
SCRIPT_DIRS = [0, 180, 45, 225, 90, 270, 135, 315]


class JoinRel:
    """Relation with rows: dict, relation (semijoin) and simple string restrictions ('a<v', 'a IS NOT NULL'), natural
    join (``*``), proj, keys, to_dicts, to_arrays, to_pandas (primary key as index), fetch1 and inserts."""

    def __init__(self, rows=(), primary_key=(), **attrs):
        self.rows = [dict(r) for r in rows]
        self.primary_key = list(primary_key)
        self.inserted = []
        for k, v in attrs.items():
            setattr(self, k, v)

    def _new(self, rows, primary_key=None):
        return JoinRel(rows, self.primary_key if primary_key is None else primary_key)

    def __call__(self):
        return self

    def __and__(self, other):
        if isinstance(other, dict):
            return self._new([r for r in self.rows if all(r[k] == v for k, v in other.items() if k in r)])
        if isinstance(other, str):
            m = re.fullmatch(r'\s*(\w+)\s+IS NOT NULL\s*', other)
            if m:
                return self._new([r for r in self.rows if r[m.group(1)] is not None])
            attr, op, val = re.fullmatch(r'\s*(\w+)\s*(>|<)\s*(\S+)\s*', other).groups()
            cmp = (lambda a, b: a > b) if op == '>' else (lambda a, b: a < b)
            return self._new([r for r in self.rows if cmp(r[attr], float(val))])
        if isinstance(other, JoinRel):
            return self._new([a for a in self.rows if any(
                all(a[k] == b[k] for k in set(a) & set(b)) for b in other.rows)])
        raise TypeError(other)

    def __mul__(self, other):
        rows = []
        for a in self.rows:
            for b in other.rows:
                if all(a[k] == b[k] for k in set(a) & set(b)):
                    rows.append({**a, **b})
        return self._new(rows, self.primary_key + [k for k in other.primary_key if k not in self.primary_key])

    def proj(self, *attrs):
        keep = self.primary_key + list(attrs)
        return self._new([{k: r[k] for k in keep if k in r} for r in self.rows])

    def keys(self):
        return [{k: r[k] for k in self.primary_key} for r in self.rows]

    def to_dicts(self):
        return [dict(r) for r in self.rows]

    def to_arrays(self, *attrs):
        arrays = tuple(np.array([r[a] for r in self.rows]) for a in attrs)
        return arrays[0] if len(arrays) == 1 else arrays

    def to_pandas(self):
        df = pd.DataFrame(self.rows)
        return df.set_index(self.primary_key) if len(df) else df

    def fetch1(self, *attrs):
        assert len(self.rows) == 1, self.rows
        values = tuple(self.rows[0][a] for a in attrs)
        return values[0] if len(values) == 1 else values

    def insert1(self, row, **kwargs):
        self.inserted.append(dict(row))
        self.rows.append(dict(row))

    def insert(self, rows, **kwargs):
        for r in rows:
            self.insert1(r)


def _borrow(template_cls, names):
    def raw(name):
        for klass in template_cls.__mro__:
            if name in vars(klass):
                return vars(klass)[name]
        raise AttributeError(name)
    return {n: raw(n) for n in names}


class _DirMap(JoinRel):
    locals().update(_borrow(MbDirectionMapTemplate, ['key_source', 'make', 'report', 'plot1', '_stim_family']))
    presentation_log_table = None
    stim_log_table = None


class _PrefDir(JoinRel):
    locals().update(_borrow(MbRetinalPrefDirTemplate, ['key_source', 'make', 'plot', '_min_od_dist_um']))
    retinal_field_location_table = None


# ----------------------------------------------------------------------------------------------------------------------
# Fakes of the upstream tables
# ----------------------------------------------------------------------------------------------------------------------
def _exp_stimulator(stimulator_id='setup1_2000-01-01', confidence='high', reason=''):
    row = {r['stimulator_id']: r for r in st.DEFAULT_STIMULATORS}[stimulator_id]
    rel = FakeRel(dict(EXP, stimulator_id=row['stimulator_id']))
    rel.get_geometry = lambda key: dict(
        screen_x_axis=row['screen_x_axis'], screen_y_axis=row['screen_y_axis'], offset_relx_um=0.,
        offset_rely_um=0., stimulator_id=row['stimulator_id'], confidence=confidence, reason=reason)
    return rel


def _retina_orientation(eye='right', orientation_deg=0.):
    rel = FakeRel(dict(EXP, eye=eye, orientation_deg=orientation_deg))
    rel.get_eye_and_orientation = lambda key: (eye, orientation_deg)
    return rel


def _log_tables(md5=MD5_RGC, name='RGC_MovingBar', n_pres=1):
    """PresentationLog (log 1, stim 2 for KEY) and StimLog with decoys: same log/stim idx in another experiment, and
    other stim idx in the same log."""
    pres_log = FilterRel(rows=[dict(KEY, log_idx=1, stim_idx=2)] * n_pres)
    stim_log = FilterRel(rows=[
        dict(EXP, log_idx=1, stim_idx=2, stim_md5=md5, stim_file_name=name),
        dict(EXP, log_idx=1, stim_idx=3, stim_md5=MD5_DS, stim_file_name='DS'),
        dict(EXP, log_idx=0, stim_idx=2, stim_md5=MD5_DS, stim_file_name='DS'),
        dict(EXP, exp_num=2, log_idx=1, stim_idx=2, stim_md5=MD5_DS, stim_file_name='DS'),
    ], primary_key=list(EXP) + ['log_idx', 'stim_idx'])
    return pres_log, stim_log


def _dir_map(eye='right', orientation_deg=0., stimulator_id='setup1_2000-01-01', logs=True, stim_confidence='high',
             stim_reason='', trial_names=SCRIPT_DIRS, **log_kwargs):
    fake = make_fake(MbDirectionMapTemplate, ['make'])
    fake.stimulus_table = FakeRel(dict(trial_info=[dict(name=str(n)) for n in trial_names]))
    fake.experiment_stimulator_table = _exp_stimulator(stimulator_id, stim_confidence, stim_reason)
    fake.retina_orientation_table = _retina_orientation(eye, orientation_deg)
    fake.mb_version_table = FakeRel(rows=list(st.DEFAULT_MB_VERSIONS))
    fake.presentation_log_table, fake.stim_log_table = _log_tables(**log_kwargs) if logs else (None, None)
    fake.make(dict(KEY))
    assert len(fake.inserted) == 1
    return fake.inserted[0]


def _by_script(row, attr):
    return dict(zip(row['script_dirs_deg'], row[attr]))


# ----------------------------------------------------------------------------------------------------------------------
# fetch_stim_log
# ----------------------------------------------------------------------------------------------------------------------
def test_fetch_stim_log_picks_entry_of_presentation():
    log, reason = fetch_stim_log(*_log_tables(), dict(KEY))
    assert reason == ''
    assert log['stim_md5'] == MD5_RGC and log['stim_file_name'] == 'RGC_MovingBar'
    assert (log['exp_num'], log['log_idx'], log['stim_idx']) == (1, 1, 2)


@pytest.mark.parametrize('n_pres', [0, 2])
def test_fetch_stim_log_needs_one_presentation_log(n_pres):
    log, reason = fetch_stim_log(*_log_tables(n_pres=n_pres), dict(KEY))
    assert log is None and reason.startswith(f'{n_pres} QDSpy log matches')


def test_fetch_stim_log_missing_stim_log_entry():
    pres_log, stim_log = _log_tables()
    stim_log.rows = [r for r in stim_log.rows if r['stim_idx'] != 2 or r['log_idx'] != 1 or r['exp_num'] != 1]
    log, reason = fetch_stim_log(pres_log, stim_log, dict(KEY))
    assert log is None and reason.startswith('0 QDSpy log entries')


@pytest.mark.parametrize('tables', [(None, FilterRel()), (FilterRel(), None)])
def test_fetch_stim_log_one_table_missing(tables):
    log, reason = fetch_stim_log(*tables, dict(KEY))
    assert log is None and 'no QDSpy log tables' in reason


# ----------------------------------------------------------------------------------------------------------------------
# MovingBarVersion
# ----------------------------------------------------------------------------------------------------------------------
def test_moving_bar_version_add_defaults():
    rel = FilterRel()
    MovingBarVersionTemplate.add_defaults(rel)
    assert [r['stim_md5'] for r in rel.rows] == [r['stim_md5'] for r in st.DEFAULT_MB_VERSIONS]
    assert all(r['dir_convention'] in st.MB_CONVENTIONS for r in rel.rows)


# ----------------------------------------------------------------------------------------------------------------------
# MbDirectionMap.make
# ----------------------------------------------------------------------------------------------------------------------
def test_dir_map_make_setup1_right_eye():
    row = _dir_map()
    assert {k: row[k] for k in KEY} == KEY
    assert row['stim_md5'] == MD5_RGC and row['stim_file_name'] == 'RGC_MovingBar'
    assert row['dir_convention'] == 'rgc_movingbar' and row['confidence'] == 'high' and row['reason'] == ''
    np.testing.assert_array_equal(row['script_dirs_deg'], SCRIPT_DIRS)
    assert row['script_dirs_deg'].dtype == float
    field, retina = _by_script(row, 'field_dirs_deg'), _by_script(row, 'retinal_dirs_deg')
    # RGC_MovingBar 0° moves down the screen, setup 1 maps screen -y to +YCoord; 90° moves left = -XCoord
    assert field[0] == pytest.approx(90) and field[90] == pytest.approx(180)
    # Right eye, orientation 0: script 0° nasal, 90° dorsal (documented case)
    assert retina[0] == pytest.approx(0, abs=1e-9) or retina[0] == pytest.approx(360)
    assert retina[90] == pytest.approx(90) and retina[270] == pytest.approx(270)
    np.testing.assert_allclose(row['dorsal_components'], np.sin(np.deg2rad(row['retinal_dirs_deg'])), atol=1e-9)


@pytest.mark.xfail(strict=True, reason="BUG: vectors_to_angles returns 360 instead of 0 for a tiny negative y "
                                       "(rounding of the script -> field matrix), outside the documented [0, 360)")
def test_dir_map_angles_in_0_360():
    row = _dir_map()  # script 270� gives the field vector (1, -1.8e-16) on setup 1
    for attr in ['field_dirs_deg', 'retinal_dirs_deg']:
        assert np.all((row[attr] >= 0) & (row[attr] < 360)), (attr, row[attr])
    assert st.vectors_to_angles([[1., -1e-17]])[0] == 0.


def test_dir_map_make_setup3_field_mirrored():
    row = _dir_map(stimulator_id='setup3_2016-11-14')  # screen x -> -XCoord, screen y -> -YCoord
    field = _by_script(row, 'field_dirs_deg')
    # 0� moves down the screen (+YCoord), 90� moves left on the screen = +XCoord (towards the curtain)
    assert field[0] == pytest.approx(90) and (field[90] == pytest.approx(0, abs=1e-9) or field[90] == pytest.approx(360))
    assert np.all((row['field_dirs_deg'] >= 0) & (row['field_dirs_deg'] < 360))


def test_dir_map_left_eye_mirrors_nasal_only():
    right, left = _dir_map(eye='right'), _dir_map(eye='left')
    np.testing.assert_allclose(left['field_dirs_deg'], right['field_dirs_deg'])
    np.testing.assert_allclose(left['dorsal_components'], right['dorsal_components'])
    # Mirroring the nasal axis maps angle a to 180 - a
    np.testing.assert_allclose(st.wrap_deg(left['retinal_dirs_deg'] - (180 - right['retinal_dirs_deg'])), 0,
                               atol=1e-9)
    assert _by_script(left, 'retinal_dirs_deg')[0] == pytest.approx(180)
    assert left['script_to_retina'][0] == pytest.approx(-right['script_to_retina'][0])
    assert left['script_to_retina'][1] == pytest.approx(right['script_to_retina'][1])


@pytest.mark.parametrize('eye', ['unknown', None])
def test_dir_map_unknown_eye_keeps_dorsal(eye):
    row = _dir_map(eye=eye)
    assert np.all(np.isnan(row['retinal_dirs_deg']))
    np.testing.assert_allclose(_by_script(row, 'dorsal_components')[90], 1, atol=1e-9)
    assert np.all(np.isnan(row['script_to_retina'][0])) and np.all(np.isfinite(row['script_to_retina'][1]))
    assert row['confidence'] == 'low' and 'eye' in row['reason']


@pytest.mark.parametrize('orientation_deg', [None, -1.])
def test_dir_map_unknown_orientation(orientation_deg):
    row = _dir_map(orientation_deg=orientation_deg)
    assert row['script_to_retina'] is None
    assert np.all(np.isnan(row['retinal_dirs_deg'])) and np.all(np.isnan(row['dorsal_components']))
    assert np.all(np.isfinite(row['field_dirs_deg']))
    assert row['confidence'] == 'low' and 'orientation' in row['reason']


def test_dir_map_orientation_rotates_retinal_dirs():
    rot0, rot90 = _dir_map(orientation_deg=0.), _dir_map(orientation_deg=90.)
    diff = st.wrap_deg(rot90['retinal_dirs_deg'] - rot0['retinal_dirs_deg'])
    assert np.allclose(diff, diff[0]) and abs(diff[0]) == pytest.approx(90)


def test_dir_map_without_log_tables():
    row = _dir_map(logs=False)
    assert row['stim_md5'] is None and row['stim_file_name'] is None and row['dir_convention'] is None
    assert row['script_to_retina'] is None and np.all(np.isnan(row['field_dirs_deg']))
    assert row['confidence'] == 'low' and 'no QDSpy log tables' in row['reason']


def test_dir_map_ds_version_from_log():
    row = _dir_map(md5=MD5_DS, name='DS')
    assert row['dir_convention'] == 'ds' and row['confidence'] == 'high'
    # DS 0° moves left on the screen = -XCoord on setup 1
    assert _by_script(row, 'field_dirs_deg')[0] == pytest.approx(180)


def test_dir_map_unknown_md5_convention_from_file_name():
    row = _dir_map(md5='f' * 32, name='RGC_MovingBar_new')
    assert row['dir_convention'] == 'rgc_movingbar' and row['confidence'] == 'medium'
    assert 'Unknown MB version' in row['reason']


def test_dir_map_stimulator_confidence_and_reason_propagate():
    row = _dir_map(stim_confidence='medium', stim_reason='outside documented period', eye='unknown')
    assert row['confidence'] == 'low'
    assert 'outside documented period' in row['reason'] and 'eye' in row['reason']
    assert len(row['reason']) <= 1023


def test_dir_map_duplicate_presentation_log():
    row = _dir_map(n_pres=2)
    assert row['stim_md5'] is None and row['confidence'] == 'low'
    assert '2 QDSpy log matches' in row['reason']


# ----------------------------------------------------------------------------------------------------------------------
# MbDirectionMap key_source, report, plot1
# ----------------------------------------------------------------------------------------------------------------------
def test_dir_map_key_source_only_movingbar():
    pres = JoinRel([dict(EXP, field='f1', stim_name='movingbar'), dict(EXP, field='f1', stim_name='chirp'),
                    dict(EXP, field='f2', stim_name='movingbar')], list(EXP) + ['field', 'stim_name'])
    stim = JoinRel([dict(stim_name='movingbar', stim_family='movingbar'), dict(stim_name='chirp', stim_family='chirp')],
                   ['stim_name'])
    exp_stim = JoinRel([dict(EXP, stimulator_id='s1', confidence='high')], list(EXP))
    orient = JoinRel([dict(EXP, eye='right', orientation_deg=0.)], list(EXP))
    rel = _DirMap(presentation_table=pres, stimulus_table=stim, experiment_stimulator_table=exp_stim,
                  retina_orientation_table=orient)
    keys = rel.key_source.to_dicts()
    assert sorted(k['field'] for k in keys) == ['f1', 'f2']
    assert all(set(k) == set(EXP) | {'field', 'stim_name'} for k in keys)


def test_dir_map_key_source_unbound():
    assert _DirMap().key_source is None


def _map_rows():
    base = dict(EXP, field='f1', stim_name='movingbar')
    return [
        dict(base, confidence='high', reason='', dir_convention='rgc_movingbar', stim_md5=MD5_RGC,
             script_dirs_deg=np.array([0., 90.]), retinal_dirs_deg=np.array([0., 90.])),
        dict(base, field='f2', confidence='low', reason='no log', dir_convention=None, stim_md5=None,
             script_dirs_deg=np.array([0., 90.]), retinal_dirs_deg=np.array([np.nan, np.nan])),
        dict(base, field='f3', exp_num=2, date='2020-02-01', confidence='low', reason='no log',
             dir_convention=None, stim_md5=None,
             script_dirs_deg=np.array([0., 90.]), retinal_dirs_deg=np.array([np.nan, np.nan])),
    ]


def test_dir_map_report():
    rel = _DirMap(_map_rows(), list(EXP) + ['field', 'stim_name'])
    df = rel.report()
    low = df[df['confidence'] == 'low'].iloc[0]
    assert (low['dir_convention'], low['stim_md5'], low['n_presentations']) == ('unknown', 'none', 2)
    assert (low['first_date'], low['last_date']) == ('2020-01-01', '2020-02-01')
    assert df['n_presentations'].sum() == 3
    assert len(_DirMap([], list(EXP)).report()) == 0


def test_dir_map_plot1_skips_nan():
    from matplotlib import pyplot as plt
    rel = _DirMap(_map_rows(), list(EXP) + ['field', 'stim_name'])
    fig, ax = rel.plot1()
    assert len(ax.texts) == 4 and 'high' in ax.get_title()
    plt.close(fig)
    fig, ax = rel.plot1(dict(field='f2'))
    assert len(ax.texts) == 0 and 'low' in ax.get_title()
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# MbRetinalPrefDir.make
# ----------------------------------------------------------------------------------------------------------------------
def _pref_dir(pref_dir, eye='right', location_rows=None, use_location=True):
    dir_map = _dir_map(eye=eye)
    fake = make_fake(MbRetinalPrefDirTemplate, ['make', '_min_od_dist_um'])
    fake.osds_table = FakeRel(dict(pref_dir=pref_dir))
    fake.mb_direction_map_table = FakeRel(dir_map)
    fake.retinal_field_location_table = FakeRel(rows=location_rows or []) if use_location else None
    key = dict(KEY, roi_id=3)
    fake.make(key)
    assert len(fake.inserted) == 1
    row = fake.inserted[0]
    assert {k: row[k] for k in key} == key
    return row


def test_pref_dir_make_without_location_table():
    row = _pref_dir(np.float32(np.pi / 2), use_location=False)
    assert row['pref_dir_retinal_deg'] == pytest.approx(90, abs=1e-4) and row['pref_dir_cardinal'] == 'dorsal'
    assert row['pref_dir_dorsal'] == pytest.approx(1, abs=1e-6) and row['pref_dir_rel_od_deg'] is None
    assert row['confidence'] == 'high' and row['reason'] == ''


def test_pref_dir_negative_rad_wraps_to_0_360():
    # OsDsIndexes stores the circular mean in (-pi, pi]: script 270° = -pi/2 is ventral, stored as 270 not -90
    row = _pref_dir(-np.pi / 2, use_location=False)
    assert row['pref_dir_retinal_deg'] == pytest.approx(270, abs=1e-4) and row['pref_dir_cardinal'] == 'ventral'
    assert isinstance(row['pref_dir_retinal_deg'], float)


def test_pref_dir_left_eye_mirrored():
    right = _pref_dir(0., eye='right', use_location=False)
    left = _pref_dir(0., eye='left', use_location=False)
    assert right['pref_dir_cardinal'] == 'nasal' and left['pref_dir_cardinal'] == 'temporal'
    assert left['pref_dir_retinal_deg'] == pytest.approx(180, abs=1e-4)


def test_pref_dir_od_position():
    # Field 500 µm nasal of the optic disc, preferred direction nasal: away from the optic disc
    row = _pref_dir(0., location_rows=[dict(temporal_nasal_pos_um=500., ventral_dorsal_pos_um=0.)])
    assert row['pref_dir_rel_od_deg'] == pytest.approx(0, abs=1e-4)
    # Field 500 µm dorsal, preferred direction nasal: +-90
    row = _pref_dir(0., location_rows=[dict(temporal_nasal_pos_um=0., ventral_dorsal_pos_um=500.)])
    assert row['pref_dir_rel_od_deg'] == pytest.approx(-90, abs=1e-4)
    # Field 500 µm temporal: towards the optic disc
    row = _pref_dir(0., location_rows=[dict(temporal_nasal_pos_um=-500., ventral_dorsal_pos_um=0.)])
    assert abs(row['pref_dir_rel_od_deg']) == pytest.approx(180, abs=1e-4)


@pytest.mark.parametrize('location_rows', [
    [],
    [dict(temporal_nasal_pos_um=None, ventral_dorsal_pos_um=500.)],  # eye unknown
    [dict(temporal_nasal_pos_um=None, ventral_dorsal_pos_um=None)],  # orientation unknown
    [dict(temporal_nasal_pos_um=500., ventral_dorsal_pos_um=0.)] * 2,
    [dict(temporal_nasal_pos_um=50., ventral_dorsal_pos_um=0.)],  # closer than _min_od_dist_um
])
def test_pref_dir_od_position_unknown(location_rows):
    row = _pref_dir(0., location_rows=location_rows)
    assert row['pref_dir_rel_od_deg'] is None
    assert row['pref_dir_retinal_deg'] == pytest.approx(0, abs=1e-4) or row['pref_dir_retinal_deg'] == \
        pytest.approx(360, abs=1e-4)


@pytest.mark.parametrize('pref_dir', [np.nan, np.float32(np.nan), None])
def test_pref_dir_missing_lowers_confidence(pref_dir):
    row = _pref_dir(pref_dir, location_rows=[dict(temporal_nasal_pos_um=500., ventral_dorsal_pos_um=0.)])
    assert row['pref_dir_retinal_deg'] is None and row['pref_dir_dorsal'] is None
    assert row['pref_dir_cardinal'] is None and row['pref_dir_rel_od_deg'] is None
    assert row['confidence'] == 'low' and row['reason'] == 'no preferred direction'


def test_pref_dir_eye_unknown_keeps_dorsal_and_reason():
    row = _pref_dir(np.pi / 2, eye='unknown', location_rows=[dict(temporal_nasal_pos_um=None,
                                                                  ventral_dorsal_pos_um=500.)])
    assert row['pref_dir_retinal_deg'] is None and row['pref_dir_rel_od_deg'] is None
    assert row['pref_dir_dorsal'] == pytest.approx(1, abs=1e-6)
    assert row['confidence'] == 'low' and 'eye' in row['reason']


def test_compute_retinal_pref_dir_reason_truncated_and_no_duplicate():
    s2r = np.eye(2)
    out = compute_retinal_pref_dir(np.nan, s2r, 'high', 'x' * 2000)
    assert len(out['reason']) == 1023
    out = compute_retinal_pref_dir(np.nan, s2r, 'low', 'no preferred direction')
    assert out['reason'] == 'no preferred direction'


# ----------------------------------------------------------------------------------------------------------------------
# MbRetinalPrefDir key_source, plot
# ----------------------------------------------------------------------------------------------------------------------
def test_pref_dir_key_source():
    osds = JoinRel([dict(KEY, roi_id=1, ds_pvalue=0.01), dict(KEY, roi_id=2, ds_pvalue=0.5)],
                   list(KEY) + ['roi_id'])
    dir_map = JoinRel([dict(KEY, eye='right')], list(KEY))
    keys = _PrefDir(osds_table=osds, mb_direction_map_table=dir_map).key_source.to_dicts()
    assert [k['roi_id'] for k in keys] == [1, 2] and 'ds_pvalue' not in keys[0]
    assert _PrefDir().key_source is None


def test_pref_dir_plot_only_ds_rois_with_angle():
    from matplotlib import pyplot as plt
    pk = list(KEY) + ['roi_id']
    osds = JoinRel([dict(KEY, roi_id=i, ds_pvalue=p) for i, p in enumerate([0.01, 0.01, 0.5, 0.01])], pk)
    rel = _PrefDir([dict(KEY, roi_id=0, pref_dir_retinal_deg=10.), dict(KEY, roi_id=1, pref_dir_retinal_deg=200.),
                    dict(KEY, roi_id=2, pref_dir_retinal_deg=30.), dict(KEY, roi_id=3, pref_dir_retinal_deg=None)],
                   pk, osds_table=osds)
    fig, ax = rel.plot()
    assert ax.get_title().startswith('n=2')
    heights = [p.get_height() for p in ax.patches]
    assert sum(heights) == 2
    plt.close(fig)
    fig, ax = rel.plot(dict(roi_id=1))
    assert ax.get_title().startswith('n=1')
    plt.close(fig)
