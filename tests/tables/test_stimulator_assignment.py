"""Stimulator / ImagingSetup tables and the per-experiment assignment (ExperimentStimulator, ExperimentImagingSetup)
with fake relations (no database): date boundaries of the default periods (stimulator_delay.csv), unknown setupids,
add_manual, delay units (ms stored, s returned), geometry axes and the reports."""
import datetime
import re
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.stimulator.stimulator import (
    ExperimentImagingSetupTemplate, ExperimentStimulatorTemplate, ImagingSetupTemplate, StimulatorTemplate)
from djimaging.utils import stimulator as st
from djimaging.utils.scanm.setup_utils import get_stimulator_delay

matplotlib.use('Agg')

EXP_PK = ['experimenter', 'date', 'exp_num']


class JoinRel:
    """Relation with rows: dict restriction, semijoin with another JoinRel (``&``), antijoin (``-``), proj,
    to_dicts, to_pandas (primary key as index), fetch1, keys and inserts."""
    __name__ = 'JoinRel'

    def __init__(self, rows=(), primary_key=(), **attrs):
        self.rows = [dict(r) for r in rows]
        self.primary_key = list(primary_key)
        self.inserted = []
        self.insert_kwargs = []
        for k, v in attrs.items():
            setattr(self, k, v)

    def _new(self, rows):
        new = JoinRel(rows, self.primary_key)
        new.__name__ = self.__name__
        return new

    def __call__(self):
        return self

    @staticmethod
    def _match(a, b):
        return all(a[k] == b[k] for k in set(a) & set(b))

    def __and__(self, other):
        if isinstance(other, dict):
            return self._new([r for r in self.rows if all(r[k] == v for k, v in other.items() if k in r)])
        return self._new([r for r in self.rows if any(self._match(r, o) for o in other.rows)])

    def __sub__(self, other):
        return self._new([r for r in self.rows if not any(self._match(r, o) for o in other.rows)])

    def proj(self, *attrs):
        keep = self.primary_key + list(attrs)
        return self._new([{k: r[k] for k in keep if k in r} for r in self.rows])

    def keys(self):
        return [{k: r[k] for k in self.primary_key} for r in self.rows]

    def to_dicts(self):
        return [dict(r) for r in self.rows]

    def to_pandas(self):
        df = pd.DataFrame(self.rows)
        return df.set_index(self.primary_key) if len(df) else df

    def fetch1(self, *attrs):
        if len(self.rows) != 1:
            raise ValueError(f"fetch1: {len(self.rows)} rows")
        values = tuple(self.rows[0][a] for a in attrs)
        return values[0] if len(values) == 1 else values

    def insert1(self, row, **kwargs):
        self.inserted.append(dict(row))
        self.insert_kwargs.append(kwargs)
        if kwargs.get('skip_duplicates') and any(
                all(r[k] == row[k] for k in self.primary_key) for r in self.rows):
            return
        self.rows.append(dict(row))

    def insert(self, rows, **kwargs):
        for r in rows:
            self.insert1(r, **kwargs)


def _borrow(template_cls, names):
    def raw(name):
        for klass in template_cls.__mro__:
            if name in vars(klass):
                return vars(klass)[name]
        raise AttributeError(name)
    return {n: raw(n) for n in names}


_ASSIGN = ['key_source', 'make', 'add_manual', 'report_unassigned', 'report', '_fetch_assigned', '_id_key',
           '_assign', '_setup_table']


class _Stimulator(JoinRel):
    __name__ = 'Stimulator'
    locals().update(_borrow(StimulatorTemplate, ['add', 'add_defaults', 'get_geometry']))


class _ImagingSetup(JoinRel):
    __name__ = 'ImagingSetup'
    locals().update(_borrow(ImagingSetupTemplate, ['add_defaults']))


class _ExpStim(JoinRel):
    locals().update(_borrow(ExperimentStimulatorTemplate, _ASSIGN + [
        'get_geometry', 'get_stimulator_delay_s', 'plot_screen_axes']))


class _ExpImaging(JoinRel):
    locals().update(_borrow(ExperimentImagingSetupTemplate, _ASSIGN + ['get_recording_params']))


def _d(s):
    return datetime.date.fromisoformat(s)


def _experiments(setups_dates):
    """Experiment (with part ExpInfo) for a list of (setupid, date)."""
    rows = [dict(experimenter='x', date=_d(date), exp_num=i + 1) for i, (_, date) in enumerate(setups_dates)]
    info = [dict(r, setupid=s) for r, (s, _) in zip(rows, setups_dates)]
    return JoinRel(rows, EXP_PK, ExpInfo=JoinRel(info, EXP_PK))


def _stim_tables(setups_dates):
    stim = _Stimulator(primary_key=['stimulator_id'])
    stim.add_defaults()
    exp_stim = _ExpStim(primary_key=EXP_PK, experiment_table=_experiments(setups_dates), stimulator_table=stim)
    return exp_stim, stim


def _populate(table):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        for key in table.key_source.keys():
            table.make(key)
    return [str(x.message) for x in w]


# Stimulator / ImagingSetup ------------------------------------------------------------------------------------------
def test_stimulator_add_defaults_inserts_all_and_skips_duplicates():
    stim = _Stimulator(primary_key=['stimulator_id'])
    stim.add_defaults()
    stim.add_defaults()  # second call: duplicates skipped, no error
    assert len(stim.rows) == len(st.DEFAULT_STIMULATORS)
    assert all(kw['skip_duplicates'] for kw in stim.insert_kwargs)
    assert {r['stimulator_id'] for r in stim.rows} == {r['stimulator_id'] for r in st.DEFAULT_STIMULATORS}


def test_stimulator_add_validates_axes_and_stringifies_setupid():
    stim = _Stimulator(primary_key=['stimulator_id'])
    with pytest.raises(ValueError, match='orthogonal'):
        stim.add('bad', 1, '+x', '-x', 'high', 'src', 50.)
    with pytest.raises(ValueError, match='Unknown axis'):
        stim.add('bad', 1, 'x', '+y', 'high', 'src', 50.)
    assert stim.rows == []
    stim.add('s', 1, '+y', '+x', 'low', 'src', 50., valid_from='2020-01-01', offset_relx_um=3.)
    row = stim.rows[0]
    assert row['setupid'] == '1' and row['valid_to'] is None and row['documented_from'] is None
    assert row['offset_relx_um'] == 3. and row['offset_rely_um'] == 0. and row['color_map'] == 'unknown'


def test_stimulator_get_geometry_returns_python_floats():
    stim = _Stimulator(primary_key=['stimulator_id'])
    stim.add('s', '3', '-x', '-y', 'high', 'src', 50., offset_relx_um=np.float32(1.5), offset_rely_um=np.float32(-2))
    geometry = stim.get_geometry('s')
    assert geometry == dict(screen_x_axis='-x', screen_y_axis='-y', offset_relx_um=1.5, offset_rely_um=-2.)
    assert all(type(geometry[k]) is float for k in ('offset_relx_um', 'offset_rely_um'))


def test_imaging_setup_add_defaults():
    tab = _ImagingSetup(primary_key=['imaging_setup_id'])
    tab.add_defaults()
    tab.add_defaults()
    assert len(tab.rows) == len(st.DEFAULT_IMAGING_SETUPS)


# Assignment ---------------------------------------------------------------------------------------------------------
def _csv_boundaries():
    """(setupid, date) on the last day of each delay period and on the first day of the next (and of the first one)."""
    cases = []
    for setupid, periods in st.stimulator_delay_periods().items():
        for valid_from, valid_to, _ in periods:
            cases.append((setupid, valid_from))
            if valid_to is not None:
                cases.append((setupid, valid_to))
    return cases


def test_assignment_matches_legacy_delay_at_every_period_boundary():
    """Delay from ExperimentStimulator (stored in ms, returned in s) equals setup_utils.get_stimulator_delay on the
    first and the last day of every period of stimulator_delay.csv: valid_from and valid_to are inclusive."""
    cases = _csv_boundaries()
    exp_stim, _ = _stim_tables(cases)
    assert _populate(exp_stim) == []
    assert len(exp_stim.rows) == len(cases)
    for i, (setupid, date) in enumerate(cases):
        key = dict(experimenter='x', date=_d(date), exp_num=i + 1)
        delay_s = exp_stim.get_stimulator_delay_s(key)
        assert type(delay_s) is float
        assert delay_s == pytest.approx(get_stimulator_delay(date, int(setupid))), (setupid, date)


@pytest.mark.parametrize('date,stimulator_id,x_axis,delay_s', [
    ('2016-11-13', 'setup3_2000-01-01', '+x', 0.066),  # QDS2 era (Baden16): screen x mirrored
    ('2016-11-14', 'setup3_2016-11-14', '-x', 0.018),  # stimulator changed on this day
])
def test_setup3_switch_2016_11_14(date, stimulator_id, x_axis, delay_s):
    exp_stim, _ = _stim_tables([('3', date)])
    _populate(exp_stim)
    key = exp_stim.keys()[0]
    geometry = exp_stim.get_geometry(key)
    assert geometry['stimulator_id'] == stimulator_id and geometry['screen_x_axis'] == x_axis
    assert geometry['confidence'] == 'medium' and geometry['reason'] != ''
    assert exp_stim.get_stimulator_delay_s(key) == pytest.approx(delay_s)


@pytest.mark.parametrize('setupid,matrix,plot_x,plot_y', [
    # setup 1: screen +x -> +XCoord (down in the top view), screen +y -> -YCoord (left)
    ('1', [[1, 0], [0, -1]], (0, -1), (-1, 0)),
    # setup 3: screen +x -> -XCoord (up), screen +y -> -YCoord (left)
    ('3', [[-1, 0], [0, -1]], (0, 1), (-1, 0)),
])
def test_get_geometry_and_plot_screen_axes(setupid, matrix, plot_x, plot_y):
    exp_stim, _ = _stim_tables([(setupid, '2023-06-01')])
    _populate(exp_stim)
    key = dict(exp_stim.keys()[0], field='GCL0')  # any key below the experiment
    geometry = exp_stim.get_geometry(key)
    assert set(geometry) == {'screen_x_axis', 'screen_y_axis', 'offset_relx_um', 'offset_rely_um', 'stimulator_id',
                             'confidence', 'reason', 'screen_to_field'}
    assert geometry['confidence'] == 'high' and geometry['reason'] == ''
    np.testing.assert_array_equal(geometry['screen_to_field'], matrix)
    # screen +x along screen_to_field[:, 0]
    np.testing.assert_array_equal(geometry['screen_to_field'] @ [1, 0], st._AXIS_VECTORS[geometry['screen_x_axis']])

    fig, ax = exp_stim.plot_screen_axes(key)
    arrows = [c for c in ax.get_children() if isinstance(c, matplotlib.text.Annotation)]
    assert [tuple(np.round(a.xy, 9)) for a in arrows] == [plot_x, plot_y]
    assert setupid in ax.get_title()
    matplotlib.pyplot.close(fig)


@pytest.mark.parametrize('setupid', ['', 'unknown', 'nan', '4'])
def test_unknown_setupid_is_not_assigned_and_reported(setupid):
    exp_stim, _ = _stim_tables([('1', '2023-06-01'), (setupid, '2023-06-01')])
    messages = _populate(exp_stim)
    assert len(exp_stim.rows) == 1 and exp_stim.rows[0]['exp_num'] == 1
    assert len(messages) == 1 and 'Not assigned' in messages[0] and 'Stimulator' in messages[0]

    df = exp_stim.report_unassigned()
    assert list(df['exp_num']) == [2] and list(df['setupid']) == [setupid]
    assert df['reason'].iloc[0] == st.assign_stimulator(setupid, _d('2023-06-01'), st.DEFAULT_STIMULATORS)[2]
    assert df['reason'].iloc[0] != ''

    with pytest.raises(ValueError, match='no assignment'):
        exp_stim.get_stimulator_delay_s(dict(exp_num=2))


def test_report_unassigned_empty_when_all_assigned():
    exp_stim, _ = _stim_tables([('1', '2023-06-01')])
    _populate(exp_stim)
    assert len(exp_stim.report_unassigned()) == 0


def test_add_manual_assigns_unassigned_experiment():
    exp_stim, stim = _stim_tables([('1', '2023-06-01'), ('4', '2023-06-02')])
    _populate(exp_stim)
    exp_stim.add_manual(dict(exp_num=2), 'setup3_2021-05-07', 'low', 'r' * 2000)
    row = exp_stim.inserted[-1]
    assert row == dict(experimenter='x', date=_d('2023-06-02'), exp_num=2, stimulator_id='setup3_2021-05-07',
                       confidence='low', reason='r' * 1023)
    assert exp_stim.insert_kwargs[-1] == dict(allow_direct_insert=True)
    assert len(exp_stim.report_unassigned()) == 0
    assert exp_stim.get_stimulator_delay_s(dict(exp_num=2)) == pytest.approx(0.075)

    with pytest.raises(ValueError, match='found 2'):
        exp_stim.add_manual(dict(experimenter='x'), 'setup1_2019-12-12', 'low', 'r')
    with pytest.raises(ValueError, match='found 0'):
        exp_stim.add_manual(dict(exp_num=3), 'setup1_2019-12-12', 'low', 'r')


def test_report_counts_per_stimulator_and_reason():
    cases = [('1', '2023-06-01'), ('1', '2024-01-01'), ('3', '2019-02-01'), ('3', '2019-03-01'), ('3', '2020-03-01'),
             ('3', '2023-06-01')]
    exp_stim, _ = _stim_tables(cases)
    _populate(exp_stim)
    df = exp_stim.report()
    counts = {(r['stimulator_id'], r['confidence']): r['n_experiments'] for r in df.to_dict('records')}
    assert counts == {('setup1_2019-12-12', 'high'): 2, ('setup3_2016-11-14', 'medium'): 2,
                      ('setup3_2019-09-06', 'medium'): 1, ('setup3_2023-03-09', 'high'): 1}
    # Dated reasons are grouped without the date, with first and last date
    row = df[df['stimulator_id'] == 'setup3_2016-11-14'].iloc[0]
    assert not re.search(r'\d{4}-\d{2}-\d{2} is outside', row['reason'])
    assert 'outside the documented period' in row['reason']
    assert (row['first_date'], row['last_date']) == (_d('2019-02-01'), _d('2019-03-01'))
    assert len(df) == 4

    detailed = exp_stim.report(detailed=True)
    assert detailed['n_experiments'].sum() == len(cases)
    assert len(detailed) == 5  # the two dated reasons of setup3_2016-11-14 are separate


def test_report_empty():
    exp_stim, _ = _stim_tables([('4', '2023-06-01')])
    _populate(exp_stim)
    assert len(exp_stim.report()) == 0


# Imaging setup ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('setupid,expected', [
    ('1', dict(scan_width_um=112., npixartifact=1)),
    (3, dict(scan_width_um=71.5, npixartifact=3)),
    ('2.0', dict(scan_width_um=71.5, npixartifact=4)),
])
def test_imaging_setup_assignment_and_recording_params(setupid, expected):
    setups = _ImagingSetup(primary_key=['imaging_setup_id'])
    setups.add_defaults()
    exp_img = _ExpImaging(primary_key=EXP_PK, experiment_table=_experiments([(setupid, '2015-01-01')]),
                          imaging_setup_table=setups)
    assert _populate(exp_img) == []
    params = exp_img.get_recording_params(exp_img.keys()[0])
    assert params == expected
    assert type(params['scan_width_um']) is float and type(params['npixartifact']) is int


def test_imaging_setup_unknown_setupid():
    setups = _ImagingSetup(primary_key=['imaging_setup_id'])
    setups.add_defaults()
    exp_img = _ExpImaging(primary_key=EXP_PK, experiment_table=_experiments([('9', '2015-01-01')]),
                          imaging_setup_table=setups)
    messages = _populate(exp_img)
    assert exp_img.rows == [] and 'ImagingSetup' in messages[0]
    assert 'No imaging setup' in exp_img.report_unassigned()['reason'].iloc[0]
    with pytest.raises(ValueError, match='no assignment'):
        exp_img.get_recording_params(dict(exp_num=1))
