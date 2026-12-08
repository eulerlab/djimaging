"""NoiseStimOffset / MbStimOffset table methods with fake relations (no database): sign conventions of the logged
RF - ROI offsets (a wrong Stimulator offset shows up as table offset - true offset, `proposed` recovers the true one),
rf_qidx / d_qi / repetition-SD filters, NaN and empty handling, and the per-stimulator summaries."""
import re

import matplotlib
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.stimulator import stim_offset as so
from djimaging.tables.stimulator.stim_offset import MbStimOffsetTemplate, NoiseStimOffsetTemplate
from tests.utils.test_stim_offset import DIRS, _bar_snippets

matplotlib.use('Agg')

EXP = dict(experimenter='x', date='2020-01-01', exp_num=1)


class JoinRel:
    """Relation with rows: dict and simple 'attr > value' restrictions, natural join (``*``), proj, to_dicts,
    to_pandas (primary key as index), fetch1 and inserts."""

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
            attr, op, val = re.fullmatch(r'\s*(\w+)\s*(>|<)\s*(\S+)\s*', other).groups()
            cmp = (lambda a, b: a > b) if op == '>' else (lambda a, b: a < b)
            return self._new([r for r in self.rows if cmp(r[attr], float(val))])
        return self

    def __mul__(self, other):
        rows = []
        for a in self.rows:
            for b in other.rows:
                common = set(a) & set(b)
                if all(a[k] == b[k] for k in common):
                    rows.append({**a, **b})
        return self._new(rows, self.primary_key + [k for k in other.primary_key if k not in self.primary_key])

    def proj(self, *attrs):
        keep = self.primary_key + list(attrs)
        return self._new([{k: r[k] for k in keep if k in r} for r in self.rows])

    def to_dicts(self):
        return [dict(r) for r in self.rows]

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


_MIXIN = ['fields', 'estimates', 'plot_estimates', '_min_fields', '_z_min']


class _Noise(JoinRel):
    locals().update(_borrow(NoiseStimOffsetTemplate, _MIXIN + ['make', '_rf_qidx_min', '_rf_restriction']))


class _Mb(JoinRel):
    locals().update(_borrow(MbStimOffsetTemplate, _MIXIN + [
        'make', '_d_qi_min', '_max_rep_sd_um', '_speed_um_s', '_fs', '_max_lag_s', '_snippets_restriction']))


def _exp_stim(stimulator_id='s3', offset=(0., 0.), stimulators=None, experiments=None):
    """ExperimentStimulator (with get_geometry) and its Stimulator table."""
    stimulators = stimulators or [dict(stimulator_id=stimulator_id, setupid='3', offset_relx_um=offset[0],
                                       offset_rely_um=offset[1], confidence='high')]
    stim_tab = JoinRel(stimulators, ['stimulator_id'])
    experiments = experiments or [dict(EXP, stimulator_id=stimulator_id, confidence='medium')]
    exp_stim = JoinRel(experiments, list(EXP), stimulator_table=stim_tab)

    def get_geometry(key):
        sid = (exp_stim & key).fetch1('stimulator_id')
        relx, rely = (stim_tab & dict(stimulator_id=sid)).fetch1('offset_relx_um', 'offset_rely_um')
        return dict(offset_relx_um=float(relx), offset_rely_um=float(rely), stimulator_id=sid)

    exp_stim.get_geometry = get_geometry
    return exp_stim


# ----------------------------------------------------------------------------------------------------------------------
# _check_unique_rois
# ----------------------------------------------------------------------------------------------------------------------
def test_check_unique_rois():
    rows = [dict(field='f1', roi_id=1, p=1), dict(field='f1', roi_id=2, p=1), dict(field='f2', roi_id=1, p=1)]
    so._check_unique_rois(rows, ['field', 'roi_id'], {}, '_x')  # distinct ROIs
    so._check_unique_rois([], ['field', 'roi_id'], {}, '_x')
    with pytest.raises(ValueError, match='_rf_restriction'):
        so._check_unique_rois(rows + [dict(field='f1', roi_id=1, p=2)], ['field', 'roi_id'], {}, '_rf_restriction')


# ----------------------------------------------------------------------------------------------------------------------
# NoiseStimOffset.make
# ----------------------------------------------------------------------------------------------------------------------
ROI_PK = list(EXP) + ['field', 'roi_id']


def _noise_table(offsets, qidx, params=None, fit_extra=None):
    """offsets: list of (relx, rely) RF - ROI per ROI of field f1 of a noise presentation."""
    pres = dict(EXP, field='f1', stim_name='noise')
    params = params or [1] * len(offsets)
    rf_roi = JoinRel([dict(pres, roi_id=i + 1, rf_params=p, relx_rf_roi_um=dx, rely_rf_roi_um=dy)
                      for i, ((dx, dy), p) in enumerate(zip(offsets, params))],
                     ROI_PK + ['stim_name', 'rf_params'], roi_pos_wrt_field_tab=JoinRel([], ROI_PK))
    fit = JoinRel([dict(pres, roi_id=i + 1, rf_params=p, rf_qidx=q) for i, (q, p) in enumerate(zip(qidx, params))],
                  ROI_PK + ['stim_name', 'rf_params'])
    table = _Noise(primary_key=list(pres), presentation_table=JoinRel([pres], list(pres)),
                   experiment_stimulator_table=_exp_stim(), rf_roi_offset_table=rf_roi, rf_fit_table=fit)
    return table, pres


def test_noise_make_summary_and_qidx_filter():
    offsets = [(10., -4.), (14., -8.), (12., -6.), (500., 500.)]
    table, pres = _noise_table(offsets, qidx=[0.9, 0.6, 0.56, 0.55])  # last one at the threshold: excluded
    table.make(dict(pres))
    row, = table.inserted
    assert row['rf_qidx_min'] == 0.55 and row['n_rois'] == 3
    assert row['rf_roi_relx_um'] == pytest.approx(12.) and row['rf_roi_rely_um'] == pytest.approx(-6.)
    assert row['sem_relx_um'] == pytest.approx(2. / np.sqrt(3))
    assert row['median_relx_um'] == pytest.approx(12.) and row['median_rely_um'] == pytest.approx(-6.)


def test_noise_make_drops_nan_offsets():
    table, pres = _noise_table([(10., 1.), (np.nan, 2.), (3., np.nan), (20., 3.)], qidx=[0.9] * 4)
    table.make(dict(pres))
    row, = table.inserted
    assert row['n_rois'] == 2 and row['rf_roi_relx_um'] == pytest.approx(15.) and row['rf_roi_rely_um'] == 2.


def test_noise_make_no_good_rf():
    table, pres = _noise_table([(10., 1.), (5., 2.)], qidx=[0.1, 0.2])
    table.make(dict(pres))
    row, = table.inserted
    assert row['n_rois'] == 0
    assert all(row[k] is None for k in ['rf_roi_relx_um', 'rf_roi_rely_um', 'sem_relx_um', 'median_rely_um'])


def test_noise_make_one_roi_has_no_sem():
    table, pres = _noise_table([(10., 1.)], qidx=[0.9])
    table.make(dict(pres))
    row, = table.inserted
    assert row['n_rois'] == 1 and row['rf_roi_relx_um'] == 10. and row['sem_relx_um'] is None


def test_noise_make_several_param_sets():
    offsets = [(10., 1.), (30., 3.)]
    table, pres = _noise_table(offsets * 2, qidx=[0.9] * 4, params=[1, 1, 2, 2])
    for r, roi_id in zip(table.rf_roi_offset_table.rows + table.rf_fit_table.rows, [1, 2, 1, 2] * 2):
        r['roi_id'] = roi_id  # two parameter sets of the same two ROIs
    with pytest.raises(ValueError, match='_rf_restriction'):
        table.make(dict(pres))
    table._rf_restriction = dict(rf_params=2)
    table.make(dict(pres))
    row, = table.inserted
    assert row['n_rois'] == 2 and row['rf_roi_relx_um'] == pytest.approx(20.)


# ----------------------------------------------------------------------------------------------------------------------
# MbStimOffset.make
# ----------------------------------------------------------------------------------------------------------------------
MB_PK = list(EXP) + ['field', 'stim_name', 'cond1']
SNIP_PK = MB_PK + ['roi_id', 'traces_params']


def _mb_table(rois, true_center=(0., 0.), table_offset=(0., 0.), field_dirs=DIRS, stim_dict=None, n_reps=3,
              noise=0., d_qi=None):
    """rois: list of (roi_id, ROI position (relx, rely), RF position) in the field frame (um), RF = ROI if None.

    The stimulus center is at `true_center` (relative to the field center), the Stimulator row says `table_offset`."""
    pres = dict(EXP, field='f1', stim_name='movingbar', cond1='control')
    snip_rows, osds_rows, pos_rows = [], [], []
    for i, (roi_id, roi_pos, rf_pos) in enumerate(rois):
        rf_pos = roi_pos if rf_pos is None else rf_pos
        snippets, t0, triggers, dt = _bar_snippets(np.subtract(rf_pos, true_center), DIRS, n_reps=n_reps,
                                                   noise=noise, seed=i)
        roi = dict(pres, roi_id=roi_id)
        snip_rows.append(dict(roi, traces_params=1, snippets=snippets, snippets_t0=t0, snippets_dt=np.float32(dt),
                              triggertimes_snippets=triggers[None, :].astype(np.float32)))
        osds_rows.append(dict(roi, traces_params=1, d_qi=0.9 if d_qi is None else d_qi[i]))
        pos_rows.append(dict(EXP, field='f1', roi_id=roi_id, relx_wrt_field=roi_pos[0], rely_wrt_field=roi_pos[1]))
    table = _Mb(
        primary_key=MB_PK,
        mb_direction_map_table=JoinRel([dict(pres, field_dirs_deg=np.asarray(field_dirs, dtype=float))], MB_PK),
        stimulus_table=JoinRel([dict(stim_name='movingbar', stim_dict=stim_dict)], ['stim_name']),
        experiment_stimulator_table=_exp_stim(offset=table_offset),
        snippets_table=JoinRel(snip_rows, SNIP_PK), osds_table=JoinRel(osds_rows, SNIP_PK),
        roi_pos_wrt_field_table=JoinRel(pos_rows, ROI_PK), Roi=JoinRel([], SNIP_PK))
    return table, pres


def test_mb_make_recovers_true_center():
    """RFs on their ROIs, stimulus center at (30, -20), table says (0, 0): mean RF - ROI = table - true offset."""
    rois = [(1, (-40., 10.), None), (2, (25., 35.), None), (3, (60., -50.), None)]
    table, pres = _mb_table(rois, true_center=(30., -20.), stim_dict=dict(velumsec=1000.))
    table.make(dict(pres))
    row, = table.inserted
    assert row['speed_um_s'] == 1000. and row['issue'] is None and row['n_rois_total'] == 3 and row['n_rois'] == 3
    assert row['rf_roi_relx_um'] == pytest.approx(-30., abs=8) and row['rf_roi_rely_um'] == pytest.approx(20., abs=8)
    parts = {p['roi_id']: p for p in table.Roi.inserted}
    assert set(parts) == {1, 2, 3}
    for roi_id, roi_pos, _ in rois:
        p = parts[roi_id]
        assert p['used'] and p['n_reps'] == 3 and p['d_qi'] == 0.9 and p['traces_params'] == 1
        # without a table offset the bar center is relative to the stimulus center: RF - true center
        assert p['bar_relx_um'] == pytest.approx(roi_pos[0] - 30., abs=8)
        assert p['bar_rely_um'] == pytest.approx(roi_pos[1] + 20., abs=8)
        assert p['relx_rf_roi_um'] == pytest.approx(p['bar_relx_um'] - roi_pos[0])


def test_mb_make_correct_table_offset_gives_zero():
    rois = [(1, (-40., 10.), None), (2, (25., 35.), None)]
    table, pres = _mb_table(rois, true_center=(30., -20.), table_offset=(30., -20.))
    table.make(dict(pres))
    row, = table.inserted
    assert row['rf_roi_relx_um'] == pytest.approx(0., abs=8) and row['rf_roi_rely_um'] == pytest.approx(0., abs=8)
    for p, (_, roi_pos, _) in zip(table.Roi.inserted, rois):  # bar centers in the field frame
        assert p['bar_relx_um'] == pytest.approx(roi_pos[0], abs=8)
        assert p['bar_rely_um'] == pytest.approx(roi_pos[1], abs=8)


def test_mb_make_speed_from_stim_dict():
    """A bar twice as fast covers twice the distance in the same lag: positions scale with the speed used."""
    rois = [(1, (50., 0.), None)]
    t_slow, pres = _mb_table(rois)  # no stim_dict: default speed
    t_slow.make(dict(pres))
    t_fast, _ = _mb_table(rois, stim_dict=dict(velumsec=2000.))
    t_fast.make(dict(pres))
    assert t_slow.inserted[0]['speed_um_s'] == 1000. and t_fast.inserted[0]['speed_um_s'] == 2000.
    assert t_fast.Roi.inserted[0]['bar_relx_um'] == pytest.approx(2 * t_slow.Roi.inserted[0]['bar_relx_um'], rel=0.1)


def test_mb_make_unknown_directions():
    table, pres = _mb_table([(1, (0., 0.), None)], field_dirs=[np.nan] * 8)
    table.make(dict(pres))
    row, = table.inserted
    assert row['n_rois_total'] == 0 and row['n_rois'] == 0 and 'MbDirectionMap' in row['issue']
    assert row['rf_roi_relx_um'] is None and table.Roi.inserted == []


def test_mb_make_filters_d_qi_and_rep_sd():
    rois = [(1, (0., 0.), None), (2, (20., 0.), None), (3, (-20., 10.), None)]
    table, pres = _mb_table(rois, d_qi=[0.9, 0.6, 0.3])  # d_qi at the threshold is excluded
    table.make(dict(pres))
    used = {p['roi_id']: p['used'] for p in table.Roi.inserted}
    assert used == {1: True, 2: False, 3: False}
    assert table.inserted[0]['n_rois'] == 1 and table.inserted[0]['n_rois_total'] == 3

    table, pres = _mb_table(rois)
    table._max_rep_sd_um = -1.  # noise-free repetitions agree exactly (rep_sd 0)
    table.make(dict(pres))
    assert not any(p['used'] for p in table.Roi.inserted) and table.inserted[0]['n_rois'] == 0
    assert table.inserted[0]['issue'] is None  # RF centers exist, none used


def test_mb_make_single_repetition_not_used():
    table, pres = _mb_table([(1, (10., 0.), None)], n_reps=1)
    table.make(dict(pres))
    p, = table.Roi.inserted
    assert p['n_reps'] == 1 and p['rep_sd_um'] is None and not p['used'] and p['bar_relx_um'] is not None


def test_mb_make_no_response():
    table, pres = _mb_table([(1, (10., 0.), None), (2, (0., 0.), None)])
    table.snippets_table.rows[0]['snippets'] = np.zeros_like(table.snippets_table.rows[0]['snippets'])
    table.make(dict(pres))
    parts = {p['roi_id']: p for p in table.Roi.inserted}
    assert parts[1]['bar_relx_um'] is None and parts[1]['relx_rf_roi_um'] is None and not parts[1]['used']
    assert table.inserted[0]['n_rois_total'] == 1 and table.inserted[0]['issue'] is None

    table.snippets_table.rows[1]['snippets'] = np.zeros_like(table.snippets_table.rows[1]['snippets'])
    table.inserted, table.Roi.inserted = [], []
    table.make(dict(pres))
    assert table.inserted[0]['n_rois_total'] == 0 and table.inserted[0]['issue'] == 'no ROI with a bar RF center'


def test_mb_make_several_param_sets():
    table, pres = _mb_table([(1, (10., 0.), None)])
    table.snippets_table.rows.append(dict(table.snippets_table.rows[0], traces_params=2))
    table.osds_table.rows.append(dict(table.osds_table.rows[0], traces_params=2))
    with pytest.raises(ValueError, match='_snippets_restriction'):
        table.make(dict(pres))
    table._snippets_restriction = dict(traces_params=2)
    table.make(dict(pres))
    p, = table.Roi.inserted
    assert p['traces_params'] == 2


# ----------------------------------------------------------------------------------------------------------------------
# fields / estimates / plot_estimates
# ----------------------------------------------------------------------------------------------------------------------
def _summary_table(per_stim):
    """per_stim: {stimulator_id: (table offset, list of (date, n_rois, relx, rely))}; one experiment per row."""
    stimulators, experiments, rows = [], [], []
    for sid, (offset, fields) in per_stim.items():
        stimulators.append(dict(stimulator_id=sid, setupid='3', offset_relx_um=offset[0], offset_rely_um=offset[1],
                                confidence='high'))
        for i, (date, n, dx, dy) in enumerate(fields):
            exp = dict(experimenter=sid, date=date, exp_num=i)
            experiments.append(dict(exp, stimulator_id=sid, confidence='medium'))
            rows.append(dict(exp, field='f1', stim_name='noise', n_rois=n, rf_roi_relx_um=dx, rf_roi_rely_um=dy))
    return _Noise(rows, list(EXP) + ['field', 'stim_name'],
                  experiment_stimulator_table=_exp_stim(stimulators=stimulators, experiments=experiments))


def _fields(mean, n, sd=2., seed=0, n_rois=10):
    rng = np.random.default_rng(seed)
    return [(f'2020-01-{i + 1:02d}', n_rois, mean[0] + rng.normal(0, sd), mean[1] + rng.normal(0, sd))
            for i in range(n)]


def test_fields_joins_assigned_stimulator():
    table = _summary_table({'a': ((5., -3.), _fields((1., 2.), 2)), 'b': ((0., 0.), _fields((0., 0.), 1))})
    df = table.fields()
    assert len(df) == 3 and 'confidence' not in df.columns
    assert set(df.loc[df.stimulator_id == 'a', 'offset_relx_um']) == {5.}
    assert set(df.loc[df.stimulator_id == 'a', 'offset_rely_um']) == {-3.}
    assert set(df.loc[df.stimulator_id == 'b', 'setupid']) == {'3'}
    assert {'date', 'n_rois', 'rf_roi_relx_um'} <= set(df.columns)


def test_estimates_propose_table_minus_mean():
    table = _summary_table({'a': ((5., -3.), _fields((20., -10.), 12) + [('2021-01-01', 0, None, None)]),
                            'b': ((5., 0.), _fields((0., 0.), 12, seed=1)),
                            'c': ((0., 0.), _fields((30., 0.), 5, seed=2))})
    est = table.estimates().set_index('stimulator_id')
    assert list(est.index) == ['a', 'b', 'c']
    assert est.loc['a', 'ok'] and not est.loc['b', 'ok'] and not est.loc['c', 'ok']  # c: below _min_fields
    assert est.loc['a', 'n_fields'] == 12 and est.loc['a', 'n_rois'] == 120  # field without ROIs ignored
    assert est.loc['a', 'last_date'] == '2020-01-12'
    assert est.loc['a', 'proposed_relx_um'] == pytest.approx(5. - est.loc['a', 'rf_roi_relx_um'])
    assert est.loc['a', 'proposed_relx_um'] == pytest.approx(-15., abs=2)
    assert est.loc['a', 'proposed_rely_um'] == pytest.approx(7., abs=2)
    # thresholds can be overridden per call, also with falsy values
    assert table.estimates(min_fields=5).set_index('stimulator_id').loc['c', 'ok']
    assert not table.estimates(z_min=1e6)['ok'].any()
    assert table.estimates(min_fields=0, z_min=0.).set_index('stimulator_id').loc['b', 'ok'] == (
        est.loc['b', 'sem_relx_um'] > 0)


def test_estimates_empty():
    table = _summary_table({})
    assert len(table.estimates()) == 0 and table.plot_estimates() is None
    table = _summary_table({'a': ((0., 0.), [('2020-01-01', 0, None, None)])})  # no presentation with ROIs
    assert len(table.estimates()) == 0 and table.plot_estimates() is None


def test_plot_estimates():
    import matplotlib.pyplot as plt
    table = _summary_table({'a': ((5., -3.), _fields((20., -10.), 12)), 'b': ((0., 0.), _fields((0., 0.), 3))})
    fig = table.plot_estimates()
    ax0, ax1 = fig.axes[:2]
    assert [t.get_text() for t in ax0.get_yticklabels()] == ['a (n=12)', 'b (n=3)']
    assert 'XCoord' in ax0.get_xlabel() and 'YCoord' in ax1.get_xlabel()
    plt.close(fig)


def test_key_sources():
    noise_table, pres = _noise_table([(1., 1.)], qidx=[0.9])
    ks = vars(NoiseStimOffsetTemplate)['key_source'].fget(noise_table)
    assert ks.to_dicts() == [pres]
    mb_table, mb_pres = _mb_table([(1, (0., 0.), None)])
    assert vars(MbStimOffsetTemplate)['key_source'].fget(mb_table).to_dicts() == [mb_pres]
    unbound = JoinRel(presentation_table=None, experiment_stimulator_table=None, rf_roi_offset_table=None,
                      mb_direction_map_table=None, snippets_table=None)
    assert vars(NoiseStimOffsetTemplate)['key_source'].fget(unbound) is None  # before the schema binds the tables
    assert vars(MbStimOffsetTemplate)['key_source'].fget(unbound) is None
