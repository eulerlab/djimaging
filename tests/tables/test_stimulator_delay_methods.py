"""LightArtifactDelay table methods with fake relations (no database): key_source restriction, make with a configured
reference store (store-relative raw_file, NaN -> NULL, issue truncation), _store_path, and the per-experiment and
per-Stimulator summaries (delays in ms, diff = measured - table, min_experiments / max_iqr_ms boundaries, empty)."""
import datajoint as dj
import matplotlib
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.stimulator.stimulator_delay import LightArtifactDelayTemplate
from djimaging.utils import light_artifact

matplotlib.use('Agg')

EXP_PK = ['experimenter', 'date', 'exp_num']


class JoinRel:
    """Relation with rows: dict restriction, semijoin with another relation, natural join (``*``), proj, to_dicts,
    to_pandas (primary key as index), fetch1 and insert1."""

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
        return self._new([a for a in self.rows if any(all(a[k] == b[k] for k in set(a) & set(b))
                                                      for b in other.rows)])

    def __mul__(self, other):
        rows = [{**a, **b} for a in self.rows for b in other.rows if all(a[k] == b[k] for k in set(a) & set(b))]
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


def _raw(name):
    for klass in LightArtifactDelayTemplate.__mro__:
        if name in vars(klass):
            return vars(klass)[name]
    raise AttributeError(name)


class _Delay(JoinRel):
    locals().update({n: _raw(n) for n in ['make', '_store_path', 'files', 'experiments', 'estimates',
                                          'plot_timeline', '_stim_family', '_ntrigger_rep']})


def _key_source(table):
    return _raw('key_source').fget(table)


@pytest.fixture
def ref_store(tmp_path):
    """A DataJoint config with a local reference store (restored afterwards)."""
    old = dj.config['stores']
    root = tmp_path / 'ref'
    root.mkdir()
    dj.config['stores'] = {'reference': {'protocol': 'file', 'location': str(root)}}
    try:
        yield root
    finally:
        dj.config['stores'] = old


# ----------------------------------------------------------------------------------------------------------------------
# key_source
# ----------------------------------------------------------------------------------------------------------------------
def test_key_source_only_chirps_with_two_triggers_per_rep():
    exp = dict(experimenter='A', date='2020-01-01', exp_num=1)
    stimuli = JoinRel([dict(stim_name='chirp', stim_family='chirp', ntrigger_rep=2),
                       dict(stim_name='lchirp', stim_family='chirp', ntrigger_rep=2),
                       dict(stim_name='chirp1', stim_family='chirp', ntrigger_rep=1),
                       dict(stim_name='noise', stim_family='noise', ntrigger_rep=2)], ['stim_name'])
    pres = JoinRel([dict(exp, field='f1', stim_name=s, pres_data_file='x') for s in
                    ['chirp', 'lchirp', 'chirp1', 'noise']], EXP_PK + ['field', 'stim_name'])
    other_exp = dict(exp, exp_num=2)  # assigned a stimulator, but no presentation
    exp_stim = JoinRel([dict(exp, stimulator_id='s1', confidence='high'),
                        dict(other_exp, stimulator_id='s1', confidence='high')], EXP_PK)
    table = _Delay(presentation_table=pres, stimulus_table=stimuli, experiment_stimulator_table=exp_stim)
    ks = _key_source(table).to_dicts()
    assert sorted(r['stim_name'] for r in ks) == ['chirp', 'lchirp']
    assert all(set(r) == set(EXP_PK + ['field', 'stim_name']) for r in ks)  # no secondary attributes


def test_key_source_unbound():
    table = _Delay(presentation_table=None, stimulus_table=None, experiment_stimulator_table=None)
    assert _key_source(table) is None


# ----------------------------------------------------------------------------------------------------------------------
# make / _store_path
# ----------------------------------------------------------------------------------------------------------------------
def _make_table(root, measure=None):
    exp_dir = root / 'Exp1'
    (exp_dir / 'Pre').mkdir(parents=True)
    (exp_dir / 'Raw').mkdir()
    (exp_dir / 'Pre' / 'SMP_M1_LR_GCL0_Chirp.h5').touch()
    (exp_dir / 'Raw' / 'M1_LR_GCL0_chirp.smp').touch()
    key = dict(experimenter='A', date='2020-01-01', exp_num=1, field='GCL0', stim_name='chirp')
    pres = JoinRel([dict(key, pres_data_file='Exp1/Pre/SMP_M1_LR_GCL0_Chirp.h5')], list(key), _filepath_store='reference')
    userinfo = JoinRel([dict(experimenter='A', raw_data_dir='Raw')], ['experimenter'])
    return _Delay(presentation_table=pres, userinfo_table=userinfo), key


def test_make_stores_raw_file_relative_to_the_store(ref_store, monkeypatch):
    measured = []

    def measure(f):
        measured.append(f)
        return dict(n_reps=3, n_reps_used=0, lat_off_ms=np.nan, lat_on_ms=np.nan, lat_off_range_ms=np.nan,
                    frame_ms=np.nan, snr_off=np.nan, reliable=False, issue='error: ' + 'x' * 400, error='x')

    monkeypatch.setattr(light_artifact, 'measure_file', measure)
    table, key = _make_table(ref_store)
    table.make(dict(key))
    row, = table.inserted
    assert measured == [str(ref_store / 'Exp1' / 'Raw' / 'M1_LR_GCL0_chirp.smp')]
    assert row['raw_file'] == 'Exp1/Raw/M1_LR_GCL0_chirp.smp'  # POSIX, relative to the reference store
    assert all(row[k] is None for k in ['lat_off_ms', 'lat_on_ms', 'lat_off_range_ms', 'frame_ms', 'snr_off'])
    assert len(row['issue']) == 255 and row['issue'].startswith('error: x')
    assert 'error' not in row and row['n_reps'] == 3 and row['reliable'] is False
    assert {k: row[k] for k in key} == key


def test_make_keeps_values_in_ms(ref_store, monkeypatch):
    monkeypatch.setattr(light_artifact, 'measure_file', lambda f: dict(
        n_reps=5, n_reps_used=4, lat_off_ms=65.5, lat_on_ms=64., lat_off_range_ms=2., frame_ms=16.58, snr_off=50.,
        reliable=True, issue=None, error=None))
    table, key = _make_table(ref_store)
    table.make(dict(key))
    row, = table.inserted
    assert row['lat_off_ms'] == 65.5 and row['frame_ms'] == 16.58 and row['issue'] is None and row['reliable']


def test_store_path(ref_store, tmp_path):
    f = LightArtifactDelayTemplate._store_path
    assert f(ref_store / 'Exp' / 'Raw' / 'x.smp', 'reference') == 'Exp/Raw/x.smp'
    assert f(str(ref_store / 'Exp' / 'Raw' / 'x.smp'), 'reference') == 'Exp/Raw/x.smp'
    outside = tmp_path / 'other' / 'x.smp'
    assert f(outside, 'reference') == str(outside)  # outside the store: absolute path
    assert f(ref_store / 'x.smp', 'unknown_store') == str(ref_store / 'x.smp')
    assert f(ref_store / '..' / 'x.smp', 'reference') == str(ref_store / '..' / 'x.smp')  # escapes the store


def test_store_path_remote_store(ref_store):
    dj.config['stores'] = dict(dj.config['stores'], remote=dict(
        protocol='s3', location='x', endpoint='e', bucket='b', access_key='a', secret_key='s'))
    p = ref_store / 'x.smp'
    assert LightArtifactDelayTemplate._store_path(p, 'remote') == str(p)


@pytest.mark.xfail(strict=True, reason="BUG: _store_path(path, None) makes the path relative to the default store, "
                                       "although without a store pres_data_file is absolute")
def test_store_path_without_store_is_absolute(tmp_path):
    old = dj.config['stores']
    dj.config['stores'] = {'default': 'processed',
                           'processed': {'protocol': 'file', 'location': str(tmp_path)}}
    try:
        p = tmp_path / 'Exp' / 'Raw' / 'x.smp'
        assert LightArtifactDelayTemplate._store_path(p, None) == str(p)
    finally:
        dj.config['stores'] = old


# ----------------------------------------------------------------------------------------------------------------------
# files / experiments / estimates / plot_timeline
# ----------------------------------------------------------------------------------------------------------------------
def _summary_table(per_stim):
    """per_stim: {stimulator_id: (setupid, table delay ms, [(date, [(lat_off_ms, reliable), ...]), ...])}."""
    stimulators, experiments, rows = [], [], []
    for sid, (setupid, table_ms, exps) in per_stim.items():
        stimulators.append(dict(stimulator_id=sid, setupid=setupid, stimulator_delay_ms=table_ms, confidence='high'))
        for i, (date, recs) in enumerate(exps):
            exp = dict(experimenter=sid, date=pd.Timestamp(date).date(), exp_num=i)
            experiments.append(dict(exp, stimulator_id=sid, confidence='medium'))
            for j, (lat, rel) in enumerate(recs):
                rows.append(dict(exp, field=f'f{j}', stim_name='chirp', stimulator_id=sid, lat_off_ms=lat,
                                 lat_on_ms=lat, reliable=rel))
    stim_tab = JoinRel(stimulators, ['stimulator_id'])
    exp_stim = JoinRel(experiments, EXP_PK, stimulator_table=stim_tab, experiment_table=JoinRel([], EXP_PK))
    return _Delay(rows, EXP_PK + ['field', 'stim_name', 'stimulator_id'], experiment_stimulator_table=exp_stim)


def test_files_joins_the_assigned_stimulator():
    table = _summary_table({'s1': ('1', 60., [('2020-01-01', [(64., True), (65., False)])]),
                            's2': ('3', 0., [('2021-01-01', [(70., True)])])})
    df = table.files()
    assert len(df) == 3 and 'confidence' not in df.columns
    assert set(df.loc[df.stimulator_id == 's1', 'stimulator_delay_ms']) == {60.}
    assert set(df.loc[df.stimulator_id == 's2', 'setupid']) == {'3'}
    assert {'lat_off_ms', 'reliable', 'date', 'field'} <= set(df.columns)


def test_experiments_median_and_diff_in_ms():
    table = _summary_table({'s2': ('3', 70., [('2021-01-01', [(72., True), (90., False)])]),
                            's1': ('1', 60., [('2020-01-02', [(64., True), (66., True), (100., False)]),
                                              ('2020-01-01', [(61., False)])])})
    df = table.experiments()
    assert list(df.stimulator_id) == ['s1', 's1', 's2']  # sorted by setup, then date
    assert [str(d) for d in df.date] == ['2020-01-01', '2020-01-02', '2021-01-01']
    assert np.isnan(df.lat_off_ms[0]) and df.lat_off_all_ms[0] == 61. and df.n_reliable[0] == 0
    assert df.lat_off_ms[1] == 65. and df.n_files[1] == 3 and df.n_reliable[1] == 2
    assert df.diff_ms[1] == 5.  # measured - table: the table delay is 5 ms too short
    assert df.diff_ms[2] == 2.


def _exps(lats, start='2020-01-'):
    return [(f'{start}{i + 1:02d}', [(lat, True)]) for i, lat in enumerate(lats)]


def test_estimates_boundaries():
    # s1: 3 experiments, IQR of [60, 62, 64] = 2 ms; s2: IQR of [60, 64, 68] = 4 ms (at max_iqr_ms); s3: 2 exps
    table = _summary_table({'s1': ('1', 60., _exps([60., 62., 64.])),
                            's2': ('2', 60., _exps([60., 64., 68.])),
                            's3': ('3', 60., _exps([63., 63.]))})
    est = table.estimates().set_index('stimulator_id')
    assert est.loc['s1', 'ok'] and est.loc['s2', 'ok'] and not est.loc['s3', 'ok']
    assert est.loc['s1', 'iqr_ms'] == 2. and est.loc['s2', 'iqr_ms'] == 4.
    assert est.loc['s1', 'proposed_ms'] == 62. and est.loc['s1', 'diff_ms'] == 2. and est.loc['s1', 'table_ms'] == 60.
    assert est.loc['s3', 'proposed_ms'] == 63.  # proposed even when not ok
    est = table.estimates(min_experiments=2, max_iqr_ms=3.9).set_index('stimulator_id')
    assert est.loc['s1', 'ok'] and not est.loc['s2', 'ok'] and est.loc['s3', 'ok']
    assert not table.estimates(min_experiments=4)['ok'].any()


def test_estimates_unreliable_only():
    table = _summary_table({'s1': ('1', 60., [('2020-01-01', [(70., False)]), ('2020-01-02', [(72., False)])])})
    est, = table.estimates().to_dict('records')
    assert not est['ok'] and np.isnan(est['proposed_ms']) and est['n_measured'] == 0
    assert est['measured_all_ms'] == 71. and est['n_experiments'] == 2


def test_empty():
    table = _summary_table({})
    assert len(table.files()) == 0 and len(table.experiments()) == 0 and len(table.estimates()) == 0
    assert table.plot_timeline() is None


def test_plot_timeline():
    import matplotlib.pyplot as plt
    table = _summary_table({'s1': ('1', 60., _exps([60., 62., 64.])),
                            's1b': ('1', 50., [('2021-01-01', [(55., True), (80., False)])]),
                            's2': ('3', 70., [('2020-01-01', [(70., False)])])})
    fig = table.plot_timeline()
    assert len(fig.axes) == 2
    ax0, ax1 = fig.axes
    assert 'setup 1' in ax0.get_title() and 'setup 3' in ax1.get_title()
    labels = set(ax0.get_legend_handles_labels()[1])
    assert {'Stimulator table', 'proposed (median)', 'recording, reliable', 'experiment'} <= labels
    assert [t.get_text().strip() for t in ax0.texts] == ['s1', 's1b']
    # setup 3 has no reliable recording: no proposed line
    assert 'proposed (median)' not in ax1.get_legend_handles_labels()[1]
    assert len(ax0.get_legend().get_texts()) == len(labels)  # duplicate labels merged
    plt.close(fig)
