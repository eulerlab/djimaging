"""ExpHistory, ExpHistoryField and ExpHistoryStimLog table methods without a database (fake relations): make on
synthetic experiment folders (data dirs, extra_data_dirs, unscanned files, raw vs pre files), linking recordings to
fields, and assigning QDSpy log entries to recordings by time (clock offset, midnight, shared logs, ties, entries
outside any recording).

The helpers in djimaging/utils/exp_history_utils.py are tested in tests/utils/test_exp_history_utils.py, the listed
status in tests/tables/test_listed_gate.py and tests/utils/test_exposure_history_dj.py."""
import datetime as dt
import os
import shutil
import types

import numpy as np
import pandas as pd
import pytest

from djimaging.tables.history import ExpHistoryFieldTemplate, ExpHistoryStimLogTemplate, ExpHistoryTemplate
from djimaging.tables.history.exp_history import _preferred_name_info, _token
from djimaging.utils import exp_history_utils as ehu
from tests.fixtures import synthetic_scanm
from tests.tables._fake_dj import FakeRel, FilterRel, make_fake

EXP_PK = ['experimenter', 'date', 'exp_num']
EXP = dict(experimenter='x', date=dt.date(2026, 8, 5), exp_num=1)
USER = dict(experimenter='x', pre_data_dir='Pre', raw_data_dir='Raw',
            datatype_loc=0, animal_loc=1, region_loc=2, field_loc=3, stimulus_loc=4, cond1_loc=5,
            cond2_loc=None, cond3_loc=None,
            opticdisk_alias='od_opticdisk_opticdisc', highres_alias='hq_hr_highresolution_512',
            outline_alias='outline_edge', mask_alias='chirp_mb_movingbar', structure_alias='structure_vessel_vessels')


class Rel(FilterRel):
    """FilterRel that also knows 'rec_start IS NOT NULL', relation restrictions (by primary key) and to_pandas."""

    def __and__(self, other):
        if other == 'rec_start IS NOT NULL':
            return self._copy([r for r in self.rows if r.get('rec_start') is not None])
        if isinstance(other, Rel):
            keys = [{k: r[k] for k in other.primary_key} for r in other.rows]
            return self._copy([r for r in self.rows if any(all(r.get(k) == v for k, v in key.items())
                                                           for key in keys)])
        return super().__and__(other)

    def proj(self, *args, **kwargs):
        pk = getattr(self, 'primary_key', None)
        if pk is None:
            return self
        return self._copy([{k: r[k] for k in list(pk) + list(args) if k in r} for r in self.rows])

    def fetch1(self, *attrs):
        if attrs == ('KEY',):
            return {k: v for k, v in super().fetch1().items() if k in self.primary_key}
        return super().fetch1(*attrs)

    def to_pandas(self):
        return pd.DataFrame(self.rows).set_index(self.primary_key)


# ----------------------------------------------------------------------------------------------------------------------
# Module helpers
# ----------------------------------------------------------------------------------------------------------------------
def test_token():
    assert _token(None) is None
    assert _token('chirp') == 'chirp'
    assert _token(3) == '3'
    assert _token('x' * 100) == 'x' * 63  # varchar(63)


def test_preferred_name_info():
    h5, smp = dict(field='GCL0'), dict(field='GCL0b')
    assert _preferred_name_info(dict(h5=h5, smp=smp), from_raw_data=False) is h5
    assert _preferred_name_info(dict(h5=h5, smp=smp), from_raw_data=True) is smp
    # falls back to the other file if one is missing
    assert _preferred_name_info(dict(h5=None, smp=smp), from_raw_data=False) is smp
    assert _preferred_name_info(dict(h5=h5, smp=None), from_raw_data=True) is h5
    assert _preferred_name_info(dict(h5=None, smp=None), from_raw_data=True) is None


# ----------------------------------------------------------------------------------------------------------------------
# key_source
# ----------------------------------------------------------------------------------------------------------------------
def _exp_rel(*exp_nums):
    return Rel(rows=[dict(EXP, exp_num=n) for n in exp_nums], primary_key=EXP_PK)


def _ks(template_cls):
    return vars(template_cls)['key_source'].fget


def _exp_nums(rel):
    return sorted(r['exp_num'] for r in rel.rows)


def test_exp_history_key_source():
    fake = make_fake(ExpHistoryTemplate, ['key_source'], experiment_table=_exp_rel(1, 2, 3),
                     experiment_imaging_setup_table=None)
    assert _exp_nums(_ks(ExpHistoryTemplate)(fake)) == [1, 2, 3]
    fake.experiment_imaging_setup_table = _exp_rel(2, 3, 4)
    assert _exp_nums(_ks(ExpHistoryTemplate)(fake)) == [2, 3]
    fake.experiment_table = None  # not bound: no key source, no error
    assert _ks(ExpHistoryTemplate)(fake) is None


def test_exp_history_field_and_stim_log_key_source():
    fake = make_fake(ExpHistoryFieldTemplate, [], field_table=Rel(
        rows=[dict(EXP, exp_num=n, field='GCL0') for n in (1, 2)], primary_key=EXP_PK + ['field']),
        exp_history_table=_exp_rel(2))
    assert _exp_nums(_ks(ExpHistoryFieldTemplate)(fake)) == [2]
    fake.exp_history_table = None
    assert _ks(ExpHistoryFieldTemplate)(fake) is None

    fake = make_fake(ExpHistoryStimLogTemplate, [], exp_history_table=_exp_rel(1, 2), log_table=_exp_rel(2, 5))
    assert _exp_nums(_ks(ExpHistoryStimLogTemplate)(fake)) == [2]
    fake.log_table = None
    assert _ks(ExpHistoryStimLogTemplate)(fake) is None


# ----------------------------------------------------------------------------------------------------------------------
# ExpHistory.make on synthetic folders
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def synthetic_h5(tmp_path_factory):
    root = synthetic_scanm.generate_tutorial_dataset(tmp_path_factory.mktemp('scanm'))
    pre_dir = root / synthetic_scanm.EXPERIMENT_DAY / synthetic_scanm.EXPERIMENT_NUMBER / 'Pre'
    return sorted(pre_dir.glob('*.h5'))


@pytest.fixture
def experiment(tmp_path, synthetic_h5, monkeypatch):
    """Experiment folder: Pre (2 recordings of GCL0, one of GCL1 in cond1 'C1'), Raw (empty), Stacks (a high
    resolution stack) and Other (not scanned by default). Store paths are relative to tmp_path."""
    exp_dir = tmp_path / 'data' / '20260805' / '1'
    for sub in ('Pre', 'Raw', 'Stacks', 'Other'):
        (exp_dir / sub).mkdir(parents=True)
    shutil.copy(synthetic_h5[0], exp_dir / 'Pre' / 'SMP_M1_LR_GCL0_chirp.h5')
    shutil.copy(synthetic_h5[1], exp_dir / 'Pre' / 'SMP_M1_LR_GCL0_MB.h5')
    shutil.copy(synthetic_h5[0], exp_dir / 'Pre' / 'SMP_M1_LR_GCL1_chirp_C1.h5')
    shutil.copy(synthetic_h5[0], exp_dir / 'Stacks' / 'SMP_M1_LR_GCL0_HR.h5')
    shutil.copy(synthetic_h5[2], exp_dir / 'Other' / 'SMP_M1_LR_GCL2_noise.h5')
    (exp_dir / 'Pre' / 'notes.txt').write_text('not a recording')

    def relative_store_path(value, store):
        assert store == 'reference'
        return os.path.relpath(value, tmp_path).replace('\\', '/')

    monkeypatch.setattr('djimaging.utils.dj_storage.relative_store_path', relative_store_path)
    return exp_dir


class _RecordingRecorder:
    def __init__(self):
        self.inserted = []

    def __call__(self):
        return self

    def insert(self, rows):
        self.inserted += [dict(r) for r in rows]


def _exp_history(exp_dir, extra_data_dirs=(), imaging_setup=None):
    return make_fake(
        ExpHistoryTemplate, ['make', '_recording_row', '_scan_width_um'],
        experiment_table=FakeRel(dict(EXP, header_path=str(exp_dir))), userinfo_table=FakeRel(USER),
        extra_data_dirs=extra_data_dirs, _count_smp_triggers=False, _filepath_store='reference',
        experiment_imaging_setup_table=imaging_setup, Recording=_RecordingRecorder())


def test_exp_history_make_registers_pre_and_warns_about_unscanned(experiment):
    fake = _exp_history(experiment)
    with pytest.warns(UserWarning, match='2 ScanM file') as record:
        fake.make(EXP)
    assert any('Stacks' in str(w.message) for w in record)  # mentions the unscanned files

    assert fake.inserted == [dict(EXP, n_recordings=3, data_dirs=['Pre', 'Raw'], unscanned_files=[
        os.path.join('Other', 'SMP_M1_LR_GCL2_noise.h5'), os.path.join('Stacks', 'SMP_M1_LR_GCL0_HR.h5')])]
    rows = {r['rec_name']: r for r in fake.Recording.inserted}
    assert sorted(rows) == ['M1_LR_GCL0_MB', 'M1_LR_GCL0_chirp', 'M1_LR_GCL1_chirp_C1']

    chirp = rows['M1_LR_GCL0_chirp']
    assert {k: chirp[k] for k in EXP_PK} == EXP
    assert (chirp['source'], chirp['link_method'], chirp['kind']) == ('h5', 'none', 'response')
    assert (chirp['field_token'], chirp['stim_token']) == ('GCL0', 'chirp')
    assert chirp['smp_file'] is None and chirp['smh_file'] is None
    assert chirp['h5_file'] == 'data/20260805/1/Pre/SMP_M1_LR_GCL0_chirp.h5'
    assert chirp['name_info']['smp'] is None and chirp['name_info']['h5']['field'] == 'GCL0'
    assert chirp['file_size_bytes'] == os.path.getsize(experiment / 'Pre' / 'SMP_M1_LR_GCL0_chirp.h5')
    assert isinstance(chirp['file_mtime'], dt.datetime)
    assert chirp['n_frames'] == synthetic_scanm.RECORDING_SPECS['chirp']['n_frames']
    assert chirp['scan_width_um'] is None  # no imaging setup bound, synthetic files have no setupid
    assert rows['M1_LR_GCL1_chirp_C1']['name_info']['h5']['cond1'] == 'C1'
    # every attribute of the definition is set (no missing column on insert)
    names = [line.split(':')[0].split('=')[0].strip() for line in ExpHistoryTemplate.Recording().definition.split('\n')
             if ':' in line and not line.strip().startswith('#')]
    assert set(names) - {'-> master'} <= set(chirp) | set(EXP)


@pytest.mark.parametrize('how', ['table', 'make_kwargs', 'both'])
def test_exp_history_make_extra_data_dirs(experiment, how):
    table_dirs = ('Stacks',) if how in ('table', 'both') else ()
    kwarg_dirs = dict(table=None, make_kwargs=['Stacks', 'Other'], both=['Other'])[how]
    fake = _exp_history(experiment, extra_data_dirs=table_dirs)
    if how == 'table':
        with pytest.warns(UserWarning, match='1 ScanM file'):
            fake.make(EXP, extra_data_dirs=kwarg_dirs)
    else:
        fake.make(EXP, extra_data_dirs=kwarg_dirs)
    expected_dirs = ['Pre', 'Raw', 'Stacks'] + (['Other'] if how != 'table' else [])
    assert fake.inserted[0]['data_dirs'] == expected_dirs
    rows = {r['rec_name']: r for r in fake.Recording.inserted}
    assert rows['M1_LR_GCL0_HR']['kind'] == 'hr'
    assert rows['M1_LR_GCL0_HR']['h5_file'] == 'data/20260805/1/Stacks/SMP_M1_LR_GCL0_HR.h5'
    assert fake.inserted[0]['n_recordings'] == len(rows) == (4 if how == 'table' else 5)


def test_exp_history_make_duplicate_folders_are_scanned_once(experiment):
    fake = _exp_history(experiment, extra_data_dirs=('Stacks', 'Other'))
    fake.make(EXP, extra_data_dirs=['Pre', './Stacks', 'Stacks/../Other'])
    assert fake.inserted[0]['data_dirs'] == ['Pre', 'Raw', 'Stacks', 'Other']
    assert fake.inserted[0]['unscanned_files'] == []
    assert len(fake.Recording.inserted) == 5


def test_exp_history_make_same_name_in_two_folders(experiment):
    """A copy of a recording in another scanned folder is registered twice, named by its folder."""
    shutil.copy(experiment / 'Pre' / 'SMP_M1_LR_GCL0_chirp.h5', experiment / 'Other' / 'SMP_M1_LR_GCL0_chirp.h5')
    fake = _exp_history(experiment)
    fake.make(EXP, extra_data_dirs=['Stacks', 'Other'])
    names = sorted(r['rec_name'] for r in fake.Recording.inserted)
    assert 'Pre/M1_LR_GCL0_chirp' in names and 'Other/M1_LR_GCL0_chirp' in names
    assert len(names) == len(set(names)) == 6
    rows = {r['rec_name']: r for r in fake.Recording.inserted}
    assert rows['Other/M1_LR_GCL0_chirp']['field_token'] == 'GCL0'


def test_exp_history_make_missing_data_dir_and_empty_experiment(tmp_path, monkeypatch):
    exp_dir = tmp_path / 'empty'
    (exp_dir / 'Pre').mkdir(parents=True)
    fake = _exp_history(exp_dir)
    with pytest.warns(UserWarning, match='Raw'):
        fake.make(EXP, verbose=1)
    assert fake.inserted == [dict(EXP, n_recordings=0, data_dirs=['Pre'], unscanned_files=[])]
    assert fake.Recording.inserted == []


def test_exp_history_make_uses_imaging_setup_scan_width(experiment):
    class ImagingSetup:
        def __call__(self):
            return self

        @staticmethod
        def get_recording_params(key):
            assert key == EXP
            return dict(scan_width_um=100.)

    fake = _exp_history(experiment, extra_data_dirs=('Stacks', 'Other'), imaging_setup=ImagingSetup())
    fake.make(EXP)
    chirp = {r['rec_name']: r for r in fake.Recording.inserted}['M1_LR_GCL0_chirp']
    assert chirp['scan_width_um'] == 100.
    assert chirp['pixel_size_um'] == pytest.approx(100. / chirp['nxpix'] / chirp['zoom'])


def test_recording_row_smp_and_h5_name_parts(tmp_path, monkeypatch):
    """With .smp and .h5, field and stimulus tokens come from the .h5 name; both name infos are kept."""
    monkeypatch.setattr('djimaging.utils.dj_storage.relative_store_path', lambda f, store: os.path.basename(f))
    monkeypatch.setattr(ehu, 'read_recording', lambda rec, **kw: dict(rec_start=None))
    smp_path, h5_path = tmp_path / 'M1_LR_GCL0_chirpold.smp', tmp_path / 'SMP_M1_LR_GCL0_chirp.h5'
    smp_path.write_bytes(b'0' * 10)
    h5_path.write_bytes(b'0' * 20)
    rec = ehu.RecordingFiles(rec_name='M1_LR_GCL0_chirpold', smp=ehu.ScanMFile(path=str(smp_path), smh=None),
                             h5=ehu.ScanMFile(path=str(h5_path)), link_method='orig_file_name')
    fake = _exp_history(tmp_path)
    row = fake._recording_row(EXP, rec, USER)
    assert row['stim_token'] == 'chirp' and row['name_info']['smp']['stimulus'] == 'chirpold'
    assert (row['smp_file'], row['smh_file'], row['h5_file']) == (smp_path.name, None, h5_path.name)
    assert row['file_size_bytes'] == 10  # size of the .smp file if there is one
    assert row['source'] == rec.source == 'smp+h5'


# ----------------------------------------------------------------------------------------------------------------------
# listed_keys and plot1
# ----------------------------------------------------------------------------------------------------------------------
def _name_info(stim, kind='response', field='GCL0', smp_stim=None):
    h5 = dict(kind=kind, field=field, stimulus=stim, region='LR', cond1=None)
    smp = None if smp_stim is None else dict(h5, stimulus=smp_stim)
    return dict(h5=h5, smp=smp)


def _history_with_recordings(rows):
    recording = Rel(rows=[dict(EXP, **r) for r in rows], primary_key=EXP_PK + ['rec_name'])
    fake = make_fake(ExpHistoryTemplate, ['listed', 'listed_keys', 'plot1'], Recording=recording,
                     primary_key=EXP_PK)
    return fake


def test_listed_keys():
    fake = _history_with_recordings([
        dict(rec_name='chirp', kind='response', name_info=_name_info('chirp')),
        dict(rec_name='flicker', kind='response', name_info=_name_info('flicker', smp_stim='chirp')),
        dict(rec_name='hr', kind='hr', name_info=_name_info('chirp', kind='hr')),
    ])
    stimulus = FakeRel(rows=[dict(stim_name='chirp', alias='chirp_globalchirp')])
    assert [k['rec_name'] for k in fake.listed_keys(stimulus)] == ['chirp']
    assert [k['rec_name'] for k in fake.listed_keys(stimulus, listed=False)] == ['flicker', 'hr']
    assert [k['rec_name'] for k in fake.listed_keys(stimulus, from_raw_data=True)] == ['chirp', 'flicker']
    assert set(fake.listed_keys(stimulus)[0]) == set(EXP_PK) | {'rec_name'}
    assert fake.listed_keys(stimulus, restriction=dict(rec_name='nope')) == []


def test_plot1(monkeypatch, capsys):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: None)

    t0 = dt.datetime(2026, 8, 5, 10)
    fake = _history_with_recordings([
        dict(rec_name='b', rec_start=t0 + dt.timedelta(minutes=5), rec_dur_s=60., kind='response',
             stim_token='chirp', absx=1., absy=2.),
        dict(rec_name='a', rec_start=t0, rec_dur_s=None, kind='hr', stim_token=None, absx=0., absy=0.),
        dict(rec_name='c', rec_start=None, rec_dur_s=None, kind='od', stim_token=None, absx=0., absy=0.),
    ])
    fake.plot1(EXP)
    fig = plt.gcf()
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels[1] == 'b (chirp)' and labels[0] in ('a (None)', 'a (nan)')  # sorted by start; without start left out
    bars = [p for p in fig.axes[0].patches]
    assert [b.get_x() for b in bars] == [0., 5.] and [b.get_width() for b in bars] == [0., 1.]
    plt.close('all')

    fake.Recording.rows = [r for r in fake.Recording.rows if r['rec_start'] is None]
    fake.plot1(EXP)
    assert 'No recording with start time' in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------------------------------
# ExpHistoryField.make
# ----------------------------------------------------------------------------------------------------------------------
def _exp_history_field(recordings, from_raw_data=0, lower_case_conds=False):
    field_table = types.SimpleNamespace(
        raw_params_table=FakeRel(dict(from_raw_data=from_raw_data)), new_primary_keys=['field', 'region', 'cond1'],
        lower_case_conds=lower_case_conds)
    field_cls = lambda: field_table  # noqa: E731
    field_cls.lower_case_conds = lower_case_conds
    exp_history = Rel(rows=[dict(EXP)], primary_key=EXP_PK,
                      Recording=Rel(rows=[dict(EXP, **r) for r in recordings], primary_key=EXP_PK + ['rec_name']))
    return make_fake(ExpHistoryFieldTemplate, ['make'], field_table=field_cls, exp_history_table=exp_history,
                     Recording=Rel(rows=[], primary_key=EXP_PK + ['field', 'region', 'cond1', 'rec_name']))


RECORDINGS = [
    dict(rec_name='M1_LR_GCL0_chirp', name_info=_name_info('chirp')),
    dict(rec_name='M1_LR_GCL0_HR', name_info=_name_info('HR', kind='hr')),
    dict(rec_name='M1_LR_GCL1_chirp', name_info=_name_info('chirp', field='GCL1')),
    dict(rec_name='Raw/M1_LR_GCL0_MB',
         name_info=dict(h5=None, smp=dict(kind='response', field='GCL0', stimulus='MB', region='LR'))),
    dict(rec_name='renamed', name_info=dict(h5=dict(kind='response', field='GCL0', stimulus='MB', region='LR'),
                                            smp=dict(kind='response', field='GCL9', stimulus='MB', region='LR'))),
    dict(rec_name='M1_LR_GCL0_chirp_C1', name_info=dict(h5=dict(kind='response', field='GCL0', stimulus='chirp',
                                                                region='LR', cond1='C1'), smp=None)),
    dict(rec_name='M1', name_info=dict(h5=None, smp=dict(kind='unknown', field=None, region=None))),
]
FIELD = dict(EXP, field='GCL0', region='LR', cond1='control')


def test_exp_history_field_make():
    fake = _exp_history_field(RECORDINGS)
    fake.make(FIELD)
    expected = ['M1_LR_GCL0_HR', 'M1_LR_GCL0_chirp', 'Raw/M1_LR_GCL0_MB', 'renamed']
    assert fake.inserted == [dict(FIELD, n_recordings=len(expected))]
    assert [r['rec_name'] for r in fake.Recording.inserted] == expected
    assert all({k: r[k] for k in FIELD} == FIELD for r in fake.Recording.inserted)


def test_exp_history_field_make_from_raw_data_uses_smp_names():
    fake = _exp_history_field(RECORDINGS, from_raw_data=1)
    fake.make(FIELD)
    names = [r['rec_name'] for r in fake.Recording.inserted]
    assert 'renamed' not in names  # its .smp name says GCL9
    assert 'M1_LR_GCL0_chirp' in names  # no .smp: falls back to the .h5 name

    fake = _exp_history_field(RECORDINGS, from_raw_data=1)
    fake.make(dict(FIELD, field='GCL9'))
    assert [r['rec_name'] for r in fake.Recording.inserted] == ['renamed']


def test_exp_history_field_make_conditions_and_no_match():
    fake = _exp_history_field(RECORDINGS, lower_case_conds=True)
    fake.make(dict(FIELD, cond1='c1'))
    assert [r['rec_name'] for r in fake.Recording.inserted] == ['M1_LR_GCL0_chirp_C1']

    fake = _exp_history_field(RECORDINGS)
    fake.make(dict(FIELD, field='GCL5'))
    assert fake.inserted == [dict(FIELD, field='GCL5', n_recordings=0)]
    assert fake.Recording.inserted == []


# ----------------------------------------------------------------------------------------------------------------------
# ExpHistoryStimLog.make
# ----------------------------------------------------------------------------------------------------------------------
STIM_PK = EXP_PK + ['log_idx', 'stim_idx']


def _rec(exp, rec_name, start, dur_s, stim_token=None, kind='response'):
    return dict(exp, rec_name=rec_name, rec_start=start, rec_dur_s=dur_s, kind=kind, stim_token=stim_token)


def _stim(exp, stim_idx, start, dur_s=10., file_name='RGC_Chirp', aborted=False, log_idx=0, md5='m'):
    return dict(exp, log_idx=log_idx, stim_idx=stim_idx, t_start=start, t_dur_s=dur_s, stim_file_name=file_name,
                stim_md5=md5, aborted=aborted)


def _stim_log(recordings, stims, log_files=None, stimulus_table=None, exps=None):
    """ExpHistoryStimLog fake. `log_files` default: one log file per experiment of `recordings`."""
    exps = exps or [dict(EXP)]
    log_files = log_files if log_files is not None else [dict(e, log_idx=0, log_path='log.txt') for e in exps]
    stim_log_table = Rel(rows=stims, primary_key=STIM_PK,
                         heading=types.SimpleNamespace(names=STIM_PK + ['t_start', 't_dur_s', 'stim_file_name',
                                                                        'stim_md5', 'aborted']))
    stim_part = types.SimpleNamespace(stim_log_table=stim_log_table)
    stim_cls = type('Stim', (Rel,), dict(stim_log_table=stim_log_table))
    exp_history = Rel(rows=exps, primary_key=EXP_PK, Recording=Rel(rows=recordings, primary_key=EXP_PK + ['rec_name']))
    log_file_table = Rel(rows=log_files, primary_key=EXP_PK + ['log_idx'])
    log_table = types.SimpleNamespace(log_file_table=log_file_table)
    fake = make_fake(ExpHistoryStimLogTemplate, ['make', '_shared_log_experiments'],
                     exp_history_table=exp_history, log_table=lambda: log_table, stimulus_table=stimulus_table,
                     _max_clock_offset_s=900., _tolerance_s=2., _window_pad_s=600.)
    stim_inst = stim_cls(rows=[], primary_key=STIM_PK)
    fake.Stim = lambda: stim_inst
    fake.Stim.stim_log_table = stim_part.stim_log_table
    fake.stim_rows = stim_inst
    return fake


def _assigned(fake):
    return {r['stim_idx']: (r['status'], r['rec_name'], None if r['lag_s'] is None else round(r['lag_s'], 3))
            for r in fake.stim_rows.inserted}


T0 = dt.datetime(2026, 8, 5, 10)


def _session(t0=T0, qdspy_shift_s=-60., exp=EXP):
    """Three recordings of 120 s every 5 min; one stimulus 5 s after each recording start, QDSpy clock shifted."""
    recs = [_rec(exp, f'GCL0_{name}', t0 + dt.timedelta(minutes=5 * i), 120., stim_token=name)
            for i, name in enumerate(['chirp', 'MB', 'noise'])]
    files = ['RGC_Chirp', 'RGC_MovingBar', 'RGC_Noise']
    stims = [_stim(exp, i, r['rec_start'] + dt.timedelta(seconds=5 + qdspy_shift_s), file_name=f)
             for i, (r, f) in enumerate(zip(recs, files))]
    return recs, stims


def test_stim_log_make_recovers_clock_offset():
    recs, stims = _session()
    # a test run before the recordings (focus scan) and one far away
    stims += [_stim(EXP, 3, T0 - dt.timedelta(minutes=3)), _stim(EXP, 4, T0 + dt.timedelta(hours=3))]
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    row = fake.inserted[0]
    assert row['clock_offset_s'] == pytest.approx(55.)  # true 60 s; lower estimate: lag 0 instead of 5 s
    assert (row['n_stims'], row['n_matched'], row['n_outside']) == (5, 3, 1)
    assert _assigned(fake) == {0: ('recording', 'GCL0_chirp', 0.), 1: ('recording', 'GCL0_MB', 0.),
                               2: ('recording', 'GCL0_noise', 0.), 3: ('in_session', None, None),
                               4: ('outside', None, None)}
    assert all({k: r[k] for k in EXP_PK} == EXP for r in fake.stim_rows.inserted)


def test_stim_log_make_without_recordings_or_stims():
    recs, stims = _session()
    fake = _stim_log([], stims)
    fake.make(EXP)
    assert fake.inserted[0]['clock_offset_s'] is None
    assert set(_assigned(fake).values()) == {('in_session', None, None)}  # no offset: all in session

    fake = _stim_log(recs, [])
    fake.make(EXP)
    assert fake.inserted == [dict(EXP, clock_offset_s=None, n_stims=0, n_matched=0, n_outside=0)]
    assert fake.stim_rows.inserted == []


def test_stim_log_make_recordings_without_start_or_duration():
    recs, stims = _session(qdspy_shift_s=0.)
    recs[1]['rec_start'] = None  # ignored
    recs[2]['rec_dur_s'] = None  # zero duration: only a stimulus within the tolerance before its start matches
    stims[2]['t_start'] = recs[2]['rec_start'] - dt.timedelta(seconds=1)
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    assigned = _assigned(fake)
    assert assigned[0][:2] == ('recording', 'GCL0_chirp')
    assert assigned[1][0] != 'recording'
    assert assigned[2][:2] == ('recording', 'GCL0_noise')


def test_stim_log_make_uses_stimulus_table_names():
    """Recording names via the Stimulus table aliases ('dn' -> noise) and logged names via the md5 pull the fit to
    the right recording even if the time stamps alone are ambiguous."""
    t0 = T0
    recs = [_rec(EXP, 'GCL0_dn', t0, 60., stim_token='dn'),
            _rec(EXP, 'GCL0_chirp', t0 + dt.timedelta(seconds=60), 60., stim_token='chirp')]
    # Back-to-back recordings, one stimulus each, starting 1 s after the recording start (QDSpy clock -30 s)
    stims = [_stim(EXP, 0, t0 + dt.timedelta(seconds=-29), dur_s=-1, file_name='xyz', md5='m_noise'),
             _stim(EXP, 1, t0 + dt.timedelta(seconds=31), dur_s=-1, file_name='abc', md5='m_chirp')]
    stimulus = FakeRel(rows=[dict(stim_name='noise', alias='dn_noise', stim_hash='m_noise', stim_dict={}),
                             dict(stim_name='chirp', alias='chirp', stim_hash='m_chirp', stim_dict={})])
    fake = _stim_log(recs, stims, stimulus_table=stimulus)
    fake.make(EXP)
    assert _assigned(fake) == {0: ('recording', 'GCL0_dn', 0.), 1: ('recording', 'GCL0_chirp', 0.)}
    assert fake.inserted[0]['clock_offset_s'] == pytest.approx(29.)


def test_stim_log_make_across_midnight():
    """An experiment running over midnight: recordings and stimuli after midnight belong to the same session."""
    t0 = dt.datetime(2026, 8, 5, 23, 52)
    recs, stims = _session(t0=t0, qdspy_shift_s=0.)  # recordings at 23:52, 23:57 and 00:02
    assert recs[2]['rec_start'].date() == dt.date(2026, 8, 6)
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    assert fake.inserted[0]['clock_offset_s'] == pytest.approx(-5.)
    assert fake.inserted[0]['n_matched'] == 3
    assert _assigned(fake)[2] == ('recording', 'GCL0_noise', 0.)


@pytest.mark.xfail(strict=True, reason="BUG: make drops the date (seconds_of_day), sessions over midnight break")
def test_stim_log_make_session_window_over_midnight():
    """Recordings 23:52 - 00:04: a stimulus at 02:00 is far from the session (not in a window spanning the day)."""
    recs, stims = _session(t0=dt.datetime(2026, 8, 5, 23, 52), qdspy_shift_s=0.)
    stims.append(_stim(EXP, 3, dt.datetime(2026, 8, 6, 2, 0)))
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    assert _assigned(fake)[3] == ('outside', None, None)
    assert fake.inserted[0]['n_outside'] == 1


@pytest.mark.xfail(strict=True, reason="BUG: make drops the date (seconds_of_day), sessions over midnight break")
def test_stim_log_make_stimulus_crosses_midnight_in_recording():
    """A stimulus that starts after midnight inside a recording that started before midnight."""
    t0 = dt.datetime(2026, 8, 5, 23, 50)
    recs, stims = _session(t0=t0, qdspy_shift_s=0.)  # recordings at 23:50, 23:55 and 00:00
    recs[1]['rec_dur_s'] = 270.  # 23:55 - 23:59:30
    recs[2]['rec_start'] = dt.datetime(2026, 8, 6, 0, 3)  # noise: 00:03 - 00:05
    stims[2]['t_start'] = dt.datetime(2026, 8, 6, 0, 3, 5)
    recs.append(_rec(EXP, 'GCL0_long', dt.datetime(2026, 8, 5, 23, 59, 50), 120., stim_token='chirp'))
    stims.append(_stim(EXP, 3, dt.datetime(2026, 8, 6, 0, 0, 55)))  # 00:00:55, inside 'long' (23:59:50 - 00:01:50)
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    assert fake.inserted[0]['n_matched'] == 4
    assert _assigned(fake)[3] == ('recording', 'GCL0_long', 60.)


@pytest.mark.xfail(strict=True, reason="BUG: make drops the date (seconds_of_day), sessions over midnight break")
def test_stim_log_make_clocks_on_different_sides_of_midnight():
    """ScanM clock after midnight, QDSpy clock 60 s behind (still before midnight)."""
    t0 = dt.datetime(2026, 8, 6, 0, 0, 30)
    recs, stims = _session(t0=t0, qdspy_shift_s=-60.)
    assert stims[0]['t_start'] == dt.datetime(2026, 8, 5, 23, 59, 35)
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    assert fake.inserted[0]['clock_offset_s'] == pytest.approx(55.)
    assert fake.inserted[0]['n_matched'] == 3


EXP2 = dict(EXP, exp_num=2)


def test_stim_log_make_shared_log_two_experiments():
    """Two retinas, one QDSpy log: the stimuli of the other experiment get status 'outside'."""
    recs1, stims1 = _session(exp=EXP)
    recs2, _ = _session(t0=T0 + dt.timedelta(minutes=30), exp=EXP2)
    stims2 = [_stim(EXP, 10 + i, r['rec_start'] + dt.timedelta(seconds=5 - 60), file_name=f)
              for i, (r, f) in enumerate(zip(recs2, ['RGC_Chirp', 'RGC_MovingBar', 'RGC_Noise']))]
    stims = stims1 + stims2  # the log of EXP (each experiment has its own copy)
    log_files = [dict(EXP, log_idx=0, log_path='shared.log'), dict(EXP2, log_idx=0, log_path='shared.log'),
                 dict(EXP, exp_num=3, log_idx=0, log_path='shared.log'),  # no ExpHistory: ignored
                 dict(EXP, date=dt.date(2026, 8, 6), exp_num=1, log_idx=0, log_path='shared.log'),  # other date
                 dict(EXP, exp_num=4, log_idx=0, log_path='other.log')]
    exps = [dict(EXP), dict(EXP2), dict(EXP, exp_num=4), dict(EXP, date=dt.date(2026, 8, 6), exp_num=1)]
    fake = _stim_log(recs1 + recs2, stims, log_files=log_files, exps=exps)
    assert fake._shared_log_experiments(EXP) == [EXP, EXP2]
    fake.make(EXP)
    row = fake.inserted[0]
    assert row['clock_offset_s'] == pytest.approx(55.)
    assert (row['n_stims'], row['n_matched'], row['n_outside']) == (6, 3, 3)
    assigned = _assigned(fake)
    assert [assigned[i][0] for i in (10, 11, 12)] == ['outside'] * 3
    assert assigned[1] == ('recording', 'GCL0_MB', 0.)


def test_shared_log_experiments_without_log_paths():
    fake = _stim_log([], [], log_files=[])
    assert fake._shared_log_experiments(EXP) == [EXP]
    fake.exp_history_table.rows = []
    assert fake._shared_log_experiments(EXP) == []


def test_stim_log_make_tie_between_overlapping_recordings():
    """Overlapping recordings: the stimulus goes to the recording that started closest to it."""
    recs = [_rec(EXP, 'long', T0, 600., stim_token='chirp'),
            _rec(EXP, 'short', T0 + dt.timedelta(seconds=100), 60., stim_token='chirp')]
    stims = [_stim(EXP, 0, T0 + dt.timedelta(seconds=1)), _stim(EXP, 1, T0 + dt.timedelta(seconds=101))]
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    assigned = _assigned(fake)
    assert assigned[0][1] == 'long' and assigned[1][1] == 'short'
    assert assigned[1][2] == pytest.approx(assigned[0][2])


def test_stim_log_make_nan_durations_and_aborted():
    recs, stims = _session(qdspy_shift_s=0.)
    stims[0]['t_dur_s'] = float('nan')
    stims[1]['aborted'] = True
    fake = _stim_log(recs, stims)
    fake.make(EXP)
    row = fake.inserted[0]
    assert row['n_matched'] == 3 and row['clock_offset_s'] == pytest.approx(-5.)
    lags = [r['lag_s'] for r in fake.stim_rows.inserted]
    assert all(isinstance(lag, float) and np.isfinite(lag) for lag in lags)
