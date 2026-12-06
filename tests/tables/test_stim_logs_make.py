"""QDSpy log tables without a database: `_parse_scan_start_time` (ScanM date/time stamps), QdsPyLogFile.add1,
QdsPyLog.make on small hand-written logs, and PresentationLog.make (stimulus filtering by md5/file name, aborted
fallback, skip/raise flags, time matching incl. midnight, ordinal matching, unmatched ExpHistory recordings).

The ExpHistoryStimLog selection and the clock offset are tested in tests/tables/test_datajoint_v2_runtime.py."""
import datetime as dt

import numpy as np
import pytest

from djimaging.tables.core.stim_logs import (PresentationLogTemplate, QdsPyLogFileTemplate, QdsPyLogTemplate,
                                             _parse_scan_start_time)
from tests.utils.test_qdspy_read_logs import CHIRP, NOISE, STAGE, _end, _frames, _line, _start, _write

EXP = dict(experimenter='x', date='2026-08-05', exp_num=1)


class Rel:
    """Relation with rows: dict and 'aborted = 0' restrictions, proj(), fetch1 (incl. 'KEY'), to_dicts(order_by),
    to_arrays and inserts."""

    def __init__(self, rows=(), primary_key=(), **attrs):
        self.rows = [dict(r) for r in rows]
        self.primary_key = list(primary_key)
        self.inserted = []
        for k, v in attrs.items():
            setattr(self, k, v)

    def _new(self, rows):
        return Rel(rows, self.primary_key)

    def __call__(self):
        return self

    def __len__(self):
        return len(self.rows)

    def __and__(self, other):
        if isinstance(other, dict):
            return self._new([r for r in self.rows if all(r[k] == v for k, v in other.items() if k in r)])
        if other == 'aborted = 0':
            return self._new([r for r in self.rows if not r['aborted']])
        raise NotImplementedError(other)

    def proj(self, *attrs):
        return self._new([{k: r[k] for k in self.primary_key + list(attrs)} for r in self.rows])

    def fetch1(self, *attrs):
        assert len(self.rows) == 1, self.rows
        if attrs == ('KEY',):
            return {k: self.rows[0][k] for k in self.primary_key}
        values = tuple(self.rows[0][a] for a in attrs)
        return values[0] if len(values) == 1 else values

    def to_dicts(self, order_by=None):
        rows = [dict(r) for r in self.rows]
        if order_by is not None:
            rows.sort(key=lambda r: tuple(r[a] for a in order_by))
        return rows

    def to_arrays(self, *attrs):
        return tuple(np.array([r[a] for r in self.rows]) for a in attrs)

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


class _LogFile(Rel):
    locals().update(_borrow(QdsPyLogFileTemplate, ['add1']))


class _Log(Rel):
    locals().update(_borrow(QdsPyLogTemplate, ['make']))


class _PresLog(Rel):
    locals().update(_borrow(PresentationLogTemplate, ['make']))


# ----------------------------------------------------------------------------------------------------------------------
# _parse_scan_start_time
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('date, time, expected', [
    ('2026-08-05', '11-00-05-250', dt.time(11, 0, 5, 250000)),
    ('2026-08-05', '11:00:05.25', dt.time(11, 0, 5, 250000)),
    ('2026-08-05', '11:00:05', dt.time(11, 0, 5)),
    ('05-08-2026', '11-00-05-250', dt.time(11, 0, 5, 250000)),
    ('05-08-2026', '23:59:59', dt.time(23, 59, 59)),
    ('2019-1-30', '19-44-04-600', dt.time(19, 44, 4, 600000)),  # ScanM writes the date without zero padding
])
def test_parse_scan_start_time_formats(date, time, expected):
    assert _parse_scan_start_time(dict(datestamp_d_m_y=date, timestamp_h_m_s_ms=time)) == expected


@pytest.mark.parametrize('convert', [str, np.str_, lambda s: s.encode(), lambda s: np.bytes_(s.encode())])
def test_parse_scan_start_time_decodes_bytes_and_numpy_strings(convert):
    d = dict(datestamp_y_m_d=convert('2026-08-05'), timestamp=convert('11-00-05-000'))
    assert _parse_scan_start_time(d) == dt.time(11, 0, 5)


def test_parse_scan_start_time_missing_or_unparseable_is_none():
    assert _parse_scan_start_time({}) is None
    assert _parse_scan_start_time(dict(date='2026-08-05')) is None
    assert _parse_scan_start_time(dict(time='11-00-05-000')) is None
    assert _parse_scan_start_time(dict(date='2026-08-05', time='eleven')) is None
    assert _parse_scan_start_time(dict(date='5 Aug 2026', time='11:00:05')) is None
    assert _parse_scan_start_time(dict(date='2026-08-05', time='25:00:00')) is None


def test_parse_scan_start_time_key_priority_and_none_values():
    # None values are skipped; the first non-None key in the documented order is used
    d = dict(datestamp_d_m_y=None, datestamp_y_m_d='2026-08-05', date='garbage',
             timestamp_h_m_s_ms='10-00-00-000', time='12:00:00')
    assert _parse_scan_start_time(d) == dt.time(10)


@pytest.mark.xfail(strict=True, reason="BUG: ScanM's unpadded millisecond field ('19-44-4-6' = 6 ms) is read by %f "
                                       "as a decimal fraction (0.6 s)")
def test_parse_scan_start_time_unpadded_milliseconds():
    # Format of ScanM's TimeStamp_h_m_s_ms, see read_header_utils.parse_scanm_datetime
    assert _parse_scan_start_time(dict(date='2019-1-30', time='19-44-4-6')) == dt.time(19, 44, 4, 6000)
    assert _parse_scan_start_time(dict(date='2019-1-30', time='19-44-4-60')) == dt.time(19, 44, 4, 60000)


# ----------------------------------------------------------------------------------------------------------------------
# QdsPyLogFile.add1
# ----------------------------------------------------------------------------------------------------------------------

def test_log_file_add1_numbers_logs_per_experiment():
    other = dict(EXP, exp_num=2)
    table = _LogFile([dict(other, log_idx=0, log_path='o/a.log'), dict(other, log_idx=1, log_path='o/b.log')],
                     primary_key=list(EXP) + ['log_idx'])
    table.add1(dict(EXP), 'e/a.log')
    table.add1(dict(EXP), 'e/b.log', skip_duplicates=True)
    assert [(r['exp_num'], int(r['log_idx']), r['log_path']) for r in table.inserted] == [
        (1, 0, 'e/a.log'), (1, 1, 'e/b.log')]
    # A path of another experiment is not a duplicate; the same path in this experiment is
    table.add1(dict(EXP), 'o/a.log')
    assert int(table.inserted[-1]['log_idx']) == 2
    with pytest.raises(ValueError, match='already exists'):
        table.add1(dict(EXP), 'e/a.log')


def test_log_file_add1_does_not_modify_key():
    key = dict(EXP)
    _LogFile(primary_key=list(EXP) + ['log_idx']).add1(key, 'e/a.log')
    assert key == EXP


# ----------------------------------------------------------------------------------------------------------------------
# QdsPyLog.make
# ----------------------------------------------------------------------------------------------------------------------

def _log_table(log_path):
    log_file = Rel([dict(EXP, log_idx=0, log_path=log_path)], primary_key=list(EXP) + ['log_idx'])
    table = _Log(log_file_table=log_file)
    table.StimLog = Rel()
    return table


def test_log_make_inserts_stats_and_stimuli(tmp_path):
    (tmp_path / 'sub').mkdir()
    _write(tmp_path / 'sub', [
        _line('20260805_100000', 'DEBUG', '... done'),
        _start('20260805_100010', CHIRP, md5='md5chirp'),
        _line('20260805_100010', 'DATA', STAGE),
        _line('20260805_100010', 'DATA', "{'nTrials': 3}"),
        _end('20260805_100042', CHIRP),
        _frames('20260805_100042', n_frames=1920, freq=60.0, n_dropped=2),
        _start('20260805_100100', NOISE, md5='md5noise'),
        _line('20260805_100100', 'DATA', "{'SequenceUsed': 4}"),
        _end('20260805_100105', NOISE, state='ABORTED'),
    ], name='log.log')
    key = dict(EXP, log_idx=0)
    table = _log_table('sub/log.log')
    table.make(dict(key), root_dir=str(tmp_path))

    assert table.inserted == [dict(key, n_lines_total=9, n_lines_data=8, n_lines_err=0, n_err=0)]
    chirp, noise = table.StimLog.inserted
    assert {k: chirp[k] for k in key} == key
    assert (chirp['stim_idx'], chirp['stim_file_name'], chirp['stim_md5']) == (0, 'chirp', 'md5chirp')
    assert chirp['stim_path'] == 'C:/Users/X/QDSpy/Stimuli'
    assert chirp['t_start'] == dt.datetime(2026, 8, 5, 10, 0, 10)
    assert chirp['t_end'] == dt.datetime(2026, 8, 5, 10, 0, 42)
    assert (chirp['t_abs_s'], chirp['t_dur_s'], chirp['aborted']) == (10., 32., False)
    assert chirp['t_dur_s_calc'] == pytest.approx(32.)
    assert chirp['n_dropped_frames'] == 2
    assert chirp['params'] == {'nTrials': 3}
    assert chirp['sequence_used'] is None
    assert chirp['other_info'] == {'stageInfo': eval(STAGE)}

    # Aborted stimuli are kept; missing frame statistics get -1
    assert (noise['stim_idx'], noise['aborted'], noise['sequence_used']) == (1, True, 4)
    assert (noise['n_dropped_frames'], noise['t_dur_s_calc']) == (-1, -1)
    assert noise['t_since_last_s'] == pytest.approx(18.)
    assert noise['other_info'] == {}


def test_log_make_without_root_dir_and_empty_log(tmp_path):
    path = _write(tmp_path, [_line('20260805_100000', 'DEBUG', 'start')], name='empty.log')
    table = _log_table(path)
    table.make(dict(EXP, log_idx=0))
    assert table.inserted[0]['n_lines_total'] == 1
    assert table.StimLog.inserted == []


def test_log_make_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _log_table('missing.log').make(dict(EXP, log_idx=0), root_dir=str(tmp_path))


# ----------------------------------------------------------------------------------------------------------------------
# PresentationLog.make
# ----------------------------------------------------------------------------------------------------------------------

PRES_PK = list(EXP) + ['field', 'stim_name', 'condition']


def _pres_key(field='GCL0', stim_name='noise', condition='c1'):
    return dict(EXP, field=field, stim_name=stim_name, condition=condition)


def _entry(stim_idx, t_start, md5='md5noise', name='noise_1500', aborted=False, log_idx=0, exp_num=1):
    t_start = t_start if isinstance(t_start, dt.datetime) else dt.datetime.combine(dt.date(2026, 8, 5), t_start)
    return dict(EXP, exp_num=exp_num, log_idx=log_idx, stim_idx=stim_idx, stim_md5=md5, stim_file_name=name,
                aborted=aborted, t_start=t_start, t_end=t_start + dt.timedelta(seconds=100))


def _pres_log(log_rows, stim_hash='md5noise', stim_dict=None, presentations=None, scan_params=None, hist=None):
    """PresentationLog with fake tables; scan_params: list of rows with scan_params_dict, or None (not bound)."""
    presentations = presentations or [_pres_key()]
    table = _PresLog(
        primary_key=PRES_PK,
        exp_table=Rel([dict(EXP), dict(EXP, exp_num=2)], primary_key=list(EXP)),
        stimulus_table=Rel([dict(stim_name='noise', stim_hash=stim_hash, stim_dict=stim_dict or {})],
                           primary_key=['stim_name']),
        log_table=Rel(log_rows),
        presentation_table=Rel([dict(p, pres_data_file=f"e/Pre/SMP_{p['field']}_{p['condition']}.h5")
                                for p in presentations], primary_key=PRES_PK),
        scan_params_table=None if scan_params is None else Rel(scan_params),
        exp_history_stim_log_table=hist,
    )
    return table


def _run(table, key=None, **kwargs):
    table.make(key or _pres_key(), **kwargs)
    assert len(table.inserted) == 1
    row = table.inserted[0]
    return row['log_idx'], row['stim_idx'], row['match_method']


def test_single_md5_match_ignores_other_stimuli_aborted_runs_and_experiments():
    rows = [_entry(0, dt.time(9), aborted=True), _entry(1, dt.time(10)), _entry(2, dt.time(11), md5='other'),
            _entry(3, dt.time(12), exp_num=2)]
    table = _pres_log(rows)
    assert _run(table) == (0, 1, 'md5')
    row = table.inserted[0]
    assert {k: row[k] for k in _pres_key()} == _pres_key()
    assert (row['t_start'], row['t_end'], row['aborted']) == (rows[1]['t_start'], rows[1]['t_end'], False)


def test_md5_from_stim_hash_list_wins_over_file_name():
    rows = [_entry(0, dt.time(9), md5='zzz', name='noise_1500'), _entry(1, dt.time(10), md5='h2', name='other')]
    assert _run(_pres_log(rows, stim_hash='h1', stim_dict=dict(stim_hash_list=['h2']))) == (0, 1, 'md5')


def test_file_name_match_is_case_insensitive_prefix():
    rows = [_entry(0, dt.time(9), md5='zzz', name='Noise_1500'), _entry(1, dt.time(10), md5='zzz', name='chirp')]
    # stim_name of the key is a candidate name
    assert _run(_pres_log(rows, stim_hash='h1')) == (0, 0, 'filename')
    # names from stim_name_list
    rows = [_entry(0, dt.time(9), md5='zzz', name='chirp'), _entry(1, dt.time(10), md5='zzz', name='RGC_DN_v2')]
    assert _run(_pres_log(rows, stim_hash='h1', stim_dict=dict(stim_name_list=['rgc_dn']))) == (0, 1, 'filename')


def test_empty_stim_hash_does_not_match_entries_without_md5():
    rows = [_entry(0, dt.time(9), md5='', name='chirp'), _entry(1, dt.time(10), md5='', name='noise_1500')]
    assert _run(_pres_log(rows, stim_hash='')) == (0, 1, 'filename')


def test_aborted_entries_only_used_if_nothing_else_matches():
    rows = [_entry(0, dt.time(9), aborted=True), _entry(1, dt.time(10), md5='other', name='chirp')]
    table = _pres_log(rows)
    assert _run(table) == (0, 0, 'md5')
    assert table.inserted[0]['aborted'] is True


def test_no_log_entries_raises_or_skips():
    rows = [_entry(0, dt.time(9), exp_num=2)]  # only another experiment has a log
    with pytest.raises(ValueError, match='No log entries at all'):
        _pres_log(rows).make(_pres_key())
    table = _pres_log(rows)
    table.make(_pres_key(), skip_if_no_log=True)
    assert table.inserted == []


def test_no_matching_entry_raises():
    rows = [_entry(0, dt.time(9), md5='other', name='chirp'), _entry(1, dt.time(10), md5='x', name='mb', aborted=True)]
    with pytest.raises(ValueError, match='No log entry found'):
        _pres_log(rows).make(_pres_key())


def _scan_params(time_str, key=None, date_str='2026-08-05'):
    return [dict(key or _pres_key(), scan_params_dict=dict(datestamp_y_m_d=date_str, timestamp_h_m_s_ms=time_str))]


def test_time_matching_picks_closest_start():
    rows = [_entry(0, dt.time(10)), _entry(1, dt.time(10, 30)), _entry(2, dt.time(11))]
    assert _run(_pres_log(rows, scan_params=_scan_params('10-40-00-000'))) == (0, 1, 'md5+time')
    # Recording before the first log entry: the first entry
    assert _run(_pres_log(rows, scan_params=_scan_params('08-00-00-000'))) == (0, 0, 'md5+time')
    # Entries of several log files of the experiment are compared alike
    rows.append(_entry(0, dt.time(11, 20), log_idx=1))
    assert _run(_pres_log(rows, scan_params=_scan_params('11-19-00-000'))) == (1, 0, 'md5+time')


def test_time_matching_unparseable_or_missing_scan_params_falls_back_to_ordinal(capsys):
    rows = [_entry(0, dt.time(10)), _entry(1, dt.time(11))]
    pres = [_pres_key(field='GCL0'), _pres_key(field='GCL1')]
    # Unparseable time stamp
    table = _pres_log(rows, presentations=pres, scan_params=_scan_params('noon', key=pres[1]))
    assert _run(table, key=pres[1], verbose=2) == (0, 1, 'md5')
    assert 'could not parse time' in capsys.readouterr().out
    # No ScanInfo row (fetch1 fails)
    table = _pres_log(rows, presentations=pres, scan_params=[])
    assert _run(table, key=pres[1], verbose=2) == (0, 1, 'md5')
    assert 'no recording start from scan_params_table' in capsys.readouterr().out


@pytest.mark.xfail(strict=True, reason="BUG: time matching compares seconds of day, so a recording just before "
                                       "midnight is matched to an entry hours earlier instead of one seconds later")
def test_time_matching_across_midnight():
    rows = [_entry(0, dt.datetime(2026, 8, 5, 23, 30)), _entry(1, dt.datetime(2026, 8, 6, 0, 0, 10))]
    assert _run(_pres_log(rows, scan_params=_scan_params('23-59-50-000'))) == (0, 1, 'md5+time')


def test_ordinal_matching_nth_presentation_gets_nth_entry():
    rows = [_entry(1, dt.time(11)), _entry(0, dt.time(10)), _entry(2, dt.time(12), md5='other')]
    pres = [_pres_key(field='GCL1'), _pres_key(field='GCL0'), _pres_key(field='GCL0', stim_name='chirp')]
    for p, stim_idx in zip(pres[:2], [1, 0]):
        assert _run(_pres_log(rows, presentations=pres), key=p) == (0, stim_idx, 'md5')


def test_ordinal_matching_more_presentations_than_entries_raises():
    rows = [_entry(0, dt.time(10)), _entry(1, dt.time(11))]
    pres = [_pres_key(field=f'GCL{i}') for i in range(3)]
    with pytest.raises(ValueError, match='presentation ordinal is 2'):
        _pres_log(rows, presentations=pres).make(pres[2])


def test_ordinal_matching_unknown_presentation_raises():
    rows = [_entry(0, dt.time(10)), _entry(1, dt.time(11))]
    with pytest.raises(ValueError, match='Could not locate'):
        _pres_log(rows, presentations=[_pres_key(field='GCL0')]).make(_pres_key(field='GCL9'))


def _hist(recordings, clock_offset_s=0., stims=()):
    hist = Rel([dict(EXP, clock_offset_s=clock_offset_s)], primary_key=list(EXP))
    hist.Stim = Rel(stims)
    hist.exp_history_table = type('ExpHistory', (), dict(Recording=Rel(recordings, primary_key=list(EXP) + ['rec_name'])))
    return hist


def test_presentation_not_in_exp_history_recordings_uses_scan_params_then_ordinal(capsys):
    rows = [_entry(0, dt.time(10)), _entry(1, dt.time(11))]
    recs = [dict(EXP, rec_name='GCL5_noise', h5_file='e/Pre/SMP_GCL5_c1.h5', smp_file=None,
                 rec_start=dt.datetime(2026, 8, 5, 10))]
    # No recording start known: ordinal, the clock offset is not used
    table = _pres_log(rows, hist=_hist(recs, clock_offset_s=3600.))
    assert _run(table, verbose=3) == (0, 0, 'md5')
    out = capsys.readouterr().out
    assert "recording=None" in out and 'ordinal matching' in out
    # Recording start from ScanInfo, shifted by the clock offset (QDSpy 10:00 + 1 h = ScanM 11:00)
    table = _pres_log(rows, hist=_hist(recs, clock_offset_s=3600.), scan_params=_scan_params('11-01-00-000'))
    assert _run(table, verbose=3) == (0, 0, 'md5+time+offset')
    assert '<-- selected' in capsys.readouterr().out


def test_exp_history_recording_start_with_aborted_fallback():
    # Only aborted runs match; ExpHistory gives the recording start, not the 'recording' status of a run
    rows = [_entry(0, dt.time(10), aborted=True), _entry(1, dt.time(11), aborted=True)]
    recs = [dict(EXP, rec_name='GCL0_noise', h5_file='e\\Pre\\SMP_GCL0_c1.h5', smp_file=None,
                 rec_start=dt.datetime(2026, 8, 5, 11, 0, 5))]
    table = _pres_log(rows, hist=_hist(recs, clock_offset_s=None))
    assert _run(table, verbose=1) == (0, 1, 'md5+time')
    assert table.inserted[0]['aborted'] is True
