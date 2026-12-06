"""ExperimentTemplate without a database: experiment folders with synthetic header .ini files in tmp_path."""
import os
import warnings
from datetime import datetime

import pytest

from djimaging.tables.core import experiment
from djimaging.tables.core.experiment import ExperimentTemplate
from tests.tables._fake_dj import FilterRel

USER_KEY = dict(experimenter='synthetic')
METHODS = ['make', 'key_source', 'rescan_filesystem', 'add_experiments', 'add_experiment']


def _raw(name):
    for klass in ExperimentTemplate.__mro__:
        if name in vars(klass):
            return vars(klass)[name]
    raise AttributeError(name)


def _fake_experiment(rows=None, userinfo_rows=None):
    """Experiment table on FilterRel (restriction by dicts works, so `only_new` can be tested)."""
    fake_cls = type('FakeExperiment', (FilterRel,), {name: _raw(name) for name in METHODS})
    fake = fake_cls(rows=rows or [], primary_key=['experimenter', 'date', 'exp_num'])
    fake.ExpInfo = FilterRel()
    fake.Animal = FilterRel()
    fake.Indicator = FilterRel()
    fake.PharmInfo = FilterRel()
    users = userinfo_rows if userinfo_rows is not None else [
        dict(USER_KEY, data_dir='unused', pre_data_dir='Pre', raw_data_dir='Raw')]
    fake.userinfo_table = FilterRel(rows=users, primary_key=['experimenter'])
    return fake


def _posix(path) -> str:
    return str(path).replace('\\', '/')


def _write_ini(folder, name='synthetic__left.ini', **fields):
    """Header file as ScanM's preprocessing writes it: one section, keys with a type prefix."""
    os.makedirs(folder, exist_ok=True)
    lines = ['[expinfo]'] + [f'string_{k}={v}' for k, v in fields.items()]
    with open(os.path.join(folder, name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def _make_exp(root, date='20200101', exp='1', name='synthetic__left.ini', subfolders=('Pre', 'Raw'), **fields):
    header_path = _posix(root) + f'/{date}/{exp}'
    _write_ini(header_path, name=name, **fields)
    for sub in subfolders:
        os.makedirs(header_path + '/' + sub, exist_ok=True)
    return header_path


def _add(fake, header_path, only_new=False, restrictions=None, verboselvl=0):
    fake.add_experiment(key=dict(USER_KEY), header_path=header_path, pre_data_dir='Pre', raw_data_dir='Raw',
                        only_new=only_new, restrictions=restrictions, verboselvl=verboselvl)


@pytest.fixture
def posix_walk(monkeypatch):
    """Header paths with '/' separators, as on Linux (see test_add_experiments_with_os_walk_paths for Windows)."""
    real = experiment.find_folders_with_file_of_type

    def find(data_dir, ending='.ini', ignore_hidden=False):
        return [_posix(p) for p in real(data_dir, ending=ending, ignore_hidden=ignore_hidden)]

    monkeypatch.setattr(experiment, 'find_folders_with_file_of_type', find)


# ---------------------------------------------------------------- add_experiment: keys and entries

def test_add_experiment_full_header(tmp_path):
    header_path = _make_exp(
        tmp_path, eye='left', projname='proj', setupid='3', prep='slice', preprem='rem', darkadapt_hrs='1',
        slicethickness_um='200', bathtemp_degc='36', prepwmorient='90', prepwmopticdiscpos='(111;222;3)',
        genline='C57', animspecies='mouse', animgender='f', animdob='2019-10-10', isepored='1', epordye='OGB-1',
        tracer='none', pharmdrug='Strychnine', pharmdrugconc_um='1', pretime='5', pharmrem='ok')
    fake = _fake_experiment()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _add(fake, header_path)

    pk = dict(USER_KEY, date=datetime(2020, 1, 1), exp_num=1)
    assert fake.inserted == [dict(pk, header_path=header_path + '/', header_name='synthetic__left.ini')]
    info = fake.ExpInfo.inserted[0]
    assert info == dict(pk, projname='proj', setupid='3', prep='slice', preprem='rem', darkadapt_hrs='1',
                        slicethickness_um='200', bathtemp_degc='36', eye='left', prepwmorient=90,
                        odx=111., ody=222., odz=3., od_ini_flag=1)
    assert isinstance(info['prepwmorient'], int)
    assert all(isinstance(info[k], float) for k in ['odx', 'ody', 'odz'])
    animal = fake.Animal.inserted[0]
    assert animal == dict(pk, genline='C57', genbkglinerem='', genline_reporter='', genline_reporterrem='',
                          animspecies='mouse', animgender='f', animdob='2019-10-10', animrem='')
    indicator = fake.Indicator.inserted[0]
    assert indicator['isepored'] == '1' and indicator['epordye'] == 'OGB-1' and indicator['virusvect'] == ''
    assert set(indicator) == set(pk) | {
        "isepored", "eporrem", "epordye", "isvirusinject", "virusvect", "virusserotype", "virustransprotein",
        "virusinjectq", "virusinjectrem", "tracer", "isbraininject", "braininjectq", "braininjectrem"}
    assert fake.PharmInfo.inserted == [dict(pk, drug='strychnine', pharmaflag=1, pharmconc='1', preapptime='5',
                                            pharmcom='ok')]


def test_add_experiment_empty_header_uses_defaults(tmp_path):
    header_path = _make_exp(tmp_path, exp='2', name='h.ini')
    fake = _fake_experiment()
    _add(fake, header_path)
    info = fake.ExpInfo.inserted[0]
    assert info['prep'] == 'wholemount'
    assert info['eye'] == 'unknown'
    assert info['prepwmorient'] == 0
    assert (info['odx'], info['ody'], info['odz'], info['od_ini_flag']) == (0, 0, 0, 0)
    assert info['projname'] == '' and info['setupid'] == ''
    assert fake.PharmInfo.inserted[0]['drug'] == 'none' and fake.PharmInfo.inserted[0]['pharmaflag'] == 0
    assert fake.PharmInfo.inserted[0]['pharmconc'] == ''


def test_add_experiment_empty_values_use_defaults(tmp_path):
    header_path = _make_exp(tmp_path, exp='2', name='h.ini', eye='', prep='', prepwmorient='',
                            prepwmopticdiscpos='', pharmdrug='None')
    fake = _fake_experiment()
    _add(fake, header_path)
    info = fake.ExpInfo.inserted[0]
    assert (info['eye'], info['prep'], info['prepwmorient'], info['od_ini_flag']) == ('unknown', 'wholemount', 0, 0)
    assert fake.PharmInfo.inserted[0]['drug'] == 'none' and fake.PharmInfo.inserted[0]['pharmaflag'] == 0


@pytest.mark.parametrize('date, exp, exp_num', [('20200101', '1', 1), ('20231231', '02', 2), ('19991105', '10', 10)])
def test_add_experiment_date_and_exp_num_from_path(tmp_path, date, exp, exp_num):
    header_path = _make_exp(tmp_path, date=date, exp=exp, name='h.ini')
    fake = _fake_experiment()
    _add(fake, header_path)
    assert fake.inserted[0]['date'] == datetime.strptime(date, '%Y%m%d')
    assert fake.inserted[0]['exp_num'] == exp_num
    assert type(fake.inserted[0]['exp_num']) is int


@pytest.mark.parametrize('date', ['2020-01-01', '01012020x', 'notes', '20201301'])
def test_add_experiment_bad_date_folder_warns_and_skips(tmp_path, date):
    header_path = _make_exp(tmp_path, date=date, name='h.ini')
    fake = _fake_experiment()
    with pytest.warns(UserWarning, match='to date'):
        _add(fake, header_path)
    assert fake.inserted == [] and fake.ExpInfo.inserted == []


def test_add_experiment_non_numeric_exp_folder_raises(tmp_path):
    header_path = _make_exp(tmp_path, exp='1a', name='h.ini')
    with pytest.raises(ValueError):
        _add(_fake_experiment(), header_path)


def test_add_experiment_header_in_subfolder_of_experiment_is_skipped(tmp_path):
    # e.g. an .ini file inside <date>/<exp>/Raw: the "date" is then the exp folder name.
    header_path = _posix(tmp_path) + '/20200101/1/Raw'
    _write_ini(header_path, name='other.ini')
    fake = _fake_experiment()
    with pytest.warns(UserWarning, match='to date'):
        _add(fake, header_path)
    assert fake.inserted == []


def test_add_experiment_missing_pre_and_raw_folders_warn_but_insert(tmp_path):
    header_path = _make_exp(tmp_path, name='h.ini', subfolders=())
    fake = _fake_experiment()
    with pytest.warns(UserWarning) as record:
        _add(fake, header_path)
    messages = [str(w.message) for w in record]
    assert any('`Pre` not found' in m for m in messages) and any('`Raw` not found' in m for m in messages)
    assert len(fake.inserted) == 1


# ---------------------------------------------------------------- header files

def test_add_experiment_no_header_raises(tmp_path):
    header_path = _posix(tmp_path) + '/20200101/1'
    os.makedirs(header_path)
    with pytest.raises(ValueError, match='No header file'):
        _add(_fake_experiment(), header_path)


def test_add_experiment_hidden_header_is_ignored(tmp_path):
    header_path = _make_exp(tmp_path, name='h.ini', projname='visible')
    _write_ini(header_path, name='.hidden.ini', projname='hidden')
    fake = _fake_experiment()
    _add(fake, header_path)
    assert fake.inserted[0]['header_name'] == 'h.ini'
    assert fake.ExpInfo.inserted[0]['projname'] == 'visible'


def test_add_experiment_identical_duplicate_headers_are_accepted(tmp_path):
    header_path = _make_exp(tmp_path, name='a.ini', projname='p')
    _write_ini(header_path, name='b.ini', projname='p')
    fake = _fake_experiment()
    _add(fake, header_path)
    assert fake.inserted[0]['header_name'] in ('a.ini', 'b.ini')
    assert len(fake.ExpInfo.inserted) == 1


def test_add_experiment_different_duplicate_headers_raise(tmp_path):
    header_path = _make_exp(tmp_path, name='a.ini', projname='p')
    _write_ini(header_path, name='b.ini', projname='q')
    fake = _fake_experiment()
    with pytest.raises(ValueError, match='2 header files'):
        _add(fake, header_path)
    assert fake.inserted == []


# ---------------------------------------------------------------- eye

@pytest.mark.parametrize('eye, exp, name, warn', [
    ('right', '1', 'h.ini', True),
    ('Right', '3', 'x__left.ini', True),
    ('left', '2', 'h.ini', True),
    ('Left', '3', 'x__RIGHT.ini', True),
    ('left', '1', 'x__left.ini', False),
    ('right', '2', 'x__right.ini', False),
    ('RIGHT', '1', 'h.ini', False),  # all caps overrides the check
    ('unknown', '1', 'h.ini', False),
])
def test_add_experiment_eye_consistency_warning(tmp_path, eye, exp, name, warn):
    header_path = _make_exp(tmp_path, exp=exp, name=name, eye=eye)
    fake = _fake_experiment()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        _add(fake, header_path)
    assert any('Eye is set to' in str(w.message) for w in record) == warn
    assert fake.ExpInfo.inserted[0]['eye'] == eye


# ---------------------------------------------------------------- prepwmorient

@pytest.mark.parametrize('value, expected', [
    ('', 0), ('0', 0), ('90', 90), (' 180 ', 180), ('-1', -1), ('111', -1), ('unknown', -1), ('270', 270)])
def test_add_experiment_prepwmorient(tmp_path, value, expected):
    header_path = _make_exp(tmp_path, name='h.ini', prepwmorient=value)
    fake = _fake_experiment()
    _add(fake, header_path)
    assert fake.ExpInfo.inserted[0]['prepwmorient'] == expected
    assert type(fake.ExpInfo.inserted[0]['prepwmorient']) is int


def test_add_experiment_prepwmorient_not_a_number_raises(tmp_path):
    header_path = _make_exp(tmp_path, name='h.ini', prepwmorient='dorsal')
    with pytest.raises(ValueError):
        _add(_fake_experiment(), header_path)


# ---------------------------------------------------------------- optic disc position

@pytest.mark.parametrize('value, expected', [
    ('(111;222;3)', (111., 222., 3., 1)),
    ('111;222;3', (111., 222., 3., 1)),
    ('(1.5, -2.5, 7)', (1.5, -2.5, 7., 1)),
    ('( -10 ; 20 )', (-10., 20., 0, 1)),
    ('(1;2;)', (1., 2., 0, 1)),
    ('(1;2;a)', (1., 2., 0, 1)),
    ('(;)', (0, 0, 0, 0)),
    ('(;;)', (0, 0, 0, 0)),
    ('()', (0, 0, 0, 0)),
    ('(5)', (0, 0, 0, 0)),
    ('', (0, 0, 0, 0)),
])
def test_add_experiment_optic_disc_position(tmp_path, value, expected):
    header_path = _make_exp(tmp_path, name='h.ini', prepwmopticdiscpos=value)
    fake = _fake_experiment()
    _add(fake, header_path)
    info = fake.ExpInfo.inserted[0]
    assert (info['odx'], info['ody'], info['odz'], info['od_ini_flag']) == expected


@pytest.mark.parametrize('value', ['(1;)', '(;2)', '(a;b)'])
def test_add_experiment_optic_disc_position_malformed_raises(tmp_path, value):
    header_path = _make_exp(tmp_path, name='h.ini', prepwmopticdiscpos=value)
    fake = _fake_experiment()
    with pytest.raises(ValueError):
        _add(fake, header_path)
    assert fake.inserted == []


# ---------------------------------------------------------------- pharmacology

@pytest.mark.parametrize('drug, expected, flag', [
    ('', 'none', 0), ('none', 'none', 0), ('NONE', 'none', 0), ('APB', 'apb', 1), ('Strychnine', 'strychnine', 1)])
def test_add_experiment_pharm_drug(tmp_path, drug, expected, flag):
    header_path = _make_exp(tmp_path, name='h.ini', pharmdrug=drug)
    fake = _fake_experiment()
    _add(fake, header_path)
    assert fake.PharmInfo.inserted[0]['drug'] == expected
    assert fake.PharmInfo.inserted[0]['pharmaflag'] == flag


# ---------------------------------------------------------------- only_new and restrictions

def test_add_experiment_only_new_skips_existing(tmp_path):
    header_path = _make_exp(tmp_path, name='h.ini')
    fake = _fake_experiment(rows=[dict(USER_KEY, date=datetime(2020, 1, 1), exp_num=1)])
    _add(fake, header_path, only_new=True, restrictions=dict(USER_KEY), verboselvl=2)
    assert fake.inserted == [] and fake.ExpInfo.inserted == []


def test_add_experiment_only_new_adds_other_experiment(tmp_path):
    header_path = _make_exp(tmp_path, exp='2', name='h.ini')
    fake = _fake_experiment(rows=[dict(USER_KEY, date=datetime(2020, 1, 1), exp_num=1)])
    _add(fake, header_path, only_new=True, restrictions=dict(USER_KEY))
    assert [r['exp_num'] for r in fake.inserted] == [2]


def test_add_experiment_verbose_prints(tmp_path, capsys):
    header_path = _make_exp(tmp_path, name='h.ini')
    _add(_fake_experiment(), header_path, verboselvl=1)
    out = capsys.readouterr().out
    assert 'header_path' in out and 'header_name' in out and 'Adding' in out


# ---------------------------------------------------------------- add_experiments

def test_add_experiments_finds_all_experiments(tmp_path, posix_walk):
    _make_exp(tmp_path, date='20200101', exp='1', name='h.ini')
    _make_exp(tmp_path, date='20200101', exp='2', name='h.ini')
    _make_exp(tmp_path, date='20200102', exp='1', name='h.ini')
    os.makedirs(tmp_path / 'empty_folder')
    fake = _fake_experiment()
    fake.add_experiments(key=dict(USER_KEY), data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw',
                         only_new=False, restrictions=None)
    keys = sorted((r['date'], r['exp_num']) for r in fake.inserted)
    assert keys == [(datetime(2020, 1, 1), 1), (datetime(2020, 1, 1), 2), (datetime(2020, 1, 2), 1)]
    assert len(fake.ExpInfo.inserted) == len(fake.PharmInfo.inserted) == 3


def test_add_experiments_restr_headers(tmp_path, posix_walk, capsys):
    keep = _make_exp(tmp_path, date='20200101', exp='1', name='h.ini')
    _make_exp(tmp_path, date='20200101', exp='2', name='h.ini')
    fake = _fake_experiment()
    fake.add_experiments(key=dict(USER_KEY), data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw',
                         only_new=False, restrictions=None, restr_headers=[keep], verboselvl=2)
    assert [r['exp_num'] for r in fake.inserted] == [1]
    assert 'Skipping' in capsys.readouterr().out


def test_add_experiments_raises_without_suppress_errors(tmp_path, posix_walk):
    _make_exp(tmp_path, date='20200101', exp='1', name='h.ini', prepwmorient='dorsal')
    with pytest.raises(ValueError):
        _fake_experiment().add_experiments(
            key=dict(USER_KEY), data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw',
            only_new=False, restrictions=None)


def test_add_experiments_suppress_errors_continues(tmp_path, posix_walk, capsys):
    _make_exp(tmp_path, date='20200101', exp='1', name='h.ini', prepwmorient='dorsal')
    _make_exp(tmp_path, date='20200101', exp='2', name='h.ini')
    fake = _fake_experiment()
    fake.add_experiments(key=dict(USER_KEY), data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw',
                         only_new=False, restrictions=None, suppress_errors=True)
    assert [r['exp_num'] for r in fake.inserted] == [2]
    assert 'Suppressed Error' in capsys.readouterr().out


@pytest.mark.xfail(os.name == 'nt', strict=True,
                   reason="BUG: os.walk joins with '\\' on Windows, add_experiment splits on '/' and skips everything")
def test_add_experiments_with_os_walk_paths(tmp_path):
    _make_exp(tmp_path, date='20200101', exp='3', name='h.ini')
    fake = _fake_experiment()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fake.add_experiments(key=dict(USER_KEY), data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw',
                             only_new=False, restrictions=None)
    assert [(r['date'], r['exp_num']) for r in fake.inserted] == [(datetime(2020, 1, 1), 3)]
    assert fake.inserted[0]['header_path'] == _posix(tmp_path) + '/20200101/3/'


# ---------------------------------------------------------------- make, rescan_filesystem, key_source

def test_make_uses_userinfo_dirs(tmp_path, posix_walk):
    _make_exp(tmp_path, date='20200101', exp='1', name='h.ini', subfolders=('MyPre', 'MyRaw'))
    fake = _fake_experiment(userinfo_rows=[
        dict(USER_KEY, data_dir=_posix(tmp_path), pre_data_dir='MyPre', raw_data_dir='MyRaw'),
        dict(experimenter='other', data_dir='nowhere', pre_data_dir='Pre', raw_data_dir='Raw')])
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # the folders MyPre/MyRaw exist, so no warning
        fake.make(dict(USER_KEY))
    assert len(fake.inserted) == 1 and fake.inserted[0]['experimenter'] == 'synthetic'


def test_make_does_not_skip_existing_entries(tmp_path, posix_walk):
    # make uses only_new=False, so an existing experiment is inserted again (DuplicateError in a real DB).
    _make_exp(tmp_path, date='20200101', exp='1', name='h.ini')
    fake = _fake_experiment(
        rows=[dict(USER_KEY, date=datetime(2020, 1, 1), exp_num=1)],
        userinfo_rows=[dict(USER_KEY, data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw')])
    fake.make(dict(USER_KEY))
    assert len(fake.inserted) == 1


def test_key_source_is_userinfo_proj():
    fake = _fake_experiment(userinfo_rows=[dict(USER_KEY, data_dir='d', pre_data_dir='Pre', raw_data_dir='Raw')])
    assert fake.key_source.to_dicts() == [dict(USER_KEY)]


def test_key_source_none_when_unbound():
    fake = _fake_experiment()
    fake.userinfo_table = None
    assert fake.key_source is None


def test_rescan_filesystem_only_new_and_restrictions(tmp_path, posix_walk, capsys):
    root_a, root_b = tmp_path / 'a', tmp_path / 'b'
    _make_exp(root_a, date='20200101', exp='1', name='h.ini')
    _make_exp(root_a, date='20200101', exp='2', name='h.ini')
    _make_exp(root_b, date='20210101', exp='1', name='h.ini')
    fake = _fake_experiment(
        rows=[dict(USER_KEY, date=datetime(2020, 1, 1), exp_num=1)],
        userinfo_rows=[dict(USER_KEY, data_dir=_posix(root_a), pre_data_dir='Pre', raw_data_dir='Raw'),
                       dict(experimenter='other', data_dir=_posix(root_b), pre_data_dir='Pre', raw_data_dir='Raw')])
    fake.rescan_filesystem(restrictions=dict(USER_KEY))
    assert [(r['experimenter'], r['exp_num']) for r in fake.inserted] == [('synthetic', 2)]
    assert 'Scanning for experimenter: synthetic' in capsys.readouterr().out

    fake.rescan_filesystem(verboselvl=0)  # all users; nothing new for synthetic
    assert [(r['experimenter'], r['exp_num']) for r in fake.inserted] == [('synthetic', 2), ('other', 1)]


def test_rescan_filesystem_suppress_errors(tmp_path, posix_walk, capsys):
    _make_exp(tmp_path, date='20200101', exp='1', name='h.ini', prepwmopticdiscpos='(1;)')
    _make_exp(tmp_path, date='20200101', exp='2', name='h.ini')
    fake = _fake_experiment(
        userinfo_rows=[dict(USER_KEY, data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw')])
    with pytest.raises(ValueError):
        fake.rescan_filesystem(verboselvl=0)
    fake = _fake_experiment(
        userinfo_rows=[dict(USER_KEY, data_dir=_posix(tmp_path), pre_data_dir='Pre', raw_data_dir='Raw')])
    fake.rescan_filesystem(verboselvl=0, suppress_errors=True)
    assert [r['exp_num'] for r in fake.inserted] == [2]
    assert 'Suppressed Error' in capsys.readouterr().out
