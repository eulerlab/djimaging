"""FieldTemplate without a database: file discovery, field grouping, file fallback and entries from a recording.

Experiment folders are built in tmp_path from the synthetic ScanM recordings (tests/fixtures/synthetic_scanm.py);
the table relations are FilterRel fakes. Existing tests: test_field_load.py (fallback basics), test_region.py.
"""
import datetime
import os
import shutil

import datajoint as dj
import numpy as np
import pytest

from djimaging.tables.core import field as field_module
from djimaging.tables.core.field import FieldTemplate, NoReadableFileError
from tests.tables._fake_dj import FakeRel, FilterRel

EXP_KEY = dict(experimenter='synthetic', date=datetime.date(2099, 1, 1), exp_num=1, raw_id=1)
USER_ROW = dict(experimenter='synthetic', data_dir='unused', pre_data_dir='Pre', raw_data_dir='Raw',
                datatype_loc=0, animal_loc=1, region_loc=2, field_loc=3, stimulus_loc=4,
                cond1_loc=5, cond2_loc=None, cond3_loc=None,
                opticdisk_alias='od_opticdisk_opticdisc', outline_alias='outline_edge_wings',
                structure_alias='structure_vessel_vessels', highres_alias='hq_hr_highresolution_512',
                mask_alias='chirp_mb_movingbar')
METHODS = ['definition', 'new_primary_keys', '_insert_regions', 'load_exp_file_info_df', 'make',
           'rescan_filesystem', '_add_entries', '_add_entry', '_load_first_file_wo_error', 'complete_keys',
           'recording_setup_kwargs']
PK = ['experimenter', 'date', 'exp_num', 'raw_id', 'field', 'region']


def _raw(name):
    for klass in FieldTemplate.__mro__:
        if name in vars(klass):
            return vars(klass)[name]
    raise AttributeError(name)


def _fake_field(header_path='unused', from_raw_data=False, rows=None, user_row=None, **attrs):
    fake_cls = type('FakeField', (FilterRel,), {name: _raw(name) for name in METHODS})
    fake = fake_cls(rows=rows or [], primary_key=list(PK))
    fake.incl_region, fake.incl_cond1, fake.incl_cond2, fake.incl_cond3 = True, False, False, False
    fake.lower_case_conds = False
    fake._filepath_store = 'reference'
    fake.region_table = FilterRel(rows=[], primary_key=['region'])
    fake.experiment_stimulator_table = None
    fake.experiment_imaging_setup_table = None
    fake.StackAverages = FilterRel(rows=[])
    fake.experiment_table = FakeRel(row=dict(EXP_KEY, header_path=header_path), ExpInfo=FakeRel(row=dict(setupid=3)))
    fake.raw_params_table = FakeRel(row=dict(raw_id=1, from_raw_data=from_raw_data))
    fake.userinfo_table = FakeRel(row=dict(user_row or USER_ROW))
    for k, v in attrs.items():
        setattr(fake, k, v)
    return fake


def _touch(folder, *names):
    os.makedirs(folder, exist_ok=True)
    for name in names:
        open(os.path.join(folder, name), 'wb').close()


@pytest.fixture
def reference_store(tmp_path, monkeypatch):
    monkeypatch.setitem(dj.config.stores, 'reference', dict(protocol='file', location=str(tmp_path)))
    return tmp_path


@pytest.fixture
def exp_dir(tmp_path, synthetic_recording_path, reference_store):
    """Experiment folder with two readable fields (GCL1: chirp + MB, IPL2: MB only) and non-field files."""
    header_path = tmp_path / '20990101' / '1'
    pre = header_path / 'Pre'
    pre.mkdir(parents=True)
    shutil.copy(synthetic_recording_path('chirp'), pre / 'SMP_M1_LR_GCL1_chirp.h5')
    shutil.copy(synthetic_recording_path('MB'), pre / 'SMP_M1_LR_GCL1_MB.h5')
    shutil.copy(synthetic_recording_path('MB'), pre / 'SMP_M1_RR_IPL2_MB.h5')
    _touch(pre, 'SMP_M1_LR_od.h5', 'SMP_M1_LR_GCL1_hr.h5', 'SMP_M1_LR_outline3.h5', 'SMP_M1_LR_Vessels_0.h5',
           'SMP_M1_LR_GCL1_notes.txt', '.SMP_M1_LR_GCL9_chirp.h5')
    return str(header_path)


def _add(fake, only_new=False, suppress_errors=False, **kwargs):
    fake._add_entries(dict(EXP_KEY), only_new=only_new, verboselvl=0, suppress_errors=suppress_errors, **kwargs)


# ---------------------------------------------------------------- definition, keys, key_source

def _bound(**attrs):
    return type('TestField', (FieldTemplate,), attrs)()


@pytest.mark.parametrize('conds', [(), ('cond1',), ('cond1', 'cond3'), ('cond1', 'cond2', 'cond3')])
def test_definition_and_new_primary_keys_with_conditions(conds):
    table = _bound(**{f'incl_{c}': True for c in conds})
    definition = table.definition
    for c in ('cond1', 'cond2', 'cond3'):
        assert (f'{c}    :varchar(16)' in definition) == (c in conds)
    assert table.new_primary_keys == ['field', 'region', *conds]
    primary_part = definition.split('---')[0]
    assert all(c in primary_part for c in conds)


def test_new_primary_keys_without_region():
    table = _bound(incl_region=False, incl_cond2=True)
    assert table.new_primary_keys == ['field', 'cond2']
    assert 'region' not in table.definition


def test_key_source_is_experiment_times_raw_params():
    class Proj:
        def __init__(self, name):
            self.name = name

        def proj(self):
            return self

        def __mul__(self, other):
            return (self.name, other.name)

    fake = type('F', (), dict(key_source=_raw('key_source'), experiment_table=Proj('exp'),
                              raw_params_table=Proj('raw')))()
    assert fake.key_source == ('exp', 'raw')


def test_key_source_none_when_unbound():
    assert _bound().key_source is None


# ---------------------------------------------------------------- load_exp_file_info_df

def test_file_info_only_response_files_with_field(exp_dir):
    fake = _fake_field(header_path=exp_dir)
    _touch(os.path.join(exp_dir, 'Pre'), 'SMP_M1_LR_GCL3.h5')  # no stimulus: skipped with a warning
    with pytest.warns(UserWarning, match='does not contain a valid stimulus'):
        df = fake.load_exp_file_info_df(EXP_KEY)
    assert sorted(os.path.basename(f) for f in df['filepath']) == [
        'SMP_M1_LR_GCL1_MB.h5', 'SMP_M1_LR_GCL1_chirp.h5', 'SMP_M1_RR_IPL2_MB.h5']
    assert set(df['kind']) == {'response'}
    assert sorted(set(zip(df['field'], df['region']))) == [('GCL1', 'LR'), ('IPL2', 'RR')]


def test_file_info_kinds_and_without_field_filter(exp_dir):
    fake = _fake_field(header_path=exp_dir)
    df = fake.load_exp_file_info_df(EXP_KEY, filter_kind=None, with_field_only=False)
    kinds = dict(zip((os.path.basename(f) for f in df['filepath']), df['kind']))
    assert kinds['SMP_M1_LR_od.h5'] == 'od'
    assert kinds['SMP_M1_LR_GCL1_hr.h5'] == 'hr'
    assert kinds['SMP_M1_LR_outline3.h5'] == 'outline'
    assert kinds['SMP_M1_LR_Vessels_0.h5'] == 'structure'
    assert 'SMP_M1_LR_GCL1_notes.txt' not in kinds and '.SMP_M1_LR_GCL9_chirp.h5' not in kinds
    df_hr = fake.load_exp_file_info_df(EXP_KEY, filter_kind=['hr', 'od'], with_field_only=False)
    assert sorted(df_hr['kind']) == ['hr', 'od']


def test_file_info_sorted_by_mask_order(exp_dir):
    """Within a field the mask file (first mask alias: chirp) comes first; drug conditions after control."""
    _touch(os.path.join(exp_dir, 'Pre'), 'SMP_M1_LR_GCL1_chirp_drug.h5', 'SMP_M1_LR_GCL1_DN.h5')
    df = _fake_field(header_path=exp_dir).load_exp_file_info_df(EXP_KEY)
    names = [os.path.basename(f) for f in df[df['field'] == 'GCL1']['filepath']]
    assert names[0] == 'SMP_M1_LR_GCL1_chirp.h5'
    assert names.index('SMP_M1_LR_GCL1_chirp_drug.h5') > names.index('SMP_M1_LR_GCL1_chirp.h5')
    assert names.index('SMP_M1_LR_GCL1_MB.h5') < names.index('SMP_M1_LR_GCL1_DN.h5')
    assert list(df['mask_order']) == sorted(df['mask_order'])


def test_file_info_default_condition_for_files_without_condition(tmp_path):
    header_path = tmp_path / 'exp'
    _touch(header_path / 'Pre', 'SMP_M1_LR_GCL1_chirp_C1.h5', 'SMP_M1_LR_GCL1_MB.h5')
    fake = _fake_field(header_path=str(header_path), incl_cond1=True)
    df = fake.load_exp_file_info_df(EXP_KEY)
    assert dict(zip(df['stimulus'], df['cond1'])) == {'chirp': 'C1', 'MB': 'control'}


def test_file_info_default_condition_when_location_not_set(tmp_path):
    """UserInfo allows condX_loc = NULL: the column is missing and all files get the default condition."""
    header_path = tmp_path / 'exp'
    _touch(header_path / 'Pre', 'SMP_M1_LR_GCL1_chirp.h5', 'SMP_M1_LR_GCL1_MB.h5')
    user_row = {**USER_ROW, 'cond2_loc': None}
    df = _fake_field(header_path=str(header_path), user_row=user_row, incl_cond2=True).load_exp_file_info_df(EXP_KEY)
    assert len(df) == 2
    assert set(df['cond2']) == {'control'}


def test_file_info_incl_region_without_region_loc_raises(tmp_path):
    """incl_region with region_loc = NULL is a misconfiguration: no 'N/A' region for all files."""
    header_path = tmp_path / 'exp'
    _touch(header_path / 'Pre', 'SMP_M1_LR_GCL1_chirp.h5')
    user_row = {**USER_ROW, 'region_loc': None}
    with pytest.raises(ValueError, match='region_loc'):
        _fake_field(header_path=str(header_path), user_row=user_row).load_exp_file_info_df(EXP_KEY)


def test_file_info_lower_case_conds(tmp_path):
    _touch(tmp_path / 'exp' / 'Pre', 'SMP_M1_LR_GCL1_chirp_C1.h5', 'SMP_M1_LR_GCL1_MB_c1.h5')
    fake = _fake_field(header_path=str(tmp_path / 'exp'), incl_cond1=True, lower_case_conds=True)
    assert set(fake.load_exp_file_info_df(EXP_KEY)['cond1']) == {'c1'}
    fake.lower_case_conds = False
    assert set(fake.load_exp_file_info_df(EXP_KEY)['cond1']) == {'c1', 'C1'}


@pytest.mark.parametrize('from_raw_data', [True, False])
def test_file_info_raw_vs_pre_folder(tmp_path, from_raw_data):
    """Raw .smp files have no 'SMP_' prefix: the locations are shifted by one."""
    header_path = tmp_path / 'exp'
    _touch(header_path / 'Pre', 'SMP_M1_LR_GCL1_chirp.h5')
    _touch(header_path / 'Raw', 'M1_RR_GCL2_MB.smp', 'M1_RR_GCL2_MB.smh')
    fake = _fake_field(header_path=str(header_path), from_raw_data=from_raw_data)
    df = fake.load_exp_file_info_df(EXP_KEY)  # from_raw_data read from the raw params table
    expected = ('GCL2', 'RR', 'MB', 'smp') if from_raw_data else ('GCL1', 'LR', 'chirp', 'h5')
    assert len(df) == 1
    row = df.iloc[0]
    assert (row['field'], row['region'], row['stimulus'], row['filepath'].rsplit('.', 1)[1]) == expected
    df_override = fake.load_exp_file_info_df(EXP_KEY, from_raw_data=not from_raw_data)
    assert df_override.iloc[0]['field'] != row['field']


def test_file_info_missing_data_folder_warns(tmp_path):
    fake = _fake_field(header_path=str(tmp_path))
    with pytest.warns(UserWarning, match='Data folder Pre not found'):
        df = fake.load_exp_file_info_df(EXP_KEY)
    assert len(df) == 0


def test_file_info_empty_data_folder(tmp_path):
    (tmp_path / 'Pre').mkdir()
    assert len(_fake_field(header_path=str(tmp_path)).load_exp_file_info_df(EXP_KEY)) == 0


def test_file_info_windows_style_header_path(exp_dir):
    """Header paths from os.walk on Windows contain backslashes; the data folder is joined with os.path.join."""
    fake = _fake_field(header_path=exp_dir.replace('/', os.sep))
    assert len(fake.load_exp_file_info_df(EXP_KEY)) == 3


# ---------------------------------------------------------------- _add_entries / _add_entry / complete_keys

def test_add_entries_end_to_end(exp_dir, reference_store):
    fake = _fake_field(header_path=exp_dir)
    _add(fake)
    rows = sorted(fake.rows, key=lambda r: r['field'])
    assert [(r['field'], r['region']) for r in rows] == [('GCL1', 'LR'), ('IPL2', 'RR')]
    gcl1 = rows[0]
    assert gcl1['field_data_file'] == '20990101/1/Pre/SMP_M1_LR_GCL1_chirp.h5'  # mask file, relative and posix
    assert rows[1]['field_data_file'] == '20990101/1/Pre/SMP_M1_RR_IPL2_MB.h5'
    assert gcl1['scan_type'] == 'xy'
    assert (gcl1['nxpix'], gcl1['nypix'], gcl1['nzpix']) == (8, 8, 0)
    assert (gcl1['absx'], gcl1['absy'], gcl1['absz'], gcl1['z_step_um']) == (123, 245, 9, 1)
    assert gcl1['npixartifact'] == 3  # setup 3 constant
    assert gcl1['pixel_size_um'] == pytest.approx(71.5 / 8)
    for k in ('absx', 'absy', 'absz', 'nxpix', 'nypix', 'nzpix', 'npixartifact', 'pixel_size_um', 'z_step_um'):
        assert np.ndim(gcl1[k]) == 0, k  # scalars, not 1-element arrays
    assert {k: v for k, v in gcl1.items() if k in EXP_KEY} == EXP_KEY
    assert sorted(r['region'] for r in fake.region_table.rows) == ['LR', 'RR']
    avgs = [r for r in fake.StackAverages.rows if r['field'] == 'GCL1']
    assert sorted(r['ch_name'] for r in avgs) == ['wDataCh0', 'wDataCh1', 'wDataCh2']
    assert all(r['ch_average'].shape == (8, 8) and r['ch_average'].dtype == np.float32 for r in avgs)


def test_add_entries_falls_back_to_next_readable_file(exp_dir):
    """An unreadable mask file (chirp) of a field: the next file by mask order (MB) defines the field."""
    with open(os.path.join(exp_dir, 'Pre', 'SMP_M1_LR_GCL1_chirp.h5'), 'wb') as f:
        f.write(b'corrupt')
    fake = _fake_field(header_path=exp_dir)
    with pytest.warns(UserWarning, match='Trying .*SMP_M1_LR_GCL1_MB.h5 instead'):
        _add(fake)
    gcl1 = [r for r in fake.rows if r['field'] == 'GCL1'][0]
    assert gcl1['field_data_file'].endswith('SMP_M1_LR_GCL1_MB.h5')
    assert len(fake.rows) == 2


def test_add_entries_only_new_skips_existing_field(exp_dir):
    existing = dict(EXP_KEY, field='GCL1', region='LR', field_data_file='old')
    fake = _fake_field(header_path=exp_dir, rows=[existing])
    _add(fake, only_new=True)
    assert sorted(r['field'] for r in fake.rows) == ['GCL1', 'IPL2']
    assert [r['field_data_file'] for r in fake.rows if r['field'] == 'GCL1'] == ['old']


def test_add_entries_same_field_name_in_two_regions_are_two_fields(exp_dir, synthetic_recording_path):
    shutil.copy(synthetic_recording_path('MB'), os.path.join(exp_dir, 'Pre', 'SMP_M1_RR_GCL1_MB.h5'))
    fake = _fake_field(header_path=exp_dir)
    _add(fake)
    assert sorted((r['field'], r['region']) for r in fake.rows) == [('GCL1', 'LR'), ('GCL1', 'RR'), ('IPL2', 'RR')]


def test_add_entries_conditions_make_separate_fields(exp_dir, synthetic_recording_path):
    shutil.copy(synthetic_recording_path('chirp'), os.path.join(exp_dir, 'Pre', 'SMP_M1_LR_GCL1_chirp_drug.h5'))
    fake = _fake_field(header_path=exp_dir, incl_cond1=True)
    _add(fake)
    gcl1 = sorted((r['cond1'], os.path.basename(r['field_data_file'])) for r in fake.rows if r['field'] == 'GCL1')
    assert gcl1 == [('control', 'SMP_M1_LR_GCL1_chirp.h5'), ('drug', 'SMP_M1_LR_GCL1_chirp_drug.h5')]


def test_add_entries_restr_headers(exp_dir, capsys):
    fake = _fake_field(header_path=exp_dir)
    _add(fake, restr_headers=['/somewhere/else'])
    assert fake.rows == []
    fake._add_entries(dict(EXP_KEY), only_new=False, verboselvl=2, suppress_errors=False,
                      restr_headers=['/somewhere/else'])
    assert 'because of restriction' in capsys.readouterr().out
    _add(fake, restr_headers=[exp_dir])
    assert len(fake.rows) == 2


def test_add_entries_no_files_inserts_nothing(tmp_path, capsys):
    (tmp_path / 'Pre').mkdir()
    fake = _fake_field(header_path=str(tmp_path))
    fake._add_entries(dict(EXP_KEY), only_new=False, verboselvl=1, suppress_errors=False)
    assert fake.rows == [] and fake.region_table.rows == []
    assert 'no files found' in capsys.readouterr().out


def test_add_entries_errors_raise_or_are_suppressed(exp_dir, capsys):
    def fail(**kwargs):
        raise ValueError('synthetic failure')

    fake = _fake_field(header_path=exp_dir, complete_keys=lambda base_key, rec: fail())
    with pytest.raises(ValueError, match='synthetic failure'):
        _add(fake)
    _add(fake, suppress_errors=True)
    out = capsys.readouterr().out
    assert out.count('Suppressed Error: synthetic failure') == 2  # both fields tried
    assert fake.rows == []


def test_add_entries_verbose_output(exp_dir, capsys):
    fake = _fake_field(header_path=exp_dir)
    fake._add_entries(dict(EXP_KEY), only_new=False, verboselvl=6, suppress_errors=False)
    out = capsys.readouterr().out
    assert 'Found 3 files in 2 fields' in out
    assert 'Add field with files' in out
    assert len(fake.rows) == 2


def test_add_entry_uses_setup_tables(exp_dir):
    """Bound ExperimentStimulator / ExperimentImagingSetup override the setupid constants."""
    class Stim:
        def __call__(self):
            return self

        def get_stimulator_delay_s(self, key):
            return 0.01

    class Imaging(Stim):
        def get_recording_params(self, key):
            return dict(scan_width_um=100., npixartifact=5)

    fake = _fake_field(header_path=exp_dir, experiment_stimulator_table=Stim(),
                       experiment_imaging_setup_table=Imaging())
    _add(fake)
    gcl1 = [r for r in fake.rows if r['field'] == 'GCL1'][0]
    assert gcl1['npixartifact'] == 5
    assert gcl1['pixel_size_um'] == pytest.approx(100. / 8)


class FakeRec:
    def __init__(self, scan_type, filepath):
        self.filepath = filepath
        self.scan_type = scan_type
        self.pos_x_um, self.pos_y_um, self.pos_z_um = np.float32(1.5), np.float32(-2.), np.float32(30.)
        self.pix_n_artifact = 2
        self.pix_nx = 32
        self.pix_ny = 16 if scan_type == 'xy' else 0
        self.pix_nz = 0 if scan_type == 'xy' else 20
        self.pix_n_line_offset, self.pix_n_retrace = 3, 12
        self.pix_dx_um = np.float64(0.5)
        self.pix_dz_um = np.float32(2.)
        shape = (self.pix_nx, self.pix_ny or self.pix_nz, 5)
        data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape).astype(float)
        data[0, 0, :2] = np.nan
        self.ch_stacks = dict(wDataCh0=data, wDataCh1=2 * data)


@pytest.mark.parametrize('scan_type', ['xy', 'xz'])
def test_complete_keys_xy_and_xz(reference_store, scan_type):
    rec = FakeRec(scan_type, str(reference_store / 'a' / 'b.h5'))
    base_key = dict(EXP_KEY, field='GCL1', region='LR')
    fake = _fake_field()
    entry, avgs = fake.complete_keys(base_key=base_key, rec=rec)
    assert base_key == dict(EXP_KEY, field='GCL1', region='LR')  # not modified
    assert entry['field_data_file'] == 'a/b.h5'
    assert entry['scan_type'] == scan_type
    assert (entry['nxpix'], entry['nypix'], entry['nzpix']) == ((32, 16, 0) if scan_type == 'xy' else (32, 0, 20))
    assert (entry['nxpix_offset'], entry['nxpix_retrace'], entry['npixartifact']) == (3, 12, 2)
    assert (entry['absx'], entry['absy'], entry['absz']) == (1.5, -2., 30.)
    assert (entry['pixel_size_um'], entry['z_step_um']) == (0.5, 2.)
    assert [a['ch_name'] for a in avgs] == ['wDataCh0', 'wDataCh1']
    expected = np.nanmedian(rec.ch_stacks['wDataCh0'], axis=2)
    np.testing.assert_allclose(avgs[0]['ch_average'], expected)
    assert avgs[0]['ch_average'].shape == (32, 16 if scan_type == 'xy' else 20)
    assert avgs[0]['ch_average'].dtype == np.float32
    assert np.isfinite(avgs[0]['ch_average']).all()  # NaN frames ignored
    assert all(a['field'] == 'GCL1' for a in avgs)


def test_complete_keys_path_outside_store_raises(reference_store, tmp_path_factory):
    rec = FakeRec('xy', str(tmp_path_factory.mktemp('elsewhere') / 'b.h5'))
    with pytest.raises(ValueError, match='outside DataJoint store'):
        _fake_field().complete_keys(base_key=dict(EXP_KEY), rec=rec)


# ---------------------------------------------------------------- _load_first_file_wo_error with user input

class _Rec:
    def __init__(self, filepath, **kwargs):
        if 'corrupt' in filepath:
            raise OSError('bad file')
        self.filepath = filepath
        self.kwargs = kwargs


def _load(filepaths, **kwargs):
    return _raw('_load_first_file_wo_error').__func__(filepaths=filepaths, setupid=3, date='d', **kwargs)


def test_load_first_file_forwards_setup_kwargs(monkeypatch):
    monkeypatch.setattr(field_module, 'ScanMRecording', _Rec)
    rec = _load(['a.h5'], stimulator_delay=0.1, npixartifact=4)
    assert rec.kwargs == dict(setup_id=3, date='d', stimulator_delay=0.1, npixartifact=4)


def test_load_first_file_order_is_kept(monkeypatch):
    monkeypatch.setattr(field_module, 'ScanMRecording', _Rec)
    with pytest.warns(UserWarning) as record:
        rec = _load(['corrupt1.h5', 'corrupt2.h5', 'c.h5', 'd.h5'])
    assert rec.filepath == 'c.h5'
    assert len(record) == 2


def test_load_first_file_empty_list_raises(monkeypatch):
    monkeypatch.setattr(field_module, 'ScanMRecording', _Rec)
    with pytest.raises(NoReadableFileError):
        _load([])


@pytest.mark.parametrize('answer', ['y', 'n'])
def test_load_first_file_user_input(monkeypatch, answer):
    monkeypatch.setattr(field_module, 'ScanMRecording', _Rec)
    prompts = []
    monkeypatch.setattr('builtins.input', lambda prompt: prompts.append(prompt) or answer)
    if answer == 'y':
        assert _load(['corrupt.h5', 'b.h5'], allow_user_input=True).filepath == 'b.h5'
    else:
        with pytest.raises(OSError, match='bad file') as e:
            _load(['corrupt.h5', 'b.h5'], allow_user_input=True)
        assert not isinstance(e.value, NoReadableFileError)
    assert len(prompts) == 1 and 'Try b.h5 instead?' in prompts[0]


def test_load_first_file_user_input_not_asked_for_last_file(monkeypatch):
    monkeypatch.setattr(field_module, 'ScanMRecording', _Rec)
    monkeypatch.setattr('builtins.input', lambda prompt: pytest.fail('asked'))
    with pytest.raises(NoReadableFileError):
        _load(['corrupt.h5'], allow_user_input=True)


# ---------------------------------------------------------------- make / rescan_filesystem

def _recording_calls(fake):
    calls = []
    fake._add_entries = lambda key, **kw: calls.append((key, kw))
    return calls


def test_make_adds_all_fields_without_user_input():
    fake = _fake_field()
    calls = _recording_calls(fake)
    fake.make(dict(EXP_KEY), verboselvl=3)
    assert calls == [(EXP_KEY, dict(only_new=False, verboselvl=3, suppress_errors=False, restr_headers=None,
                                    allow_user_input=False))]


def test_rescan_filesystem_iterates_restricted_key_source():
    keys = [dict(EXP_KEY, exp_num=1), dict(EXP_KEY, exp_num=2)]
    fake = _fake_field()
    fake.key_source = FilterRel(rows=keys)
    calls = _recording_calls(fake)
    fake.rescan_filesystem(restrictions=dict(exp_num=2), suppress_errors=True, restr_headers=['h'])
    assert [c[0]['exp_num'] for c in calls] == [2]
    assert calls[0][1]['only_new'] and calls[0][1]['suppress_errors'] and calls[0][1]['restr_headers'] == ['h']
    calls.clear()
    fake.rescan_filesystem()
    assert [c[0]['exp_num'] for c in calls] == [1, 2]


def test_rescan_filesystem_forwards_allow_user_input():
    fake = _fake_field()
    fake.key_source = FilterRel(rows=[dict(EXP_KEY)])
    calls = _recording_calls(fake)
    fake.rescan_filesystem(allow_user_input=True)
    assert calls[0][1].get('allow_user_input') is True


def test_rescan_filesystem_does_not_prompt_by_default():
    """Default False: non-interactive scripts must not hit input() (EOFError) on a corrupt file."""
    fake = _fake_field()
    fake.key_source = FilterRel(rows=[dict(EXP_KEY)])
    calls = _recording_calls(fake)
    fake.rescan_filesystem()
    assert calls[0][1].get('allow_user_input') is False
