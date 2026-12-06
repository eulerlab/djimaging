"""PresentationTemplate without a database: definition variants, file selection, building the entries from a
(synthetic) ScanMRecording, make/_add_entries with fakes, check_triggers and the plots.

The gate itself (`check_listed_for_presentation`) and the listing rule are tested in test_listed_gate.py and
tests/utils/test_stimulus_listing.py; compute_triggers_with_retry in tests/utils/test_scanm_recording.py.
"""
import copy
import warnings

import datajoint as dj
import matplotlib
import numpy as np
import pandas as pd
import pytest

from djimaging.tables import core
from djimaging.tables.core import presentation as presentation_module
from djimaging.tables.core.presentation import compute_triggers_with_retry
from djimaging.utils.scanm.recording import ScanMRecording
from tests.fixtures.synthetic_scanm import STIMULATOR_DELAY_MS
from tests.tables._fake_dj import FakeRel, FilterRel, InsertRecorder

matplotlib.use('Agg')

DATE = '2099-01-01'
FIELD_KEY = dict(experimenter='Tester', date=DATE, exp_num=1, raw_id=1, field='GCL0')


# ---------------------------------------------------------------- fakes

def _field_flags(incl_region=True, incl_cond1=False, incl_cond2=False, incl_cond3=False):
    return type('FieldFlags', (), dict(incl_region=incl_region, incl_cond1=incl_cond1, incl_cond2=incl_cond2,
                                       incl_cond3=incl_cond3))


class FakeField:
    """Field table: class flags, `load_exp_file_info_df` returning a fixed DataFrame, and `pixel_size_um`."""

    def __init__(self, rows, incl_region=True, incl_cond1=False, incl_cond2=False, incl_cond3=False,
                 pixel_size_um=14., npixartifact=1, scan_type='xy'):
        self.rows = rows
        self.incl_region, self.incl_cond1, self.incl_cond2, self.incl_cond3 = (
            incl_region, incl_cond1, incl_cond2, incl_cond3)
        self.pixel_size_um = pixel_size_um
        self.npixartifact = npixartifact
        self.scan_type = scan_type
        self.calls = []

    @property
    def new_primary_keys(self):
        return ['field'] + (['region'] if self.incl_region else []) + [
            c for c in ['cond1', 'cond2', 'cond3'] if getattr(self, f'incl_{c}')]

    def __call__(self):
        return self

    def __and__(self, key):
        return FakeRel(dict(pixel_size_um=self.pixel_size_um, npixartifact=self.npixartifact,
                            scan_type=self.scan_type))

    def load_exp_file_info_df(self, key, filter_kind='response'):
        self.calls.append((dict(key), filter_kind))
        if self.rows is None:  # data folder not found: Field returns an empty DataFrame without columns
            return pd.DataFrame()
        df = pd.DataFrame(self.rows)
        return df[df['kind'] == filter_kind] if len(df) > 0 else df


def _stimulus_table(**stims):
    rows = []
    for stim_name, attrs in stims.items():
        rows.append(dict(dict(stim_name=stim_name, alias=stim_name.lower(), isrepeated=False, ntrigger_rep=10,
                              stim_dict=None), **attrs))
    return FilterRel(rows=rows, primary_key=['stim_name'])


class _Experiment:
    def __init__(self, setupid=1):
        self.ExpInfo = FakeRel(dict(setupid=setupid))

    def __call__(self):
        return self


def _raw(name):
    for klass in core.PresentationTemplate.__mro__:
        if name in vars(klass):
            return vars(klass)[name]
    raise AttributeError(name)


_METHODS = ['definition', 'new_primary_keys', 'key_source', 'load_field_stim_file_info_df', 'make',
            'rescan_filesystem', '_add_entries', '_add_entry', '_complete_keys', 'check_triggers', 'plot1',
            'plot1_triggers', 'recording_setup_kwargs']


class _PresentationBase(InsertRecorder):
    """Borrows the template's methods; `self & key` selects inserted rows; part tables record inserts."""
    _filepath_store = 'reference'
    incl_region = True
    incl_cond1 = True
    incl_cond2 = False
    incl_cond3 = False
    experiment_stimulator_table = None
    experiment_imaging_setup_table = None

    def __and__(self, key):
        return FilterRel(rows=[r for r in self.inserted if all(r.get(k) == v for k, v in key.items())])


FakePresentation = type('FakePresentation', (_PresentationBase,), {name: _raw(name) for name in _METHODS})


def make_presentation(field_rows, stims=None, field_kwargs=None, raw_params=None, **attrs):
    pres = FakePresentation()
    pres.field_table = FakeField(field_rows, **(field_kwargs or {}))
    pres.stimulus_table = _stimulus_table(**(stims or dict(chirp={})))
    pres.raw_params_table = FakeRel(dict(dict(from_raw_data=False, trigger_precision='line',
                                              compute_from_stack=False), **(raw_params or {})))
    pres.experiment_table = _Experiment()
    pres.ScanInfo = FilterRel()
    pres.StackAverages = FilterRel()
    for k, v in attrs.items():
        setattr(pres, k, v)
    return pres


def _file(stimulus, region='LR', field='GCL0', kind='response', **kwargs):
    return dict(dict(field=field, region=region, stimulus=stimulus, kind=kind,
                     filepath=f'Pre/SMP_M1_{region}_{field}_{stimulus}.h5'), **kwargs)


# ---------------------------------------------------------------- definition / primary keys

@pytest.mark.parametrize('field_flags, expected', [
    (dict(), ['stim_name', 'cond1']),
    (dict(incl_region=False), ['stim_name', 'region', 'cond1']),
    (dict(incl_cond1=True), ['stim_name']),
])
def test_new_primary_keys_only_adds_keys_not_in_field(field_flags, expected):
    pres = make_presentation([], field_kwargs=field_flags)
    assert pres.new_primary_keys == expected


def test_new_primary_keys_and_definition_with_all_conditions():
    pres = make_presentation([], field_kwargs=dict(incl_region=False))
    pres.incl_cond2 = pres.incl_cond3 = True
    assert pres.new_primary_keys == ['stim_name', 'region', 'cond1', 'cond2', 'cond3']
    primary = pres.definition.split('---')[0]
    for col in ['region', 'cond1', 'cond2', 'cond3']:
        assert f'    {col} ' in primary


def test_definition_has_no_duplicate_condition_columns():
    """A condition already in the field's primary key is inherited, not redeclared."""
    pres = make_presentation([], field_kwargs=dict(incl_region=True, incl_cond1=True))
    pres.incl_cond2 = True
    primary = pres.definition.split('---')[0]
    assert 'region' not in primary and 'cond1' not in primary
    assert 'cond2' in primary


def test_definition_uses_filepath_store():
    pres = make_presentation([])
    pres._filepath_store = 'otherstore'
    assert 'pres_data_file :<filepath@otherstore>' in pres.definition


def test_definition_of_template_subclass():
    table = type('TestPresentation', (core.PresentationTemplate,), dict(field_table=_field_flags(incl_region=False)))
    definition = table().definition
    assert 'region   :varchar(16)' in definition and 'cond1    :varchar(16)' in definition
    assert 'cond2' not in definition


def test_key_source_joins_projections():
    class Rel:
        def __init__(self, name):
            self.name = name

        def proj(self):
            return self

        def __mul__(self, other):
            return Rel(f'{self.name}*{other.name}')

    pres = make_presentation([], field_table=Rel('field'), stimulus_table=Rel('stim'), raw_params_table=Rel('raw'))
    assert pres.key_source.name == 'field*stim*raw'


def test_key_source_is_none_when_tables_unbound():
    pres = make_presentation([], field_table=None)
    assert pres.key_source is None


# ---------------------------------------------------------------- load_field_stim_file_info_df

def test_file_info_df_filters_by_field_keys_and_listing():
    rows = [_file('chirp'), _file('chirp', region='RR'), _file('chirp', field='GCL1'), _file('noise'),
            _file('chirp', kind='hr')]
    pres = make_presentation(rows)
    key = dict(FIELD_KEY, region='LR', stim_name='chirp')
    df = pres.load_field_stim_file_info_df(key)
    assert list(df['filepath']) == ['Pre/SMP_M1_LR_GCL0_chirp.h5']
    assert pres.field_table.calls == [(key, 'response')]
    assert list(df['stim_name']) == ['chirp']
    assert list(df['cond1']) == ['control']  # default for a condition only in the presentation key


def test_file_info_df_alias_matches_case_insensitive_and_several_files():
    rows = [_file('Chirp'), _file('gchirp'), _file('chirp_v2'), _file('xchirp')]
    pres = make_presentation(rows, stims=dict(chirp=dict(alias='chirp_gchirp')))
    df = pres.load_field_stim_file_info_df(dict(FIELD_KEY, region='LR', stim_name='chirp'))
    assert sorted(df['stimulus']) == ['Chirp', 'gchirp']


def test_file_info_df_keeps_given_conditions_and_fills_missing():
    rows = [_file('chirp', cond1='drug'), _file('chirp', cond1=np.nan)]
    pres = make_presentation(rows)
    df = pres.load_field_stim_file_info_df(dict(FIELD_KEY, region='LR', stim_name='chirp'))
    assert list(df['cond1']) == ['drug', 'control']


def test_file_info_df_defaults_for_region_and_all_conditions():
    rows = [_file('chirp', region=np.nan, cond2='wash'), _file('chirp', region='RR')]
    pres = make_presentation(rows, field_kwargs=dict(incl_region=False))
    pres.incl_cond2 = pres.incl_cond3 = True
    df = pres.load_field_stim_file_info_df(dict(FIELD_KEY, stim_name='chirp'))
    assert list(df['region']) == ['N/A', 'RR']
    assert list(df['cond1']) == ['control', 'control']
    assert list(df['cond2']) == ['wash', 'control']
    assert list(df['cond3']) == ['control', 'control']


def test_file_info_df_region_column_added_when_missing():
    rows = [dict(field='GCL0', stimulus='chirp', kind='response', filepath='Pre/a_chirp.h5')]
    pres = make_presentation(rows, field_kwargs=dict(incl_region=False))
    df = pres.load_field_stim_file_info_df(dict(FIELD_KEY, stim_name='chirp'))
    assert list(df['region']) == ['N/A']


def test_file_info_df_no_listed_file_gives_empty_df_with_key_columns():
    pres = make_presentation([_file('noise')])
    df = pres.load_field_stim_file_info_df(dict(FIELD_KEY, region='LR', stim_name='chirp'))
    assert len(df) == 0
    assert {'stim_name', 'cond1'} <= set(df.columns)


@pytest.mark.xfail(strict=True, reason="BUG: missing data folder (Field returns a DataFrame without columns) "
                                       "crashes with KeyError 'field' instead of finding no files")
def test_file_info_df_missing_data_folder_gives_no_files():
    pres = make_presentation(None)
    df = pres.load_field_stim_file_info_df(dict(FIELD_KEY, region='LR', stim_name='chirp'))
    assert len(df) == 0


@pytest.mark.xfail(strict=True, reason="BUG: missing data folder crashes _add_entries (KeyError), also with "
                                       "suppress_errors=True in rescan_filesystem")
def test_add_entries_missing_data_folder_adds_nothing():
    pres = make_presentation(None)
    pres._add_entries(dict(FIELD_KEY, region='LR', stim_name='chirp'), only_new=True, verboselvl=0,
                      suppress_errors=True)
    assert pres.inserted == []


# ---------------------------------------------------------------- _add_entries / make / rescan_filesystem

def _record_add_entry(pres):
    calls = []
    pres._add_entry = lambda pres_key, filepath, verboselvl=0: calls.append((pres_key, filepath))
    return calls


def test_add_entries_one_presentation_per_condition():
    rows = [_file('chirp', cond1='control'), _file('chirp', cond1='drug'), _file('noise')]
    pres = make_presentation(rows)
    calls = _record_add_entry(pres)
    key = dict(FIELD_KEY, region='LR', stim_name='chirp')
    pres.make(key)
    filepath = 'Pre/SMP_M1_LR_GCL0_chirp.h5'
    assert [(k['cond1'], f) for k, f in calls] == [('control', filepath), ('drug', filepath)]
    for pres_key, _ in calls:
        assert set(pres_key) == set(key) | {'cond1'}
        assert {k: pres_key[k] for k in key} == key


def test_add_entries_single_new_key():
    """With the condition in the field key, stim_name is the only new key: grouping by a one-element list."""
    rows = [_file('chirp', cond1='control')]
    pres = make_presentation(rows, field_kwargs=dict(incl_cond1=True))
    calls = _record_add_entry(pres)
    key = dict(FIELD_KEY, region='LR', cond1='control', stim_name='chirp')
    pres.make(key)
    assert calls == [(key, 'Pre/SMP_M1_LR_GCL0_chirp.h5')]


def test_add_entries_duplicate_files_raise():
    rows = [_file('chirp'), _file('gchirp')]
    pres = make_presentation(rows, stims=dict(chirp=dict(alias='chirp_gchirp')))
    _record_add_entry(pres)
    with pytest.raises(ValueError, match='multiple files'):
        pres.make(dict(FIELD_KEY, region='LR', stim_name='chirp'))


def test_add_entries_no_files_adds_nothing():
    pres = make_presentation([_file('noise')])
    calls = _record_add_entry(pres)
    pres.make(dict(FIELD_KEY, region='LR', stim_name='chirp'))
    assert calls == []


def test_add_entries_only_new_skips_existing(capsys):
    rows = [_file('chirp', cond1='control'), _file('chirp', cond1='drug')]
    pres = make_presentation(rows)
    pres.inserted.append(dict(FIELD_KEY, region='LR', stim_name='chirp', cond1='control'))
    calls = _record_add_entry(pres)
    pres._add_entries(dict(FIELD_KEY, region='LR', stim_name='chirp'), only_new=True, verboselvl=2,
                      suppress_errors=False)
    assert [k['cond1'] for k, _ in calls] == ['drug']
    assert 'Skipping presentation' in capsys.readouterr().out


def test_add_entries_gate_rejects_unlisted_file(monkeypatch):
    """The last check before inserting uses the listing rule again (here forced to disagree with the filter)."""
    pres = make_presentation([_file('chirp')])
    calls = _record_add_entry(pres)
    monkeypatch.setattr(presentation_module, 'is_listed_for',
                        lambda stim, stim_name, alias, kind='response': False)
    pres.load_field_stim_file_info_df = lambda key: pd.DataFrame([dict(
        _file('chirp'), stim_name='chirp', cond1='control')])
    with pytest.raises(ValueError, match='not listed'):
        pres.make(dict(FIELD_KEY, region='LR', stim_name='chirp'))
    assert calls == []


def test_add_entries_suppress_errors(capsys):
    pres = make_presentation([_file('chirp')])

    def fail(pres_key, filepath, verboselvl=0):
        raise RuntimeError('broken file')

    pres._add_entry = fail
    key = dict(FIELD_KEY, region='LR', stim_name='chirp')
    pres._add_entries(key, only_new=False, verboselvl=0, suppress_errors=True)
    assert 'Suppressed Error: broken file' in capsys.readouterr().out
    with pytest.raises(RuntimeError, match='broken file'):
        pres._add_entries(key, only_new=False, verboselvl=0, suppress_errors=False)


def test_add_entries_verbose_output(capsys):
    pres = make_presentation([_file('chirp')])
    _record_add_entry(pres)
    pres._add_entries(dict(FIELD_KEY, region='LR', stim_name='chirp'), only_new=False, verboselvl=4,
                      suppress_errors=False)
    out = capsys.readouterr().out
    assert 'Processing key' in out and 'Found 1 files' in out and 'Adding presentation' in out
    assert 'SMP_M1_LR_GCL0_chirp.h5' in out


def test_rescan_filesystem_uses_key_source_and_only_new():
    keys = [dict(FIELD_KEY, region='LR', stim_name='chirp'), dict(FIELD_KEY, region='LR', stim_name='noise')]
    pres = make_presentation([])
    pres.__class__ = type('P', (FakePresentation,), dict(key_source=FilterRel(rows=keys)))
    calls = []
    pres._add_entries = lambda key, only_new, verboselvl, suppress_errors: calls.append(
        (key, only_new, suppress_errors))
    pres.rescan_filesystem()
    assert calls == [(keys[0], True, False), (keys[1], True, False)]
    calls.clear()
    pres.rescan_filesystem(dict(stim_name='noise'), suppress_errors=True)
    assert calls == [(keys[1], True, True)]


# ---------------------------------------------------------------- _add_entry / _complete_keys with a synthetic recording

@pytest.fixture
def reference_store(tutorial_data_dir):
    saved = copy.deepcopy(dj.config.stores)
    dj.config.stores['reference'] = dict(protocol='file', location=str(tutorial_data_dir))
    yield tutorial_data_dir
    dj.config.stores = saved


@pytest.fixture
def chirp_file(synthetic_recording_path, reference_store):
    return str(synthetic_recording_path('chirp'))


def _pres_key(**kwargs):
    return dict(FIELD_KEY, region='LR', stim_name='chirp', cond1='control', **kwargs)


def test_add_entry_inserts_presentation_scaninfo_and_averages(chirp_file):
    pres = make_presentation([], stims=dict(chirp=dict(isrepeated=True, ntrigger_rep=2)))
    key = _pres_key()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        pres._add_entry(key, chirp_file)

    assert len(pres.inserted) == 1
    entry = pres.inserted[0]
    assert {k: entry[k] for k in key} == key
    assert entry['pres_data_file'] == '20990101/1/Pre/SYN_SUBJECT_REGION_FIELD0_chirp_TEST.h5'
    assert entry['triggertimes'].dtype == np.float32 and entry['triggertimes'].size == 10
    assert entry['trigger_valid'] == 1 and isinstance(entry['trigger_valid'], int)
    assert (entry['absx'], entry['absy'], entry['absz']) == (123, 245, 9)
    assert entry['scan_type'] == 'xy'
    assert (entry['nxpix'], entry['nypix'], entry['nzpix'], entry['nframes']) == (8, 8, 0, 900)
    assert entry['npixartifact'] == 1  # setup 1
    assert entry['pixel_size_um'] == pytest.approx(112. / 8)
    assert entry['z_step_um'] == pytest.approx(1.)

    scaninfo, = pres.ScanInfo.inserted
    assert {k: scaninfo[k] for k in key} == key
    assert scaninfo['scan_period'] == pytest.approx(0.128)
    assert scaninfo['scan_frequency'] == pytest.approx(1 / 0.128)
    assert scaninfo['zoom'] == 1 and scaninfo['angle_deg'] == 0
    assert scaninfo['scan_params_dict'] == {}

    avgs = pres.StackAverages.inserted
    assert [a['ch_name'] for a in avgs] == ['wDataCh0', 'wDataCh1', 'wDataCh2']
    rec = ScanMRecording(chirp_file)
    for avg in avgs:
        assert {k: avg[k] for k in key} == key
        assert avg['ch_average'].dtype == np.float32 and avg['ch_average'].shape == (8, 8)
        np.testing.assert_allclose(avg['ch_average'], np.median(rec.ch_stacks[avg['ch_name']], axis=2), rtol=1e-6)


def test_add_entry_keys_are_stable(chirp_file):
    """Building the entries does not change the key passed in, and two runs give the same entries."""
    key = _pres_key()
    key_copy = dict(key)
    entries = []
    for _ in range(2):
        pres = make_presentation([], stims=dict(chirp=dict(isrepeated=True, ntrigger_rep=2)))
        pres._add_entry(key, chirp_file)
        entries.append(pres.inserted[0])
    assert key == key_copy
    assert entries[0].keys() == entries[1].keys()
    np.testing.assert_array_equal(entries[0]['triggertimes'], entries[1]['triggertimes'])


def test_add_entry_warns_on_invalid_triggers_and_pixel_size(chirp_file):
    pres = make_presentation([], stims=dict(chirp=dict(isrepeated=True, ntrigger_rep=3)),
                             field_kwargs=dict(pixel_size_um=7.))
    with pytest.warns(UserWarning) as record:
        pres._add_entry(_pres_key(), chirp_file)
    messages = ' '.join(str(w.message) for w in record)
    assert 'pixel_size_um' in messages
    assert 'Found 10 triggers, expected 3 (per rep)' in messages
    assert pres.inserted[0]['trigger_valid'] == 0


def test_add_entry_from_triggers_in_file_has_no_stimulator_delay(chirp_file):
    """With precomputed triggers (not from raw data / stack), the trigger times of the file are taken as they are."""
    pres = make_presentation([], stims=dict(chirp=dict(isrepeated=True, ntrigger_rep=2)))
    pres._add_entry(_pres_key(), chirp_file)
    np.testing.assert_allclose(pres.inserted[0]['triggertimes'], ScanMRecording(chirp_file).trigger_times, rtol=1e-6)


@pytest.mark.parametrize('isrepeated, ntrigger_rep, stim_dict, expected_min', [
    (True, 2, None, 4),
    (False, 10, None, 8),
    (False, 10, dict(ntrigger_versions=[10, 5]), 4),
    (False, 10, dict(ntrigger_versions=[]), 8),
])
def test_add_entry_computes_triggers_from_stack(chirp_file, monkeypatch, isrepeated, ntrigger_rep, stim_dict,
                                                expected_min):
    calls = []
    orig = presentation_module.compute_triggers_with_retry

    def spy(rec, min_expected_triggers, verboselvl=0):
        calls.append(min_expected_triggers)
        orig(rec, min_expected_triggers=min_expected_triggers, verboselvl=verboselvl)

    monkeypatch.setattr(presentation_module, 'compute_triggers_with_retry', spy)
    pres = make_presentation([], stims=dict(chirp=dict(isrepeated=isrepeated, ntrigger_rep=ntrigger_rep,
                                                       stim_dict=stim_dict)),
                             raw_params=dict(compute_from_stack=True, trigger_precision='pixel'))
    pres.experiment_stimulator_table = lambda: type('S', (), dict(
        get_stimulator_delay_s=staticmethod(lambda key: STIMULATOR_DELAY_MS / 1000.)))()
    pres._add_entry(_pres_key(), chirp_file)
    assert calls == [expected_min]
    np.testing.assert_allclose(pres.inserted[0]['triggertimes'],
                               ScanMRecording(chirp_file).trigger_times + STIMULATOR_DELAY_MS / 1000., atol=1e-5)


def test_complete_keys_xz_scan(reference_store):
    """An xz recording: averages over time keep the (x, z) shape; values pass through unchanged."""
    rec = type('Rec', (), dict(
        filepath='Pre/xz.h5', trigger_valid=True, trigger_times=np.array([1., 2.]), pos_x_um=np.float32(1.5),
        pos_y_um=np.float32(2.), pos_z_um=np.float32(-3.), scan_type='xz', pix_n_artifact=0, pix_nx=6, pix_ny=0,
        pix_nz=4, pix_n_line_offset=2, pix_n_retrace=3, pix_dx_um=np.float32(0.5), pix_dz_um=np.float32(2.),
        ch_n_frames=5, ch_stacks=dict(wDataCh0=np.arange(6 * 4 * 5, dtype=float).reshape(6, 4, 5)),
        scan_frequency=1., scan_period=1., scan_line_duration=0.25, real_pixel_duration=0.01, obj_zoom=2.,
        obj_angle_deg=90., wparams_other=dict(a=1)))()
    pres = make_presentation([])
    pres._filepath_store = 'reference'
    pres_entry, scaninfo_entry, avg_entries = pres._complete_keys(_pres_key(), rec)
    assert pres_entry['scan_type'] == 'xz'
    assert (pres_entry['nxpix'], pres_entry['nypix'], pres_entry['nzpix']) == (6, 0, 4)
    assert (pres_entry['nxpix_offset'], pres_entry['nxpix_retrace']) == (2, 3)
    assert pres_entry['pres_data_file'] == 'Pre/xz.h5'
    assert pres_entry['triggertimes'].dtype == np.float32
    avg, = avg_entries
    assert avg['ch_average'].shape == (6, 4)
    np.testing.assert_array_equal(avg['ch_average'], np.arange(6 * 4 * 5).reshape(6, 4, 5)[:, :, 2])
    assert scaninfo_entry['zoom'] == 2. and scaninfo_entry['angle_deg'] == 90.
    assert scaninfo_entry['scan_params_dict'] == dict(a=1)


def test_complete_keys_nan_frames_ignored_in_average(reference_store):
    stack = np.ones((2, 2, 4))
    stack[0, 0, :3] = np.nan
    rec = type('Rec', (), dict(
        filepath='a.h5', trigger_valid=False, trigger_times=np.array([]), pos_x_um=0, pos_y_um=0, pos_z_um=0,
        scan_type='xy', pix_n_artifact=0, pix_nx=2, pix_ny=2, pix_nz=0, pix_n_line_offset=0, pix_n_retrace=0,
        pix_dx_um=1., pix_dz_um=None, ch_n_frames=4, ch_stacks=dict(wDataCh0=stack), scan_frequency=1.,
        scan_period=1., scan_line_duration=1., real_pixel_duration=1., obj_zoom=1., obj_angle_deg=0.,
        wparams_other={}))()
    pres_entry, _, (avg,) = make_presentation([])._complete_keys(_pres_key(), rec)
    np.testing.assert_array_equal(avg['ch_average'], np.ones((2, 2)))
    assert pres_entry['trigger_valid'] == 0 and pres_entry['triggertimes'].size == 0
    assert pres_entry['z_step_um'] is None


# ---------------------------------------------------------------- check_triggers

class _JoinRel:
    """Presentation-like relation for check_triggers: joins and projections keep the rows; restriction by a dict
    or a list of dicts filters on stim_name; restriction by another _JoinRel keeps rows whose key matches."""
    primary_key = ['field', 'stim_name']

    def __init__(self, rows):
        self.rows = rows

    def __call__(self):
        return self

    def __mul__(self, other):
        return self

    def proj(self, *args):
        return self

    def __and__(self, other):
        if isinstance(other, dict):
            other = [other]
        if isinstance(other, list):
            return _JoinRel([r for r in self.rows if any(all(r[k] == v for k, v in o.items()) for o in other)])
        keys = {tuple(r[k] for k in self.primary_key) for r in other.rows}
        return _JoinRel([r for r in self.rows if tuple(r[k] for k in self.primary_key) in keys])

    def to_dicts(self):
        return [dict(r) for r in self.rows]


def test_check_triggers_passes_rows_references_and_versions(monkeypatch):
    rows = [dict(field='F0', stim_name='chirp', triggertimes=np.arange(4.), nframes=100, scan_period=0.1,
                 ntrigger_rep=2, isrepeated=True, stim_dict=None),
            dict(field='F1', stim_name='chirp', triggertimes=np.arange(3.), nframes=100, scan_period=0.1,
                 ntrigger_rep=2, isrepeated=True, stim_dict=None),
            dict(field='F0', stim_name='mb', triggertimes=np.arange(8.), nframes=100, scan_period=0.1,
                 ntrigger_rep=8, isrepeated=False, stim_dict=dict(ntrigger_versions=[8, 16]))]
    rel = _JoinRel(rows)
    pres = make_presentation([])
    pres.__class__ = type('P', (FakePresentation,), dict(
        __and__=lambda self, other: rel & other, __mul__=lambda self, other: rel,
        proj=lambda self, *a: rel, primary_key=_JoinRel.primary_key))
    pres.ScanInfo = rel
    pres.stimulus_table = rel
    captured = {}

    def fake_check(rows, key_names, only_broken, reference_rows, **kwargs):
        captured.update(rows=rows, key_names=key_names, only_broken=only_broken, reference_rows=reference_rows,
                        kwargs=kwargs)
        return 'result'

    import djimaging.utils.trigger_checks as trigger_checks
    monkeypatch.setattr(trigger_checks, 'check_triggers_of_presentations', fake_check)
    assert pres.check_triggers(dict(field='F0'), dict(stim_name='chirp'), only_broken=False,
                               count_rel_tol=0.1) == 'result'
    assert [(r['field'], r['stim_name']) for r in captured['rows']] == [('F0', 'chirp')]  # restrictions ANDed
    assert sorted(r['field'] for r in captured['reference_rows']) == ['F0', 'F1']  # all chirp presentations
    assert captured['key_names'] == ['field', 'stim_name']
    assert captured['only_broken'] is False and captured['kwargs'] == dict(count_rel_tol=0.1)
    assert captured['rows'][0]['ntrigger_versions'] is None

    pres.check_triggers(dict(stim_name='mb'))
    assert captured['rows'][0]['ntrigger_versions'] == [8, 16]
    np.testing.assert_array_equal(captured['rows'][0]['triggertimes'], np.arange(8.))


def test_check_triggers_without_matching_rows(monkeypatch):
    rel = _JoinRel([])
    pres = make_presentation([])
    pres.__class__ = type('P', (FakePresentation,), dict(
        __and__=lambda self, other: rel & other, __mul__=lambda self, other: rel,
        proj=lambda self, *a: rel, primary_key=_JoinRel.primary_key))
    pres.ScanInfo = rel
    pres.stimulus_table = rel
    df = pres.check_triggers(dict(field='nothing'))
    assert len(df) == 0


# ---------------------------------------------------------------- plots

def test_plot1_with_and_without_alt_channel(monkeypatch):
    calls = []
    monkeypatch.setattr(presentation_module, 'plot_field', lambda main, alt, **kw: calls.append((main, alt, kw)))
    monkeypatch.setattr(presentation_module, 'get_primary_key', lambda table, key: key)
    avg = np.arange(4.).reshape(2, 2)

    class Avgs:
        def __init__(self, ch=None):
            self.ch = ch

        def __and__(self, other):
            return Avgs(other.get('ch_name', self.ch) if isinstance(other, dict) else self.ch)

        def fetch1(self, attr):
            if self.ch != 'wDataCh0':
                raise dj.DataJointError('no rows')
            return avg

    pres = make_presentation([], userinfo_table=lambda: type('U', (), dict(
        get_stack_names=staticmethod(lambda key: ('wDataCh0', 'wDataCh1'))))())
    pres.StackAverages = Avgs()
    pres.plot1(key=_pres_key())
    main, alt, kw = calls[0]
    np.testing.assert_array_equal(main, avg)
    assert np.isnan(alt).all() and alt.shape == avg.shape
    assert kw['scan_type'] == 'xy' and kw['npixartifact'] == 1


def test_plot1_triggers(chirp_file, monkeypatch):
    monkeypatch.setattr(presentation_module, 'get_primary_key', lambda table, key: key)
    pres = make_presentation([], stims=dict(chirp=dict(isrepeated=True, ntrigger_rep=2)))
    key = _pres_key()
    pres._add_entry(key, chirp_file)
    fig, ax, rec = pres.plot1_triggers(key=key)
    assert ax.get_title() == '10 triggers detected'
    assert rec.trigger_threshold == 30_000
    assert len(ax.lines) == 3  # trace, threshold, triggers
    matplotlib.pyplot.close(fig)


# ---------------------------------------------------------------- compute_triggers_with_retry

class _FakeRec:
    """Trigger channel stand-in: the number of triggers found depends only on the threshold."""
    filepath = 'fake.h5'

    def __init__(self, auto_threshold, n_found_by_threshold):
        self.auto_threshold = auto_threshold
        self.n_found = n_found_by_threshold
        self.trigger_threshold = None
        self.thresholds = []

    def compute_triggers(self, trigger_threshold=None):
        if trigger_threshold == 'auto':
            self.trigger_threshold = self.auto_threshold
        elif trigger_threshold is not None:
            self.trigger_threshold = trigger_threshold
        self.thresholds.append(self.trigger_threshold)
        self.trigger_times = np.zeros(self.n_found(self.trigger_threshold))


def test_retry_stops_once_enough_triggers(capsys):
    rec = _FakeRec(100., lambda thr: 10 if thr < 70 else 5)
    compute_triggers_with_retry(rec, min_expected_triggers=10, verboselvl=2)
    assert rec.thresholds == pytest.approx([100., 80., 64.])
    assert rec.trigger_times.size == 10
    out = capsys.readouterr().out
    assert out.count('Reducing the trigger threshold') == 2
    assert 'Reduced trigger threshold to 64' in out


def test_retry_not_needed():
    rec = _FakeRec(100., lambda thr: 12)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        compute_triggers_with_retry(rec, min_expected_triggers=10)
    assert rec.thresholds == [100.]


def test_retry_gives_up_after_n_retries_and_restores_threshold():
    rec = _FakeRec(100., lambda thr: 3 if thr > 1 else 99)
    with pytest.warns(UserWarning, match='Found 3 triggers, expected at least 10 \\(also with a reduced'):
        compute_triggers_with_retry(rec, min_expected_triggers=10, n_retries=3, factor=0.5)
    assert rec.thresholds == pytest.approx([100., 50., 25., 12.5, 100.])
    assert rec.trigger_threshold == 100.


def test_retry_with_zero_retries_warns_without_recomputing():
    rec = _FakeRec(100., lambda thr: 3)
    with pytest.warns(UserWarning) as record:
        compute_triggers_with_retry(rec, min_expected_triggers=10, n_retries=0)
    assert 'reduced' not in str(record[0].message)
    assert rec.thresholds == [100.]
