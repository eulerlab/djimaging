"""HighResTemplate without a database: definition, keys, file info defaults, entries from a recording, plot1.

Complements test_highres_make.py (no highres file, .h5 -> .smp fallback). Relations are FakeRel/FilterRel fakes;
the end-to-end test reads a synthetic ScanM recording (tests/fixtures/synthetic_scanm.py).
"""
import datajoint as dj
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.misc import HighResTemplate
from djimaging.tables.misc import highresolution as hr_module
from tests.tables._fake_dj import FakeRel, FilterRel, make_fake

KEY = dict(experimenter='synthetic', date='2099-01-01', exp_num=1, raw_id=1, field='GCL1', region='RR')
METHODS = ['definition', 'new_primary_keys', 'key_source', 'make', 'load_field_stim_file_info_df', '_raw_file_of',
           '_add_entry', '_complete_keys', 'plot1']


class FieldTable(FakeRel):
    """Field table fake whose `load_exp_file_info_df` returns a fixed table (same for .h5 and raw data)."""

    def __init__(self, df=None, incl_region=True, incl_cond1=False, incl_cond2=False, incl_cond3=False):
        super().__init__()
        self.df = df if df is not None else pd.DataFrame()
        self.incl_region, self.incl_cond1, self.incl_cond2, self.incl_cond3 = \
            incl_region, incl_cond1, incl_cond2, incl_cond3
        self.new_primary_keys = ['field'] + [n for n in ('region', 'cond1', 'cond2', 'cond3') if getattr(self, f'incl_{n}')]

    def load_exp_file_info_df(self, key, filter_kind=None, from_raw_data=None):
        return self.df.copy()


def _fake(field_table=None, incl=(True, True, False, False), **attrs):
    region, c1, c2, c3 = incl
    fake = make_fake(HighResTemplate, METHODS, field_table=field_table or FieldTable(),
                     raw_params_table=FakeRel(dict(from_raw_data=0)),
                     incl_region=region, incl_cond1=c1, incl_cond2=c2, incl_cond3=c3, _fallback_to_raw=True,
                     _filepath_store='reference', recording_setup_kwargs=lambda key: {},
                     StackAverages=FilterRel(rows=[]), primary_key=list(KEY))
    for k, v in attrs.items():
        setattr(fake, k, v)
    return fake


def _row(filepath, **kw):
    return dict(dict(filepath=filepath, field='GCL1', region='RR', kind='hr', mask_order=1), **kw)


@pytest.fixture
def reference_store(tmp_path, monkeypatch):
    monkeypatch.setitem(dj.config.stores, 'reference', dict(protocol='file', location=str(tmp_path)))
    return tmp_path


# ---------------------------------------------------------------- definition, new_primary_keys, key_source

@pytest.mark.parametrize('field_incl, expected', [
    ((True, False, False, False), ['cond1', 'cond2', 'cond3']),
    ((False, False, False, False), ['region', 'cond1', 'cond2', 'cond3']),
    ((True, True, True, True), []),
    ((False, True, False, True), ['region', 'cond2']),
])
def test_new_primary_keys_and_definition(field_incl, expected):
    fake = _fake(field_table=FieldTable(None, *field_incl), incl=(True, True, True, True))
    assert fake.new_primary_keys == expected
    definition = fake.definition
    head, body = definition.split('---')
    for name in ('region', 'cond1', 'cond2', 'cond3'):
        assert (f'{name} ' in head) == (name in expected)
        assert name not in body
    assert '-> self.field_table' in head
    assert 'highres_file :<filepath@reference>' in body


def test_definition_respects_own_flags():
    fake = _fake(field_table=FieldTable(None, False, False, False, False), incl=(False, False, False, False))
    assert fake.new_primary_keys == []
    head = fake.definition.split('---')[0]
    assert not any(f'{n} ' in head for n in ('region', 'cond1', 'cond2', 'cond3'))


def test_definition_filepath_store():
    fake = _fake(_filepath_store='otherstore')
    assert '<filepath@otherstore>' in fake.definition


def test_key_source():
    field_table = FieldTable()
    assert _fake(field_table=field_table).key_source is field_table
    fake = _fake()
    fake.field_table = None  # unbound template: no key source
    assert fake.key_source is None


# ---------------------------------------------------------------- load_field_stim_file_info_df

def test_file_info_filters_by_field_keys_and_sets_defaults():
    df = pd.DataFrame([_row('a.h5'), _row('b.h5', field='GCL2'), _row('c.h5', region='LR')])
    fake = _fake(field_table=FieldTable(df), incl=(True, True, True, True))
    out = fake.load_field_stim_file_info_df(dict(KEY))
    assert list(out['filepath']) == ['a.h5']
    assert list(out['cond1']) == ['control']
    assert list(out['cond2']) == ['control']
    assert list(out['cond3']) == ['control']


def test_file_info_keeps_given_conditions_and_fills_missing():
    df = pd.DataFrame([_row('a.h5', cond1='drug', cond2=None, cond3='x'),
                       _row('b.h5', cond1=None, cond2='wash', cond3=None)])
    fake = _fake(field_table=FieldTable(df), incl=(True, True, True, True))
    out = fake.load_field_stim_file_info_df(dict(KEY))
    assert list(out['cond1']) == ['drug', 'control']
    assert list(out['cond2']) == ['control', 'wash']
    assert list(out['cond3']) == ['x', 'control']


def test_file_info_region_default_when_field_has_no_region():
    df = pd.DataFrame([_row('a.h5', region=None), _row('b.h5', region='LR')])
    field_table = FieldTable(df, incl_region=False)
    fake = _fake(field_table=field_table, incl=(True, False, False, False))
    key = {k: v for k, v in KEY.items() if k != 'region'}
    out = fake.load_field_stim_file_info_df(key)
    assert list(out['region']) == ['N/A', 'LR']

    df_no_col = df.drop(columns='region')  # region location NULL in UserInfo
    fake = _fake(field_table=FieldTable(df_no_col, incl_region=False), incl=(True, False, False, False))
    out = fake.load_field_stim_file_info_df(key)
    assert list(out['region']) == ['N/A', 'N/A']


def test_file_info_no_file_has_new_key_columns():
    fake = _fake(field_table=FieldTable(pd.DataFrame()), incl=(True, True, True, False))
    out = fake.load_field_stim_file_info_df(dict(KEY))
    assert len(out) == 0
    assert list(out.columns) == ['filepath', 'cond1', 'cond2']


def test_file_info_no_raw_fallback_if_disabled():
    calls = []

    class Field(FieldTable):
        def load_exp_file_info_df(self, key, filter_kind=None, from_raw_data=None):
            calls.append(from_raw_data)
            return pd.DataFrame()

    fake = _fake(field_table=Field(), _fallback_to_raw=False)
    assert len(fake.load_field_stim_file_info_df(dict(KEY))) == 0
    assert calls == [None]


# ---------------------------------------------------------------- make

def test_make_one_entry_per_condition_and_warns_on_duplicates():
    df = pd.DataFrame([_row('a.h5', cond1='control'), _row('a2.h5', cond1='control'), _row('b.h5', cond1='drug')])
    fake = _fake(field_table=FieldTable(df))
    added = []
    fake._add_entry = lambda key, filepath, setup_kwargs: added.append((key, filepath))
    with pytest.warns(UserWarning, match='More than one highres file'):
        fake.make(dict(KEY), verboselvl=2)
    assert added == [(dict(KEY, cond1='control'), 'a.h5'), (dict(KEY, cond1='drug'), 'b.h5')]


def test_make_without_new_primary_keys(capsys):
    df = pd.DataFrame([_row('a.h5'), _row('b.h5')])
    fake = _fake(field_table=FieldTable(df), incl=(False, False, False, False))
    added = []
    fake._add_entry = lambda key, filepath, setup_kwargs: added.append((key, filepath))
    with pytest.warns(UserWarning, match='More than one highres file'):
        fake.make(dict(KEY), verboselvl=1)
    assert added == [(dict(KEY), 'a.h5')]
    assert 'Processing 1 highres files' in capsys.readouterr().out


def test_make_without_new_primary_keys_and_no_file(capsys):
    fake = _fake(field_table=FieldTable(pd.DataFrame()), incl=(False, False, False, False))
    fake._add_entry = lambda *args, **kwargs: pytest.fail('nothing to add')
    fake.make(dict(KEY), verboselvl=2)
    assert 'No highres files found' in capsys.readouterr().out


def test_make_quiet_with_negative_verbosity():
    import warnings
    df = pd.DataFrame([_row('a.h5'), _row('a2.h5')])
    fake = _fake(field_table=FieldTable(df))
    added = []
    fake._add_entry = lambda key, filepath, setup_kwargs: added.append(filepath)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fake.make(dict(KEY), verboselvl=-1)
    assert added == ['a.h5']


def test_raw_file_of_non_h5_is_none():
    fake = _fake()
    assert fake._raw_file_of(dict(KEY), '/x/M1_RR_GCL1_512.smp') is None


# ---------------------------------------------------------------- _complete_keys, _add_entry

class FakeRec:
    def __init__(self, filepath, scan_type='xyz'):
        self.filepath = filepath
        self.scan_type = scan_type
        self.pos_x_um, self.pos_y_um, self.pos_z_um = np.float32(1.5), np.float32(-2.), np.float32(30.)
        self.pix_n_artifact = 2
        self.pix_nx, self.pix_ny, self.pix_nz = 16, 8, 4
        self.pix_n_line_offset, self.pix_n_retrace = 3, 12
        self.pix_dx_um, self.pix_dz_um = 0.5, 2.
        self.ch_n_frames = 5
        data = np.arange(16 * 8 * 5, dtype=float).reshape(16, 8, 5)
        data[0, 0, :2] = np.nan
        self.ch_stacks = dict(wDataCh0=data, wDataCh1=-data)


def test_complete_keys(reference_store):
    rec = FakeRec(str(reference_store / 'exp' / 'Pre' / 'SMP_hr.h5'))
    base_key = dict(KEY, cond1='control')
    entry, avgs = _fake()._complete_keys(base_key, rec)
    assert base_key == dict(KEY, cond1='control')  # not modified
    assert entry['highres_file'] == 'exp/Pre/SMP_hr.h5'
    assert {k: entry[k] for k in KEY} == KEY
    assert (entry['absx'], entry['absy'], entry['absz']) == (1.5, -2., 30.)
    assert entry['scan_type'] == 'xyz'
    assert (entry['nxpix'], entry['nypix'], entry['nzpix']) == (16, 8, 4)
    assert (entry['npixartifact'], entry['nxpix_offset'], entry['nxpix_retrace']) == (2, 3, 12)
    assert (entry['pixel_size_um'], entry['z_step_um'], entry['nframes']) == (0.5, 2., 5)
    assert [a['ch_name'] for a in avgs] == ['wDataCh0', 'wDataCh1']
    np.testing.assert_allclose(avgs[0]['ch_average'], np.nanmedian(rec.ch_stacks['wDataCh0'], axis=2))
    np.testing.assert_allclose(avgs[1]['ch_average'], -avgs[0]['ch_average'])
    assert avgs[0]['ch_average'].shape == (16, 8)
    assert np.isfinite(avgs[0]['ch_average']).all()
    assert all(a['cond1'] == 'control' and a['field'] == 'GCL1' for a in avgs)


def test_complete_keys_outside_store_raises(reference_store, tmp_path_factory):
    rec = FakeRec(str(tmp_path_factory.mktemp('elsewhere') / 'hr.h5'))
    with pytest.raises(ValueError, match='outside DataJoint store'):
        _fake()._complete_keys(dict(KEY), rec)


def test_add_entry_inserts_master_and_averages(reference_store, monkeypatch):
    path = str(reference_store / 'hr.h5')
    seen = {}

    def _rec(filepath, **kwargs):
        seen.update(kwargs, filepath=filepath)
        return FakeRec(filepath)

    monkeypatch.setattr(hr_module, 'ScanMRecording', _rec)
    fake = _fake()
    key = dict(KEY, cond1='control')
    fake._add_entry(key, filepath=path, setup_kwargs=dict(setup_id=3, date='2099-01-01'))
    assert seen == dict(filepath=path, setup_id=3, date='2099-01-01')
    assert len(fake.inserted) == 1 and fake.inserted[0]['highres_file'] == 'hr.h5'
    assert [a['ch_name'] for a in fake.StackAverages.inserted] == ['wDataCh0', 'wDataCh1']


def test_make_end_to_end_with_synthetic_recording(reference_store, synthetic_recording_path):
    import shutil
    src = synthetic_recording_path('chirp')
    dst = reference_store / 'Pre' / 'SMP_M1_RR_GCL1_512.h5'
    dst.parent.mkdir()
    shutil.copy(src, dst)
    fake = _fake(field_table=FieldTable(pd.DataFrame([_row(str(dst))])),
                 recording_setup_kwargs=lambda key: dict(setup_id=3, date=key['date']))
    fake.make(dict(KEY))
    assert len(fake.inserted) == 1
    entry = fake.inserted[0]
    assert entry['highres_file'] == 'Pre/SMP_M1_RR_GCL1_512.h5'
    assert entry['cond1'] == 'control'
    assert entry['scan_type'] == 'xy'
    avgs = fake.StackAverages.inserted
    assert len(avgs) >= 1
    for avg in avgs:
        assert avg['ch_average'].shape == (entry['nxpix'], entry['nypix'])
        assert avg['ch_average'].ndim == 2
    assert entry['nframes'] > 1


# ---------------------------------------------------------------- plot1

def _plot_fake(alt_name):
    stack = np.arange(6.).reshape(3, 2)
    fake = _fake(userinfo_table=FakeRel(dict(data_stack_name='wDataCh0', alt_stack_name=alt_name)))
    fake.userinfo_table.get_stack_names = lambda key: ('wDataCh0', alt_name)
    fake.StackAverages = FilterRel(rows=[dict(KEY, cond1='control', ch_name='wDataCh0', ch_average=stack),
                                         dict(KEY, cond1='control', ch_name='wDataCh1', ch_average=2 * stack)])
    fake.__class__.__and__ = lambda self, other: FakeRel(dict(scan_type='xy'))
    return fake, stack


@pytest.mark.parametrize('alt_name', ['wDataCh1', None])
def test_plot1(monkeypatch, alt_name):
    calls = []
    monkeypatch.setattr(hr_module, 'plot_field', lambda main, alt, **kw: calls.append((main, alt, kw)))
    fake, stack = _plot_fake(alt_name)
    fake.plot1(key=dict(KEY, cond1='control', extra='ignored'))
    (main, alt, kw), = calls
    np.testing.assert_array_equal(main, stack)
    if alt_name is None:
        assert alt.shape == stack.shape and np.isnan(alt).all()
    else:
        np.testing.assert_array_equal(alt, 2 * stack)
    assert kw['scan_type'] == 'xy' and kw['roi_mask'] is None
    assert 'extra' not in kw['title']


def test_stack_averages_definition():
    definition = vars(HighResTemplate.StackAverages)['definition'].fget(None)
    assert '-> master' in definition and 'ch_average :<npy@processed>' in definition
