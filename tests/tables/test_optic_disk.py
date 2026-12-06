"""OpticDiskTemplate and its file helpers without a database (fake relations, tiny synthetic h5 files)."""
import os
import sys

import h5py
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.location import optic_disk
from djimaging.tables.location.optic_disk import (
    OpticDiskTemplate, load_od_pos_from_file, load_od_pos_from_h5_file, load_od_pos_from_smp_file)
from tests.tables._fake_dj import FakeRel, FilterRel, make_fake

USER = dict(experimenter='synthetic', datatype_loc=0, animal_loc=1, region_loc=2, field_loc=3, stimulus_loc=4,
            condition1_loc=None, opticdisk_alias='od_opticdisk_opticdisc', highres_alias='hq_hr_highresolution_512',
            outline_alias='outline_edge_wings', mask_alias='chirp_mb', pre_data_dir='Pre', raw_data_dir='Raw')
EXP_KEY = dict(experimenter='synthetic', date='2024-01-01', exp_num=1)
KEY = dict(EXP_KEY, raw_id=1)


def _write_wparams_h5(filepath, x, y, z):
    """Minimal pre-processed file: wParamsNum with Igor dimension labels, as ScanM's h5 export writes it."""
    params = {'User_dxPix': 64, 'XCoord_um': x, 'YCoord_um': y, 'ZCoord_um': z}
    with h5py.File(filepath, 'w') as f:
        dataset = f.create_dataset('wParamsNum', data=np.asarray(list(params.values()), dtype=np.float32))
        labels = np.full((len(params) + 1, 1), '', dtype=h5py.string_dtype(encoding='utf-8'))
        labels[1:, 0] = list(params)
        dataset.attrs['IGORWaveDimensionLabels'] = labels


def _smp_reader(positions, seen=None):
    """Stand-in for read_smp_utils.load_wparams: wparams (lower keys) of the file name."""
    def load_wparams(filepath, return_file=True, lower_keys=True):
        assert not return_file
        if seen is not None:
            seen.append(str(filepath))
        x, y, z = positions[os.path.basename(str(filepath))]
        return dict(xcoord_um=x, ycoord_um=y, zcoord_um=z, user_dxpix=64)
    return load_wparams


# ---------------------------------------------------------------- readers

def test_load_od_pos_from_h5_file_x_y_z_order(tmp_path):
    filepath = tmp_path / 'SMP_M1_RR_OD.h5'
    _write_wparams_h5(filepath, x=-1250.5, y=310., z=-42.)
    odx, ody, odz = load_od_pos_from_h5_file(str(filepath))
    assert (odx, ody, odz) == (-1250.5, 310., -42.)


def test_load_od_pos_from_h5_file_keeps_nan(tmp_path):
    filepath = tmp_path / 'SMP_M1_RR_OD.h5'
    _write_wparams_h5(filepath, x=np.nan, y=1., z=2.)
    odx, ody, odz = load_od_pos_from_h5_file(str(filepath))
    assert np.isnan(odx) and (ody, odz) == (1., 2.)


def test_load_od_pos_from_h5_file_missing_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        load_od_pos_from_h5_file(str(tmp_path / 'missing.h5'))


def test_load_od_pos_from_smp_file(monkeypatch):
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', _smp_reader({'M1_RR_OD.smp': (5., -6., 7.)}))
    assert load_od_pos_from_smp_file('Raw/M1_RR_OD.smp') == (5., -6., 7.)


def test_load_od_pos_from_file_raw_reads_smp(monkeypatch):
    seen = []
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', _smp_reader({'M1_RR_OD.smp': (1., 2., 3.)}, seen))
    assert load_od_pos_from_file('/exp/Raw/M1_RR_OD.smp', from_raw_data=True) == (1., 2., 3.)
    assert seen == ['/exp/Raw/M1_RR_OD.smp']


def test_load_od_pos_from_file_pre_reads_h5(tmp_path, monkeypatch):
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', lambda *a, **k: pytest.fail('smp read'))
    filepath = tmp_path / 'Pre' / 'SMP_M1_RR_OD.h5'
    filepath.parent.mkdir()
    _write_wparams_h5(filepath, 10., 20., 30.)
    assert load_od_pos_from_file(str(filepath), from_raw_data=False) == (10., 20., 30.)


def test_load_od_pos_from_file_falls_back_to_raw(monkeypatch):
    """An unreadable .h5 file in Pre: the position is read from Raw/<name>.smp (SMP_ prefix dropped)."""
    seen = []
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', _smp_reader({'M1_RR_OD.smp': (1., 2., 3.)}, seen))
    pos = load_od_pos_from_file('/data/exp/Pre/SMP_M1_RR_OD.h5', from_raw_data=False, fallback_raw=True)
    assert pos == (1., 2., 3.)
    assert seen == ['/data/exp/Raw/M1_RR_OD.smp']


def test_load_od_pos_from_file_fallback_uses_given_dirs(monkeypatch):
    seen = []
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', _smp_reader({'M1_RR_OD.smp': (1., 2., 3.)}, seen))
    load_od_pos_from_file('/data/exp/pre2/SMP_M1_RR_OD.h5', from_raw_data=False, pre_data_dir='pre2',
                          raw_data_dir='raw2')
    assert seen == ['/data/exp/raw2/M1_RR_OD.smp']


@pytest.mark.xfail(strict=True, reason="BUG: raw fallback path strips 'SMP_' from every folder of the path")
def test_load_od_pos_from_file_fallback_only_changes_file_name(monkeypatch):
    seen = []
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', _smp_reader({'M1_RR_OD.smp': (1., 2., 3.)}, seen))
    assert load_od_pos_from_file('/data/SMP_exps/Pre/SMP_M1_RR_OD.h5', from_raw_data=False) == (1., 2., 3.)
    assert seen == ['/data/SMP_exps/Raw/M1_RR_OD.smp']


@pytest.mark.xfail(sys.platform == 'win32', strict=True,
                   reason="BUG: raw fallback path only matches '/' separators, not os.path.join's on Windows")
def test_load_od_pos_from_file_fallback_with_os_path_join(tmp_path, monkeypatch):
    """The file paths come from os.path.join(header_path, pre_data_dir, filename) in get_file_info_df."""
    (tmp_path / 'Pre').mkdir()
    (tmp_path / 'Raw').mkdir()
    h5_file = os.path.join(str(tmp_path), 'Pre', 'SMP_M1_RR_OD.h5')
    with open(h5_file, 'wb') as f:
        f.write(b'not an h5 file')
    seen = []
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', _smp_reader({'M1_RR_OD.smp': (1., 2., 3.)}, seen))
    assert load_od_pos_from_file(h5_file, from_raw_data=False) == (1., 2., 3.)
    assert os.path.normpath(seen[0]) == os.path.normpath(os.path.join(str(tmp_path), 'Raw', 'M1_RR_OD.smp'))


def test_load_od_pos_from_file_no_fallback_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', lambda *a, **k: pytest.fail('smp read'))
    with pytest.raises(OSError):
        load_od_pos_from_file(str(tmp_path / 'Pre' / 'SMP_x.h5'), from_raw_data=False, fallback_raw=False)


def test_load_od_pos_from_file_failed_fallback_raises_h5_error(tmp_path, monkeypatch):
    def no_smp(*args, **kwargs):
        raise FileNotFoundError('no smp')
    monkeypatch.setattr(optic_disk.read_smp_utils, 'load_wparams', no_smp)
    with pytest.raises(OSError) as error:
        load_od_pos_from_file(str(tmp_path / 'Pre' / 'SMP_x.h5'), from_raw_data=False, fallback_raw=True)
    assert 'no smp' not in str(error.value)  # the original h5 error, not the one of the fallback


# ---------------------------------------------------------------- load_exp_file_info_df

def _exp_dir(tmp_path, pre_files=(), raw_files=()):
    for sub, names in [('Pre', pre_files), ('Raw', raw_files)]:
        if names:
            (tmp_path / sub).mkdir(exist_ok=True)
        for name in names:
            (tmp_path / sub / name).write_bytes(b'')
    return tmp_path


def _info_fake(header_path):
    return make_fake(OpticDiskTemplate, ['load_exp_file_info_df'],
                     experiment_table=FakeRel(dict(header_path=str(header_path))), userinfo_table=FakeRel(USER))


def test_load_exp_file_info_df_keeps_only_od_files(tmp_path):
    exp_dir = _exp_dir(tmp_path, pre_files=['SMP_M1_RR_OD.h5', 'SMP_M1_RR_C1_GChirp.h5', 'SMP_M1_RR_HR.h5'])
    df, from_raw_data = _info_fake(exp_dir).load_exp_file_info_df(KEY, from_raw_data=False)
    assert from_raw_data is False
    assert [os.path.basename(f) for f in df['filepath']] == ['SMP_M1_RR_OD.h5']
    assert list(df['region']) == ['RR']


def test_load_exp_file_info_df_raw(tmp_path):
    exp_dir = _exp_dir(tmp_path, pre_files=['SMP_M1_LR_OD.h5'], raw_files=['M1_RR_opticdisk.smp', 'M1_RR_C1_MB.smp'])
    df, from_raw_data = _info_fake(exp_dir).load_exp_file_info_df(KEY, from_raw_data=True)
    assert from_raw_data is True
    assert [os.path.basename(f) for f in df['filepath']] == ['M1_RR_opticdisk.smp']


def test_load_exp_file_info_df_missing_folder_warns(tmp_path):
    with pytest.warns(UserWarning, match='not found'):
        df, from_raw_data = _info_fake(tmp_path).load_exp_file_info_df(KEY, from_raw_data=True)
    assert len(df) == 0 and from_raw_data is True


def test_load_exp_file_info_df_no_od_file(tmp_path):
    exp_dir = _exp_dir(tmp_path, pre_files=['SMP_M1_RR_C1_GChirp.h5'])
    df, _ = _info_fake(exp_dir).load_exp_file_info_df(KEY, from_raw_data=False)
    assert len(df) == 0


# ---------------------------------------------------------------- key_source / _regions

class _OpRel:
    """Records relational operations as a nested tuple."""

    def __init__(self, name):
        self.name = name

    def proj(self):
        return _OpRel(('proj', self.name))

    def __and__(self, other):
        return _OpRel(('&', self.name, other.name))

    def __mul__(self, other):
        return _OpRel(('*', self.name, other.name))


def _ks_fake(**attrs):
    return make_fake(OpticDiskTemplate, ['key_source', '_regions'], **attrs)


def test_key_source_per_experiment():
    fake = _ks_fake(incl_region=False, experiment_table=_OpRel('exp'), raw_params_table=_OpRel('raw'))
    assert fake.key_source.name == ('*', ('proj', 'exp'), ('proj', 'raw'))


def test_key_source_per_region_only_regions_with_fields():
    fake = _ks_fake(incl_region=True, region_table=_OpRel('region'), field_table=_OpRel('field'),
                    raw_params_table=_OpRel('raw'))
    assert fake.key_source.name == ('*', ('&', ('proj', 'region'), ('proj', 'field')), ('proj', 'raw'))


def test_key_source_per_region_without_field_table():
    fake = _ks_fake(incl_region=True, region_table=_OpRel('region'), field_table=None, raw_params_table=_OpRel('raw'))
    assert fake.key_source.name == ('*', ('proj', 'region'), ('proj', 'raw'))


def test_key_source_unbound_is_none():
    assert _ks_fake(incl_region=False, experiment_table=None, raw_params_table=None).key_source is None


# ---------------------------------------------------------------- make

HEADER = dict(header_path='/data/exp', header_name='exp.ini')


def _make_fake(file_infos, monkeypatch, incl_region=False, regions=None, od_ini_flag=0, from_raw_data=False,
               od_ini=(0., 0., 0.), positions=None):
    """OpticDisk with fake tables; `file_infos` maps from_raw_data to a list of (filepath, region) of OD files."""
    exp_info = FakeRel(dict(od_ini_flag=od_ini_flag, odx=od_ini[0], ody=od_ini[1], odz=od_ini[2]))
    fake = make_fake(OpticDiskTemplate, ['make', '_regions'], incl_region=incl_region, _filepath_store='reference',
                     experiment_table=FakeRel(HEADER, ExpInfo=exp_info),
                     raw_params_table=FakeRel(dict(from_raw_data=int(from_raw_data))),
                     userinfo_table=FakeRel(USER), field_table=None,
                     region_table=FilterRel(rows=[dict(EXP_KEY, region=r) for r in (regions or [])],
                                            primary_key=list(EXP_KEY) + ['region']))
    calls = []

    def load_exp_file_info_df(key, from_raw_data):
        calls.append(from_raw_data)
        infos = file_infos.get(from_raw_data, [])
        df = pd.DataFrame(dict(filepath=[f for f, _ in infos], region=[r for _, r in infos],
                               kind=['od'] * len(infos)))
        return df, from_raw_data
    fake.load_exp_file_info_df = load_exp_file_info_df
    fake.calls = calls

    loaded = []

    def load_pos(filepath, from_raw_data, **kwargs):
        loaded.append((filepath, from_raw_data, kwargs))
        return (positions or {}).get(filepath, (1., 2., 3.))
    monkeypatch.setattr(optic_disk, 'load_od_pos_from_file', load_pos)
    monkeypatch.setattr(optic_disk, 'relative_store_path', lambda path, store: f"rel:{str(path).replace(os.sep, '/')}")
    fake.loaded = loaded
    return fake


def test_make_stores_position_of_od_file(monkeypatch):
    fake = _make_fake({False: [('/data/exp/Pre/SMP_M1_RR_OD.h5', 'RR')]}, monkeypatch,
                      positions={'/data/exp/Pre/SMP_M1_RR_OD.h5': (-800., 250., -12.5)})
    fake.make(KEY)
    assert fake.inserted == [dict(KEY, odx=-800., ody=250., odz=-12.5, od_fromfile='rel:/data/exp/Pre/SMP_M1_RR_OD.h5')]
    filepath, from_raw_data, kwargs = fake.loaded[0]
    assert not from_raw_data
    assert kwargs == dict(fallback_raw=True, pre_data_dir='Pre', raw_data_dir='Raw')
    assert fake.calls == [0]


def test_make_from_raw_data_setting(monkeypatch):
    fake = _make_fake({True: [('/data/exp/Raw/M1_RR_OD.smp', 'RR')], False: [('/data/exp/Pre/SMP_M1_RR_OD.h5', 'RR')]},
                      monkeypatch, from_raw_data=True)
    fake.make(KEY)
    assert fake.loaded[0][:2] == ('/data/exp/Raw/M1_RR_OD.smp', True)
    assert fake.calls == [True]


def test_make_falls_back_to_other_data_kind(monkeypatch):
    """No OD file among the pre-processed files: the raw file is used (and read as raw)."""
    fake = _make_fake({True: [('/data/exp/Raw/M1_RR_OD.smp', 'RR')]}, monkeypatch, from_raw_data=False)
    fake.make(KEY)
    assert fake.calls == [False, True]
    assert fake.loaded[0][:2] == ('/data/exp/Raw/M1_RR_OD.smp', True)
    assert fake.inserted[0]['od_fromfile'] == 'rel:/data/exp/Raw/M1_RR_OD.smp'


def test_make_several_od_files_uses_first_and_warns(monkeypatch):
    fake = _make_fake({False: [('/p/SMP_M1_RR_OD.h5', 'RR'), ('/p/SMP_M1_RR_opticdisk.h5', 'RR')]}, monkeypatch)
    with pytest.warns(UserWarning, match='Multiple optic disk files'):
        fake.make(KEY)
    assert [f for f, _, _ in fake.loaded] == ['/p/SMP_M1_RR_OD.h5']


def test_make_uses_header_position_without_od_file(monkeypatch):
    fake = _make_fake({}, monkeypatch, od_ini_flag=1, od_ini=(100., -200., 3.))
    fake.make(KEY)
    assert fake.loaded == []
    row = fake.inserted[0]
    assert (row['odx'], row['ody'], row['odz']) == (100., -200., 3.)
    assert row['od_fromfile'] == 'rel:/data/exp/exp.ini'


def test_make_without_any_od_information_inserts_nothing(monkeypatch):
    fake = _make_fake({}, monkeypatch, od_ini_flag=0)
    with pytest.warns(UserWarning, match='No optic disk information'):
        fake.make(KEY)
    assert fake.inserted == []


def test_make_per_region_picks_the_region_file(monkeypatch):
    files = {False: [('/p/SMP_M1_LR_OD.h5', 'LR'), ('/p/SMP_M1_RR_OD.h5', 'RR')]}
    for region in ['RR', 'LR']:
        fake = _make_fake(files, monkeypatch, incl_region=True, regions=['LR', 'RR'])
        fake.make(dict(KEY, region=region))
        assert [f for f, _, _ in fake.loaded] == [f'/p/SMP_M1_{region}_OD.h5']
        assert fake.inserted[0]['region'] == region


def test_make_per_region_no_file_of_region_and_several_regions(monkeypatch):
    """LR has no OD recording: neither RR's recording nor the single header position is used."""
    fake = _make_fake({False: [('/p/SMP_M1_RR_OD.h5', 'RR')]}, monkeypatch, incl_region=True, regions=['LR', 'RR'],
                      od_ini_flag=1)
    with pytest.warns(UserWarning, match='several regions'):
        fake.make(dict(KEY, region='LR'))
    assert fake.inserted == [] and fake.loaded == []
    assert fake.calls == [False, True]


def test_make_per_region_single_region_uses_unmatched_file(monkeypatch):
    fake = _make_fake({False: [('/p/SMP_M1_OD.h5', None)]}, monkeypatch, incl_region=True, regions=['RR'])
    fake.make(dict(KEY, region='RR'))
    assert [f for f, _, _ in fake.loaded] == ['/p/SMP_M1_OD.h5']


def test_make_per_region_single_region_uses_header(monkeypatch):
    fake = _make_fake({}, monkeypatch, incl_region=True, regions=['RR'], od_ini_flag=1, od_ini=(4., 5., 6.))
    fake.make(dict(KEY, region='RR'))
    assert fake.inserted == [dict(KEY, region='RR', odx=4., ody=5., odz=6., od_fromfile='rel:/data/exp/exp.ini')]
