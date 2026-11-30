"""OutlineAbsTemplate / OutlineRelTemplate on synthetic outline recordings (fake relations, no database)."""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from djimaging.tables.location import outline
from djimaging.tables.location.outline import OutlineAbsTemplate, OutlineRelTemplate
from djimaging.utils.scanm.setup_utils import get_retinal_position
from tests.tables._fake_dj import FakeRel, make_fake

EXP_KEY = dict(experimenter='x', date='2024-01-01', exp_num=1)


class _PartRecorder:
    def __init__(self):
        self.inserted = []

    def insert(self, rows, **kwargs):
        self.inserted.extend(dict(r) for r in rows)


def _fake_rec(filepath, **kwargs):
    """ScanMRecording stand-in; positions are encoded in the file name `.../<x>_<y>_<z>/...`."""
    x, y, z = (float(v) for v in os.path.basename(os.path.dirname(filepath)).split('_'))
    return SimpleNamespace(filepath=filepath, pos_x_um=x, pos_y_um=y, pos_z_um=z, scan_type='xy',
                           pix_n_artifact=2, pix_nx=64, pix_ny=32, pix_nz=1, pix_n_line_offset=3, pix_n_retrace=12,
                           pix_dx_um=1.5, pix_dz_um=None, ch_n_frames=10, setup_kwargs=kwargs)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(outline, 'ScanMRecording', _fake_rec)
    monkeypatch.setattr(outline, 'relative_store_path', lambda path, store: f"rel/{os.path.basename(path)}")


def _abs_table(file_info_df, num_loc=3):
    part = _PartRecorder()
    table = make_fake(OutlineAbsTemplate, ['make', 'complete_key', 'recording_setup_kwargs'],
                      _num_loc=num_loc, _filepath_store='reference',
                      experiment_stimulator_table=None, experiment_imaging_setup_table=None,
                      experiment_table=FakeRel(ExpInfo=FakeRel(dict(setupid=1))),
                      load_exp_file_info_df=lambda key: file_info_df)
    table.OutlineAbsField = lambda: part
    return table, part


def _file_info(names_xyz, field='outline'):
    rows = [dict(field=field, filepath=f"/data/{x}_{y}_{z}/SMP_C1_{field}_{name}.smp")
            for name, (x, y, z) in names_xyz]
    return pd.DataFrame(rows)


def test_outline_abs_make_sorts_by_number_and_appends_it_to_field(patched):
    # Files listed out of order: the outline must follow the recording numbers
    df = _file_info([('3', (30, 3, 0)), ('1', (10, 1, 0)), ('2', (20, 2, 0)), ('10', (100, 10, 0))])
    table, part = _abs_table(df)
    table.make(dict(EXP_KEY))

    entry = table.inserted[0]
    assert np.asarray(entry['outline_abs_xy']).tolist() == [[10, 1], [20, 2], [30, 3], [100, 10]]
    assert [f['field'] for f in part.inserted] == ['outline01', 'outline02', 'outline03', 'outline10']
    assert [f['absx'] for f in part.inserted] == [10, 20, 30, 100]
    first = part.inserted[0]
    assert {k: first[k] for k in EXP_KEY} == EXP_KEY
    assert first['field_data_file'] == 'rel/SMP_C1_outline_1.smp'
    assert first['nxpix_offset'] == 3 and first['nxpix_retrace'] == 12 and first['pixel_size_um'] == 1.5
    assert first['z_step_um'] is None and first['nframes'] == 10


def test_outline_abs_make_keeps_number_already_in_field(patched):
    df = pd.DataFrame([dict(field='outline2', filepath='/data/2_0_0/SMP_C1_outline2_2.smp'),
                       dict(field='outline1', filepath='/data/1_0_0/SMP_C1_outline1_1.smp')])
    table, part = _abs_table(df)
    table.make(dict(EXP_KEY))
    assert [f['field'] for f in part.inserted] == ['outline1', 'outline2']


def test_outline_abs_make_passes_setup_kwargs_to_recording(patched, monkeypatch):
    seen = []
    monkeypatch.setattr(outline, 'ScanMRecording', lambda filepath, **kw: seen.append(kw) or _fake_rec(filepath))
    table, _ = _abs_table(_file_info([('1', (0, 0, 0))]))
    table.make(dict(EXP_KEY))
    assert seen == [dict(setup_id=1, date='2024-01-01')]


def test_outline_abs_make_without_num_loc_keeps_file_order(patched):
    df = _file_info([('b', (2, 0, 0)), ('a', (1, 0, 0))])
    table, part = _abs_table(df, num_loc=None)
    table.make(dict(EXP_KEY))
    assert np.asarray(table.inserted[0]['outline_abs_xy']).tolist() == [[2, 0], [1, 0]]
    assert [f['field'] for f in part.inserted] == ['outline', 'outline']


def test_outline_abs_make_non_numeric_info_uses_raw_string(patched):
    df = _file_info([('b', (2, 0, 0)), ('a', (1, 0, 0))])
    table, part = _abs_table(df)
    table.make(dict(EXP_KEY), verbose=True)
    assert np.asarray(table.inserted[0]['outline_abs_xy']).tolist() == [[1, 0], [2, 0]]
    fields = [f['field'] for f in part.inserted]
    assert fields[0].startswith('outline') and fields[0].endswith('a') and fields[1].endswith('b')


def test_outline_abs_make_mixed_numeric_and_raw_info(patched):
    # One file has a number, one does not: sorting must not crash on int vs str
    df = _file_info([('2', (2, 0, 0)), ('x', (9, 0, 0))])
    table, part = _abs_table(df)
    table.make(dict(EXP_KEY))
    assert len(part.inserted) == 2


def test_outline_abs_make_no_files_inserts_nothing(patched, capsys):
    table, part = _abs_table(pd.DataFrame())
    table.make(dict(EXP_KEY), verbose=True)
    assert table.inserted == [] and part.inserted == []
    assert 'No outline files' in capsys.readouterr().out


def _loader(tmp_path, file_info_df=None, monkeypatch=None):
    user = dict(raw_data_dir='Raw', pre_data_dir='Pre')
    table = make_fake(OutlineAbsTemplate, ['load_exp_file_info_df'], _from_raw_data=True,
                      experiment_table=FakeRel(dict(header_path=str(tmp_path))), userinfo_table=FakeRel(user))
    if monkeypatch is not None:
        calls = []
        monkeypatch.setattr(outline, 'get_file_info_df',
                            lambda folder, user_dict, from_raw: calls.append((folder, from_raw)) or file_info_df)
        table.calls = calls
    return table


def test_load_exp_file_info_df_missing_folder_warns(tmp_path):
    table = _loader(tmp_path)
    with pytest.warns(UserWarning, match='not found'):
        df = table.load_exp_file_info_df(dict(EXP_KEY))
    assert len(df) == 0


def test_load_exp_file_info_df_keeps_only_outlines(tmp_path, monkeypatch):
    (tmp_path / 'Raw').mkdir()
    files = pd.DataFrame([dict(kind='outline', field='outline', filepath='a'),
                          dict(kind='response', field='GCL1', filepath='b'),
                          dict(kind='outline', field='outline', filepath='c')])
    table = _loader(tmp_path, files, monkeypatch)
    df = table.load_exp_file_info_df(dict(EXP_KEY))
    assert list(df.filepath) == ['a', 'c']
    assert table.calls == [(os.path.join(str(tmp_path), 'Raw'), True)]


def test_load_exp_file_info_df_no_outlines_warns(tmp_path, monkeypatch):
    (tmp_path / 'Raw').mkdir()
    files = pd.DataFrame([dict(kind='response', field='GCL1', filepath='b')])
    table = _loader(tmp_path, files, monkeypatch)
    with pytest.warns(UserWarning, match='No outline files'):
        df = table.load_exp_file_info_df(dict(EXP_KEY))
    assert len(df) == 0


# ---------------------------------------------------------------- OutlineRel

OD = dict(odx=100., ody=-50., odz=7.)


def _rel_table(eye, orientation_deg, outline_abs_xy=((110., -40.), (90., -60.), (100., -50.))):
    field_rows = [dict(EXP_KEY, field='outline01', absx=110., absy=-40., absz=10.),
                  dict(EXP_KEY, field='outline02', absx=80., absy=-20., absz=3.)]
    abs_table = FakeRel(dict(outline_abs_xy=list(outline_abs_xy)),
                        OutlineAbsField=FakeRel(rows=field_rows, primary_key=list(EXP_KEY) + ['field']))
    part = _PartRecorder()
    table = make_fake(OutlineRelTemplate, ['make'],
                      opticdisk_table=FakeRel(OD), outline_abs_table=abs_table,
                      retina_orientation_table=FakeRel(
                          get_eye_and_orientation=lambda key: (eye, orientation_deg)))
    table.OutlineRelField = lambda: part
    return table, part


@pytest.mark.parametrize('eye,orientation', [('right', 0.), ('left', 30.), ('right', 270.)])
def test_outline_rel_make_relative_and_retinal_coordinates(eye, orientation):
    table, part = _rel_table(eye, orientation)
    table.make(dict(EXP_KEY))
    entry = table.inserted[0]

    rel = np.asarray(entry['outline_rel_xy'])
    np.testing.assert_allclose(rel, [[10, 10], [-10, -10], [0, 0]])
    retina = np.asarray(entry['outline_retina_xy'], dtype=float)
    expected = [get_retinal_position(x, y, orientation, eye) for x, y in rel]
    np.testing.assert_allclose(retina, expected, atol=1e-9)
    # optic disk itself is at the origin of the retina
    np.testing.assert_allclose(retina[2], [0, 0], atol=1e-9)
    # rotation preserves distances to the optic disk
    np.testing.assert_allclose(np.linalg.norm(retina, axis=1), np.linalg.norm(rel, axis=1))

    f1, f2 = part.inserted
    assert f1['field'] == 'outline01' and f2['field'] == 'outline02'
    assert (f1['relx'], f1['rely'], f1['relz']) == (10., 10., 3.)
    assert (f2['relx'], f2['rely'], f2['relz']) == (-20., 30., -4.)
    vd, tn = get_retinal_position(-20., 30., orientation, eye)
    assert f2['ventral_dorsal_pos_um'] == pytest.approx(vd)
    assert f2['temporal_nasal_pos_um'] == pytest.approx(tn)


def test_outline_rel_make_right_eye_no_rotation_signs():
    # Convention of get_retinal_position: +x is ventral, +y is nasal for the right eye
    table, part = _rel_table('right', 0.)
    table.make(dict(EXP_KEY))
    f2 = part.inserted[1]  # relx=-20, rely=30
    assert f2['ventral_dorsal_pos_um'] == pytest.approx(20.)
    assert f2['temporal_nasal_pos_um'] == pytest.approx(30.)


def test_outline_rel_make_left_and_right_eye_mirror_temporal_nasal():
    out = {}
    for eye in ('left', 'right'):
        table, part = _rel_table(eye, 45.)
        table.make(dict(EXP_KEY))
        out[eye] = np.asarray(table.inserted[0]['outline_retina_xy'], dtype=float)
    np.testing.assert_allclose(out['left'][:, 0], out['right'][:, 0])
    np.testing.assert_allclose(out['left'][:, 1], -out['right'][:, 1])


def test_outline_rel_make_unknown_orientation():
    table, part = _rel_table('right', None)
    table.make(dict(EXP_KEY))
    entry = table.inserted[0]
    assert np.isnan(np.asarray(entry['outline_retina_xy'], dtype=float)).all()
    np.testing.assert_allclose(np.asarray(entry['outline_rel_xy']), [[10, 10], [-10, -10], [0, 0]])
    for f in part.inserted:
        assert f['ventral_dorsal_pos_um'] is None and f['temporal_nasal_pos_um'] is None
        assert f['relx'] is not None


def test_outline_rel_make_unknown_eye():
    table, part = _rel_table(None, 0.)
    table.make(dict(EXP_KEY))
    retina = np.asarray(table.inserted[0]['outline_retina_xy'], dtype=float)
    assert np.isnan(retina[:, 1]).all() and np.isfinite(retina[:, 0]).all()
    for f in part.inserted:
        assert f['temporal_nasal_pos_um'] is None and isinstance(f['ventral_dorsal_pos_um'], float)


def test_outline_rel_make_accepts_array_outline():
    # outline_abs_xy may come back from the blob as an (n, 2) array
    table, _ = _rel_table('right', 0., outline_abs_xy=np.array([[110., -40.], [100., -50.]]))
    table.make(dict(EXP_KEY))
    np.testing.assert_allclose(np.asarray(table.inserted[0]['outline_rel_xy']), [[10, 10], [0, 0]])
