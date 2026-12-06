"""RetinalFieldLocationTableParamsTemplate / RetinalFieldLocationFromTableTemplate on tiny CSV files (no database)."""
import copy
import datetime

import datajoint as dj
import matplotlib
import numpy as np
import pytest

from djimaging.tables.location import location_from_table
from djimaging.tables.location.location_from_table import (
    RetinalFieldLocationFromTableTemplate, RetinalFieldLocationTableParamsTemplate,
    prepare_dj_config_location_from_table)
from djimaging.utils.dj_utils import make_hash
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')

STORE = RetinalFieldLocationTableParamsTemplate.store
KEY = dict(experimenter='Smith', date=datetime.date(2024, 1, 2), exp_num=1, field='GCL1', table_hash='h')
DEFAULT_COLS = dict(col_experimenter='experimenter', col_exp_num='exp_num', col_date='date', col_field='field',
                    col_ventral_dorsal_pos='ventral_dorsal_pos', col_temporal_nasal_pos='temporal_nasal_pos')
HEADER = 'experimenter,exp_num,date,field,ventral_dorsal_pos,temporal_nasal_pos'


def _csv(path, lines, header=HEADER):
    path.write_text('\n'.join([header] + list(lines)) + '\n')
    return path


def _table(table_path, **cols):
    params = dict(DEFAULT_COLS, table_hash='h', table_path=str(table_path))
    params.update(cols)
    return make_fake(RetinalFieldLocationFromTableTemplate, ['make'],
                     params_table=FakeRel(params, store=STORE), field_table=None, expinfo_table=None)


# ---------------------------------------------------------------- make: row matching

def test_make_picks_the_matching_row_and_copies_both_axes(tmp_path):
    path = _csv(tmp_path / 'loc.csv', [
        'Smith,1,20240102,GCL2,900,800',
        'Smith,2,20240102,GCL1,700,600',
        'Smith,1,20240103,GCL1,500,400',
        'Jones,1,20240102,GCL1,300,200',
        'Smith,1,20240102,GCL1,-1250.5,310.25',
    ])
    table = _table(path)
    table.make(dict(KEY))
    assert len(table.inserted) == 1
    entry = table.inserted[0]
    assert {k: entry[k] for k in KEY} == KEY
    # values are taken unchanged (sign and unit of the table) from the column of the same axis
    assert entry['ventral_dorsal_pos'] == -1250.5
    assert entry['temporal_nasal_pos'] == 310.25
    assert set(entry) == set(KEY) | {'ventral_dorsal_pos', 'temporal_nasal_pos'}


def test_make_does_not_modify_the_key(tmp_path):
    path = _csv(tmp_path / 'loc.csv', ['Smith,1,20240102,GCL1,1,2'])
    key = dict(KEY)
    _table(path).make(key)
    assert key == KEY


def test_make_without_field_column_matches_on_experiment_only(tmp_path):
    path = _csv(tmp_path / 'loc.csv', ['Smith,1,20240102,whatever,10,-20', 'Smith,2,20240102,whatever,1,1'])
    for field in ['GCL1', 'IPL7']:
        table = _table(path, col_field='')
        table.make(dict(KEY, field=field))
        assert [(e['field'], e['ventral_dorsal_pos'], e['temporal_nasal_pos'])
                for e in table.inserted] == [(field, 10, -20)]


def test_make_no_match_warns_and_inserts_nothing(tmp_path):
    path = _csv(tmp_path / 'loc.csv', ['Smith,1,20240102,GCL2,1,2'])
    table = _table(path)
    with pytest.warns(UserWarning, match='Did not find entry'):
        table.make(dict(KEY))
    assert table.inserted == []


@pytest.mark.parametrize('csv_field', ['GCL01', 'gcl1', 'GCL1 '])
def test_make_field_names_must_match_exactly(tmp_path, csv_field):
    path = _csv(tmp_path / 'loc.csv', [f'Smith,1,20240102,{csv_field},1,2'])
    table = _table(path)
    with pytest.warns(UserWarning, match='Did not find entry'):
        table.make(dict(KEY))
    assert table.inserted == []


def test_make_multiple_matching_rows_raise(tmp_path):
    path = _csv(tmp_path / 'loc.csv', ['Smith,1,20240102,GCL1,1,2', 'Smith,1,20240102,GCL1,3,4'])
    with pytest.raises(AssertionError, match='Multiple rows'):
        _table(path).make(dict(KEY))


def test_make_duplicate_experiment_rows_raise_without_field_column(tmp_path):
    path = _csv(tmp_path / 'loc.csv', ['Smith,1,20240102,GCL1,1,2', 'Smith,1,20240102,GCL2,3,4'])
    with pytest.raises(AssertionError, match='Multiple rows'):
        _table(path, col_field='').make(dict(KEY))


def test_make_nan_cells_in_other_rows_do_not_interfere(tmp_path):
    path = _csv(tmp_path / 'loc.csv', [
        'Smith,1,20240102,,5,6',
        'Smith,1,20240102,GCL2,,',
        'Smith,1,20240102,GCL1,7.5,-8.5',
    ])
    table = _table(path)
    table.make(dict(KEY))
    entry = table.inserted[0]
    assert (entry['ventral_dorsal_pos'], entry['temporal_nasal_pos']) == (7.5, -8.5)


# ---------------------------------------------------------------- make: column mapping

def test_make_maps_columns_via_params(tmp_path):
    header = 'who,num,date,recording,y_pos,x_pos,ventral_dorsal_pos,temporal_nasal_pos'
    path = _csv(tmp_path / 'loc.csv', ['Smith,1,20240102,GCL1,11,22,-1,-1'], header=header)
    table = _table(path, col_experimenter='who', col_exp_num='num', col_field='recording',
                   col_ventral_dorsal_pos='y_pos', col_temporal_nasal_pos='x_pos')
    table.make(dict(KEY))
    entry = table.inserted[0]
    assert (entry['ventral_dorsal_pos'], entry['temporal_nasal_pos']) == (11, 22)


@pytest.mark.xfail(strict=True, reason="BUG: make parses df.date, ignoring the col_date column mapping")
def test_make_maps_date_column_via_params(tmp_path):
    header = 'experimenter,exp_num,rec_date,field,ventral_dorsal_pos,temporal_nasal_pos'
    path = _csv(tmp_path / 'loc.csv', ['Smith,1,20240102,GCL1,3,4'], header=header)
    table = _table(path, col_date='rec_date')
    table.make(dict(KEY))
    assert [(e['ventral_dorsal_pos'], e['temporal_nasal_pos']) for e in table.inserted] == [(3, 4)]


# ---------------------------------------------------------------- make: reading the attached file

@pytest.mark.xfail(strict=True, reason="BUG: the fetched <attach> path is resolved against the store location, "
                                       "not opened where DataJoint extracted it")
def test_make_reads_the_fetched_attachment_not_a_file_in_the_store(tmp_path, monkeypatch):
    # <attach> fetch extracts the file to dj.config['download_path'] (default '.') and returns e.g. 'loc.csv'
    download, store = tmp_path / 'download', tmp_path / 'store'
    download.mkdir()
    store.mkdir()
    _csv(download / 'loc.csv', ['Smith,1,20240102,GCL1,1,2'])
    _csv(store / 'loc.csv', ['Smith,1,20240102,GCL1,99,99'])
    monkeypatch.chdir(download)
    monkeypatch.setitem(dj.config.stores, STORE, dict(protocol='file', location=str(store)))
    table = _table('loc.csv')
    table.make(dict(KEY))
    entry = table.inserted[0]
    assert (entry['ventral_dorsal_pos'], entry['temporal_nasal_pos']) == (1, 2)


# ---------------------------------------------------------------- params table

def test_add_table_inserts_path_mapping_and_hash():
    params = make_fake(RetinalFieldLocationTableParamsTemplate, ['add_table'])
    params.add_table('/data/loc.csv', col_field='', col_date='rec_date')
    entry = params.inserted[0]
    assert entry['table_path'] == '/data/loc.csv'
    assert entry['col_field'] == '' and entry['col_date'] == 'rec_date'
    assert entry['table_hash'] == make_hash(dict(table_path='/data/loc.csv', col_field='', col_date='rec_date'))


def test_add_table_hash_depends_on_path_and_mapping():
    params = make_fake(RetinalFieldLocationTableParamsTemplate, ['add_table'])
    params.add_table('/data/a.csv')
    params.add_table('/data/a.csv')
    params.add_table('/data/b.csv')
    params.add_table('/data/a.csv', col_field='')
    hashes = [e['table_hash'] for e in params.inserted]
    assert hashes[0] == hashes[1]
    assert len(set(hashes)) == 3
    assert all(len(h) <= 63 for h in hashes)


def test_params_definition_uses_store():
    definition = RetinalFieldLocationTableParamsTemplate.definition.fget(
        RetinalFieldLocationTableParamsTemplate.__new__(RetinalFieldLocationTableParamsTemplate))
    assert f'<attach@{STORE}>' in definition


# ---------------------------------------------------------------- key_source and plot

class _Proj:
    def __init__(self, name):
        self.name = name

    def proj(self):
        return self

    def __mul__(self, other):
        return ('join', self.name, other.name)


def test_key_source_joins_fields_and_params():
    table = make_fake(RetinalFieldLocationFromTableTemplate, ['key_source'],
                      field_table=_Proj('field'), params_table=_Proj('params'))
    assert table.key_source == ('join', 'field', 'params')


def test_key_source_unbound_tables_returns_none():
    table = make_fake(RetinalFieldLocationFromTableTemplate, ['key_source'], field_table=None, params_table=None)
    assert table.key_source is None


@pytest.mark.parametrize('key', [None, dict(field='GCL1')])
def test_plot(monkeypatch, key):
    monkeypatch.setattr(location_from_table.plt, 'show', lambda: None)
    rows = [dict(temporal_nasal_pos=1., ventral_dorsal_pos=2.)]
    fake = FakeRel(rows=rows)
    RetinalFieldLocationFromTableTemplate.plot(fake, key=key)
    ax = matplotlib.pyplot.gcf().axes[0]
    assert ax.get_xlabel() == 'temporal_nasal_pos' and ax.get_ylabel() == 'ventral_dorsal_pos'
    assert len(ax.collections) == (1 if key is None else 2)
    np.testing.assert_allclose(ax.collections[-1].get_offsets(), [[1., 2.]])
    matplotlib.pyplot.close('all')


# ---------------------------------------------------------------- dj config

@pytest.fixture
def restore_stores():
    saved = copy.deepcopy(dj.config.stores)
    yield
    dj.config.stores = saved


def test_prepare_dj_config_adds_store_and_keeps_others(tmp_path, restore_stores):
    dj.config.stores['other_store'] = dict(protocol='file', location='/somewhere')
    prepare_dj_config_location_from_table(str(tmp_path))
    assert dj.config.stores[STORE] == dict(protocol='file', location=str(tmp_path))
    assert dj.config.stores['other_store'] == dict(protocol='file', location='/somewhere')
    assert dj.config.get_store_spec(STORE)['location'] == str(tmp_path)


def test_prepare_dj_config_missing_folder_raises(tmp_path, restore_stores):
    before = copy.deepcopy(dj.config.stores)
    with pytest.raises(AssertionError, match='folder'):
        prepare_dj_config_location_from_table(str(tmp_path / 'missing'))
    assert dj.config.stores == before
