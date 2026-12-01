"""Region: the single origin of `region` (Field, per-region RetinaOrientation and OpticDisk reference it)."""
import pandas as pd
import pytest

from djimaging.tables import core, location
from djimaging.tables.location.optic_disk import select_region_od_files
from djimaging.utils.dj_utils import get_input_tables


class FakeRegion:
    """Stand-in for a bound Region table class: records inserts."""
    rows = []

    def insert(self, rows, skip_duplicates=False, ignore_extra_fields=False):
        assert skip_duplicates and ignore_extra_fields
        FakeRegion.rows.extend(rows)


def _bound(template, **attrs):
    return type(f"Test{template.__name__}", (template,), attrs)


def test_region_definition():
    definition = core.RegionTemplate().definition
    assert get_input_tables(definition) == ['experiment_table']
    assert 'region   :varchar(16)' in definition


def test_field_references_region_table():
    definition = _bound(core.FieldTemplate, region_table=FakeRegion)().definition
    assert '-> self.region_table' in definition
    assert 'region   :varchar' not in definition
    assert core.FieldTemplate().new_primary_keys == ['field', 'region']


def test_field_without_region_table_defines_region():  # legacy
    definition = core.FieldTemplate().definition
    assert 'region   :varchar(16)' in definition
    assert 'region_table' not in definition


def test_field_inserts_regions():
    FakeRegion.rows = []
    field = _bound(core.FieldTemplate, region_table=FakeRegion)()
    exp_key = dict(experimenter='A', date='2022-01-01', exp_num=1, raw_id=1)
    field._insert_regions(exp_key, ['RR', 'LR', 'RR'])
    assert [r['region'] for r in FakeRegion.rows] == ['LR', 'RR']
    assert FakeRegion.rows[0]['exp_num'] == 1


def test_field_without_region_table_inserts_nothing():
    core.FieldTemplate()._insert_regions(dict(exp_num=1), ['RR'])  # no region table bound: no error


def test_retina_orientation_per_region():
    definition = _bound(core.RetinaOrientationTemplate, incl_region=True, region_table=FakeRegion)().definition
    assert get_input_tables(definition) == ['region_table']
    assert 'region   :varchar' not in definition
    assert get_input_tables(core.RetinaOrientationTemplate().definition) == ['experiment_table']


def test_per_region_tables_require_region_table():
    with pytest.raises(ValueError, match='region_table'):
        _ = _bound(core.RetinaOrientationTemplate, incl_region=True)().definition
    with pytest.raises(ValueError, match='region_table'):
        _ = _bound(location.OpticDiskTemplate, incl_region=True)().definition


def test_optic_disk_per_region():
    definition = _bound(location.OpticDiskTemplate, incl_region=True, region_table=FakeRegion)().definition
    assert get_input_tables(definition) == ['experiment_table', 'raw_params_table', 'region_table']
    assert 'region   :varchar' not in definition


def _od_files(*regions):
    return pd.DataFrame(dict(region=list(regions), filepath=[f'od_{i}.h5' for i in range(len(regions))]))


def test_select_region_od_files_by_region():
    df = _od_files('LR', 'RR', None)
    assert list(select_region_od_files(df, 'RR', single_region=False)['filepath']) == ['od_1.h5']
    assert list(select_region_od_files(df, 'N/A', single_region=False)['filepath']) == ['od_2.h5']
    assert len(select_region_od_files(df, 'XX', single_region=False)) == 0


def test_select_region_od_files_single_region_takes_all():
    df = _od_files('OD', None)  # e.g. the alias in the region part of the file name
    assert list(select_region_od_files(df, 'RR', single_region=True)['filepath']) == ['od_0.h5', 'od_1.h5']
    no_region_col = pd.DataFrame(dict(filepath=['od.h5']))
    assert list(select_region_od_files(no_region_col, 'N/A', single_region=False)['filepath']) == ['od.h5']
    assert len(select_region_od_files(pd.DataFrame(), 'RR', single_region=True)) == 0
