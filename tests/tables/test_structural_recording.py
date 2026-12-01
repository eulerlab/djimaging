"""StructuralRecordingTemplate without a database (fake relations), on synthetic ScanM files."""
import shutil

import numpy as np
import pytest

from djimaging.tables.history import StructuralRecordingTemplate
from djimaging.utils import exp_history_utils as ehu
from tests.fixtures import synthetic_scanm
from tests.tables._fake_dj import FakeRel, make_fake
from tests.tables.test_definitions_other_tables import _test_definition

USER = dict(experimenter='synthetic', datatype_loc=0, animal_loc=1, region_loc=2, field_loc=3, stimulus_loc=4,
            opticdisk_alias='od_opticdisk_opticdisc', highres_alias='hq_hr_highresolution_512',
            outline_alias='outline_edge_wings', structure_alias='structure_vessel_vessels', mask_alias='chirp_mb')
KEY = dict(experimenter='synthetic', rec_name='M1_RR_Vessels_3')


@pytest.fixture(scope='module')
def vessel_tile(tmp_path_factory):
    """A synthetic recording renamed as tile 3 of a blood vessel scan."""
    root = synthetic_scanm.generate_tutorial_dataset(tmp_path_factory.mktemp('scanm'))
    pre_dir = root / synthetic_scanm.EXPERIMENT_DAY / synthetic_scanm.EXPERIMENT_NUMBER / 'Pre'
    target = pre_dir / 'SMP_M1_RR_Vessels_3.h5'
    shutil.copy(sorted(pre_dir.glob('*.h5'))[0], target)
    return target


class StackAveragesRecorder:
    def __init__(self):
        self.inserted = []

    def __call__(self):
        return self

    def insert(self, rows):
        self.inserted += [dict(r) for r in rows]


def _fake(h5_file, field_table=None, image_channels=None, key=KEY):
    name_info = dict(h5=ehu.parse_recording_name(str(h5_file), USER), smp=None)
    recording = FakeRel(dict(key, kind=name_info['h5']['kind'], name_info=name_info, h5_file=str(h5_file),
                             smp_file=None, scan_type='xy'), _filepath_store=None)
    exp_history = FakeRel(Recording=recording, userinfo_table=FakeRel(USER))
    return make_fake(StructuralRecordingTemplate, ['make', '_series_key_names'], exp_history_table=exp_history,
                     field_table=field_table, image_channels=image_channels, _from_raw_data=False,
                     StackAverages=StackAveragesRecorder())


def test_definition_StructuralRecordingTemplate():
    _test_definition(StructuralRecordingTemplate)


def test_make(vessel_tile):
    fake = _fake(vessel_tile)
    assert fake.exp_history_table.Recording.rows[0]['kind'] == 'structure'
    fake.make(KEY)
    assert fake.inserted == [dict(KEY, series='Vessels/RR', series_num=3, image_source='h5', image_issue=None)]
    averages = {r['ch_name']: r['ch_average'] for r in fake.StackAverages.inserted}
    assert sorted(averages) == ['wDataCh0', 'wDataCh1', 'wDataCh2']
    assert all(a.ndim == 2 and a.dtype == np.float32 for a in averages.values())


def test_make_with_field_table_and_channels(vessel_tile):
    fake = _fake(vessel_tile, field_table=FakeRel(new_primary_keys=['field', 'region', 'cond1']),
                 image_channels=('wDataCh0',))
    fake.make(KEY)
    assert fake.inserted[0]['series'] == 'Vessels/RR/control'  # labelled like the fields
    assert [r['ch_name'] for r in fake.StackAverages.inserted] == ['wDataCh0']


def test_make_optic_disc(vessel_tile):
    od_file = vessel_tile.with_name('SMP_M1_RR_OD.h5')
    shutil.copy(vessel_tile, od_file)
    key = dict(KEY, rec_name='M1_RR_OD')
    fake = _fake(od_file, key=key)
    assert fake.exp_history_table.Recording.rows[0]['kind'] == 'od'
    fake.make(key)
    assert fake.inserted == [dict(key, series='optic disc', series_num=None, image_source='h5', image_issue=None)]
    assert len(fake.StackAverages.inserted) == 3


def test_kinds():
    assert StructuralRecordingTemplate.kinds == ('od', 'outline', 'structure')


def test_make_unreadable_file(tmp_path):
    fake = _fake(tmp_path / 'SMP_M1_RR_Vessels_3.h5')  # missing file: inserted without image, not retried
    fake.make(KEY)
    row = fake.inserted[0]
    assert row['series'] == 'Vessels/RR' and row['image_source'] is None and 'SMP_M1_RR_Vessels_3.h5' in \
        row['image_issue']
    assert fake.StackAverages.inserted == []
