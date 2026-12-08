"""Field: unreadable files are skipped (next file of the field), unreadable fields do not abort the experiment."""
import pandas as pd
import pytest

from djimaging.tables.core import field as field_module
from djimaging.tables.core.field import FieldTemplate, NoReadableFileError
from tests.tables._fake_dj import make_fake


class FakeRecording:
    def __init__(self, filepath, **kwargs):
        if 'corrupt' in filepath:
            raise OSError('Unable to synchronously open file (file signature not found)')
        self.filepath = filepath


@pytest.fixture
def fake_recording(monkeypatch):
    monkeypatch.setattr(field_module, 'ScanMRecording', FakeRecording)


def _load(filepaths, **kwargs):
    return FieldTemplate.__dict__['_load_first_file_wo_error'].__func__(
        filepaths=filepaths, setupid='1', date=None, **kwargs)


def test_load_uses_next_file(fake_recording):
    with pytest.warns(UserWarning, match='Trying b.h5 instead'):
        rec = _load(['corrupt.h5', 'b.h5'])
    assert rec.filepath == 'b.h5'


def test_load_raises_if_no_file_readable(fake_recording):
    with pytest.warns(UserWarning):
        with pytest.raises(NoReadableFileError, match='corrupt1.h5') as e:
            _load(['corrupt1.h5', 'corrupt2.h5'])
    assert 'corrupt2.h5' in str(e.value)


def test_add_entries_skips_unreadable_field(fake_recording):
    file_info_df = pd.DataFrame(dict(field=['GCL1', 'GCL2', 'GCL2'], region='LR', kind='response', mask_order=1,
                                     filepath=['corrupt_GCL1.h5', 'corrupt_GCL2_chirp.h5', 'GCL2_mb.h5']))
    added = []
    fake = make_fake(FieldTemplate, ['_add_entries'], incl_region=True, new_primary_keys=['field', 'region'],
                     load_exp_file_info_df=lambda key: file_info_df, _insert_regions=lambda key, regions: None,
                     _add_entry=lambda field_key, filepaths, **kw: added.append(
                         (field_key['field'], FieldTemplate.__dict__['_load_first_file_wo_error'].__func__(
                             filepaths=filepaths, setupid='1', date=None).filepath)))
    with pytest.warns(UserWarning, match="Skipping field .*GCL1"):
        fake._add_entries(dict(experimenter='x'), only_new=False, verboselvl=0, suppress_errors=False,
                          restr_headers=None, allow_user_input=False)
    assert added == [('GCL2', 'GCL2_mb.h5')]
