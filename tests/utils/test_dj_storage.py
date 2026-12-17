from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import datajoint as dj
import numpy as np

from djimaging.utils.dj_storage import (
    file_store_path,
    load_array,
    local_file_path,
    local_path,
    open_object,
    relative_store_path,
)


def test_load_array_preserves_numpy_array():
    array = np.arange(5)
    assert load_array(array) is array


def test_load_array_materializes_npy_ref():
    array = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    ref = dj.NpyRef(
        {"shape": list(array.shape), "dtype": str(array.dtype), "path": "unused.npy"},
        backend=object(),
    )
    ref._cached = array

    loaded = load_array(ref)

    assert loaded is array
    np.testing.assert_array_equal(loaded.squeeze().copy().astype(np.float64), array.squeeze())


def test_local_path_and_open_object_support_regular_files(tmp_path: Path):
    path = tmp_path / "object.txt"
    path.write_text("payload")

    with local_path(path) as resolved:
        assert resolved == path

    with open_object(path, mode="r") as file:
        assert file.read() == "payload"


def test_local_file_path_resolves_file_object_ref(tmp_path: Path):
    backend = SimpleNamespace(protocol="file", spec={"location": str(tmp_path)})
    ref = dj.ObjectRef(
        path="folder/object.bin",
        size=None,
        hash=None,
        ext=None,
        is_dir=False,
        timestamp=datetime.now(),
        _backend=backend,
    )

    assert local_file_path(ref) == tmp_path / "folder" / "object.bin"


def test_relative_store_path_rejects_paths_outside_store(tmp_path: Path):
    import pytest

    store = tmp_path / "store"
    store.mkdir()
    with dj.config.override(
        stores={"default": "test", "test": {"protocol": "file", "location": str(store)}}
    ):
        assert relative_store_path(store / "folder" / "file.bin", "test") == "folder/file.bin"
        assert file_store_path("folder/file.bin", "test") == store / "folder" / "file.bin"
        assert local_file_path("folder/file.bin", "test") == store / "folder" / "file.bin"
        with local_path("folder/file.bin", "test") as path:
            assert path == store / "folder" / "file.bin"
        with pytest.raises(ValueError, match="outside DataJoint store"):
            relative_store_path(tmp_path / "outside.bin", "test")


def test_relative_store_path_keeps_file_symlinks(tmp_path: Path):
    """A data collection of symlinks to raw files: the link path is stored, not its target (ROI masks and other
    derived files are looked up and written next to the link). Folder links (e.g. to the store) are still resolved."""
    import os

    import pytest

    store = tmp_path / "store"
    (store / "raw").mkdir(parents=True)
    (store / "collection" / "Raw").mkdir(parents=True)
    target = store / "raw" / "Q1_Chirp.smp"
    target.write_bytes(b"x")
    link = store / "collection" / "Raw" / "Q1_gChirp_control_r1.smp"
    try:
        os.symlink(target, link)
        os.symlink(store, tmp_path / "store_link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported here")
    with dj.config.override(
        stores={"default": "test", "test": {"protocol": "file", "location": str(store)}}
    ):
        assert relative_store_path(link, "test") == "collection/Raw/Q1_gChirp_control_r1.smp"
        assert relative_store_path(target, "test") == "raw/Q1_Chirp.smp"
        via_folder_link = tmp_path / "store_link" / "collection" / "Raw" / "Q1_gChirp_control_r1.smp"
        assert relative_store_path(via_folder_link, "test") == "collection/Raw/Q1_gChirp_control_r1.smp"
