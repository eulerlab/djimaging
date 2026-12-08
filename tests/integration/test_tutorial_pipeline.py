import os

import h5py
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from djimaging.tables.classifier_v2.rgc_classifier_v2 import save_classifier_to_file
from djimaging.utils import mask_utils
from djimaging.utils.dj_storage import load_array, local_file_path
from djimaging.utils.mask_format_utils import to_python_format
from tests.fixtures.random_utils import numpy_seed


pytestmark = pytest.mark.skipif(
    os.environ.get("DJ_TEST_MYSQL") != "1",
    reason="requires the MySQL integration-test service",
)


def _check_disconnected_rois(roi_mask_table, restrictions, n_masks):
    """check_disconnected_rois / plot_disconnected_rois run on the stored masks (also used by the motion test)."""
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")

    problems = roi_mask_table.check_disconnected_rois(restrictions, verbose=False)
    assert isinstance(problems, list) and len(problems) <= n_masks
    mask_tab = roi_mask_table._stored_mask_table()
    assert len(mask_tab & restrictions) == n_masks
    roi_mask_table.plot_disconnected_rois((mask_tab & restrictions).keys()[0])
    plt.close("all")


def _check_rescan_adds_presentations_to_existing_field(tutorial_schema, key):
    """Rescanning with only_new_fields=False adds new presentations of fields that already have a RoiMask.

    Simulates a newly added stimulus by removing one non-main presentation mask. The existing main entry
    must not be re-inserted from fetched values (a fetched <filepath> is an ObjectRef and cannot be inserted).
    """
    roi_mask = tutorial_schema.RoiMask()
    main_before = (roi_mask & key).proj("roi_mask_source").fetch1()
    main_mask_before = load_array((roi_mask & key).fetch1("roi_mask"))
    main_pres_key = (roi_mask.RoiMaskPresentation.proj() & (roi_mask & key)).fetch1()
    pres_keys = (roi_mask.RoiMaskPresentation & key).keys()
    new_pres_key = next(pres_key for pres_key in pres_keys if pres_key != main_pres_key)
    new_pres_mask = load_array((roi_mask.RoiMaskPresentation & new_pres_key).fetch1("roi_mask"))
    (roi_mask.RoiMaskPresentation & new_pres_key).delete_quick()

    roi_mask.rescan_filesystem(restrictions=key, verboselvl=0, roi_mask_dir="AutoROIs", only_new_fields=False)

    assert len(roi_mask.RoiMaskPresentation & key) == len(pres_keys)
    np.testing.assert_array_equal(
        load_array((roi_mask.RoiMaskPresentation & new_pres_key).fetch1("roi_mask")), new_pres_mask)
    assert (roi_mask & key).proj("roi_mask_source").fetch1() == main_before
    np.testing.assert_array_equal(load_array((roi_mask & key).fetch1("roi_mask")), main_mask_before)


def test_tutorial_pipeline(tutorial_schema, tutorial_data_dir, dj_test_stores):
    experiment_key = {"experimenter": "synthetic"}

    tutorial_schema.UserInfo().upload_user(
        {
            **experiment_key,
            "data_dir": str(tutorial_data_dir),
            "datatype_loc": 0,
            "animal_loc": 1,
            "region_loc": 2,
            "field_loc": 3,
            "stimulus_loc": 4,
            "cond1_loc": 5,
            "cond2_loc": 6,
            "cond3_loc": 7,
        },
        verbose=0,
    )
    tutorial_schema.RawDataParams().add_params(
        from_raw_data=False, igor_roi_masks="yes", experimenter_list=["synthetic"])

    tutorial_schema.Experiment().rescan_filesystem(restrictions=experiment_key, verboselvl=0)

    processed = dj_test_stores["processed"]
    external_files_before = {path for path in processed.rglob("*") if path.is_file()}
    tutorial_schema.Field().rescan_filesystem(restrictions=experiment_key, verboselvl=0)
    assert {path for path in processed.rglob("*") if path.is_file()} == external_files_before, (
        "Field channel averages must stay in the database"
    )

    tutorial_schema.Stimulus().add_nostim(skip_duplicates=True)
    tutorial_schema.Stimulus().add_chirp(
        spatialextent=1000,
        stim_name="gChirp",
        alias="chirp_gchirp_globalchirp",
        skip_duplicates=True,
    )
    tutorial_schema.Stimulus().add_chirp(
        spatialextent=300,
        stim_name="lChirp",
        alias="lchirp_localchirp",
        skip_duplicates=True,
    )
    with h5py.File(tutorial_data_dir / "resources" / "noise.h5", "r") as h5_file:
        noise_stimulus = h5_file["stimulusarray"][:].T.astype(int)
    tutorial_schema.Stimulus().add_noise(
        stim_name="noise",
        pix_n_x=20,
        pix_n_y=15,
        pix_scale_x_um=30,
        pix_scale_y_um=30,
        stim_path=tutorial_data_dir / "resources" / "noise.h5",
        stim_trace=noise_stimulus,
        skip_duplicates=True,
    )
    tutorial_schema.Stimulus().add_movingbar(skip_duplicates=True)

    external_files_before = {path for path in processed.rglob("*") if path.is_file()}
    tutorial_schema.Presentation().populate(display_progress=False)
    tutorial_schema.RoiMask().rescan_filesystem(
        restrictions=experiment_key,
        verboselvl=0,
        roi_mask_dir="AutoROIs",
    )
    _check_rescan_adds_presentations_to_existing_field(tutorial_schema, experiment_key)
    tutorial_schema.Roi().populate(experiment_key, display_progress=False)

    tutorial_schema.Traces().populate(experiment_key, display_progress=False)
    tutorial_schema.PreprocessParams().add_default(skip_duplicates=True)
    tutorial_schema.PreprocessTraces().populate(experiment_key, display_progress=False)
    tutorial_schema.Snippets().populate(experiment_key, display_progress=False)
    tutorial_schema.Averages().populate(experiment_key, display_progress=False)
    tutorial_schema.ChirpQI().populate(experiment_key, display_progress=False)

    with numpy_seed(42):
        tutorial_schema.OsDsIndexes().populate(experiment_key, display_progress=False)

    external_files_after = {path for path in processed.rglob("*") if path.is_file()}
    assert external_files_after == external_files_before, (
        "Presentation channel averages, ROI masks, traces, snippets, averages, "
        "and response metrics must stay in the database"
    )

    tutorial_schema.RetinaOrientation().populate(experiment_key, display_progress=False)
    tutorial_schema.OpticDisk().populate(experiment_key, display_progress=False)
    tutorial_schema.RelativeFieldLocation().populate(experiment_key, display_progress=False)
    tutorial_schema.RetinalFieldLocation().populate(experiment_key, display_progress=False)

    expected_counts = {
        tutorial_schema.Experiment(): 1,
        tutorial_schema.Field(): 1,
        tutorial_schema.Presentation(): 3,
        tutorial_schema.RoiMask(): 1,
        tutorial_schema.RoiMask.RoiMaskPresentation(): 3,
        tutorial_schema.Roi(): 2,
        tutorial_schema.Traces(): 6,
        tutorial_schema.PreprocessTraces(): 6,
        tutorial_schema.Snippets(): 4,
        tutorial_schema.Averages(): 4,
        tutorial_schema.ChirpQI(): 2,
        tutorial_schema.OsDsIndexes(): 2,
        tutorial_schema.RetinaOrientation(): 1,
        tutorial_schema.OpticDisk(): 1,
        tutorial_schema.RelativeFieldLocation(): 1,
        tutorial_schema.RetinalFieldLocation(): 1,
    }
    count_mismatches = {}
    for table, expected_count in expected_counts.items():
        observed_count = len(table & experiment_key)
        if observed_count != expected_count:
            count_mismatches[table.full_table_name] = {
                "expected": expected_count,
                "observed": observed_count,
            }
    assert not count_mismatches, f"Unexpected table counts: {count_mismatches}"

    _check_disconnected_rois(tutorial_schema.RoiMask(), experiment_key, n_masks=3)

    assert np.all((tutorial_schema.Presentation() & experiment_key).to_arrays("trigger_valid") == 1)
    trigger_report = tutorial_schema.Presentation().check_triggers(experiment_key, only_broken=False)
    assert len(trigger_report) == 3
    assert (trigger_report["issues"] == "").all(), trigger_report["details"].tolist()
    assert len(tutorial_schema.Presentation().check_triggers(experiment_key)) == 0
    assert np.all(np.isfinite((tutorial_schema.ChirpQI() & experiment_key).to_arrays("qidx")))
    assert np.all(np.isfinite((tutorial_schema.OsDsIndexes() & experiment_key).to_arrays("ds_index")))
    assert np.all(np.isfinite((tutorial_schema.OsDsIndexes() & experiment_key).to_arrays("os_index")))

    with numpy_seed(42):
        tutorial_schema.Baden16TracesV3().populate(experiment_key, display_progress=False)
    baden_traces = (tutorial_schema.Baden16TracesV3() & experiment_key).to_dicts()
    assert len(baden_traces) == 2

    # Exercise classifier loading and population with a model trained in this environment.
    train_x = np.zeros((75, 4))
    train_y = np.arange(1, 76)
    classifier = DummyClassifier(strategy="uniform").fit(train_x, train_y)
    classifier_file = tutorial_data_dir / "resources" / "test_classifier.pkl"
    save_classifier_to_file(
        classifier=classifier,
        chirp_feats=np.ones((baden_traces[0]["preproc_chirp"].size, 1)),
        bar_feats=np.ones((baden_traces[0]["preproc_bar"].size, 1)),
        feature_names=["chirp", "bar", "ds", "size"],
        train_x=train_x,
        train_y=train_y,
        y_names={label: str(label) for label in train_y},
        classifier_file=classifier_file,
    )
    tutorial_schema.ClassifierV2().add(classifier_file=classifier_file)
    summary = tutorial_schema.CelltypeAssignmentV2().populate(
        experiment_key, {"classifier_id": 1}, display_progress=False,
    )
    assert summary == {"success_count": 1, "error_list": []}
    assignments = (tutorial_schema.CelltypeAssignmentV2() & experiment_key).to_dicts()
    assert len(assignments) == 2
    for row in assignments:
        np.testing.assert_allclose(row["probs_per_cluster"], np.full(75, 1 / 75))

    # Deploying a modified ROI mask replaces the entry, cascades the delete and only repopulates Roi.
    # The masks come from the Igor h5 files, so write corrected numpy mask files (one ROI removed) first.
    pres_keys = (tutorial_schema.RoiMask.RoiMaskPresentation() & experiment_key).proj().to_dicts()
    pres_files = [
        mask_utils.to_roi_mask_file(
            str(local_file_path((tutorial_schema.Presentation() & key).fetch1("pres_data_file"), "reference")),
            roi_mask_dir="CorrectedROIs", file_format="numpy")
        for key in pres_keys]
    corrected_masks = []
    for key in pres_keys:
        mask = to_python_format(load_array((tutorial_schema.RoiMask.RoiMaskPresentation() & key).fetch1("roi_mask")))
        mask[mask == mask.max()] = 0
        corrected_masks.append(mask)
    tutorial_schema.RoiMask()._save_roi_mask_files(pres_files, corrected_masks)

    tutorial_schema.RoiMask().deploy_roi_mask(
        (tutorial_schema.Field() & experiment_key).proj().fetch1(),
        roi_table=tutorial_schema.Roi(), roi_mask_dir="CorrectedROIs", verbose=False)

    assert len(tutorial_schema.RoiMask() & experiment_key) == 1
    assert len(tutorial_schema.RoiMask.RoiMaskPresentation() & experiment_key) == 3
    assert len(tutorial_schema.Roi() & experiment_key) == 1
    for table in (tutorial_schema.Traces(), tutorial_schema.Snippets(), tutorial_schema.ChirpQI(),
                  tutorial_schema.CelltypeAssignmentV2()):
        assert len(table & experiment_key) == 0, table.full_table_name
