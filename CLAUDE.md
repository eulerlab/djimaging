# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`djimaging` is a library of reusable **DataJoint 2** table templates (and helpers) for 2-photon imaging pipelines of the Euler lab. It targets a shared MySQL 8 server; there is no local DB setup. Python >=3.11, dependencies managed with [uv](https://docs.astral.sh/uv/) (`uv.lock`, `.venv` present).

## Commands

```bash
uv pip install -e .                  # install editable; extras: ".[autorois]", ".[rf]", ".[cascade]", ".[dev]"
uv run pytest -v tests --ignore=tests/integration       # unit tests (what the python-app CI runs; also runs flake8)
uv run pytest tests/utils/test_x.py::test_name          # single test
DJIMAGING_TEST_DATA=X:/Data/DataJointTestData uv run pytest tests --ignore=tests/integration
                                                 # real test data (default <repo>/test_data); tests skip if missing
DJ_TEST_MYSQL=1 uv run pytest -q tests/integration      # MySQL integration tests; needs a MySQL server
                                                 # (DJ_TEST_CONFIG=<dj config file>, else env DJ_HOST/DJ_PORT/DJ_USER/DJ_PASS,
                                                 # defaults 127.0.0.1:3306 root/datajoint; DJ_TEST_SCHEMA=<prefix> names the
                                                 # schemas <prefix>_tutorial/_motion/_motion_refine/_stimulator/_history, the run aborts
                                                 # if one exists; only schemas created by the run are dropped)
python3 make_project.py <project> [--blocks basic,rf_sta | --all] [--target-dir PATH]   # standalone project (default ../djimaging-projects/<project>): installable package dji_<project> with schema, settings.py and numbered notebooks 01_setup, 02_roi_masks, 03_traces, 04_<block>... built from the chosen table blocks; never overwrites files
```

`pyproject.toml` turns DataJoint v1-style `fetch()` and `ERD` deprecation warnings into **errors** in pytest — use the v2 API (`fetch1`, `to_dicts`/`to_arrays`, etc.).

## Architecture

- **`djimaging/tables/<area>/`** — the core of the repo: table *templates* (e.g. `core`, `response`, `receptivefield`, `classifier`, `classifier_v2`, `color_flicker`, `ipl`, `location`, `motion_correction`, `spike_estimation`, `misc`). Each is an abstract `dj.Manual/Imported/Computed/Lookup` subclass named `*Template`. Its `definition` is a property, and upstream dependencies are declared as abstract properties (e.g. `field_table`, `userinfo_table`) that are filled in by the concrete schema. `_new_table_example.py` shows the canonical pattern (`make` fetches via `fetch1`, delegates computation to a function outside `make`, then inserts).
- **`djimaging/schemas/`** — *example* schemas that wire templates together by subclassing them under `@schema` and binding the abstract table attributes (`core_schema`, `full_rgc_schema`, `rf_glm_schema`, `tutorial_schema`). Users copy these into their own project, or generate a custom schema with `make_project.py` from the table blocks in `djimaging/schemas/blocks/` (`core`, `history`, `motion`, `motion_refine`, `basic`, `location`, `classifier`, `rf_sta`, `rf_glm`, `rf_movie`, `stimulator`, `mouse_cam`, `stimulator_delay`, `mb_direction`, `rf_offset`, `stim_offset`, plus the notebook-only `cellviz`; `core_schema` re-exports `blocks/core`). The `history` block (`ExpHistory`, `ExpHistoryField`, `StructuralRecording`, `ExpHistoryStimLog`, QDSpy logs) registers every recording, independent of stimuli (`StructuralRecording`: optic disc, outline and other structural recordings such as blood vessel tiles, which are never Fields, with their images; kinds come from the `UserInfo` aliases; the optic disc position of the location tables stays in `OpticDisk`); whether a recording is *listed* (may become a `Presentation` and get traces) is decided only by `djimaging.utils.stimulus_listing`. The optional `motion_refine` block (requires `motion`) inserts `RefinedRoiMask` before `MotionRoiMask` and sets `MotionRoiMask.refined_roi_mask_table`; without it `MotionRoiMask` starts from the drawn `RoiMask` mask. The `motion` block switches core into motion mode by code substitution in `make_project.py`: motion tables are inserted before `Traces`, `RoiMask` gets `_presentation_masks = False` (no `RoiMaskPresentation`; `MotionRoiMask` replaces it) and `Traces` gets `_include_motion_correction = True`; method and validation in `docs/motion_qc.md`. Each schema block has a matching percent-format notebook part in `djimaging/notebooks/blocks/` (plus `preamble`, `overview`, `cleanup`), so the generated notebooks only contain cells for tables in the schema: `core` is split into `01_setup`/`02_roi_masks`/`03_traces`, other blocks go where their `notebook` key in `BLOCKS` says (`'own'` = a numbered notebook of their own, titled by the part's first `# # ` heading); every notebook must be runnable on its own (shared helpers like `plot_if_data` come from `djimaging.utils.dj_utils` via the preamble). Register new blocks in `BLOCKS` in `make_project.py` (`description`, `requires`, optional `notebook`, `extras`); schemas are created with `dj.Schema()` and activated later through `djimaging.utils.dj_utils.activate_schema`. The core chain is UserInfo → RawDataParams → Experiment → (Region →) Field → Stimulus/Presentation → ROI/Traces → Snippets/Averages → analyses. `Region` (filled by `Field` from the file names) is the only table that defines `region`; per-region tables (`RetinaOrientation`, `OpticDisk` with `incl_region`) reference it, because DataJoint 2 cannot join or cascade-delete through two tables that each define their own `region` (different lineage).
- **Setup-dependent parameters** (stimulator delay, scan width, light artifact rows) come from `Stimulator`/`ImagingSetup` via `ExperimentStimulator`/`ExperimentImagingSetup` when bound (`RecordingSetupMixin` in `tables/core/setup_params.py`; `make_project.py` inserts the `stimulator` block before `Field`), else from the `setupid` constants in `utils/scanm/setup_utils.py`.
- **Stimulator delay** (trigger → light on the retina, added to all trigger times): `djimaging/utils/scanm/stimulator_delay.csv` (photodiode measurements; provenance and the 2026-12 light-artifact check in `docs/stimulator_delay.md`). `LightArtifactDelay` (block `stimulator_delay`, `djimaging/utils/light_artifact.py`) measures it from the light artifact of the raw chirp `.smp` files and proposes a value per `Stimulator` row; it only checks, the pipeline uses `Stimulator`.
- **Stimulus center offset** (`Stimulator.offset_relx_um`/`offset_rely_um`): `NoiseStimOffset` and `MbStimOffset` (block `stim_offset`, `djimaging/utils/stim_offset.py`) estimate it from the mean RF - ROI offset per presentation (noise RFs; moving bar RF centers from the response timing per direction) and propose a value per `Stimulator` row; they only log, nothing is corrected.
- **Stimulus geometry** comes only from `Stimulator`/`ExperimentStimulator` (`djimaging/tables/stimulator/`, conventions and documented setup transforms in `djimaging/utils/stimulator.py`); no `setupid` branches for stimulus geometry. Noise stimuli must declare `stim_dict['array_to_screen']`.
- **`djimaging/utils/`** — computation and IO helpers kept separate from tables (trace/snippet/filter/mask utils, `motion/` (registration, structural-channel cleaning, z proxy, trust, per-ROI shifts), `scanm/` and `qdspy/` file readers, `receptive_fields/`, `dj_storage.py` for object/array references, `dj_utils.py`).
- **`djimaging/autorois/`** — optional ROI detection (U-Net, finetuned Cellpose3, MEDIAR, correlation maps, autoshift); needs the `autorois` extra; the Cellpose3 and MEDIAR models additionally need `cellpose` / `mediar`, which are deliberately not dependencies (numpy conflicts, see README). The default model set is only the latest UNet (+ CorrRoiMask); others must be requested via `load_default_autorois_models(models=[...])`. Training code lives in the separate `autorois` repo; here is inference only. Model weights (`Resources/AutoROIs/models/{UNET,CELLPOSE3,MEDIAR}_v0.2.0`) are in the `reference` store.
- **`djimaging/cellviz/`** — CellViz, an opt-in, read-only viewer of one field (notebook viewer + MP4 export); it
  adds no table and changes no pipeline file. Entry point `CellViz.from_schema(schema, field_key)` (schema module,
  `globals()` or `dj.Schema`; tables found by example-schema names, `dj_adapter.SCHEMA_NAMES`; partial field keys are
  resolved by `dj_adapter.resolve_field_key`). Data loading (`offline.LocalFieldSource` for local ScanM files,
  `dj_adapter.DataJointFieldSource` for stored results) is separate from rendering (`render.CellVizFigure`, shared by
  `viewer.CellViz` and `export.export_mp4`). Arrays are kept in display orientation `[y, x]` / `(t, y, x)`; ROI IDs
  come only from the mask labels; all sync is by timestamp. HighRes is registered to the functional field by image
  correlation (`registration.py`), because the scans are not always centred alike. The trial mean ± SD panel
  (`trials.py`) cuts repeats with the pipeline's `split_trace_by_reps` (same `ntrigger_rep`, trigger delay,
  `Snippets._pad_trace`) and never pools moving-bar directions. Per-frame drawing is blitted: per-frame artists are
  drawn over a cached background, so everything that must appear above the movie (field overlays `render.OVERLAYS`,
  selected outlines, ROI labels) is redrawn per frame too; avoid per-frame Matplotlib text (slow in Agg), use
  `TextStamp`, and draw many outline segments as one path (`_segments_patch`). MP4 exports go to
  `<processed store>/cellviz/<schema>` (outside DataJoint's `_hash`/`_schema` GC folders), never into the `reference`
  store. In projects it is the `cellviz` block of `make_project.py`: notebook part only (`schema=False` in `BLOCKS`, no
  schema part), last numbered notebook; optional deps in the `cellviz` extra.
- **`djimaging/user/`** — personal project folders, not under version control.
- **`djimaging/tables/spike_estimation/`** — Cascade spike inference; Cascade is deliberately not a dependency (not on PyPI, its `setup.py` pins Python 3.7 / TF 2.3, models live in its repo): `CascadeSpikes.populate` imports `cascade2p` from the git checkout in `CascadeParams.cascade_folder` (needs commit `bcc0014`+, else predictions are shifted by one frame, Cascade issue #90; it warns and stores the commit in `cascade_commit`). Setup in README.
- **`djimaging/user/`** — legacy personal project folders (git-ignored, imported as `djimaging.user.<project>`); still supported, but `make_project.py` now creates standalone projects outside the repo.

## DataJoint 2 storage conventions

Configured via a JSON config (template: `djimaging/djconfig/djconf_template.json`, never commit personal configs). Store roles:
- `reference` store (`<filepath@reference>`): read-only references to externally managed acquisition/stimulus/model files; paths must be relative to the common reference root.
- Small arrays/objects (traces, snippets, masks, small analyses) → `<blob>` (in the DB).
- Large arrays/objects (stimulus/population matrices, full STRFs, correlation maps, models) → `<npy@processed>` / `<blob@processed>` in the writable `processed` store.

## Notes

- `scikit-learn` is pinned to `==1.7.2` and numpy >=2 because saved classifier pickles depend on them; don't bump casually.
- `scanm-support` is installed from a git URL (see `[tool.uv.sources]`).
- Main branch of the repo for PRs is `main`.
