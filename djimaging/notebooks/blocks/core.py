# %% [markdown]
# # Core: Data import
#
# The first tables describe *where* your data is and *how* to read it.
#
# - `UserInfo`: Who recorded the data and where the data folder is. Also defines how the folder structure maps to
#   animal, region, field, stimulus, and conditions.
# - `RawDataParams`: Parameters for reading the raw data files (e.g. which data type, which channels).

# %%
reference_root = Path(dj.config.get_store_spec('reference')['location'])

userinfo = {
    'experimenter': 'TestUser', # Replace this if you want to use your own data
    'data_dir': str(reference_root / 'Data/DataJointTestData/xy-RGCs'), # Replace the relative dataset path for your data
    'datatype_loc': 0,
    'animal_loc': 1,
    'region_loc': 2,
    'field_loc': 3,
    'stimulus_loc': 4,
    'cond1_loc': 5,
    'cond2_loc': 6,
    'cond3_loc': 7,
}

assert os.path.isdir(userinfo['data_dir'])

# %%
UserInfo().upload_user(userinfo)
UserInfo()

# %%
# Plot the data files in the selected folder
UserInfo().plot1(key=None, show_pre=False, show_raw=False, show_header=True)

# %% [markdown]
# ### Raw data parameters
#
# `RawDataParams` defines how your recordings are read. There is no default that fits all data, so set these two:
#
# - `from_raw_data`: Which files to read the imaging stacks from.
#   `True`: the raw ScanM files (`.smp`, in the `raw_data_dir` of `UserInfo`).
#   `False`: the preprocessed Igor files (`.h5`, in the `pre_data_dir` of `UserInfo`).
# - `igor_roi_masks`: Where the ROI masks come from.
#   `'yes'`: the masks drawn in Igor and stored in the `.h5` files.
#   `'no'`: ignore Igor masks, use mask files only (e.g. from AutoROIs or the ROI canvas).
#   `'either'`: per field, the mask file if there is one, else the Igor mask.
#   `'init'`: the database is filled from mask files, Igor masks only serve as starting mask in the ROI canvas.
#   See the ROI masks notebook for details.

# %%
from_raw_data = __FROM_RAW_DATA__
igor_roi_masks = __IGOR_ROI_MASKS__

RawDataParams().add_params(from_raw_data=from_raw_data, igor_roi_masks=igor_roi_masks)
RawDataParams()

# %% [markdown]
# ## Experiments and fields
#
# - `Experiment`: One entry per recorded animal/preparation, including meta data (animal, indicator, pharmacology).
# - `Field`: One entry per imaged field (a scan region of the recording), found by scanning the data folder.
#   It also fills `Region` with the regions of each experiment (region part of the file names, e.g. pieces of the
#   retina; 'N/A' if there is none).
# - `RetinaOrientation`: Eye and orientation of the retina in the chamber, read from the experiment header. All
#   retinal coordinates (locations, moving bar directions) use it. Unknown values are NULL; correct wrong ones with
#   `RetinaOrientation().set_manual(key, eye='left', orientation_deg=90)`.

# %%
Experiment().rescan_filesystem(verboselvl=2)
Experiment()

# %%
Field().rescan_filesystem(verboselvl=2)
Field()

# %%
RetinaOrientation().populate(display_progress=True)
RetinaOrientation() & "eye IS NULL OR orientation_deg IS NULL OR source != 'header'"  # entries to check

# %%
# If you call plot1 on a djimaging table, it will plot the given key.
# If you pass key=None or no key it will pick a key at random.
# This is implemented for most core tables and can be useful to get a quick impression of the data.
plot_if_data(Field(), key=None)

# %% [markdown]
# ## Stimuli and presentations
#
# - `Stimulus`: Definitions of the stimuli you used (chirp, moving bar, noise, ...), including the stimulus trace
#   and how many triggers belong to one repetition.
# - `Presentation`: One entry per presentation of a stimulus in a field, with trigger times and scan info.
#   Contains the data that is shared by all ROIs of the field.
#
# ### QDSpy identifiers of the stimuli (`stim_hash_list`, `stim_name_list`)
#
# **Why it matters**: recordings are assigned to a `Stimulus` by the stimulus part of their file name (`alias`).
# Which QDSpy script was actually shown is only known from the QDSpy logs. `PresentationLog` (history block) links
# each presentation to its log entry, first by the md5 hash of the QDSpy script (`stim_hash_list`), then by its file
# name (`stim_name_list`). Without them, no presentation is linked to its log, so e.g. the moving bar version (which
# decides the bar directions on the retina, `MovingBarVersion`) and the exact stimulus timing are unknown.
#
# **Where to find them**: every stimulus start in a QDSpy log file (`Resources/__Setup_<id>/log files` in the
# reference store) lists the script file name and its md5 hash. After `QdsPyLog` is populated (history block),
# the cell "Logged QDSpy stimuli" there lists all logged scripts of your experiments and whether a `Stimulus` below
# claims them. Script versions and their conventions are documented in the QDSpy-stimuli-Documentation repo.
# You can add identifiers later: update the `stim_dict` of the `Stimulus` entry and populate `PresentationLog` again.
#
# The lists below are the versions of the Euler lab's standard RGC stimuli (as in all_gcl_v2). Remove what you did
# not use and add your own versions; an empty list means the stimulus is not matched to the logs.

# %%
# To compute receptive fields, the noise stimulus trace must be loaded and set!
import h5py

noise_file = reference_root / 'Resources/Stimulus/noise.h5'

with h5py.File(noise_file, "r") as f:
    noise_stimulus = f['stimulusarray'][:].T.astype(int)

# %%
# Global chirp, 1000 um. Versions:
# - f124bb886d58ff93a1e1d4448d76e979: standard (setup 1: Dominic, Tom, Ryan, Nadine; setup 3: Katrin)
# - a54b9cb714cb964bbec150c6b2205929: as f124bb88, but resets the background to black at the beginning (Flo)
# Not included: 2259330f4015ea49d3dc2d7241d4b43d (800 um; Chenchen, Klaudia, Tom), add it here if you pool 800 um.
GCHIRP_HASHES = ["f124bb886d58ff93a1e1d4448d76e979", "a54b9cb714cb964bbec150c6b2205929"]
GCHIRP_NAMES = ["Chirp", "RGC_Chirp"]

# Local chirp, 300 um: no standard versions known, add the ones of your logs
LCHIRP_HASHES = []
LCHIRP_NAMES = []

# Moving bar (RGC_MovingBar and DS scripts); versions and their directions: Stimulus.add_movingbar and MovingBarVersion
MOVINGBAR_HASHES = ["a574d90497d97ff9b93381f6b2eb207d", "31ca3c0d0ce464357ee7a7f5b57849c5",
                    "bc083a0411701c4141e7b55f6a9c898b"]
MOVINGBAR_NAMES = ["RGC_MovingBar", "RGC_MovingBar_2", "DS"]

# Dense noise. The standard RGC noise of the lab (Noise_RGC, DN) has 40 um pixels:
#   hashes 193b854eefc34b8d606b3b9ff20be394, 04ffdaff3608c3fd9c753dd9ff0eca82, 521d77a52eff75053da309ada99d1156.
# They only belong here if your noise below has the same geometry (pix_scale 40 um, offset -20 um), so they are not set.
NOISE_HASHES = []
NOISE_NAMES = []

# %%
Stimulus().add_nostim(skip_duplicates=True)
Stimulus().add_chirp(spatialextent=1000, stim_name='gChirp', alias="chirp_gchirp_globalchirp",
                     stim_hash_list=GCHIRP_HASHES, stim_name_list=GCHIRP_NAMES, skip_duplicates=True)
Stimulus().add_chirp(spatialextent=300, stim_name='lChirp', alias="lchirp_localchirp",
                     stim_hash_list=LCHIRP_HASHES, stim_name_list=LCHIRP_NAMES, skip_duplicates=True)
Stimulus().add_noise(
    stim_name='noise',
    pix_n_x=20,
    pix_n_y=15,
    pix_scale_x_um=30,
    pix_scale_y_um=30,
    offset_x_um=-15,
    offset_y_um=-15,
    stim_path=noise_file,
    stim_trace=noise_stimulus,
    array_to_screen={'x': '+y', 'y': '+x'},  # Axes of noise.h5 (transposed) on the QDSpy screen, used by RfRoiOffset
    stim_hash_list=NOISE_HASHES,
    stim_name_list=NOISE_NAMES,
    skip_duplicates=True,
)
Stimulus().add_movingbar(
    ntrigger_rep=1,
    trial_info=[dict(name=d, ntrigger=1) for d in (0, 180, 45, 225, 90, 270, 135, 315)],
    bardx=300,
    bardy=1000,
    velumsec=1000,
    tmovedurs=4.0,
    stim_hash_list=MOVINGBAR_HASHES,
    stim_name_list=MOVINGBAR_NAMES,
    skip_duplicates=True,
)

# %%
# Add custom stimulus if needed, with its QDSpy identifiers (see above)
# Stimulus().add_stimulus(stim_name='my_stimulus', alias="stimname_stimnameabbr_alternativename", isrepeated=True, ntrigger_rep=6,
#                         trial_info=[dict(name=d, ntrigger=1) for d in range(1, 7)],
#                         stim_dict=dict(stim_hash_list=["<md5 from the QDSpy log>"], stim_name_list=["<QDSpy file name>"]),
#                         skip_duplicates=True)

# %%
Stimulus()

# %%
Presentation().populate(processes=20, display_progress=True)
Presentation()

# %%
plot_if_data(Presentation(), key=None)

# %% [markdown]
# # Core: ROIs
#
# - `RoiMask`: The ROI mask of a field (which pixels belong to which ROI). Masks are drawn manually and/or
#   proposed by AutoROIs and saved to files, which are then loaded into the table.
# - `Roi`: One entry per ROI, derived from the masks.
#
# Without ROI masks, all following sections stay empty.
#
# ## How ROI masks get into the database
#
# `RoiMask` is a manual table, and ROI masks are never computed inside the database. A mask always originates
# from a **file**, and the table then reads that file in:
#
# 1. **Create a mask.** Either let AutoROIs propose masks for all fields without one with
#    `RoiMask().create_missing_roi_masks(...)` (no GUI, see below), or draw a mask with
#    `RoiMask().draw_roi_mask(...)`. The latter opens an interactive canvas (`start_gui()`) on the recording stacks
#    of one field. You can start from an AutoROIs proposal or from an existing mask, clean it up by hand, and, if
#    the field has several presentations, shift the mask to match each of them.
# 2. **Save to a file.** `create_missing_roi_masks` and saving in the canvas write one mask file per presentation,
#    next to the recording file, in the sub-directory `roi_mask_dir` (here `AutoROIs`). The format is set by
#    `_roi_file_format` of the table:
#    `'numpy'` (`.npy`, recommended) or `'pickle'` (`.pkl`, for older masks). Nothing is written to the database yet.
# 3. **Load the files into the database** with `RoiMask().rescan_filesystem(roi_mask_dir=...)`. For each new field,
#    this reads the mask of every presentation, uses the mask of the preferred presentation (see `mask_alias` and
#    `highres_alias` in `UserInfo`) as the field mask (`RoiMask`), and stores one entry per presentation in
#    `RoiMask.RoiMaskPresentation`, together with how it relates to the field mask (`as_field_mask`: `same`,
#    `shifted` by `shift_dx`/`shift_dy`, or `different`).
#
# Masks drawn in Igor are an alternative source: if `igor_roi_masks` in `RawDataParams` allows it, the mask is read
# from the `.h5` recording file instead of a mask file. With `igor_roi_masks='either'` this is decided per field: a mask
# file is used if one exists, otherwise the Igor mask. (Tables created before `'either'` existed need
# `RawDataParams().alter()` before they accept this value.)
#
# Each entry records where its mask came from in `roi_mask_file` (path relative to the `reference` store) and
# `roi_mask_source` (`igor_h5`, `numpy`, `pickle` or `other`). Masks that are already in the database are not
# overwritten by a rescan; `RoiMask().check_filesystem_consistency()` tells you if a file was changed afterwards.

# %%
# If you have saved some of your AutoROIs ROI masks you can load them here.
RoiMask().rescan_filesystem(verboselvl=2, roi_mask_dir='AutoROIs')
RoiMask()

# %%
# Find all the fields that still require a ROI mask.
missing_fields = RoiMask().list_missing_field()
print(f"{len(missing_fields)} fields without ROI mask")

# %% [markdown]
# ## AutoROIs models
#
# AutoROIs proposes a ROI mask for a field, which you can then clean and correct by hand in the ROI canvas.
# Several models are available. They differ in how they work, what they need (extras of the `djimaging` package),
# and how much memory they use. Select them by name in `RoiMask().create_missing_roi_masks(model=...)`,
# `load_default_autorois_models(models=[...])` or `RoiMask().draw_roi_mask(autorois_models=[...])`.
#
# | Name | Type | Input | Extra | Memory |
# |---|---|---|---|---|
# | `CorrRoiMask` | classical (pixel correlations) | ch0 stack | - | low, CPU only, slow on large fields |
# | `UNet_v1` | U-Net, first version (v0.1.0) | ch0 + ch1 averages | `autorois` | moderate |
# | `UNet` | U-Net, retrained (v0.2.0), **default** | ch0 average | `autorois` | moderate |
# | `Cellpose3_cyto2` | Cellpose 3 finetuned from `cyto2` | ch0 average | separate install, see README | moderate |
# | `Cellpose3_cyto3` | Cellpose 3 finetuned from `cyto3` | ch0 average | separate install, see README | moderate |
# | `MEDIAR` | MEDIAR (transformer), finetuned | ch0 average | separate install, see README | high (about 0.5 GB of weights) |
#
# - **`CorrRoiMask`**: Needs no weights and no training data. It seeds ROIs at pixels whose time course is highly
#   correlated with their neighbours and grows them while they stay correlated and below a maximum area. The
#   parameters depend on the cell type (`kind='default_rgc'`, `'default_bc'`, `'default_ac'`), and it is the only
#   model available for bipolar and amacrine cells.
#   **For photoreceptors**, use `kind='default_pr'` or `kind='default_pr_watershed'`. These use a multi-scale
#   correlation map (correlations at pixel shifts of 1 to 3) and seed ROIs at local maxima that stand out from their
#   neighbourhood. `'default_pr'` grows the ROIs from the seeds, `'default_pr_watershed'` uses a watershed on the
#   correlation map instead. The two give similar results, `'default_pr'` was slightly better in first tests. Both
#   are loaded under the name `CorrRoiMask`, so only one of them can be loaded at a time.
# - **`UNet`, `UNet_v1`**: Instance segmentation in the style of Panoptic-DeepLab. The network predicts foreground,
#   offsets to the ROI centres and a centre heat map; pixels are assigned to the closest centre. `UNet` was retrained
#   on a larger dataset and uses only ch0, `UNet_v1` uses ch0 and ch1. Use `UNet` unless you want to compare.
# - **`Cellpose3_cyto2`, `Cellpose3_cyto3`**: [Cellpose](https://github.com/MouseLand/cellpose) predicts flow fields
#   that point to cell centres. We finetuned two base models on human ROI masks. The expected ROI diameter is set in
#   um and converted to pixels with the pixel size.
# - **`MEDIAR`**: A transformer-based cell segmentation model (MiT-b5 encoder), finetuned on human ROI masks. The
#   image is resized to 512x512 for the network. It is the largest and slowest model.
#
# **Note:** `Cellpose3_*` and `MEDIAR` need packages (`cellpose`, `mediar`) that are not installed with djimaging,
# because they conflict with the up-to-date `numpy` (`mediar` pins `monai==1.4.0` which needs `numpy<2`, and
# `cellpose` 3.x needs `numpy<2.1`). You have to install them yourself, preferably in a separate environment
# (see the README). `UNet`, `UNet_v1` and `CorrRoiMask` only need the extra `autorois`.
#
# `create_missing_roi_masks` loads only the model you ask for and releases it when it is done. The default
# `load_default_autorois_models()` loads `UNet` and `CorrRoiMask`. Loaded models stay in memory (the neural
# networks may also occupy GPU memory) for as long as they are referenced, and the ROI canvas keeps a reference to
# the models it was given. To keep memory low, therefore, only load the models you want to use, and release the
# canvas and the models before loading the next ones (see `free_memory()` below).

# %% [markdown]
# ## Check the size of the light artifact
#
# The top rows of every field are corrupted by the stimulus light (the *light artifact*). ROIs must not extend into
# them, so the cleaning steps below remove these rows from the masks, and the AutoROIs models ignore them. How many
# rows that are is taken from the setup (`npixartifact`), but the real artifact can be **larger than expected**, e.g.
# with a different laser power or after a change of the setup. **Check it once for your data**, before you create or
# correct masks.
#
# `RoiMask().plot_light_artifact(...)` shows the rows at the top of a field: the stack average and three row
# profiles (mean, temporal standard deviation, and correlation with the next row). Inside the artifact the rows are
# far stronger and more correlated than the tissue below, and the profiles step at its edge. The gray dashed line is
# the setup value, the red line your candidate `n_artifact`. Choose the first row after the step. With
# `restrictions=...`, the profiles of several fields are overlaid, so you can pick one value for all of them. If the
# value differs from the setup value, pass it as `n_artifact` to `create_missing_roi_masks` and
# `correct_roi_masks`.
#
# **Note:** the plot loads the recording of each field, so a large `restrictions` takes a while.

# %%
# Check the light artifact of one field (first field if no field_key is given)
RoiMask().plot_light_artifact(field_key=None, n_max=15, n_artifact=None)

# %%
# Check several fields at once, to choose one value for all of them
# RoiMask().plot_light_artifact(restrictions=dict(experimenter='Ran'), n_max=15, n_artifact=None, max_fields=20)

# %%
# Number of light artifact rows for all following steps. None: use the setup value.
n_artifact = None

# %% [markdown]
# ## Generate the missing ROI masks with AutoROIs
#
# `RoiMask().create_missing_roi_masks(...)` runs an AutoROIs model on every field that has no ROI mask yet, without
# the ROI canvas. For each field it
#
# 1. loads the recordings of all presentations of the field (only after the stimulus onset),
# 2. lets the model propose a mask on the first presentation (the reference),
# 3. cleans the mask (removes the light artifact rows, splits disconnected ROIs, removes tiny ROIs),
# 4. estimates the shift of every other presentation relative to the reference ("auto shift"), and
# 5. saves one mask file per presentation to `roi_mask_dir`, exactly like *Save all to file* in the ROI canvas.
#
# Nothing is written to the database by this step. The following `rescan_filesystem` loads the new files.
# Fields for which the files already exist are skipped, so it is safe to run the cell again, e.g. after an
# interruption.
#
# | Parameter | Meaning |
# |---|---|
# | `model` | Name of the model (see the table above). Default: `'UNet'` (`'CorrRoiMask'` if `kind` is not `'default_rgc'`). |
# | `kind` | Cell type: `'default_rgc'`, `'default_bc'`, `'default_ac'`, `'default_pr'` or `'default_pr_watershed'`. Only `CorrRoiMask` exists for other cells than RGCs. |
# | `autorois_models` | Optional, already loaded models (dict from `load_default_autorois_models`). By default only `model` is loaded and released again at the end. |
# | `restrictions` | Restrict the fields, e.g. `dict(experimenter='Ran')`. `None`: all fields without ROI mask. |
# | `roi_mask_dir` | Sub-directory next to the recording files where the mask files are saved. Use different directories to keep the masks of different models. |
# | `old_prefix`, `new_prefix` | Replace a path prefix when resolving the file paths, e.g. if the data was moved. |
# | `roi_channel` | Which recording channel the model is applied to. Default: the ROI channel of the user info. The first other channel is the second input of `UNet_v1`. |
# | `use_stim_onset` | `True`: ignore the recording before the first stimulus trigger. |
# | `use_all_stacks` | `False`: the model sees only the first presentation. `True`: all presentations of a field, concatenated in time (only useful if they are aligned). |
# | `clean` | Clean the mask after the model (artifact rows, disconnected ROIs, tiny ROIs). |
# | `min_size` | Smallest ROI in pixels that survives cleaning. |
# | `connectivity` | `1`: only horizontal/vertical neighbours belong to the same ROI. `2`: diagonal neighbours too. |
# | `vessel_threshold` | Remove ROIs on blood vessels, which the model sometimes mistakes for cells (default `50`, `None`: off). Needs a second recording channel (e.g. SR101), otherwise it is ignored. See below. |
# | `max_vessel_overlap` | A ROI is removed if more than this fraction of its pixels is on a vessel. |
# | `auto_shift` | `True`: estimate the shift of the other presentations from their correlation maps. `False`: no shift, all presentations get the same mask. |
# | `max_shift` | Largest shift in pixels that auto shift searches for. Default: `_max_shift` of the table (5). |
# | `n_artifact` | Number of light artifact rows at the top of the field. `None`: setup value. See *Check the size of the light artifact* above. |
# | `overwrite_files` | `False`: skip fields whose mask files all exist. `True`: overwrite the files, **including masks you corrected by hand**. |
# | `suppress_errors` | `True`: continue with the next field if one fails, and report the errors in the result. |
# | `verbose` | Print progress. |
#
# **Blood vessels.** Vessels are bright in the second recording channel (e.g. SR101) and the model sometimes proposes
# ROIs on them. Cells can be bright in both channels (bleed-through), so the second channel is not simply
# thresholded. Instead, both average images are z-scored (median and MAD, ignoring the light artifact rows), the
# second channel is predicted from the ROI channel, and pixels that stand out from this prediction are vessels.
# `vessel_threshold` is the distance in robust standard deviations: it is relative to each field and does not depend on
# absolute brightness. Lower values find more vessel pixels. A ROI is removed if more than `max_vessel_overlap` of its
# pixels are on vessels. Fields without vessels are not affected. To choose the value, plot
# `djimaging.utils.mask_utils.estimate_vessel_mask(alt_img, main_img, n_artifact, alt_z=...)`.
#
# The function returns a dict with the fields that got new files (`'created'`), were skipped (`'skipped'`) and
# failed (`'errors'`).
#
# The proposals are only as good as the model. Check them (next cells) and correct fields where they are wrong in
# the ROI canvas, see the end of this section. To compare several models, run the cell once per model with a
# different `roi_mask_dir`. Because only the requested model is loaded and released afterwards, memory stays low.

# %%
result = RoiMask().create_missing_roi_masks(
    model='UNet',
    kind='default_rgc',
    autorois_models=None,
    restrictions=None,
    roi_mask_dir='AutoROIs',
    old_prefix=None,
    new_prefix=None,
    roi_channel=None,
    use_stim_onset=True,
    use_all_stacks=False,
    clean=True,
    min_size=3,
    connectivity=2,
    vessel_threshold=50,
    max_vessel_overlap=0.2,
    auto_shift=True,
    max_shift=None,
    n_artifact=n_artifact,
    overwrite_files=False,
    suppress_errors=True,
    verbose=True,
)

# %%
for failed_key, error in result['errors']:
    print(failed_key, repr(error))

# %%
# Load the just created ROI masks into the database
RoiMask().rescan_filesystem(verboselvl=2, roi_mask_dir='AutoROIs')

# %% [markdown]
# ### Correct existing ROI masks
#
# Masks in the database, e.g. drawn in Igor, may miss cells that are inactive or contain artifacts.
# `RoiMask().correct_roi_masks(...)` proposes corrections without a GUI. For each field with a mask it
#
# 1. cleans the mask (removes the light artifact rows, splits disconnected ROIs, removes tiny ROIs),
# 2. lets an AutoROIs model propose a mask and adds the ROIs of the model that are **missing** in the mask. Added ROIs
#    never overlap or touch existing ROIs, and existing ROIs are never changed, and
# 3. if the mask changed, saves the corrected mask to one file per presentation in `roi_mask_dir`.
#
# The database is **not** changed by this step. Review the corrections with `plot_roi_mask_correction` and replace
# the entry of a field you accept with `deploy_roi_mask`. This deletes everything downstream of the ROI mask of that
# field (traces, snippets, analyses, ...) and only repopulates `Roi`. With `deploy=True` all corrected fields are
# replaced right away, so only use it if you do not want to review them.
#
# The parameters `model`, `kind`, `autorois_models`, `restrictions`, `old_prefix`, `new_prefix`, `roi_channel`,
# `use_stim_onset`, `clean`, `min_size`, `connectivity`, `vessel_threshold`, `max_vessel_overlap`, `overwrite_files`, `suppress_errors` and `verbose` are
# the same as above. In addition:
#
# | Parameter | Meaning |
# |---|---|
# | `roi_mask_dir` | Sub-directory for the corrected files. Use another one than `AutoROIs`, so the originals are kept. |
# | `add_missing` | `True`: add the ROIs that the model finds but the mask misses. `False`: only clean the masks (no model is loaded). |
# | `vessel_filter_existing` | `True`: also remove vessel ROIs (see `vessel_threshold` above) from the existing mask. Default `False`: only new ROIs are filtered, since the existing mask may be curated. |
# | `shrink` | `True`: also remove border pixels that do not fit the activity of their ROI (e.g. drawn one pixel into a neighbour or a dark gap) or are lit by a brighter neighbour, see `mask_utils.shrink_rois_to_fit`. Strict: most fields stay unchanged. In the ROI canvas: 'Shrink ROI' (selected ROI, more sensitive) and 'Shrink all ROIs' (dangerzone). |
# | `n_artifact` | Number of light artifact rows at the top of the field (see above). `None`: setup value. |
# | `iou_threshold` | A ROI of the model counts as missing if its overlap (intersection over union) with every existing ROI is below this value. Lower values add fewer ROIs. |
# | `deploy` | `True`: replace the database entries of the corrected fields right away. Requires `roi_table`. **Deletes the downstream tables of these fields.** |
# | `roi_table` | The ROI table, populated for the deployed fields. |
#
# Fields whose presentations have different (not just shifted) masks are skipped.

# %%
# Only writes files and does not touch the database
correction = RoiMask().correct_roi_masks(
    model='UNet',
    kind='default_rgc',
    autorois_models=None,
    restrictions=None,
    roi_mask_dir='CorrectedROIs',
    old_prefix=None,
    new_prefix=None,
    roi_channel=None,
    use_stim_onset=True,
    clean=True,
    min_size=3,
    connectivity=2,
    vessel_threshold=50,
    max_vessel_overlap=0.2,
    vessel_filter_existing=False,
    add_missing=True,
    iou_threshold=0.1,
    shrink=False,
    n_artifact=n_artifact,
    overwrite_files=False,
    deploy=False,
    roi_table=None,
    suppress_errors=True,
    verbose=True,
)

# %%
# Review a correction (red: added, blue: removed)
# RoiMask().plot_roi_mask_correction(
#     field_key=correction['corrected'][0]['field_key'], roi_mask_dir='CorrectedROIs', n_artifact=n_artifact)

# %%
# Replace the database entry of an accepted field. Deletes everything downstream of the ROI mask of this field!
# RoiMask().deploy_roi_mask(correction['corrected'][0]['field_key'], roi_table=Roi, roi_mask_dir='CorrectedROIs')

# %% [markdown]
# ### Correct single fields in the ROI canvas
#
# To check or correct a mask by hand, open the canvas on a field. It starts from the mask in the database.
# Edit it and save it to file (*Save all to file*), or, if you pass the `Roi` table, replace the database entry with
# *Deploy to database* (only enabled in the *Dangerzone*). Deploying **deletes everything downstream of the ROI
# mask of this field** (traces, snippets, analyses, ...), and only repopulates `Roi`.
#
# The canvas can also run the AutoROIs models itself, see "AutoROIs models" above. Preload the models you need with
# `load_default_autorois_models(models=[...])` and pass them as `autorois_models`. Each loaded model needs memory,
# so only load the ones you use, and release the canvas and the models with `free_memory()` when you are done
# (see below).

# %%
import gc


def free_memory():
    """Release memory of objects that are no longer referenced, also on the GPU."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# %%
# Canvas without AutoROIs models
# field_key = Field().keys()[0]  # Pick the field you want to look at
# roi_canvas = RoiMask().draw_roi_mask(
#     field_key=field_key, canvas_width=30, roi_mask_dir='AutoROIs', roi_table=Roi, autorois_models=None)
# roi_canvas.start_gui()

# %%
# Canvas with preloaded AutoROIs models (see "AutoROIs models" above for the available names)
# from djimaging.tables.core.roi_mask import load_default_autorois_models
#
# field_key = Field().keys()[0]  # Pick the field you want to look at
#
# autorois_models = load_default_autorois_models(models=['UNet'])
#
# roi_canvas = RoiMask().draw_roi_mask(
#     field_key=field_key, canvas_width=30, roi_mask_dir='AutoROIs', roi_table=Roi, autorois_models=autorois_models)
# roi_canvas.start_gui()

# %%
# Release the canvas and the models when you are done
# roi_canvas = None
# autorois_models = None
# free_memory()

# %%
plot_if_data(RoiMask())

# %%
Roi().populate(processes=20, display_progress=True)
Roi()

# %%
plot_if_data(Roi(), key=None)

# %% [markdown]
# # Core: Traces and responses
#
# - `Traces`: Raw fluorescence trace of each ROI for each presentation.
# - `PreprocessParams`: Parameters for trace preprocessing (e.g. detrending, normalization).
# - `PreprocessTraces`: Preprocessed traces, computed from `Traces` with the chosen parameters.
# - `Snippets`: Preprocessed traces cut into repetitions of the stimulus using the trigger times.
# - `Averages`: Average over the repetitions (snippets), resampled to a common time grid.

# %%
Traces().populate(processes=20, display_progress=True)
Traces()

# %%
PreprocessParams().add_default(skip_duplicates=True)
PreprocessParams()

# %%
PreprocessTraces().populate(processes=20, display_progress=True)
PreprocessTraces()

# %%
plot_if_data(PreprocessTraces(), key=None)

# %%
Snippets().populate(processes=20, display_progress=True)
Snippets()

# %%
plot_if_data(Snippets(), key=None)

# %%
Averages().populate(processes=20, display_progress=True)
Averages()

# %%
plot_if_data(Averages(), method='plot', restriction={"stim_name": "gChirp"})
