# %% [markdown]
# # CellViz: inspect recordings
#
# CellViz plays back the recordings of one field with the ROI mask of each presentation, and shows the traces of the
# ROIs in sync with the movie and the stimulus triggers, next to their trial mean ± SD.
#
# It is **read-only**: it only reads your tables (and the recording files referenced by `Presentation`), never
# inserts, updates or deletes anything, and adds no table to your schema. MP4 exports are written to your `processed`
# store (folder `cellviz/`), never into the raw data.
#
# It needs a field with populated `RoiMask` and `Traces`. Optional, if they are in your schema and populated:
# `PreprocessTraces` (preprocessed traces), `ChirpQI` / `OsDsIndexes` (quality filter, block `basic`), `HighRes`
# (HighRes view, block `highres`), `Snippets` (repeat settings for the trial mean).

# %%
# Clickable figure (click ROIs in the field view or heatmap, click the traces to seek) needs ipympl.
# Without it the figure is shown as an image and ROIs are selected in the list next to it.
USE_WIDGET_BACKEND = True

if USE_WIDGET_BACKEND:
    try:
        from IPython import get_ipython
        get_ipython().run_line_magic('matplotlib', 'widget')
    except Exception as e:  # ipympl not installed or not in IPython
        print(f"%matplotlib widget not available ({type(e).__name__}: {e}); select ROIs in the list instead.")

# %% [markdown]
# ## Choose a field and open CellViz
#
# `CellViz.list_fields` lists the fields that have a ROI mask and populated `Traces`.

# %%
from djimaging.cellviz import CellViz

fields = CellViz.list_fields(schema)
print(f"{len(fields)} field(s) with traces")
fields

# %%
# Any (partial) key that matches exactly one field of the table above, e.g. dict(date='2026-09-16', field='GCL0').
# None takes the first field. Pass raw_id=... / preprocess_id=... to `from_schema` if your schema has several.
FIELD_KEY = None

if len(fields) > 0:
    cv = CellViz.from_schema(schema, field_key=FIELD_KEY)
    display(cv)
else:
    cv = None
    print("No field with RoiMask and Traces yet: populate them first (02_roi_masks, 03_traces), then re-run.")

# %% [markdown]
# ## The viewer
#
# - **Stimulus**, **channel** and **signal**: each presentation of the field (stimulus and conditions) is one entry;
#   its own ROI mask is shown. Signal: raw `Traces` or `PreprocessTraces`.
# - **Recording / HighRes**: the functional movie, or the static `HighRes` image with the ROIs registered onto it by
#   image correlation (if the registration cannot be verified, the view stays at recording resolution and the reason
#   is in *Details*).
# - **Overlay** (both views): *ROI outlines* of the eligible ROIs, the *ROI mask* (filled labels; ROIs excluded by
#   the quality filter in grey), the *ROI activity* (each ROI filled by its trace value at the current time) or
#   *none*. Selected ROIs are always outlined in their colour.
# - **All eligible ROIs / Selected ROIs**: heatmap and mean trace of the population, or the traces of the selected
#   ROIs (click a cell with `%matplotlib widget`, or use the list).
# - **QI filter** (chirp: `ChirpQI.qidx`, moving bar: `OsDsIndexes.d_qi`, off at start) directly above the ROI list.
#   ROIs without a value are counted separately from ROIs below the threshold.
# - **Trial mean ± SD**: the repeats are cut like `Snippets`; for the moving bar only the repeats of the current
#   direction are summarised.
# - **play / scrub / speed**: playback follows the recording clock (frames are skipped if rendering is too slow).
# - **Export MP4** of the current view and time range, into the folder shown in the export row.
#
# Keys, file paths and diagnostics are in the collapsed *Details* section.

# %% [markdown]
# ## Drive the viewer from code
#
# Every control can also be set from code, e.g. to reproduce a view for an export. The figure above updates.

# %%
if cv is not None:
    print([info.name for info in cv.source.list_presentations()])

# %%
# ROI mask as overlay on the recording
if cv is not None:
    cv.set_view('native')
    cv.set_overlay('mask')

# %%
# Select a few ROIs and show only their traces
if cv is not None:
    cv.select_rois(cv.eligible[:3])
    cv.set_display('selected')
    cv.set_time(cv.pres.triggers[0] if cv.pres.triggers.size else 0.)  # jump to the first trigger

# %%
# Quality filter (only for chirp and moving bar, if ChirpQI / OsDsIndexes are populated); None turns it off
if cv is not None:
    if cv.pres.quality is not None:
        cv.set_threshold(0.35)
        print(cv.classes.summary())
    else:
        print("No quality metric for this presentation:", cv.pres.quality_unavailable)

# %%
# HighRes view with the ROI activity as overlay (falls back to the recording view if HighRes is not available)
if cv is not None:
    cv.set_view('highres')
    cv.set_overlay('activity')
    print('view:', cv.view)

# %%
# Other presentation / channel
# cv.select_presentation(cv.pres.info.name, channel='wDataCh0')

# %% [markdown]
# ## Export an MP4
#
# The export renders every movie frame of the time range with the current view, overlay, selection and filter (a
# JSON file with the same settings is written next to it). By default exports go to
# `<processed store>/cellviz/<schema>`; change the folder in the export row or with `cv.export_dir = ...`. Writing
# into the `reference` store (the raw data) is refused.

# %%
from djimaging.cellviz.export import find_ffmpeg

EXPORT_MP4 = False  # True: writes a short video (5 s of recording) into the export folder

if cv is None:
    print("No field opened, no export.")
elif EXPORT_MP4 and find_ffmpeg()[0] is not None:
    print("Export folder:", cv.export_dir)
    cv.set_view('native')
    cv.set_overlay('outlines')
    t0 = cv.current_time
    meta = cv.export(t_start=t0, t_stop=t0 + 5., speed=1.0)
    print(meta['file'], f"({meta['n_frames']} frames, {meta['fps']:.1f} fps)")
else:
    print("No export:", "EXPORT_MP4 = False" if not EXPORT_MP4 else find_ffmpeg()[1])

# %%
if EXPORT_MP4 and cv is not None and cv.last_export is not None:
    from IPython import display as ipd
    ipd.display(ipd.Video(cv.last_export['file'], embed=True, width=640))
