# Baden et al. 2016 chirp: time base, display and the RGC classifier (v2)

Analysis of 2026-12-04. Offline only: no database access. Nothing in djimaging or all_gcl_v2 was changed.

**Starting point.** In `all_gcl_v2` (`dji_allgcl2/notebooks/04_analyses.py`), Franke_Baden16 is kept out of the
classifier for two reasons: it is the training data, and its chirp was displayed slightly differently. For new data,
`preprocess_chirp_v2` (`djimaging/tables/classifier_v2/baden16_traces_v2.py`) corrects the chirp difference. Four
questions:

1. Does the timing correction for new data agree with what we know about the stimulus differences
   (`berenslab/bc_models_jaxley/README.md`, done for the bipolar cells of Franke et al. 2017)?
2. Do freshly extracted traces still differ from the published ones, because of an error in the export
   (`imaging_2p_data/BadenEtAl_RGCs_2016_v1.mat`)?
3. Can we get classifier predictions for the recomputed Baden traces?
4. Can we map the original Baden types onto our ROIs?

**Short answers.**

1. Only for half of the training data. The Baden data were recorded with two display timings: 2013 and 2014–15.
   The correction fits 2014. For 2013 it is 0.3–0.45 s off from the end of the frequency chirp onwards. Inside the
   training set, the two years are shifted against each other by 1 to 3 samples.
2. No. The Franke-style compression is not in this export. The mat traces are a plain trigger-aligned average at
   0.128 s per sample, with a per-field offset of under one frame. However, 24 fields do not reproduce from the raw
   files (cause unknown).
3. Not done yet. The classifier is now accessible; the analysis is to be run on the cluster (see Q3).
4. Feasible, by mask overlap. Not done: it needs the database.

---

## Data and method

| What | Where |
| --- | --- |
| Published data | `C:\Users\joesterle\github\imaging_2p_data\BadenEtAl_RGCs_2016_v1.mat`: `chirp_avg` (249 × 11210), `chirp_time`, `cell_id` (year, month, day, exp, **field 1–171**, field-in-exp, **ROI label**), `rois` (64 × 64 × 171, mask labels = `cell_id[:, 6]`), `structural`, `cluster_idx`, `chirp_qi`, `bar_tc`, … |
| Raw chirp files | `U:\Data\Franke\<date>\1\Raw\<field>_Chirp(s).smp` (read only). Mat field → raw file via `dji_allgcl2/utils/baden16_data_dict.py` (noise file; the chirp file is the one with the same prefix). 138 fields are in the dict; 11 have 2–3 chirp files, and the best-matching one was used. |
| BC reference analysis | `berenslab/bc_models_jaxley/README.md` (display model, QDS2 `Chirp.py`, latency, gamma) |

Per field (`scripts/b16_timebase.py`):

1. Load the chirp `.smp` (ScanM, `wDataCh0`). Orient it to the mat by correlating its median image with
   `structural` (8 orientations).
2. Compute ROI traces with the **mat ROI masks**. Each ROI gets the time of its mean scan line. Detrend with
   Savitzky–Golay (60 s, order 3).
3. Get triggers and the light artifact from the uncropped line (`djimaging.utils.light_artifact`, threshold 20000,
   no stimulator delay).
4. Average the repetitions in trigger time on a 2 ms grid.
5. Fit the time base of the mat export, `tau_trigger = s · chirp_time + c`, by maximizing the mean correlation with
   `chirp_avg` over the field's cells. Then, with `s` fixed, fit `c` again for each segment: steps, frequency chirp,
   contrast chirp, and the early and late halves of each chirp.
6. From the light artifact: latency of the ON and OFF steps, frame duration (trigger interval / 300 frames),
   repetition length, mid-gray level and contrast-chirp frequency.

---

## Q2: time base of the mat export

All 129 fields with a fit; `results/fields_summary.csv`, `results/summary.txt`.

- **`s = 0.9975` in every field.** The real sample spacing is 0.128 s. The labels in `chirp_time`
  (dt = 0.1283 s) are wrong by 0.25 %. This is harmless, because the classifier uses sample indices.
- **No warping.** The offsets of steps, frequency chirp and contrast chirp agree within about 3 ms in every field.
  The mat traces are a plain trigger-aligned average. There is **no 1.6 % compression** like in the Franke 2017 BC
  export.
- **Sample i is at trigger time 0.128·i.** The median offset is +1 ms (`chirp_time[0] = 64 ms`, median `c` = −63 ms).
  Between fields the offset varies within about one frame: field IQR −26 … +22 ms, full range about 130 ms. This is
  probably because Igor cut the snippets at frame resolution. Freshly extracted traces (line-precise) therefore
  differ from the mat by this per-field offset.
- **Agreement, recomputed vs. mat** (`results/cell_r.npy`, indexed like the mat cells): per-cell r for cells with
  `chirp_qi > 0.45` has median 0.92 (10th / 25th / 75th / 90th percentile 0.25 / 0.82 / 0.96 / 0.98).
- **24 fields do not reproduce** (field r < 0.4, about 1600 cells). Examples are k = 22 (2013-04-29 Q6) and k = 25
  (2013-05-02 Q1); the list is in `summary.txt`. The checks so far:
  - the masks align with the image: the best x/y shift is 0 and the orientation is identity
    (`results/low_r_mask_shift.txt`);
  - no other chirp file of the same day fits better (`results/low_r_other_files.txt`);
  - no relabelling of ROIs fits (`scripts/b16_perm.py`).

  So the mat chirp traces of these fields probably come from a recording other than the one on U:. **Open.**
- 2014-09-01 (k = 132–140) has no triggers. This is the day already excluded in `01_setup`.
- **What `preprocess_chirp_v2` would do to recomputed Baden traces.** It maps Baden sample `b` to light time
  `b − 0.128` s, then stretches samples 80–159 (dt 1/7.5 s). The pipeline also adds the stimulator delay of 27 ms
  that the table lists for setup 2, where the measured latency is about 65 ms. Against the mat this gives about
  −0.1 s for samples < 80 and about +0.33 s from sample 160 on.

## Display of the Baden chirp (light artifact)

`results/frames_2013_vs_2014.png` shows the frame-averaged artifact of 2013-04-19 against 2014-05-05.

| | 2013 (5602 cells, 3826 with a type) | 2014–15 (5608 cells, 4156 with a type) |
| --- | --- | --- |
| Frame sequence | QDS2 `Chirp.py`: triggers at frames 0 and 300, ON at frame 120, 470-frame chirps (freq. chirp ends at frame ~1070) | same |
| Projector frame | **16.853 ms (59.3 Hz)** | 16.580 ms (60.3 Hz), as in the 2014 BC data |
| Repetition (trigger to trigger) | 32.77 s (~1945 frames, ~15 fewer at the end) | 32.49 s (1960 frames) |
| Display latency (OFF step after trigger 2) | ~66 ms (IQR 64–68) | ~64 ms |
| Mid-gray / full light (artifact, 3-frame mean) | ~0.36, i.e. gamma ≈ 1.5 | ~0.16, i.e. gamma ≈ 2.7 (like the BC data) |

- 2015 (2015-07-10/14/23) is not on U: and is assumed to be like 2014.
- The QDS2 display model of bc_models_jaxley fits 2013 only with a wrong start (RMSE 0.09 vs. ~0.03 for 2014). A
  model with exact 60 Hz frames (480-frame chirps) fails (RMSE 0.24). Script: `scripts/b16_display_fit.py`.
- **Gamma.** Earlier notes say that the RGC data were gamma corrected. That holds at best partly, and only for 2013.
  Caveat: the artifact mostly sees one LED.
- **Pitfall.** The median of the unsmoothed artifact underestimates mid-gray (0.17 instead of 0.36 in 2013),
  because the projector shows mid-gray as bit planes. Average over frames instead. The `art_mid_frac` column in
  `fields_summary.csv` is this biased median.
- The stimulator table value for setup 2 before 2016-04-25 is 27 ms. The measured latency is about 65 ms in all
  years. This agrees with the BC result.

## Q1: the classifier's correction for new data

`scripts/b16_q1.py` → `results/q1_mapping_error.txt`.

The model behind the comparison:

1. **Truth for Baden sample i.** Its old trigger time is `0.128·i + c0`. Subtract the old latency and divide by the
   old frame duration to get the QDS2 frame. Map that frame to the modern QDSpy scene time:
   - steps: frame / 60;
   - chirps: frame k shows design time `0.017·k` (modern: k / 60 with 480 frames);
   - plus the gray and dark segments.
2. **Modern data.** Light time = scene time (QDSpy, 60 Hz). This assumes the stimulator delays of the modern setups
   are right.
3. **Classifier.** It reads the new trace at light time `b_i − 0.128` s (`baden16like_times`).

Error = used − true. A positive error means the classifier reads the new trace later than the training sample
corresponds to. Values in ms, for c0 = −8 ms; the per-field c0 spread adds about ±64 ms:

| Segment | ON 2 s | OFF 5 s | gray 7 s | freq. start | freq. mid | freq. end | gray 19 s | contr. start | contr. mid | contr. end | end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2013 | −32 | +2 | +27 | +63 | +189 | +316 | +369 | +425 | +391 | +360 | +378 |
| 2014 | −67 | −83 | −95 | −109 | −47 | +8 | +55 | +83 | −15 | −109 | −124 |
| Mean of both | −50 | −40 | −34 | −23 | +71 | +162 | +212 | +254 | +188 | +126 | +127 |

- **2014:** the correction is right within about ±0.1–0.15 s.
- **2013:** the projector ran at 59.3 Hz. In trigger time the old chirp therefore nearly keeps its design duration
  and needs almost no stretching. The 1/7.5 Hz stretch puts these samples 0.3–0.45 s too late. The correction
  ("lose 2 frames in the first chirp flicker") was evidently made for 2014-like timing.
- Against the average time base of the training set, the current correction is 1–2 samples off from the second half
  of the frequency chirp to the end.

**Check without the model** (`scripts/b16_yearlag.py` → `results/year_lag_2013_vs_2014.txt`). Within the mat file:
the lag between the mean trace of 2013 cells and of 2014/15 cells of the same cluster (QI > 0.45, ≥ 15 cells per
year, 30–40 clusters). In samples; + = a feature comes at a higher index in 2013.

| Window | Measured, median [IQR] | Model |
| --- | --- | --- |
| Steps | +0.1 [−0.0, +0.5] | +0.6 |
| Frequency chirp, early | +1.0 [+0.5, +1.5] | +1.6 |
| Frequency chirp, late | ambiguous (aliased at 7.8 Hz) | +2.1 |
| Contrast chirp, early | +3.0 [+1.1, +5.2] | +2.9 |
| Contrast chirp, late | ambiguous (periodic, 2 Hz ≈ 3.9 samples) | +3.4 |
| End | +2.3 [+1.1, +3.3] | +3.9 (the model ignores that 2013 repetitions end ~15 frames early) |

**Conclusion.** The training data mix two chirp time bases, shifted by 1 to 3 samples in the chirps. No single
correction can match both. The present one matches 2014.

## Q3: predictions for the recomputed Baden traces (not done)

Script: `scripts/b16_q3.py` (run on the cluster, see below). It writes `results/q3_summary.txt`,
`results/q3_summary.csv`, `results/q3_predictions.npz` (predicted cluster per model and chirp variant) and
`<cache>/q3_probs.npz` (all probabilities and the chirp variants). Checks built in: cell order of
`RGCData_postprocessed.mat` = mat export (`cluster_idx`), training chirp = `chirp_avg / max|chirp_avg|` (exact; the
training bars likewise = `bar_tc / max|bar_tc|`), features of the training cells = shipped `train_x`. Recomputed
traces are normalized like the training chirp after subtracting the median of their first 8 samples.

This needs `Resources/Classifier_v2/rgc_classifier_v2_sklearn_1_7.pkl` (4.1 GB). It is readable now, but too
large for the laptop (slow share, too little free RAM), so Q3 is to be run on the cluster. What is known from
`Resources/Classifier_v2/dev_new_classifier.ipynb`:

- **Training data.** `RGCData_postprocessed.mat` (`data.chirp.traces`, `data.ds.tc`, `data.ds.dP`,
  `data.info.area2d`, labels `data.info.final_idx`), read by `djimaging.utils.baden16_utils.load_baden_data`. It has
  the same 11210 cells as `BadenEtAl_RGCs_2016_v1.mat`; the classifier uses the 7979 with `final_idx > 0` and
  (bar QI > 0.6 or chirp QI > 0.45). To check: same cell order, and chirp traces equal to `chirp_avg`.
- **Features.** `extract_features`: chirp (249 samples, max abs 1, baseline median 0) projected on
  `chirp_feats.npz` (20 features), bar time component (32 samples, max abs 1) on `bar_feats.npz` (8), DS p-value,
  ROI area.
- **Model.** `CalibratedClassifierCV(RandomForestClassifier(ccp_alpha=1e-4, max_depth=20, max_features=4,
  min_samples_leaf=2, min_samples_split=5, n_estimators=600, random_state=765), method='sigmoid', cv=5)`, test
  accuracy 0.76 on a 10 % hold-out. The shipped model was then **refit on all 7979 cells**, so on Baden cells it is
  in-sample (accuracy 0.994). Comparisons on Baden cells therefore need out-of-fold predictions (same
  hyperparameters, e.g. 5-fold), not only the shipped model.
- `U:\Resources\Classifier` (`/gpfs01/euler/data/Resources/Classifier`) holds the older classifier work (v1, data,
  rebuttal, data sharing). It should answer open questions here; not yet looked through.

Plan (bar features, DS p-value and ROI area always from `RGCData_postprocessed.mat`; shipped model and out-of-fold
predictions; agreement with `final_idx` at cluster and group level, overall, by year, and for the fields that
reproduce vs. the 24 that do not):

1. Original chirp: sanity check of the features (expected ~0.99 in-sample, ~0.76 out-of-fold).
2. Recomputed chirp at the per-field fitted time base (`recomputed_at_mat_times` in `data/fields/*.pkl`): the
   effect of re-extraction alone.
3. Recomputed chirp at the nominal time base (sample i at trigger time 0.128·i): adds the per-field offset.
4. Recomputed chirp through `preprocess_chirp_v2` (emulated on the rep-averaged trace `A`: baseline = median of the
   first 1.024 s, sampled at 7.8125 Hz, max abs 1, read at trigger time `b − 0.128 + delay`), with the table delay
   of 27 ms and with the measured ~65 ms: the effect of the new-data correction on old data.

## Q4: Baden types on our ROIs (not done)

Feasible. Each mat field's `rois` mask fits the raw scan with the orientation found in `b16_timebase.py` (best
shift 0). Map by IoU between the oriented mat masks and the Franke_Baden16 `RoiMask` of the same field (e.g. > 0.5,
one-to-one). Then carry over `cluster_idx` / `group_idx`.

This needs the database, or the corrected mask files of all_gcl_v2. Neither is on U:; `U:\Data\Franke\...` has no
`all_gcl_v2` folder.

Alternative (a design decision, not a fix): use the mat masks as the Franke_Baden16 masks, so that `roi_id` equals
`cell_id[:, 6]` directly.

## Open points

- Should the classifier's chirp correction be changed (e.g. one fitted to the mean time base, or to 2013 / 2014
  separately)? Decide after Q3.
- The 24 fields that do not reproduce: where do their mat chirp traces come from?
- Gamma of the 2013 vs. 2014 RGC recordings (0.36 vs. 0.16 mid-gray), against the notes.
- Stimulator delay of setup 2 before 2016-04-25: 27 ms in the table, about 65 ms measured. This also affects
  `Presentation` of Franke_Baden16.

---

## Files

| Path | Content |
| --- | --- |
| `scripts/b16_paths.py` | All paths (raw data, mats, classifier, all_gcl_v2 checkout, cache), overridable by `B16_*` environment variables. |
| `scripts/b16_cache.py` | Reads the needed variables of the `.mat` into `<cache>/b16.npz` (output path is the second argument; `noise_time` fields as `nt_*`). |
| `scripts/b16_timebase.py` | Main per-field analysis (above). `python b16_timebase.py all` or `… 3,4,22`; skips fields whose `data/fields/<k>.pkl` exists. About 30 s per field over the network; 4 processes in parallel used about 35 min. (A first parallel run hit MemoryErrors in 3 fields, which were rerun.) |
| `scripts/b16_summary.py` | `python b16_summary.py <data dir>` → `fields_summary.csv`, `cell_r.npy`, printed summary. |
| `scripts/b16_q3.py` | Q3: shipped and out-of-fold classifier predictions for the original and recomputed chirps (variants in the docstring). |
| `scripts/b16_q1.py` | Mapping error of `preprocess_chirp_v2` vs. the display model (Q1). |
| `scripts/b16_yearlag.py` | 2013 vs. 2014/15 lag within clusters, plus the model prediction. |
| `scripts/b16_display_fit.py` | Display-model fit (QDS2 470 vs. exact 480 frames) to the artifact. |
| `scripts/b16_frames.py`, `b16_segments.py`, `b16_plot_frames.py` | Frame-resolved artifact, segment boundaries, figure. |
| `scripts/b16_lowr.py`, `b16_shift.py`, `b16_perm.py` | Checks of the fields that do not reproduce (other files, mask shift / orientation, relabelling). |
| `scripts/chirp_files.py`, `inspect_mat.py`, `b16_look.py`, `clf_look.py` | Small inspection helpers. |
| `results/` | `fields_summary.csv`, `summary.txt`, `field_run_log.txt`, `q1_mapping_error.txt`, `year_lag_2013_vs_2014.txt`, `low_r_*.txt`, `cell_r.npy`, `frames_2013_vs_2014.png` |
| `data/` (git-ignored, 1.3 GB) | `b16.npz`; `fields/<k>.pkl` per mat field (k = 0-based, field k + 1). Each pickle holds the fit, per-cell r, cell indices, the recomputed traces on the 2 ms grid (`A`) and at the mat times, the triggers, the orientation, and the artifact info incl. the rep-averaged artifact. |

Run the scripts with the djimaging venv (`uv run --no-sync python …`). They need a checkout of
`djimaging-all_gcl_v2` (added to `sys.path`) and read access to the raw data. All paths are in
`scripts/b16_paths.py`; the defaults are for the Windows laptop, environment variables override them. The scripts
that took the cache folder as first argument (`b16_summary.py`, `b16_q1.py`, `b16_yearlag.py`) still accept it and
otherwise use `B16_CACHE_DIR`.

### Running on the cluster

```bash
cd <djimaging>/classifier
export B16_DATA_ROOT=/gpfs01/euler/data/Data/
export B16_MAT=/gpfs01/euler/data/Resources/Classifier/BadenEtAl_RGCs_2016_v1.mat   # same file as the local copy
export B16_CLASSIFIER_DIR=/gpfs01/euler/data/Resources/Classifier_v2
export B16_ALLGCL2_REPO=<path to djimaging-all_gcl_v2>
# optional: B16_CACHE_DIR (default classifier/data), B16_RESULTS_DIR (default classifier/results)

mkdir -p "${B16_CACHE_DIR:-data}"                                    # the cache is git-ignored
uv run --no-sync python scripts/b16_cache.py "$B16_MAT" "${B16_CACHE_DIR:-data}/b16.npz"
uv run --no-sync python scripts/b16_timebase.py all                  # <cache>/fields/<k>.pkl; skips existing ones
uv run --no-sync python scripts/b16_summary.py
uv run --no-sync python scripts/b16_q3.py --n-jobs 16      # Q3; ~16 GB RAM (shipped model + one fold model)
```

`b16_q3.py --skip-shipped --n-estimators 20` is a quick test without the 4.1 GB model (out-of-fold only).

Instead of rebuilding the cache, `classifier/data/` (1.3 GB) can be copied from the laptop.
