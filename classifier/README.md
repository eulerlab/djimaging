# Baden et al. 2016 chirp: time base, display and the RGC classifier (v2)

Analysis of 2026-12-04 (Q3 and the paper-style recompute on 2026-12-07). Offline only: no database access. Nothing in djimaging or all_gcl_v2 was changed.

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
   0.128 s per sample: whole frames from the trigger frame, **median** over repetitions (as the paper says). With
   that, 20 of the earlier "24 fields that do not reproduce" do (median r 0.925 over the reproducing fields); they
   only failed because one bad repetition wrecked the mean. 4 fields remain.
3. Yes, but they agree with the original types less: out-of-fold cluster accuracy is 0.64 instead of 0.76 over all
   cells (0.67 in the fields that reproduce), with traces recomputed like the export (frames, median). The first
   recompute (interpolated, mean) gave 0.55 / 0.62. Time base, year and the `preprocess_chirp_v2` correction change
   it by at most 1.5 points. The remaining gap is open.
4. Feasible, by mask overlap. Not done: it needs the database.

**Consequence for the pipeline** (2026-12-07): `Baden16TracesV3` replaces `Baden16TracesV2` in djimaging and
all_gcl_v2. It takes the median over chirp repetitions, and reproduces the training chirps for the Baden 2016
recordings themselves (see "Pipeline: Baden16TracesV3" below).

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

  **Resolved for 20 of them** (see "Recomputing like the export" below): these fields have a repetition with a
  large slow deflection, which wrecks the mean over repetitions but not the median that the export used. Still not
  reproducing: k = 3, 4 (2013-03-12), 22 (2013-04-29 Q6), 36 (2013-06-03 Q4); for these the mat traces may come
  from another recording. k = 5 (2013-03-12, r 0.44 before) is borderline at 0.39. The `field r` subsets in Q3 still use the old r of `b16_timebase.py`.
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

## Q3: predictions for the recomputed Baden traces

Script: `scripts/b16_q3.py`, run on the cluster on 2026-12-07 (see below). It writes `results/q3_summary.txt`,
`results/q3_summary.csv` (both copied here), `results/q3_predictions.npz` (predicted cluster per model and chirp
variant) and `<cache>/q3_probs.npz` (all probabilities and the chirp variants); the last two are only on the
cluster. Checks built in, all passed: cell order of `RGCData_postprocessed.mat` = mat export (`cluster_idx`),
training chirp = `chirp_avg / max|chirp_avg|` (exact; the training bars likewise = `bar_tc / max|bar_tc|`),
features and labels of the training cells = shipped `train_x` / `train_y`. Recomputed traces are normalized like
the training chirp after subtracting the median of their first 8 samples.

### Results

6095 of the 7979 training cells have recomputed traces (2013: 3529, 2014–15: 2566); 1132 of them are in fields
that do not reproduce (field r < 0.4). Bar features, DS p-value and ROI area always come from the training data.
Correlation of the chirp variants with the training chirp, median over cells (fields that reproduce):
`recomp_fit` 0.84 (0.88), `recomp_nominal` 0.83 (0.87), `ppv2_*` 0.67–0.68 (0.75–0.76).

Out-of-fold cluster accuracy vs. `final_idx` (5-fold stratified, seed 0, hyperparameters as shipped; group
accuracy in brackets):

| Chirp | All (6095) | Reproduce (4963) | Low r (1132) | Reproduce, 2013 | Reproduce, 2014–15 | Cell r > 0.8 (3518) | Same as `mat` prediction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mat` (training chirp) | 0.76 (0.79) | 0.76 (0.79) | 0.75 (0.78) | 0.77 | 0.75 | 0.77 (0.80) | – |
| `recomp_fit` | 0.54 (0.59) | 0.62 (0.68) | 0.19 (0.23) | 0.62 | 0.62 | 0.69 (0.73) | 0.61 |
| `recomp_nominal` | 0.54 (0.59) | 0.62 (0.67) | 0.18 (0.22) | 0.62 | 0.62 | 0.69 (0.73) | 0.61 |
| `ppv2_d27` | 0.53 (0.58) | 0.61 (0.66) | 0.17 (0.21) | 0.61 | 0.61 | 0.67 (0.72) | 0.60 |
| `ppv2_d65`, `ppv2_dfield` | 0.53 (0.58) | 0.61 (0.66) | 0.17 (0.21) | 0.61 | 0.61 | 0.68 (0.72) | 0.59 |

- **This recompute costs about 14 points** (0.76 → 0.62 in the fields that reproduce), and still 8 points in cells
  with r > 0.8. The out-of-fold models give the same cluster for the recomputed and the original chirp in only
  61 % of the cells. Most of this comes from processing the traces differently from the export (interpolation,
  mean over repetitions); see the next section.
- **The time base does not matter.** Per-field fitted and nominal time base give the same accuracy, and so do
  2013 and 2014–15 (0.62 each). The two display timings of the training data (Q1) are not visible here.
- **`preprocess_chirp_v2` costs about 1.5 points** on these old data, although it lowers the correlation with the
  training chirp from 0.88 to 0.75. The delay (27 ms, 65 ms or the measured per-field latency) makes no difference.
- **Fields that do not reproduce** are near chance (0.18) here; with the median over repetitions most of them
  reproduce (next section).
- **The shipped model is not usable for this comparison.** It is in-sample: 0.994 on `mat`, and 0.78 on the
  recomputed chirp in the fields that reproduce, because it recognizes the cells from their unchanged bar, DS and
  area features.
- Caveat: `final_idx` was assigned on the mat traces, so any difference in the traces lowers the agreement; it does
  not say which version is more correct.

### Recomputing like the export (`b16_paper.py`)

Baden et al. 2016, Methods: "we de-trended the Ca2+ traces by high-pass filtering above ~0.1Hz. […] we then
subtracted the baseline (median of first eight samples), computed the median activity r(t) across stimulus
repetitions […] and normalized it such that max(|r(t)|) = 1." The first recompute (`b16_timebase.py`) used a
Savitzky–Golay detrend (60 s), interpolation at line-precise times and the mean. `scripts/b16_paper.py` recomputes
all fields with every combination of

- detrend: `sg60` (as before), `hp` (0.1 Hz, Butterworth order 2, zero phase: the paper taken literally), `hpc`
  (0.01 Hz, Butterworth order 1, causal; best of a sweep over 0.005–0.05 Hz, order 1/2, zero phase / causal,
  SG 20–300 s and linear detrend on fields 8, 58, 78, 94);
- sampling: `interp` (at the fitted time base, as before) or `frames` (249 whole frames from the trigger frame plus
  an integer shift fitted per field; no interpolation);
- average over repetitions: `mean` or `median` (baseline subtracted per repetition, then max |x| = 1);

then reruns the out-of-fold classification (600 trees, as in Q3). Results in `results/paper_summary.txt` / `.csv`.

| Variant | r with `chirp_avg`, median (reproducing fields) | OOF cluster acc., all 6095 | Reproduce (4963) | Low r (1132) | Same as `mat` prediction |
| --- | --- | --- | --- | --- | --- |
| `mat` | – | 0.76 (0.79) | 0.76 (0.79) | 0.75 (0.78) | – |
| `sg60_interp_mean` (first recompute) | 0.84 (0.88) | 0.55 (0.60) | 0.64 (0.69) | 0.19 (0.23) | 0.63 |
| `sg60_interp_median` | 0.87 (0.88) | 0.64 (0.68) | 0.66 (0.71) | 0.53 (0.57) | 0.74 |
| `sg60_frames_mean` | 0.88 (0.91) | 0.57 (0.61) | 0.65 (0.70) | 0.18 (0.22) | 0.64 |
| **`sg60_frames_median`** | **0.91 (0.925)** | **0.64 (0.68)** | **0.67 (0.71)** | **0.52 (0.56)** | **0.75** |
| `hp_frames_median` (paper literally) | 0.76 (0.76) | 0.35 (0.41) | 0.35 (0.41) | 0.34 (0.39) | 0.40 |
| `hpc_frames_median` | 0.91 (0.92) | 0.59 (0.64) | 0.61 (0.67) | 0.51 (0.55) | 0.69 |

Group accuracy in brackets. "Low r" = the old field r < 0.4 of `b16_timebase.py`; it mixes the 20 fields that now
reproduce with the 4 that do not. (The `sg60_interp_mean` rerun here gives 0.64 instead of 0.62 in the reproducing
fields; it differs from Q3's `recomp_fit` only in the repetition cut and the averaging grid.)

- **Median over repetitions**, as in the paper. In most fields it changes little, but 20 of the 24 low-r fields go
  from r < 0.4 to 0.66–0.98: one repetition with a large slow deflection wrecks their mean.
- **Whole frames from the trigger frame** fit better than interpolation in every field and variant; the fitted frame
  shift is 0 in all 129 fields. Igor cut the snippets at the trigger frame, as in the BC procedure
  (`U:\User\Franke\BCs_GluSnFr_Data\Procedures\GluSnFr_chirps.ipf`).
- **Detrending.** The paper's "~0.1 Hz" taken literally as a steep filter is clearly wrong (r 0.76, accuracy 0.35).
  A weak detrend fits: SG 60 s and a causal first-order 0.01 Hz high-pass both reach r ≈ 0.92; SG 60 s classifies
  better.
- **Remaining gap:** 0.67 vs. 0.76 in the reproducing fields, at r ≈ 0.92. Candidates: the exact Igor detrend, ROI
  averaging, how the classifier's chirp projection reacts to small differences. Igor procedures of the 2016 RGC data
  would settle the processing; not found yet (`ret2p-matlab` starts from Igor's per-repetition snippets and does
  not show the detrend).

### Classifier background

`Resources/Classifier_v2/rgc_classifier_v2_sklearn_1_7.pkl` (4.1 GB) is too large for the laptop (slow share, too
little free RAM), so Q3 was run on the cluster. What is known from
`Resources/Classifier_v2/dev_new_classifier.ipynb`:

- **Training data.** `RGCData_postprocessed.mat` (`data.chirp.traces`, `data.ds.tc`, `data.ds.dP`,
  `data.info.area2d`, labels `data.info.final_idx`), read by `djimaging.utils.baden16_utils.load_baden_data`. It has
  the same 11210 cells as `BadenEtAl_RGCs_2016_v1.mat`, in the same order; the classifier uses the 7979 with
  `final_idx > 0` and (bar QI > 0.6 or chirp QI > 0.45).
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

Chirp variants in `b16_q3.py`:

1. `mat`: original chirp, the sanity check of the features.
2. `recomp_fit`: recomputed chirp at the per-field fitted time base (`recomputed_at_mat_times` in
   `data/fields/*.pkl`): the effect of re-extraction alone.
3. `recomp_nominal`: recomputed chirp at the nominal time base (sample i at trigger time 0.128·i): adds the
   per-field offset.
4. `ppv2_d27`, `ppv2_d65`, `ppv2_dfield`: recomputed chirp through `preprocess_chirp_v2` (emulated on the
   rep-averaged trace `A`: baseline = median of the first 1.024 s, sampled at 7.8125 Hz, max abs 1, read at trigger
   time `b − 0.128 + delay`), with the table delay of 27 ms, the measured ~65 ms, and each field's measured latency:
   the effect of the new-data correction on old data.

## Q4: Baden types on our ROIs (not done)

Feasible. Each mat field's `rois` mask fits the raw scan with the orientation found in `b16_timebase.py` (best
shift 0). Map by IoU between the oriented mat masks and the Franke_Baden16 `RoiMask` of the same field (e.g. > 0.5,
one-to-one). Then carry over `cluster_idx` / `group_idx`.

This needs the database, or the corrected mask files of all_gcl_v2. Neither is on U:; `U:\Data\Franke\...` has no
`all_gcl_v2` folder.

Alternative (a design decision, not a fix): use the mat masks as the Franke_Baden16 masks, so that `roi_id` equals
`cell_id[:, 6]` directly.

## Pipeline: Baden16TracesV3

`djimaging/tables/classifier_v2/baden16_traces_v3.py` (djimaging be221a5; all_gcl_v2 1a9998c). V2 is kept as a
template but no longer used in the example schemas, the `classifier` block or all_gcl_v2. Two modes, chosen per row
by `_baden16_restriction` (all_gcl_v2: `experimenter='Franke_Baden16'`) and stored in `preproc_mode`:

| | `new` (`preprocess_chirp_v3`) | `baden16` (`preprocess_chirp_baden16`) |
| --- | --- | --- |
| For | recordings with the modern QDSpy chirp | the Baden et al. 2016 recordings (training data) |
| Detrend | Savitzky–Golay 60 s, order 3 (as V2) | same |
| Repetitions | cut at the triggers in light time (stimulator delay included), resampled at 7.8125 Hz | 249 whole frames from the frame that contains the raw trigger (stimulator delay removed again; needs 7.8125 Hz) |
| Baseline | median of the first 8 × 0.128 s, per repetition | median of the first 8 samples, per repetition |
| Average | **median** over repetitions (V2: mean) | **median** over repetitions |
| Time mapping | as V2: read at `baden16like_times − 0.128 s` (fitted to the 2014–15 display, Q1) | none: the training stimulus |
| Normalization | max \|x\| = 1 | same |

Decisions:

- New data keep the 2014–15 time base of V2 (not the training-set mix): Q3 showed that the time base changes the
  accuracy by at most 1.5 points.
- New data are interpolated, not snapped to frames: snapping gained only ~0.5 points on Baden data and is not defined
  for other frame rates.
- Franke_Baden16 gets cell types from the shipped classifier. They are **in-sample** (the model was refit on all
  training cells) and not comparable to other datasets; the original Baden labels are not carried over (Q4 not done).
- Because the `baden16` mode removes the stimulator delay again, the 27 vs. 65 ms question (open points) does not
  affect these chirps.

Check on the raw files (scratch script, the functions applied to ROI traces of the `.smp` files with the mat masks,
triggers + 27 ms as stored by `Presentation`), median r with `chirp_avg` per field:

| Field | `baden16` | `b16_paper` `sg60_frames_median` | `new` (V3) | V2 |
| --- | --- | --- | --- | --- |
| 8 | 0.914 | 0.914 | 0.685 | 0.714 |
| 58 (one bad repetition) | 0.849 | 0.849 | 0.654 | 0.368 |
| 78 | 0.895 | 0.899 | 0.758 | 0.741 |
| 94 | 0.948 | 0.947 | 0.834 | 0.847 |
| 23 (formerly low r) | 0.783 | 0.782 | 0.319 | 0.093 |
| 22 (does not reproduce) | 0.168 | 0.168 | 0.165 | 0.074 |

The `baden16` mode reproduces `b16_paper.py`. On Baden data the `new` mode is necessarily worse (it maps the modern
stimulus timing); against V2 it is much more robust to a bad repetition and 0.01–0.03 lower in clean fields (the
median of 5 repetitions is slightly noisier than the mean). The gain on modern data is not measured yet. Unit tests:
`tests/tables/test_baden16_traces_v3.py`.

## New data: type distribution in all_gcl_v2

First `CelltypeAssignmentV2` run with `Baden16TracesV3` (2026-12-07, all experimenters except Franke_Baden16).
Several groups were far more frequent than in Baden (e.g. G17, G32, G38 about twice their share, G14, G43 also above;
G42, G31, G12 below). Share of the three largest excess groups:

| Subset of the new ROIs | n share | G17 | G32 | G38 |
| --- | --- | --- | --- | --- |
| Baden typed cells (7982) | – | 5.5 % | 2.6 % | 5.2 % |
| all | 100 % | 8.8 % | 8.2 % | 11.5 % |
| `prob_cluster` ≥ 0.8 | – | 4.8 % | 17.3 % | 4.6 % |
| QI filter of the training data (chirp QI > 0.45 or bar QI > 0.6) | 60 % | 4.8 % | 6.1 % | 12.4 % |
| fails the QI filter | 40 % | 14.8 % | 11.5 % | 10.1 % |
| QI filter and `prob_cluster` ≥ 0.8 | 11 % | 2.9 % | 17.6 % | 4.2 % |

Per experimenter, G17 + G32 + G38 are 17 % (Franke) to 35 % (Dyszkant) of all ROIs, against 13.4 % in Baden.

- **Not caused by the trace processing.** On the recomputed Baden traces (Q3, out-of-fold, fields that reproduce),
  G17, G32 and G38 are not over-predicted; the over-predicted groups there are G39, G44, G29, G6 (factor 1.2–1.4).
  Small groups are under-predicted even on the original traces (G19 0.58, G24 0.62, G5 0.64, G8 0.71 of their true
  count), so part of the deficits in the new data is the classifier's own bias.
- **G17, G38: unresponsive and uncertain cells.** G17 is back at Baden level with the QI filter, G38 with the
  probability threshold. The G38 cells that pass the QI filter (p ≥ 0.5) match Baden's G38 closely (mean chirp and bar
  r = 0.98 each), so their remaining excess is probably real composition.
- **G32: brighter mid-gray.** The light artifacts of the modern recordings (all experimenters alike) have mid-gray at
  about 0.5 of full light (linearized display); Franke_Baden16 has about 0.28 (2013: 0.36, 2014–15: 0.16, see
  "Display"). Gray and both chirps are about 1.8 times brighter relative to the ON step. The confident G32 cells
  (p ≥ 0.8) match Baden's G32 in the steps (recovery in the dark after the ON step, r of the mean chirp 0.80, bar 0.83)
  but stay at about −0.5 under gray and chirps, where Baden's G32 is at −0.2 to −0.45. They may be G32 cells under the
  brighter gray or other luminance-sensitive types. Within Baden, 2013 vs. 2014–15 (mid-gray 0.36 vs. 0.16) does not
  settle it: G32 is somewhat more suppressed in 2013 in gray 2 and the contrast chirp (−0.52 / −0.40 vs. −0.42 /
  −0.29) but not in gray 1, G31 shows the opposite, and the years differ in composition. 0.5 is outside the training
  range.
- ROI areas are comparable (not pursued further).

**Decision:** no correction and no prior (the probabilities already contain the Baden type frequencies). Use the QI
filter of the training data and a probability threshold for type statistics, and treat G31 / G32 (Unc. SbC) as less
reliable: report them merged or at the supergroup level. Documented in the all_gcl_v2 README ("Using the cell
types"). Not done: a cross-check classifier on the parts of the stimulus that are the same in both (steps 0–8 s, moving
bar), and translating the responses to the Baden stimulus with a model.

## Open points

- Chirp time mapping for new data: kept at 2014–15 in `Baden16TracesV3` (Q3: at most 1.5 points to gain).
- Is the G32 excess in the new data real composition or a consequence of the brighter mid-gray (see "New data")?
- Does the median over repetitions (V3) improve the classification of modern data? Compare V2 and V3 predictions on
  all_gcl_v2 (needs the database).
- Why do recomputed traces still lose 9 points of accuracy (0.67 vs. 0.76) in fields that reproduce, even when
  processed like the export (exact Igor detrend, ROI averaging)? Igor procedures of the 2016 RGC data would help.
- The 4 fields that still do not reproduce (k = 3, 4, 22, 36; k = 5 borderline): where do their mat chirp traces come from?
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
| `scripts/b16_paper.py` | Recompute like the export (detrend × sampling × average variants, `traces`) and out-of-fold classification per variant (`classify`). |
| `scripts/b16_q1.py` | Mapping error of `preprocess_chirp_v2` vs. the display model (Q1). |
| `scripts/b16_yearlag.py` | 2013 vs. 2014/15 lag within clusters, plus the model prediction. |
| `scripts/b16_display_fit.py` | Display-model fit (QDS2 470 vs. exact 480 frames) to the artifact. |
| `scripts/b16_frames.py`, `b16_segments.py`, `b16_plot_frames.py` | Frame-resolved artifact, segment boundaries, figure. |
| `scripts/b16_lowr.py`, `b16_shift.py`, `b16_perm.py` | Checks of the fields that do not reproduce (other files, mask shift / orientation, relabelling). |
| `scripts/chirp_files.py`, `inspect_mat.py`, `b16_look.py`, `clf_look.py` | Small inspection helpers. |
| `results/` | `fields_summary.csv`, `summary.txt`, `field_run_log.txt`, `q1_mapping_error.txt`, `year_lag_2013_vs_2014.txt`, `q3_summary.txt`, `q3_summary.csv`, `paper_summary.txt`, `paper_summary.csv`, `low_r_*.txt`, `cell_r.npy`, `frames_2013_vs_2014.png` |
| `data/` (git-ignored, 1.3 GB) | `b16.npz`; `fields/<k>.pkl` per mat field (k = 0-based, field k + 1). Each pickle holds the fit, per-cell r, cell indices, the recomputed traces on the 2 ms grid (`A`) and at the mat times, the triggers, the orientation, and the artifact info incl. the rep-averaged artifact. `paper_fields/<k>.pkl` (from `b16_paper.py traces`): per variant the traces at the 249 mat samples and per-cell r, the fitted frame shifts. |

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

`b16_paper.py` needs no shipped model and runs on the laptop (traces about 10 s per field, 4 workers; classify a
few minutes):

```bash
uv run --no-sync python scripts/b16_paper.py traces all --workers 4   # <cache>/paper_fields/<k>.pkl
uv run --no-sync python scripts/b16_paper.py classify                  # results/paper_summary.txt / .csv
```

`b16_q3.py --skip-shipped --n-estimators 20` is a quick test without the 4.1 GB model (out-of-fold only).

Instead of rebuilding the cache, `classifier/data/` (1.3 GB) can be copied from the laptop.
