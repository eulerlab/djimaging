# Test campaign ledger

One module per session. Update the row of the module you worked on in the same commit series.
Row format (the coverage script parses `path | status`): `djimaging/<path>.py | done|wip|skip|todo | note`.
`skip` = not worth testing (say why). `wip` = another agent has it, pick another module.

## Already covered by the first campaign (PR 91)

Snippet, filter, trace, preprocess, receptive-field, ScanM/QDSpy reader, filesystem, alias, mask, image,
baden16, storage, exposure-history, response-feature, clustering, classifier and location helpers.
The clustering tables (`djimaging/tables/clustering`) and `RetinalFieldLocationCatTemplate` were removed after
PR 91 together with their tests; don't add rows for them.
Rows below are added as modules are finished.

## Modules

djimaging/utils/snippet_utils.py | done | PR 91
djimaging/utils/mask_utils.py | done | PR 91
djimaging/utils/receptive_fields/temporal_rf_utils.py | done | PR 91
djimaging/utils/receptive_fields/spatial_rf_utils.py | done | PR 91
djimaging/utils/receptive_fields/srf_contour_utils.py | done | PR 91
djimaging/utils/receptive_fields/split_rf_utils.py | done | PR 91
djimaging/tables/core/preprocesstraces.py | done | PR 91
djimaging/tables/core/roi_mask.py | done | before 30%; only module-level pure helpers tested (_roi_mask_source_from_path, _get_autorois_model, _predict_roi_mask, _remove_vessel_rois, load_stack_data, load_default_autorois_models); 0 bugs found; rest lives in table methods needing MySQL (after-coverage not re-measured, .coverage is stale)
djimaging/tables/misc/corr_map.py | done | 37% -> 66%; 3 bugs found, 3 fixed: cross_correlate_images zero-lag index for odd sizes, max_shift window wrapping, CrossCondCorrMap with non-default _split_cond; rest is make/plot needing MySQL
djimaging/tables/spike_estimation/cascade.py | done | 35% -> 72%; 3 bugs found, 3 fixed: CascadeSpikes key_source/populate called proj() on the bound class (key_source None, populate() crash), compute_dff kept the raw trace when the percentile range was zero; plus CascadeSpikes.cascade_commit and a warning for Cascade before the issue #90 off-by-one fix; plot methods untested
djimaging/utils/receptive_fields/rfest_glm.py | done | 78% -> 95%; 6 bugs found, 6 fixed: MLE slice off-by-one (changes mle-initialized fits), stable softplus/softmax, predict without spline basis, compute_ci gain R and projected-matrix crash; rest is GPU/import glue
djimaging/tables/receptivefield/rf_offset.py | skip | 37%; module-level helpers (compute_rf_roi_offset, fit_affine_roi_to_rf) are already covered, the missed lines are table methods needing MySQL
djimaging/utils/receptive_fields/glm_utils.py | todo | 74%; the missed lines are mostly plotting (plot_rf_summary, plot_test_rf_quality), little numeric logic left
djimaging/tables/receptivefield/spatial_rf.py | done | 28% -> 98%; 3 bugs found, 3 fixed (2 in spatial_rf_utils): unbounded Gaussian stddevs collapsed noisy fits to 0, SLSQP absolute tolerance made fits depend on sRF scale (both change stored values on repopulation), DoG make crashed on an all-zero sRF; table methods tested with fakes
djimaging/tables/location/outline.py | done | 31% -> 79%; 0 bugs found; make() of OutlineAbs/OutlineRel tested with fakes (FakeRel.to_arrays gained include_key); plot1 untested
djimaging/tables/motion_correction/motion_detection.py | done | 37% -> 64%; 0 bugs found; module helpers and make/get_motion/get_reference tested with fakes and a patched load_stacks on synthetic motion; plotting untested
djimaging/tables/receptivefield/fast_sta.py | done | 41% -> 78%; 0 bugs found; params, make_fetch/compute/insert (STA recovery on synthetic noise) and FastStaQuality tested with fakes; plots/populate untested; later fix 592f446: FastStaQuality baseline only from acausal lags, else NULL (user decision)
djimaging/tables/motion_correction/motion_trust.py | done | 26% -> 66%; 0 bugs found; make/valid_repeats tested with fakes and synthetic motion; plot1 untested
djimaging/tables/receptivefield/srf_contour.py | done | 48% -> 96%; 1 bug found, 1 fixed: OFF sRFs got no contours with norm_kind='zero_one' (changes stored values for those); table methods tested with fakes
djimaging/tables/ipl/ipl.py | done | 32% -> 96%; 4 bugs found, 4 fixed (plot/GUI only, make() correct): borders drawn to hard-coded x=63, plt.cm.get_cmap removed in matplotlib 3.9, gui sliders not bound (bot/top vs left/right), slider max used field width instead of depth
djimaging/tables/misc/highres_alignment.py | done | 25% -> 52%; 0 bugs found; make and helpers tested with fakes on synthetic shifted fields; rest is plot1/plot
djimaging/tables/motion_correction/motion_roi_mask.py | done | 31% -> 81%; 0 bugs found; both mask sources, shift signs, subpixel per-ROI shifts tested with fakes (_fake_dj.FilterRel added); plot1 untested

## Known suspicions not yet tested

- `Snippets._pad_trace = True` may drop a complete last repetition when the trace ends exactly at its end.
- `srf_dog_model_from_params` is fixed and tested but nothing calls it (candidate for removal).
- `cross_correlate_images`: a zero-variance image gives NaN max_corr and an arbitrary shift; values zeroed outside
  max_shift can win argmax when every correlation inside the window is negative.
- `CascadeSpikesTemplate.populate` ORs multiple positional restrictions when selecting param rows but ANDs them in
  `super().populate`.
- `CascadeTracesTemplate.make` crashes on empty triggertimes (`triggertimes[0]`); the `stim_start is not None` check
  is dead code.
- `rfest_glm` (copied from rfest): with `best_train_cost` the chosen index is argmin of the cost *before* step j but
  the parameters *after* step j are returned; a NaN metric is picked as best by `_best_index` and `_fit_hps`;
  `num_iters=0` crashes; `y_pred['opt']` is the stopping iteration's prediction, not the best model's, unless
  `compute_ci=True`; a negative gain R swaps the upper and lower CI bounds.
- `FitGauss2DRF.make` crashes (TypeError) on an all-zero, all-NaN or 1x1 sRF since `fit_rf_model` returns `params=None`;
  unlike DoG there is no warn-and-skip. `fit_rf_model` also returns None whenever every qi is NaN.
- `OutlineAbsTemplate.make`: a non-numeric file-name suffix is zero-padded like a number ('outline' + 'a' -> 'outline0a');
  with mixed numbered/unnumbered files `np.argsort` sorts as strings (10 before 2). `OutlineAbsTemplate.opticdisk_table`
  is declared but unused; `OutlineRelTemplate.make` has a leftover debug `print(key)`.
- `MotionDetection.make` crashes (np.ptp/np.max of an empty array) when a presentation has fewer frames than
  `shift_bin_frames`.
- `get_rf_timing_params`: `ceil(filter_dur_s_past / dt)` is not robust to float error (dt 0.09999999999999964 gives 4 taps for 0.3 s).
- `FastSta.make_compute`: a trace ending just before the last stimulus frame becomes all-NaN after `finalize_trace`, dropping the RF.
- `MotionTrust.make`: if z is finite only before stimulus onset, `dz_max_um` is stored as NaN (not None) with a warning.
- `RoiIplDepth.make` with `thick=0` divides by zero (inf/nan ipl_depth); nothing validates `thick > 0`.
- IPL plots draw the image with `extent=(0, nx, 0, ny)` (pixel centres at i+0.5) but borders and ROI centres at index i:
  half-pixel visual offset in the GUI.
- `registration.xcorr_disp` (via `align_highres`): subpixel shift biased toward 0 on small fields (true 2.4 px -> 2.2-2.3 px
  at 48-64 px, 2.4 at 128 px; worse with vessel-like structure). Probably the taper/edge content.

## Decided (not bugs)

- `RfContours.make`: if any level has no contour, area/cdia/irregular_index are NaN and the ROI is dropped from
  RfContourMetrics, even when the first level has a contour. Intended quality gate (user, 2026-11-30).
