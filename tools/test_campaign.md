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
djimaging/tables/stimulator/stim_offset.py | done | 48% -> 90% (new tests alone); 0 bugs found; make/key_source of NoiseStimOffset/MbStimOffset, fields/estimates/plot_estimates tested with a local join fake
djimaging/tables/classifier_v2/celltype_assignment_v2.py | done | 40% -> 95%; 1 bug found, 1 fixed (plot only): group trace plot crashed when no cell matched
djimaging/tables/receptivefield/glm.py | done | 42% -> 92%; 1 bug found, fix 4671f1d on test/glm awaits review: _MemmappedArrays left basis projection temp files on Windows (xfail on dev)
djimaging/tables/location/roi_location.py | done | 53% -> 91%; 0 bugs found; scan-angle rotation direction and xz z direction unverified (suspicions)
djimaging/tables/receptivefield/spatial_rf_joint.py | done | 38% -> 97%; 1 bug found, fix fd7816b on test/spatial_rf_joint awaits review: flat colour inserted NaN/inf (xfail on dev)
djimaging/tables/location/optic_disk.py | done | 42% -> 91%; 1 bug found, 1 fixed: raw .smp fallback path of an unreadable .h5 on Windows
djimaging/tables/stimulator/mb_direction.py | done | 53% -> 95%; 1 bug found, fix 3988f9b on test/mb_direction awaits review: vectors_to_angles returned 360 instead of 0 (xfail on dev)
djimaging/tables/motion_correction/refined_roi_mask.py | done | 36% -> 96%; 1 bug found, fix 17429e6 on test/refined_roi_mask awaits review: Roi.contrast NOT NULL but NaN inserted with refine_mask=False (xfail on dev)
djimaging/tables/receptivefield/noise_traces.py | done | 39% -> 95%; 2 bugs found, 1 fixed (plot1 missed decreasing stim changes); fix 510f2ae on test/noise_traces awaits review: stim_idxs uint16 wrap (xfail on dev)
djimaging/tables/receptivefield/temporal_rf.py | done | 40% -> 97%; 1 bug found, fix e771225 on test/temporal_rf awaits review: main_peak_lag window (2 xfails on dev)
djimaging/tables/receptivefield/split_strf.py | done | 52% -> 98%; 1 bug found, fix 075cdc7 on test/split_strf awaits review: per-colour params split all colours (xfail on dev); plus flake8 F541
djimaging/tables/core/snippets.py | done | 58% -> 74%; 2 bugs found: fix a4d5051 on test/snippets awaits review (snippet_base_dt < dt/2 gave all-NaN), _pad_trace drops a complete last rep: strict xfail, user decision
djimaging/tables/response/sinespot/sinespot_features.py | done | 57% -> 94%; 1 bug found, 1 fixed: response matrix crashed below 10 Hz
djimaging/tables/location/location_from_table.py | done | 45% -> 94%; 2 bugs found, 1 fixed (col_date ignored); fix 633c149 on test/location_from_table awaits review: attachment path resolved against store root (xfail on dev)
djimaging/tables/stimulator/stimulator_delay.py | done | 54% -> 93%; 1 bug found, fix c40587f on test/stimulator_delay awaits review: _store_path with store None used the default store (xfail on dev)
djimaging/tables/core/traces.py | done | 51% -> 95%; 0 bugs found; gui_clip_trace skipped (GUI)
djimaging/tables/stimulator/stimulator.py | done | 52% -> 95%; 0 bugs found
djimaging/tables/core/stim_logs.py | done | 65% -> 89%; 2 bugs found, fixes bd2d67b (ms field) and 8a79a23 (midnight) on test/stim_logs await review (xfails on dev)
djimaging/tables/core/experiment.py | done | 26% -> 94%; 1 bug found, fix 93b05f0 on test/experiment awaits review: header paths not parsed on Windows (Windows-only xfail on dev)
djimaging/tables/core/presentation.py | done | 38% -> 95%; 1 bug found, 1 fixed: missing data folder crashed make/rescan_filesystem
djimaging/tables/core/field.py | done | 50% -> 91%; 2 bugs found, 1 fixed (NULL region/cond location KeyError); rescan_filesystem ignores allow_user_input: strict xfail, user decision
djimaging/tables/history/exp_history.py | done | 47% -> 92%; 1 bug found, fix 6b7b517 on test/exp_history awaits review: ExpHistoryStimLog wrong over midnight (3 xfails on dev)
djimaging/tables/core/stimulus.py | done | 29% -> 98%; 2 bugs found, 1 fixed (float trial_info trigger counts); fix daa3c99 on test/stimulus awaits review: check_alias case-sensitive (xfail on dev)
djimaging/tables/misc/highresolution.py | done | 60% -> 98% (with test_highres_make.py); 0 bugs found
djimaging/tables/misc/sr_index.py | done | 52% -> 94%; 0 bugs found
djimaging/tables/response/movingbar/orientation.py | done | 45% -> 98%; 0 bugs found; DS/OS maths already covered by test_osds_make.py
djimaging/tables/location/location.py | done | 63% -> 95% (with test_location_helpers.py); 0 bugs found
djimaging/tables/color_flicker/center_surround.py | done | 63% -> 91%; 2 bugs found, 1 fixed (plot() used non-existent columns); fix 221d9f5 on test/center_surround awaits review: transposed rf accepted (xfail on dev)
djimaging/tables/misc/light_artifact.py | done | 51% -> 92%; 0 bugs found; 1 suspicion (may read the first image pixel, not the artifact)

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
- Second campaign (2026-12-06), details per module on the review page: `LightArtifact.make` reads pixel 0 of the
  cropped stack, while `utils/light_artifact.py` says the artifact is in the line-offset/retrace pixels that
  cropping removes (may store an image pixel, not the artifact). `CenterSurround.make` ignores rf columns 2+.
  `compute_os_ds_idxs`: all-zero snippets give ds_pvalue 0; NaN snippets crash SVD. `RelativeRoiLocationWrtField`:
  scan-angle rotation direction and xz z sign unverified. `PresentationLog` scan_params_table time matching is
  unreachable in the current pipeline. `Stimulus.add_noise` alias with pix_scale None gives 'dnNonem'.
  `stimulator_offset_estimates`: SEM 0 gives z NaN / ok False. `sr_index`: exactly one repetition falls back to
  frames 0..100 silently. `retinal_position_or_none`: NaN rely drops both axes.

## Decided (not bugs)

- `RfContours.make`: if any level has no contour, area/cdia/irregular_index are NaN and the ROI is dropped from
  RfContourMetrics, even when the first level has a contour. Intended quality gate (user, 2026-11-30).
