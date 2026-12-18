# Stimulator delay

The stimulator delay is the time from a stimulus trigger, as ScanM records it, to the light on the retina. djimaging
adds it to all trigger times (`Presentation.triggertimes`), so it aligns the responses with the stimulus.

## Where the values come from

`djimaging/utils/scanm/stimulator_delay.csv` (`date;setup1;setup2;setup3`, delay in ms): a row starts a period of a
setup; the period ends the day before the next row with a value for that setup. The `stimulator` block turns every
period into a `Stimulator` row (`Stimulator().add_defaults()`); without the block, `setup_utils.get_stimulator_delay`
reads the file directly.

The values were measured with a photodiode and light steps, except for these:

| Row | Setup | Value | Source |
|---|---|---|---|
| 2000-01-01 | 1 | 70 ms (was 0) | Light artifact, 2026-12: Szatko 2019-12-09 (2 experiments, 10 chirp files, 69.4-70.1 ms). The next row (2019-12-12, 64 ms) measures 69 ms in the same way. Earlier setup 1 data was not measured. |
| 2000-01-01 | 3 | 66 ms (was 0) | Light artifact, 2026-12: 22 experiments of 2013-2014 (incl. Baden et al. 2016), reliable recordings 67 ms (6 experiments), all recordings 65 ms. |
| 2000-01-01 | 2 | 66 ms (was 27) | Light artifact, 2026-12-18: Franke et al. 2017 data (all_ipl), 34 experiments 2014-10-21 to 2016-03-21, 7 measured, median 66.3 ms (IQR 1.0 ms, 64.5-67.2 ms; 9 reliable files; all recordings 64.2 ms). The 27 ms had no known source. The same measurement gives 98.9 ms for the next row (photodiode 100 ms), so the method agrees with the photodiode on this setup. |

The 0 ms values were placeholders (no stimulator has no delay): with them, the responses of these experiments were
placed about 65-70 ms (half a frame at 7.8 Hz) too early relative to the stimulus.

## Checking the delay with the light artifact

`LightArtifactDelay` (block `stimulator_delay`, template `djimaging.tables.stimulator.LightArtifactDelayTemplate`)
measures the delay of every chirp presentation from the light artifact of the raw `.smp` file: the line offset and
retrace pixels see the stimulus light, on the same clock as the responses. Method, validation and caveats are in
`djimaging/utils/light_artifact.py`. `LightArtifactDelay().estimates()` proposes one value per `Stimulator` row.

Light artifact and photodiode measure slightly different things: the artifact is the delay on the clock of the
responses, through the optics of the setup, for every recording; the photodiode resolves the LEDs separately (the
projector shows them one after another within a frame, the PMT channel sees mostly one). Use the light artifact to
find wrong or outdated rows and changes of the delay, and a photodiode to confirm new values after setup changes.

State of 2026-12 (all-GCL v2 data, 430 experiments, 1598 chirp recordings; measured - table):

| Stimulator | Table | Measured | Note |
|---|---|---|---|
| setup1_2019-12-12 | 64 | 69 | 218 experiments, IQR 0.6 ms |
| setup1_2025-02-17 | 58 | 53 | 5 experiments |
| setup2_2016-04-25 | 100 | - | 2016-05-30: 99 ms; 2017-2018: below 70 ms, all recordings jump by projector frames |
| setup2_2018-11-16 | 32 | - | all recordings jump by projector frames (all-recordings median 27 ms) |
| setup3_2016-11-14 | 18 | 33 | 11 experiments, IQR 0.5 ms |
| setup3_2019-09-06 | 34 | - | 2 experiments, not reliable (35 ms) |
| setup3_2021-05-07 | 75 | 62 | 17 experiments, IQR 0.3 ms |
| setup3_2023-03-09 | 76 | 69 | 9 experiments, IQR 0.4 ms |

These rows were not changed: they are photodiode measurements and the differences (-13 to +15 ms) should be confirmed
with a photodiode first (see above).
