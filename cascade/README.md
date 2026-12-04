# Cascade spike inference for retinal OGB-1 data

These scripts train and benchmark [Cascade](https://github.com/HelmchenLabSoftware/Cascade) models for our 2P
recordings: mouse retinal ganglion cells loaded with OGB-1 by electroporation, imaged at 7.8125 Hz. The model is then
used by `CascadeSpikes` (`djimaging/tables/spike_estimation/cascade.py`).

| Script | What it does |
| --- | --- |
| `ground_truth.py` | writes ground truth in Cascade's format, preprocessed like our traces (retinal data from Spikefinder; copies of Cascade's datasets) |
| `benchmark.py` | cross-validates training sets on 9 retinal cells with known spikes; scores the Spikefinder submissions for reference |
| `train_cascade_model.py` | trains the final model; estimates the noise levels of our traces |

`models/`, `ground_truth/` and `benchmark/` are created here and are git-ignored.

## Why

**Our traces are not dF/F.** OGB-1 loading by electroporation varies a lot between cells, and a cell's brightness or
response amplitude does not tell how much it spikes. `CascadeTraces` therefore normalizes each trace, following Theis et
al. 2016 (`compute_cascade_firing_rate`):

1. detrend with a 60 s Savitzky–Golay filter
2. scale so that the 2.5th percentile is 0 and the 80th percentile is 1

Cascade's ground truth, and every published Cascade model, is dF/F. A model trained on dF/F reads our normalized traces
on the wrong scale:

- responses of about 1 look like 100 % dF/F, so spike counts are inflated
- noise levels come out around 9 instead of around 1, so Cascade picks networks for the wrong noise level

The fix is to train on ground truth that went through the same preprocessing as our traces.

**There is retinal ground truth.** Theis et al. 2016 (Neuron 90:471) recorded 9 mouse RGCs with OGB-1 at 7.8 Hz together
with juxtacellular spikes (dataset 4). It was Spikefinder dataset 4: 6 training cells, plus 3 test cells whose spikes
were published after the challenge. In total that is 11,610 spikes in 44 min. It is not part of Cascade's ground truth.

**Cascade issue #90.** Cascade before commit `bcc0014` (2026-10-27) shifted predictions by one frame. Use a checkout at
that commit or later; the scripts refuse older ones.

## Setup

- Cascade git checkout at `bcc0014` or later:
  `git clone https://github.com/HelmchenLabSoftware/Cascade.git /path/to/Cascade`
- An environment with djimaging and the `cascade` extra (TensorFlow etc.): `uv pip install -e ".[cascade]"`.
  `ground_truth.py` and `benchmark.py spikefinder-reference` need no TensorFlow.
- A GPU for training.
- Spikefinder data including the test spikes: `V:\data\spikefinder\truth`. The public download,
  `https://s3.amazonaws.com/neuro.datasets/challenges/spikefinder/spikefinder.train.zip`, has only the 6 training cells.

Run the scripts from this folder (`cd cascade`).

## 1. Ground truth

```bash
# Retinal cells: back to 7.8125 Hz (Spikefinder upsampled them to 100 Hz), preprocessed like CascadeTraces
python ground_truth.py spikefinder --spikefinder-folder V:/data/spikefinder/truth --out-folder ground_truth

# Cascade's datasets: resampled to 7.8125 Hz, preprocessed the same way
python ground_truth.py preprocess --source-folder /path/to/Cascade/Ground_truth --out-folder ground_truth

python ground_truth.py info ground_truth/*
```

- Both commands use the defaults of `CascadeTracesParams.add_default` (window 60 s, order 3, percentiles 2.5/80). If
  your `CascadeTracesParams` differ, pass the same values (`--window-length`, `--q-lower`, ...).
- Every dataset folder gets a `preprocessing.json`. `train_cascade_model.py` prints it and warns when the datasets of
  one model were preprocessed differently.
- The 1 ms spike times of the test cells are used where available; otherwise the 10 ms Spikefinder bins.
- The files were checked with Cascade's own loader (`calibrated_ground_truth_artificial_noise`): they are read at
  7.8125 Hz without resampling, and the spikes are binned as expected.

## 2. Benchmark

Reference first: how the Spikefinder submissions do on the 3 retinal test cells, at our frame resolution:

```bash
python benchmark.py spikefinder-reference --truth-folder V:/data/spikefinder/truth \
    --zips-folder V:/data/spikefinder/zips --stm-folder V:/data/spikefinder/stm
```

| algorithm | corr, 40 ms bins | corr per frame (128 ms) | corr, smoothed (200 ms) |
| --- | --- | --- | --- |
| MLspike (deneux), best in the challenge | 0.33 | 0.44 | 0.62 |
| DeepSpike (speiser) | 0.32 | 0.43 | 0.63 |
| Cascade's precursor (rupprecht) | 0.29 | 0.40 | 0.57 |
| STM (Theis et al. 2016) | 0.25 | 0.35 | 0.49 |

Then cross-validate candidate training sets on all 9 retinal cells and compare them with the model used so far:

```bash
python benchmark.py run --cascade-folder /path/to/Cascade \
    --retina-folder ground_truth/DS90-OGB1-m-retina-Theis2016 --ground-truth-folder ground_truth \
    --existing-model current=/path/to/Cascade/Pretrained_models/Global_EXC_7.8125Hz_smoothing200ms_causalkernel \
    --candidate cortex=default \
    --candidate retina=retina@10-14 \
    --candidate both=default+retina \
    --noise-levels 3-14 --ensemble-size 2
```

- `--existing-model`: evaluated as it is, with our preprocessed traces. That is exactly how the pipeline uses it now.
- `--candidate NAME=SPEC[@NOISE_LEVELS]`: `default` is the default dataset list of `train_cascade_model.py` (excitatory
  neurons, DS01–DS20, here the preprocessed copies); `retina` is the retinal training cells of the fold. Candidates with
  `retina` are trained once per fold (default 3 folds of 3 cells; `--folds 9` = leave-one-out). They are never tested on
  cells they were trained on.
- Metrics per cell:
  - `corr`: correlation of predicted and true spikes per frame
  - `corr_smooth`: the same after smoothing both with 200 ms
  - `count_ratio`: predicted / true spike count (bias)

  The summary also lists the 3 Spikefinder test cells separately, which compares directly with the reference table.
- Trained models are reused when you rerun (add `--retrain` to retrain). Results go to `benchmark/`: `summary.csv`,
  `results_per_cell.csv`, predictions.
- Use `--ensemble-size 2` for the comparison; train the final model with the default of 5.

**Noise levels.** Cascade uses a ground truth trace only for networks at noise levels above the trace's own noise. After
our preprocessing, the retinal cells have noise levels 9.2–12.7, so they train only networks at level 10 and above. Our
traces (e.g. a chirp recording, median 9, 5–95 %: 3–12) also need lower levels; there, only the other datasets
contribute. Cascade uses the closest trained level for each trace, so `retina@10-14` predicts low-noise traces with the
level-10 networks. The benchmark tests whether that is better than mixing in the other data.

**Caveat.** The benchmark has 9 cells from one study. Differences of a few hundredths in correlation are within the noise
(see `corr_sem`).

## 3. Train the final model

Estimate the noise levels of our traces, as they go into Cascade (`pp_trace` of `CascadeTraces`):

```python
import numpy as np
pp_traces = (CascadeTraces & 'stim_name="chirp"').to_arrays('pp_trace')   # any representative selection
np.save('pp_traces.npy', np.array(list(pp_traces), dtype=object))
```

```bash
python train_cascade_model.py noise --cascade-folder /path/to/Cascade --traces pp_traces.npy
```

Then train the winning configuration on all retinal cells, e.g. for `both`:

```bash
python train_cascade_model.py train --cascade-folder /path/to/Cascade --ground-truth-folder ground_truth \
    --add-datasets ground_truth/DS90-OGB1-m-retina-Theis2016 --noise-levels 3-14 \
    --model-name Retina_OGB_pp_7.8125Hz_smoothing200ms_causalkernel_<date> --dry-run
```

Drop `--dry-run` to train. The model goes to `models/<model_name>/`, with `training_info.txt` (command, Cascade commit,
datasets, their preprocessing, TensorFlow version, GPU, duration). The script refuses an existing model folder, because
Cascade would train with the old `config.yaml` in it. It also refuses a dataset folder without `*_mini.mat` files,
because Cascade would silently skip it.

Defaults:

- 7.8125 Hz
- 200 ms smoothing
- causal kernel, so response latencies are not shifted earlier
- Cascade's ensemble size (5) and epochs (20)

See `--help`.

## 4. Use it

1. Copy `models/<model_name>` into `<Cascade>/Pretrained_models/` of the checkout that `CascadeParams` uses (also
   `bcc0014` or later).
2. Add a new parameter set, so results of the old model stay:

   ```python
   CascadeParams().add_default(model_name='<model_name>', cascade_params_id=2)
   CascadeSpikes().populate()
   ```

The model is only valid for traces preprocessed with the same `CascadeTracesParams` as its ground truth. Its
`training_info.txt` records them.

## Limits

- **Absolute rates.** Normalization removes absolute amplitude, so the model's spike counts reflect the typical RGC of
  the ground truth (about 4 spikes/s in these 9 cells), not each cell's true rate. `count_ratio` in the benchmark shows
  how well the population scale holds.
- **Cell types.** The ground truth is RGCs. Displaced amacrine cells in the GCL are not represented.
- **Sparse cells.** Percentile normalization blows up traces of cells that rarely respond: the 80th percentile is then
  near baseline. This is the same for the ground truth (e.g. cortical cells at 0.2 Hz have noise levels of 7–11 after
  preprocessing) and for our data.
