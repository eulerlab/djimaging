# Benchmark run commands

Commands of the 2026-12-04 benchmark run on a GPU server. Workflow and background: `README.md` in this folder;
results and decision: its Results section.

## 0. Paths and checks

```bash
cd /path/to/djimaging/cascade
export CASCADE=/path/to/Cascade         # your Cascade clone
export SF=/path/to/spikefinder/truth    # 4.train.*.csv, 4.test.*.csv, data.4.test.preprocessed.mat
unset VIRTUAL_ENV                       # silences uv's warning if another virtual env is active

# Cascade must contain the fix of issue #90
git -C $CASCADE merge-base --is-ancestor bcc0014 HEAD && echo "fix included" || echo "fix MISSING"

# TensorFlow must see the GPU (the last line must list a GPU, not [])
uv run python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
nvidia-smi
```

If no GPU is listed:

```bash
uv pip list | grep -iE "^tensorflow|nvidia-cudnn"     # CUDA build installed (nvidia-* packages)?
uv run python -c "import tensorflow as tf; print(tf.sysconfig.get_build_info().get('is_cuda_build'))"
```

## 1. tmux

```bash
tmux new -s cascade          # detach: Ctrl-b d; reattach: tmux attach -t cascade
```

tmux does not keep the variables: inside it, repeat the `cd`, `export` and `unset` lines of step 0.

## 2. Ground truth (done 2026-12-04)

```bash
uv run python ground_truth.py spikefinder --spikefinder-folder $SF --out-folder ground_truth
uv run python ground_truth.py preprocess --source-folder $CASCADE/Ground_truth --out-folder ground_truth
uv run python ground_truth.py info ground_truth/*
```

Expected: 9 retinal cells (about 11,600 spikes); DS01–DS20 and DS90 all `preprocessed`.
DS03 keeps 1 of 161 trials; the rest are shorter than 10 s and give no training samples at 7.8 Hz anyway.

Noise levels after preprocessing: GCaMP (DS06–DS17) mostly 1–3, OGB-1 (DS01, DS02, DS04) 6–9, retina 9–13.

## 3. Quick test (minutes)

```bash
uv run python benchmark.py run --cascade-folder $CASCADE \
    --retina-folder ground_truth/DS90-OGB1-m-retina-Theis2016 --ground-truth-folder ground_truth \
    --out-folder benchmark_smoke \
    --existing-model current=$CASCADE/Pretrained_models/Global_EXC_7.8125Hz_smoothing200ms_causalkernel \
    --candidate retina=retina@10-11 --ensemble-size 1 --epochs 2
```

Expected: a summary table with `current` and `retina`. The correlations mean nothing here (tiny models); this only
checks that the real Cascade runs through every step.

## 4. Full run (hours)

```bash
uv run python benchmark.py run --cascade-folder $CASCADE \
    --retina-folder ground_truth/DS90-OGB1-m-retina-Theis2016 --ground-truth-folder ground_truth \
    --existing-model current=$CASCADE/Pretrained_models/Global_EXC_7.8125Hz_smoothing200ms_causalkernel \
    --candidate retina=retina@10-14 \
    --candidate ogb=DS01-OGB1-m-V1+DS02-OGB1-2-m-V1+DS04-OGB1-zf-pDp+retina@4-14 \
    --candidate cortex=default \
    --candidate both=default+retina \
    --noise-levels 3-14 --ensemble-size 2 2>&1 | tee benchmark_run.log
```

| Candidate | Training data | Noise levels |
| --- | --- | --- |
| `current` | the model used so far (dF/F ground truth), evaluated only | its own |
| `retina` | retinal training cells of each fold | 10–14 |
| `ogb` | OGB-1 datasets DS01, DS02, DS04 + retina | 4–14 |
| `cortex` | DS01–DS20, preprocessed | 3–14 |
| `both` | DS01–DS20 + retina | 3–14 |

- After an interruption, run the same command again: finished models are reused. If the script names a half-trained
  model folder, delete that folder and rerun.
- Progress: `grep -E "^===|Using|Done in" benchmark_run.log`

## 5. Results

- `benchmark/summary.csv`
- the two tables at the end of `benchmark_run.log` (all 9 cells; the 3 Spikefinder test cells)

Reference on the 3 test cells (`benchmark.py spikefinder-reference`), r per 128 ms frame:

| Algorithm | r per frame |
| --- | --- |
| MLspike, best Spikefinder entry | 0.44 |
| Rupprecht, precursor of Cascade | 0.40 |
| trivial baseline: positive derivative of the trace | 0.20 (0.24 on all 9 cells) |

## 6. Final model

Not trained: no candidate beat `current` (README, Results). If a later run finds a better configuration, train it on
all retinal cells with ensemble size 5 (README step 3).
