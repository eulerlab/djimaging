"""Benchmark Cascade models on retinal ground truth (Theis et al. 2016 / Spikefinder dataset 4).

Subcommands:

    run                    cross-validate candidate training sets on the retinal cells and evaluate existing models
    spikefinder-reference  score the Spikefinder challenge submissions on the same retinal test cells, as reference

`run` needs Cascade and TensorFlow (see README.md); `spikefinder-reference` only needs numpy/pandas.

Candidates (`--candidate NAME=SPEC[@NOISE_LEVELS]`): SPEC joins dataset tokens with '+':
    default    the default datasets of train_cascade_model.py (looked up in --ground-truth-folder)
    retina     the retinal training cells of the current fold (never the held-out cells)
    <name>     any other dataset in --ground-truth-folder, or a folder path
Examples: cortex=default   retina=retina@10-14   both=default+retina

Candidates that contain `retina` are trained once per fold; the others once. Existing models
(`--existing-model NAME=PATH_TO_MODEL_FOLDER`) are only evaluated, e.g. the model in use so far.

All models get the retinal traces as written by ground_truth.py, i.e. preprocessed like CascadeTraces.
"""

import argparse
import glob
import os
import shutil
import sys
import zipfile

import numpy as np

from ground_truth import read_ground_truth_file, EPHYS_UNIT
from train_cascade_model import (DEFAULT_DATASETS, enable_tensorflow_memory_growth, import_cascade, model_is_trained,
                                 parse_noise_levels, train_model, TrainingError)

RETINA_TOKEN = 'retina'


# ----------------------------------------------------------------------------------------------------------------------
# Ground truth cells and metrics
# ----------------------------------------------------------------------------------------------------------------------

def load_cells(folder):
    """Cells of a ground truth folder: name, file, traces, frame times and spike times (s) per trial."""
    cells = []
    for path in sorted(glob.glob(os.path.join(folder, '*_mini.mat'))):
        name = os.path.basename(path)[:-len('_mini.mat')]
        trials = read_ground_truth_file(path)
        cells.append(dict(name=name, file=path, trials=[
            dict(trace=t['fluo_mean'], times=t['fluo_time'], spikes=t['events_AP'] * EPHYS_UNIT) for t in trials]))
    if not cells:
        sys.exit(f'No *_mini.mat files in {folder}.')
    return cells


def spikes_per_frame(spike_times, frame_times):
    """Spike counts per frame, with the bins Cascade uses for training (centered on the frame times)."""
    dt = np.mean(np.diff(frame_times))
    edges = np.append(frame_times, frame_times[-1] + dt) - dt / 2
    return np.histogram(spike_times, bins=edges)[0].astype(float)


def gaussian_smooth(x, sigma_frames):
    """Gaussian smoothing that keeps NaN frames NaN and does not pull the ends toward zero."""
    from scipy.ndimage import gaussian_filter1d
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if sigma_frames <= 0 or ok.sum() < 2:
        return x
    filled = np.interp(np.arange(x.size), np.nonzero(ok)[0], x[ok])
    out = gaussian_filter1d(filled, sigma_frames, mode='nearest')
    out[~ok] = np.nan
    return out


def correlation(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def score(pred, true, frame_rate, smoothing=0.2):
    """Metrics of one trace. pred and true in spikes per frame; frames where pred is NaN (Cascade's padding) ignored."""
    ok = np.isfinite(pred)
    p, t = pred[ok], true[ok]
    sigma = smoothing * frame_rate
    return dict(
        corr=correlation(p, t),  # per frame, as in the Spikefinder evaluation (there: 40 ms bins)
        corr_smooth=correlation(gaussian_smooth(pred, sigma)[ok], gaussian_smooth(true, sigma)[ok]),
        spikes_true=float(t.sum()),
        spikes_pred=float(p.sum()),
        n_frames=int(ok.sum()),
    )


def make_folds(cells, n_folds):
    """Assign cells to folds round-robin in name order (train and test cells of Spikefinder are mixed)."""
    n_folds = min(n_folds, len(cells))
    return [[c['name'] for i, c in enumerate(cells) if i % n_folds == k] for k in range(n_folds)]


# ----------------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------------

def parse_candidate(text, default_noise_levels):
    if '=' not in text:
        raise argparse.ArgumentTypeError(f'Candidate {text!r}: expected NAME=SPEC[@NOISE_LEVELS].')
    name, spec = text.split('=', 1)
    noise_levels = default_noise_levels
    if '@' in spec:
        spec, nl = spec.rsplit('@', 1)
        noise_levels = parse_noise_levels(nl)
    tokens = [t for t in spec.split('+') if t]
    return dict(name=name, tokens=tokens, noise_levels=noise_levels, uses_retina=RETINA_TOKEN in tokens)


def expand_datasets(tokens, retina_folder):
    datasets = []
    for t in tokens:
        if t == 'default':
            datasets += DEFAULT_DATASETS
        elif t == RETINA_TOKEN:
            datasets.append(retina_folder)
        else:
            datasets.append(t)
    return datasets


def make_fold_folder(out_folder, fold_index, cells, held_out, dataset_name):
    """Folder with the retinal training cells of one fold (copies; the held-out cells are left out)."""
    folder = os.path.join(out_folder, 'folds', f'fold{fold_index}', dataset_name)
    os.makedirs(folder, exist_ok=True)
    keep = {c['name'] for c in cells if c['name'] not in held_out}
    present = {os.path.basename(p)[:-len('_mini.mat')] for p in glob.glob(os.path.join(folder, '*_mini.mat'))}
    if present and present != keep:
        sys.exit(f'{folder} holds other cells than this fold needs; remove it.')
    for c in cells:
        if c['name'] in keep and c['name'] not in present:
            shutil.copy2(c['file'], folder)
    info = os.path.join(os.path.dirname(cells[0]['file']), 'preprocessing.json')
    if os.path.isfile(info):
        shutil.copy2(info, folder)
    return folder


def predict_cells(cascade, model_path, cells):
    """Predictions (spikes per frame) for every trial of every cell."""
    model_folder, model_name = os.path.split(os.path.abspath(model_path))
    preds = {}
    for c in cells:
        preds[c['name']] = []
        for t in c['trials']:
            p = cascade.predict(model_name, t['trace'][np.newaxis, :].astype(float), model_folder=model_folder,
                                verbosity=0)[0]
            preds[c['name']].append(p)
        clear_session()
    return preds


def clear_session():
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except ImportError:
        pass


def get_or_train(model_path, train_kwargs, retrain):
    if model_is_trained(model_path, train_kwargs['noise_levels'], train_kwargs.get('ensemble_size') or 5):
        if not retrain:
            print(f'Using trained model {model_path}')
            return model_path
        shutil.rmtree(model_path)
    elif os.path.exists(model_path):
        sys.exit(f'{model_path} exists but is not a finished model (interrupted?); remove it and rerun.')
    model_folder, model_name = os.path.split(model_path)
    try:
        return train_model(model_name=model_name, model_folder=model_folder, **train_kwargs)
    except TrainingError as e:
        sys.exit(str(e))


def cmd_run(args):
    cells = load_cells(args.retina_folder)
    retina_name = os.path.basename(os.path.normpath(args.retina_folder))
    frame_rate = 1. / np.mean(np.diff(cells[0]['trials'][0]['times']))
    folds = make_folds(cells, args.folds)
    out = os.path.abspath(args.out_folder)
    os.makedirs(out, exist_ok=True)
    candidates = [parse_candidate(c, args.noise_levels) for c in (args.candidate or [])]
    existing = []
    for e in args.existing_model or []:
        name, path = e.split('=', 1)
        existing.append((name, path))
    if not candidates and not existing:
        sys.exit('Nothing to do: give --candidate and/or --existing-model.')

    print(f'{len(cells)} retinal cells, {frame_rate:.4f} Hz, {len(folds)} folds: {folds}')
    cascade, _, _, _ = import_cascade(args.cascade_folder, allow_old=args.allow_old_cascade)
    enable_tensorflow_memory_growth()

    common = dict(cascade_folder=args.cascade_folder, ground_truth_folder=args.ground_truth_folder,
                  sampling_rate=args.sampling_rate, smoothing=args.smoothing, causal_kernel=args.causal_kernel,
                  ensemble_size=args.ensemble_size, epochs=args.epochs, verbose=args.verbose,
                  allow_old_cascade=args.allow_old_cascade)
    rows = []

    def evaluate(model_label, model_path, eval_cells, fold):
        preds = predict_cells(cascade, model_path, eval_cells)
        np.savez_compressed(os.path.join(out, 'predictions', f'{model_label}_fold{fold}.npz'),
                            **{f'{k}__{i}': p for k, v in preds.items() for i, p in enumerate(v)})
        for c in eval_cells:
            for i, (t, p) in enumerate(zip(c['trials'], preds[c['name']])):
                true = spikes_per_frame(t['spikes'], t['times'])
                rows.append(dict(model=model_label, fold=fold, cell=c['name'], trial=i,
                                 **score(p, true, frame_rate, smoothing=args.smoothing)))

    os.makedirs(os.path.join(out, 'predictions'), exist_ok=True)
    for name, path in existing:
        print(f'\n=== {name}: existing model {path}')
        evaluate(name, path, cells, fold='all')

    for cand in candidates:
        print(f'\n=== {cand["name"]}: {"+".join(cand["tokens"])}, noise levels {cand["noise_levels"]}')
        if not cand['uses_retina']:
            model_path = os.path.join(out, 'models', cand['name'])
            datasets = expand_datasets(cand['tokens'], None)
            get_or_train(model_path, dict(common, datasets=datasets, noise_levels=cand['noise_levels']), args.retrain)
            evaluate(cand['name'], model_path, cells, fold='all')
            continue
        for k, held_out in enumerate(folds):
            fold_folder = make_fold_folder(out, k, cells, held_out, retina_name)
            model_path = os.path.join(out, 'models', f'{cand["name"]}_fold{k}')
            datasets = expand_datasets(cand['tokens'], fold_folder)
            get_or_train(model_path, dict(common, datasets=datasets, noise_levels=cand['noise_levels']), args.retrain)
            evaluate(cand['name'], model_path, [c for c in cells if c['name'] in held_out], fold=k)

    report(rows, out)


def report(rows, out):
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'results_per_trace.csv'), index=False)
    per_cell = df.groupby(['model', 'cell']).agg(
        corr=('corr', 'mean'), corr_smooth=('corr_smooth', 'mean'),
        spikes_true=('spikes_true', 'sum'), spikes_pred=('spikes_pred', 'sum')).reset_index()
    per_cell['count_ratio'] = per_cell['spikes_pred'] / per_cell['spikes_true']
    per_cell.to_csv(os.path.join(out, 'results_per_cell.csv'), index=False)

    def summarize(d):
        return pd.Series(dict(
            n_cells=len(d), corr=d['corr'].mean(), corr_sem=d['corr'].std(ddof=1) / np.sqrt(len(d)),
            corr_smooth=d['corr_smooth'].mean(),
            count_ratio_median=d['count_ratio'].median(),
            count_ratio_total=d['spikes_pred'].sum() / d['spikes_true'].sum()))

    pd.set_option('display.width', 200)
    summary = per_cell.groupby('model').apply(summarize, include_groups=False).sort_values('corr', ascending=False)
    summary.to_csv(os.path.join(out, 'summary.csv'))
    print('\nAll cells (corr: per frame; corr_smooth: both smoothed with the model smoothing; count_ratio: predicted /'
          ' true spikes):')
    print(summary.round(3).to_string())
    test = per_cell[per_cell['cell'].str.contains('_test')]
    if len(test):
        print('\nSpikefinder test cells only (comparable with `spikefinder-reference`):')
        print(test.groupby('model').apply(summarize, include_groups=False).sort_values('corr', ascending=False)
              .round(3).to_string())
    print(f'\nResults in {out}')


# ----------------------------------------------------------------------------------------------------------------------
# spikefinder-reference
# ----------------------------------------------------------------------------------------------------------------------

def rebin(x100, n_frames, frame_rate):
    """Sum a 100 Hz series into frames centered at k / frame_rate (as spikes_per_frame does).

    Frames that the series covers only partly (the first, and the last ones) are NaN: with a constant offset in a
    prediction, their smaller sums would dominate the correlation.
    """
    cs = np.concatenate([[0.], np.cumsum(np.nan_to_num(x100))])
    edges = (np.arange(n_frames + 1) - 0.5) / frame_rate * 100.  # in 100 Hz samples
    out = np.diff(np.interp(np.clip(edges, 0, x100.size), np.arange(cs.size), cs))
    out[(edges[:-1] < 0) | (edges[1:] > x100.size)] = np.nan
    return out


def find_member(names, filename):
    hits = [n for n in names if os.path.basename(n) == filename and '__MACOSX' not in n]
    return hits[0] if hits else None


def cmd_spikefinder_reference(args):
    import io
    import pandas as pd
    truth = pd.read_csv(os.path.join(args.truth_folder, f'{args.dataset}.test.spikes.csv'))
    filename = f'{args.dataset}.test.spikes.csv'
    sources = []
    for z in sorted(glob.glob(os.path.join(args.zips_folder, '*.zip'))):
        with zipfile.ZipFile(z) as f:
            member = find_member(f.namelist(), filename)
            if member is None:
                print(f'{os.path.basename(z)}: no {filename}')
                continue
            sources.append((os.path.basename(z)[:-4], pd.read_csv(io.BytesIO(f.read(member)))))
    if args.stm_folder and os.path.isfile(os.path.join(args.stm_folder, filename)):
        sources.append(('stm (Theis et al. 2016)', pd.read_csv(os.path.join(args.stm_folder, filename))))

    rows = []
    for name, pred in sources:
        for i, col in enumerate(truth.columns):
            t100 = truth[col].values
            n = int(np.sum(~np.isnan(t100)))
            if col not in pred.columns or n == 0:
                continue
            p100 = pred[col].values[:n].astype(float)
            t100 = t100[:n]
            n_frames = int(np.floor(n / 100. * args.frame_rate))
            p_fr, t_fr = rebin(p100, n_frames, args.frame_rate), rebin(t100, n_frames, args.frame_rate)
            c40 = correlation(p100[:n // 4 * 4].reshape(-1, 4).sum(1), t100[:n // 4 * 4].reshape(-1, 4).sum(1))
            rows.append(dict(algorithm=name, cell=i, corr_40ms=c40, corr=correlation(p_fr, t_fr),
                             corr_smooth=correlation(gaussian_smooth(p_fr, args.smoothing * args.frame_rate),
                                                     gaussian_smooth(t_fr, args.smoothing * args.frame_rate))))
    df = pd.DataFrame(rows)
    summary = df.groupby('algorithm')[['corr_40ms', 'corr', 'corr_smooth']].mean().sort_values('corr', ascending=False)
    print(f'Spikefinder dataset {args.dataset}, test cells (n={truth.shape[1]}); corr_40ms: challenge metric, '
          f'corr / corr_smooth: per {1000 / args.frame_rate:.0f} ms frame as in `run`:')
    print(summary.round(3).to_string())
    if args.out:
        df.to_csv(args.out, index=False)


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('run', help='cross-validate candidates and evaluate existing models on the retinal cells')
    p.add_argument('--cascade-folder', required=True)
    p.add_argument('--retina-folder', required=True, help='retinal ground truth written by ground_truth.py spikefinder')
    p.add_argument('--ground-truth-folder', help='root of the other datasets, e.g. written by ground_truth.py '
                                                 'preprocess (default <cascade-folder>/Ground_truth)')
    p.add_argument('--out-folder', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark'))
    p.add_argument('--candidate', action='append', help='NAME=SPEC[@NOISE_LEVELS], repeatable (see above)')
    p.add_argument('--existing-model', action='append', help='NAME=PATH to a model folder, repeatable')
    p.add_argument('--noise-levels', type=parse_noise_levels, default=parse_noise_levels('2-14'),
                   help='default noise levels of candidates (default 2-14)')
    p.add_argument('--folds', type=int, default=3, help='folds over the retinal cells (default 3; 9 = leave-one-out)')
    p.add_argument('--sampling-rate', type=float, default=7.8125)
    p.add_argument('--smoothing', type=float, default=0.2, help='s, also used for corr_smooth (default 0.2)')
    kernel = p.add_mutually_exclusive_group()
    kernel.add_argument('--causal-kernel', dest='causal_kernel', action='store_true', default=True)
    kernel.add_argument('--symmetric-kernel', dest='causal_kernel', action='store_false')
    p.add_argument('--ensemble-size', type=int, help='Cascade default 5; smaller is faster for a first comparison')
    p.add_argument('--epochs', type=int)
    p.add_argument('--verbose', type=int, choices=[0, 1, 2, 3])
    p.add_argument('--retrain', action='store_true', help='retrain models that exist already')
    p.add_argument('--allow-old-cascade', action='store_true')
    p.set_defaults(func=cmd_run)

    p = sub.add_parser('spikefinder-reference', help='score Spikefinder submissions on the retinal test cells')
    p.add_argument('--truth-folder', required=True, help='folder with <dataset>.test.spikes.csv')
    p.add_argument('--zips-folder', required=True, help='folder with the submission zips')
    p.add_argument('--stm-folder', help='folder with the STM predictions (Theis et al. 2016)')
    p.add_argument('--dataset', type=int, default=4)
    p.add_argument('--frame-rate', type=float, default=7.8125)
    p.add_argument('--smoothing', type=float, default=0.2)
    p.add_argument('--out', help='CSV file for the per-cell results')
    p.set_defaults(func=cmd_spikefinder_reference)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
