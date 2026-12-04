"""Train a Cascade spike inference model (e.g. for retinal ganglion cells imaged with OGB-1 at 7.8125 Hz).

Two subcommands, see README.md in this folder:

    noise   estimate Cascade noise levels of your traces, to choose the noise levels to train
    train   create a model folder and train the model (all noise levels x ensemble members)

Example:

    python train_cascade_model.py noise --cascade-folder /path/to/Cascade --traces pp_traces.npy
    python train_cascade_model.py train --cascade-folder /path/to/Cascade --noise-levels 2-8 --dry-run
    python train_cascade_model.py train --cascade-folder /path/to/Cascade --noise-levels 2-8

Cascade (https://github.com/HelmchenLabSoftware/Cascade) is not a dependency of djimaging: it is imported from the
git checkout given with --cascade-folder (needs its own environment, e.g. the "cascade" extra of djimaging).
"""

import argparse
import datetime
import glob
import importlib
import inspect
import json
import os
import platform
import re
import subprocess
import sys

import numpy as np

# Cascade commit that fixed predictions being shifted by one frame (HelmchenLabSoftware/Cascade issue #90)
CASCADE_OFF_BY_ONE_FIX_COMMIT = 'bcc00141a6a89c03402b0352d0b9be08baedd636'

# Excitatory ground truth: the datasets of Cascade's Global_EXC models (DS03-DS20) plus the mouse V1 OGB-1 datasets
# DS01/DS02, the closest match to OGB-1 in mouse retina. Interneuron (DS22-DS27, DS33), inhibitory (DS41) and the
# fast/new indicator datasets (DS21, DS28-DS32) are left out on purpose; add them with --add-datasets.
DEFAULT_DATASETS = [
    'DS01-OGB1-m-V1',
    'DS02-OGB1-2-m-V1',
    'DS03-Cal520-m-S1',
    'DS04-OGB1-zf-pDp',
    'DS05-Cal520-zf-pDp',
    'DS06-GCaMP6f-zf-aDp',
    'DS07-GCaMP6f-zf-dD',
    'DS08-GCaMP6f-zf-OB',
    'DS09-GCaMP6f-m-V1',
    'DS10-GCaMP6f-m-V1-neuropil-corrected',
    'DS11-GCaMP6f-m-V1-neuropil-corrected',
    'DS12-GCaMP6s-m-V1-neuropil-corrected',
    'DS13-GCaMP6s-m-V1-neuropil-corrected',
    'DS14-GCaMP6s-m-V1',
    'DS15-GCaMP6s-m-V1',
    'DS16-GCaMP6s-m-V1',
    'DS17-GCaMP5k-m-V1',
    'DS18-R-CaMP-m-CA3',
    'DS19-R-CaMP-m-S1',
    'DS20-jRCaMP1a-m-V1',
]

DEFAULT_MODELS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


# ----------------------------------------------------------------------------------------------------------------------
# Cascade import and version checks
# ----------------------------------------------------------------------------------------------------------------------

def get_git_commit(folder):
    """Git commit (HEAD) of the checkout in `folder`, None if it is not a git checkout."""
    try:
        res = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    commit = res.stdout.strip()
    return commit if res.returncode == 0 and re.fullmatch(r'[0-9a-f]{40}', commit) else None


def git_is_dirty(folder):
    """Whether the checkout has uncommitted changes to tracked files, None if unknown."""
    try:
        res = subprocess.run(['git', '-C', str(folder), 'status', '--porcelain', '--untracked-files=no'],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(res.stdout.strip()) if res.returncode == 0 else None


def has_off_by_one_bug():
    """Whether the imported cascade2p predates the fix of Cascade issue #90, None if unknown."""
    try:
        source = inspect.getsource(importlib.import_module('cascade2p.utils').preprocess_traces)
    except (ImportError, AttributeError, OSError, TypeError):
        return None
    return re.search(r'before_frac\s*\*\s*window_size\s*-\s*1\b', source) is not None


def enable_tensorflow_memory_growth():
    """Let TensorFlow allocate GPU memory as needed instead of reserving almost all of it at start-up."""
    try:
        import tensorflow as tf
    except ImportError:
        return
    for gpu in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def import_cascade(cascade_folder, allow_old=False):
    """Import cascade2p from the git checkout in `cascade_folder`; refuse versions with the off-by-one bug."""
    cascade_folder = os.path.abspath(cascade_folder)
    if not os.path.isdir(os.path.join(cascade_folder, 'cascade2p')):
        sys.exit(f'No cascade2p package in {cascade_folder}: --cascade-folder must be the Cascade git checkout.')
    if cascade_folder not in sys.path:
        sys.path.insert(0, cascade_folder)
    enable_tensorflow_memory_growth()
    from cascade2p import cascade, config, utils

    commit = get_git_commit(cascade_folder)
    print(f'Cascade: {cascade_folder} (commit {commit or "unknown"})')
    if has_off_by_one_bug() is True:
        msg = (f'This Cascade version predates the fix of issue #90 (commit {CASCADE_OFF_BY_ONE_FIX_COMMIT[:7]}): '
               f'its predictions are shifted by one frame. Run `git pull` in {cascade_folder}.')
        if not allow_old:
            sys.exit(msg + ' (Override with --allow-old-cascade.)')
        print('WARNING: ' + msg)
    return cascade, config, utils, commit


# ----------------------------------------------------------------------------------------------------------------------
# noise
# ----------------------------------------------------------------------------------------------------------------------

def load_traces(path):
    """Traces from a .npy file: a 2D array (n_traces, n_frames) or a 1D object array of 1D traces of any length."""
    arr = np.load(path, allow_pickle=True)
    if arr.dtype == object:
        return [np.asarray(t, dtype=float).ravel() for t in arr]
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return [arr]
    if arr.ndim != 2:
        sys.exit(f'Expected a 1D or 2D array in {path}, got shape {arr.shape}.')
    return list(arr)


def suggest_noise_levels(noise_levels, q_low=5, q_high=95, margin=1):
    """Integer noise levels covering the q_low..q_high percentiles of `noise_levels`, widened by `margin`."""
    lo = int(np.floor(np.nanpercentile(noise_levels, q_low))) - margin
    hi = int(np.ceil(np.nanpercentile(noise_levels, q_high))) + margin
    lo = max(lo, 1)
    hi = max(hi, lo)
    return list(range(lo, hi + 1))


def cmd_noise(args):
    _, _, utils, _ = import_cascade(args.cascade_folder, allow_old=True)  # the noise estimate is not affected by #90
    traces = load_traces(args.traces)

    noise = []
    for trace in traces:
        trace = trace[np.isfinite(trace)]
        if trace.size < 10:
            continue
        noise.append(float(utils.calculate_noise_levels(trace[np.newaxis, :], args.frame_rate)[0]))
    noise = np.asarray(noise)
    if noise.size == 0:
        sys.exit('No usable traces (each needs at least 10 finite samples).')

    pcts = [0, 5, 25, 50, 75, 95, 100]
    print(f'\nCascade noise levels of {noise.size} traces at {args.frame_rate} Hz (in % dF/F per sqrt(Hz)):')
    for p, v in zip(pcts, np.percentile(noise, pcts)):
        print(f'  {p:3d}th percentile: {v:6.2f}')
    levels = suggest_noise_levels(noise)
    print(f'\nSuggested --noise-levels {levels[0]}-{levels[-1]}  ({levels})')
    print('Cascade picks, for each trace, the model trained on the closest noise level; traces outside the trained '
          'range use the nearest one.')


# ----------------------------------------------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------------------------------------------

def parse_noise_levels(text):
    """'2-8' -> [2..8]; '2,3,5' -> [2, 3, 5]; '2-4,7' -> [2, 3, 4, 7]."""
    levels = []
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = (int(x) for x in part.split('-', 1))
            levels.extend(range(a, b + 1))
        else:
            levels.append(int(part))
    levels = sorted(set(levels))
    if not levels or min(levels) < 1:
        raise argparse.ArgumentTypeError(f'Invalid noise levels {text!r}: need integers >= 1, e.g. 2-8.')
    return levels


def default_model_name(sampling_rate, smoothing, causal_kernel):
    rate = f'{sampling_rate:g}'
    kernel = '_causalkernel' if causal_kernel else ''
    return f'Global_EXC_{rate}Hz_smoothing{round(smoothing * 1000)}ms{kernel}_{datetime.date.today():%Y%m%d}'


def to_dataset_entry(ds, ground_truth_folder):
    """A dataset name in the ground truth folder stays a name; any other existing folder becomes an absolute path."""
    if not os.path.isabs(ds) and os.path.isdir(os.path.join(ground_truth_folder, ds)):
        return ds
    return os.path.abspath(ds) if os.path.isdir(ds) else ds


def resolve_datasets(datasets, ground_truth_folder):
    """Check that every dataset folder exists and contains Cascade ground truth files (*_mini.mat).

    Cascade's training silently drops datasets it cannot load, so a typo would otherwise go unnoticed.
    Names are looked up in `ground_truth_folder`; absolute paths are used as they are (Cascade joins
    the dataset with the ground truth folder with os.path.join, which keeps absolute paths).
    """
    resolved, problems = [], []
    for ds in datasets:
        path = ds if os.path.isabs(ds) else os.path.join(ground_truth_folder, ds)
        files = sorted(glob.glob(os.path.join(path, '*_mini.mat')))
        if not os.path.isdir(path):
            problems.append(f'  {ds}: folder not found ({path})')
        elif not files:
            problems.append(f'  {ds}: no *_mini.mat files in {path}')
        else:
            resolved.append((ds, path, len(files)))
    return resolved, problems


class TrainingError(RuntimeError):
    pass


def model_is_trained(model_path, noise_levels=None, ensemble_size=None):
    """Whether `model_path` holds a finished model: config says so and all network files exist."""
    cfg_file = os.path.join(model_path, 'config.yaml')
    if not os.path.isfile(cfg_file):
        return False
    with open(cfg_file) as f:
        text = f.read()
    if not re.search(r'^training_finished:\s*Yes', text, flags=re.MULTILINE):
        return False
    files = glob.glob(os.path.join(model_path, 'Model_NoiseLevel_*_Ensemble_*.h5'))
    if noise_levels is None or ensemble_size is None:
        return len(files) > 0
    return len(files) >= len(noise_levels) * ensemble_size


def train_model(cascade_folder, noise_levels, model_name=None, model_folder=DEFAULT_MODELS_FOLDER,
                ground_truth_folder=None, datasets=None, sampling_rate=7.8125, smoothing=0.2, causal_kernel=True,
                ensemble_size=None, epochs=None, batch_size=None, verbose=None, dry_run=False, allow_old_cascade=False):
    """Train a Cascade model; returns the model path. Raises TrainingError on invalid settings or failed training.

    `datasets`: names in `ground_truth_folder` (default <cascade_folder>/Ground_truth) or folder paths.
    """
    cascade, config, _, commit = import_cascade(cascade_folder, allow_old=allow_old_cascade)
    cascade_folder = os.path.abspath(cascade_folder)
    ground_truth_folder = os.path.abspath(ground_truth_folder or os.path.join(cascade_folder, 'Ground_truth'))
    model_folder = os.path.abspath(model_folder)

    if git_is_dirty(cascade_folder):
        print(f'WARNING: the Cascade checkout {cascade_folder} has uncommitted changes.')

    datasets = list(dict.fromkeys(datasets if datasets is not None else DEFAULT_DATASETS))  # unique, keep order
    datasets = [to_dataset_entry(ds, ground_truth_folder) for ds in datasets]
    resolved, problems = resolve_datasets(datasets, ground_truth_folder)
    if problems:
        raise TrainingError('Ground truth problems:\n' + '\n'.join(problems))

    model_name = model_name or default_model_name(sampling_rate, smoothing, causal_kernel)
    model_path = os.path.join(model_folder, model_name)

    cfg = dict(
        model_name=model_name,
        sampling_rate=sampling_rate,
        training_datasets=datasets,
        noise_levels=list(noise_levels),
        smoothing=smoothing,
        causal_kernel=int(causal_kernel),
    )
    # Only override Cascade's config template (cascade2p/config.py) where asked
    for key, value in [('ensemble_size', ensemble_size), ('nr_of_epochs', epochs),
                       ('batch_size', batch_size), ('verbose', verbose)]:
        if value is not None:
            cfg[key] = value

    print(f'\nModel: {model_name}\n  -> {model_path}')
    print(f'Sampling rate: {sampling_rate} Hz, smoothing: {smoothing} s, '
          f'kernel: {"causal" if causal_kernel else "symmetric"}')
    print(f'Noise levels: {cfg["noise_levels"]}')
    print(f'Ground truth ({len(resolved)} datasets, {sum(n for *_, n in resolved)} neurons):')
    for ds, path, n in resolved:
        print(f'  {ds:45s} {n:4d} neurons' + (f'  ({path})' if os.path.isabs(ds) else ''))
    for line in describe_preprocessing(resolved):
        print(line)
    n_models = len(cfg['noise_levels']) * cfg.get('ensemble_size', 5)
    print(f'Networks to train: {n_models}')

    if os.path.exists(model_path):
        # cascade.create_model_folder only warns if the folder exists, and train_model then uses the OLD config.yaml
        raise TrainingError(f'{model_path} exists already. Choose another model name or remove the folder.')

    if dry_run:
        print('\nDry run: nothing created.')
        return model_path

    os.makedirs(model_folder, exist_ok=True)
    cascade.create_model_folder(cfg, model_folder=model_folder)
    started = datetime.datetime.now()
    cascade.train_model(model_name, model_folder=model_folder, ground_truth_folder=ground_truth_folder)
    finished = datetime.datetime.now()

    missing = [f'Model_NoiseLevel_{nl}_Ensemble_{e}.h5'
               for nl in cfg['noise_levels'] for e in range(cfg.get('ensemble_size', 5))
               if not os.path.isfile(os.path.join(model_path, f'Model_NoiseLevel_{nl}_Ensemble_{e}.h5'))]
    if missing:
        raise TrainingError(f'Training did not produce {len(missing)} model files, e.g. {missing[:3]}. '
                            f'A noise level below the noise of all ground truth traces gets no training data.')

    # Cascade leaves training_finished at 'Running' (its update is commented out); set it ourselves
    cfg_file = os.path.join(model_path, 'config.yaml')
    final_cfg = config.read_config(cfg_file)
    final_cfg['training_finished'] = 'Yes'
    config.write_config(final_cfg, cfg_file)

    write_training_info(os.path.join(model_path, 'training_info.txt'), cascade_folder=cascade_folder, commit=commit,
                        ground_truth_folder=ground_truth_folder, resolved=resolved, started=started,
                        finished=finished)
    print(f'\nDone in {finished - started}. Model: {model_path}')
    return model_path


def describe_preprocessing(resolved):
    """Lines describing how each dataset was preprocessed (preprocessing.json written by ground_truth.py)."""
    kinds = {}
    for ds, path, _ in resolved:
        info_file = os.path.join(path, 'preprocessing.json')
        if os.path.isfile(info_file):
            with open(info_file) as f:
                info = json.load(f)
            key = json.dumps(info.get('preprocessing'), sort_keys=True)
        else:
            key = 'none (Cascade dF/F)'
        kinds.setdefault(key, []).append(ds)
    lines = [f'Preprocessing of the ground truth: {next(iter(kinds))}'] if len(kinds) == 1 else [
        'WARNING: the datasets are preprocessed differently:', *[f'  {k}: {v}' for k, v in kinds.items()]]
    return lines


def cmd_train(args):
    datasets = [ds for ds in (args.datasets or DEFAULT_DATASETS) + (args.add_datasets or [])
                if ds not in (args.exclude_datasets or [])]
    try:
        train_model(args.cascade_folder, args.noise_levels, model_name=args.model_name, model_folder=args.model_folder,
                    ground_truth_folder=args.ground_truth_folder, datasets=datasets,
                    sampling_rate=args.sampling_rate, smoothing=args.smoothing, causal_kernel=args.causal_kernel,
                    ensemble_size=args.ensemble_size, epochs=args.epochs, batch_size=args.batch_size,
                    verbose=args.verbose, dry_run=args.dry_run, allow_old_cascade=args.allow_old_cascade)
    except TrainingError as e:
        sys.exit(str(e))


def write_training_info(path, cascade_folder, commit, ground_truth_folder, resolved, started, finished):
    try:
        import tensorflow as tf
        tf_version = tf.__version__
        gpus = [d.name for d in tf.config.list_physical_devices('GPU')]
    except ImportError:
        tf_version, gpus = 'unknown', []
    lines = [
        f'command: {" ".join(sys.argv)}',
        f'started: {started.isoformat(timespec="seconds")}',
        f'finished: {finished.isoformat(timespec="seconds")}',
        f'cascade_folder: {cascade_folder}',
        f'cascade_commit: {commit or "unknown"}',
        f'cascade_dirty: {git_is_dirty(cascade_folder)}',
        f'ground_truth_folder: {ground_truth_folder}',
        'datasets:',
        *[f'  - {ds} ({n} neurons)' for ds, _, n in resolved],
        *describe_preprocessing(resolved),
        f'python: {platform.python_version()}',
        f'tensorflow: {tf_version}',
        f'gpus: {gpus}',
        f'host: {platform.node()}',
    ]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('noise', help='estimate Cascade noise levels of traces')
    p.add_argument('--cascade-folder', required=True, help='Cascade git checkout')
    p.add_argument('--traces', required=True,
                   help='.npy: 2D (n_traces, n_frames) or 1D object array of traces, as fed to Cascade (dF/F)')
    p.add_argument('--frame-rate', type=float, default=7.8125, help='Hz (default 7.8125)')
    p.set_defaults(func=cmd_noise)

    p = sub.add_parser('train', help='train a model')
    p.add_argument('--cascade-folder', required=True, help='Cascade git checkout (commit bcc0014 or later)')
    p.add_argument('--noise-levels', type=parse_noise_levels, required=True,
                   help='integer noise levels to train, e.g. 2-8 or 2,3,4 (see the noise subcommand)')
    p.add_argument('--model-name', help='default: Global_EXC_<rate>Hz_smoothing<ms>ms[_causalkernel]_<date>')
    p.add_argument('--model-folder', default=DEFAULT_MODELS_FOLDER,
                   help=f'where the model folder is created (default {DEFAULT_MODELS_FOLDER})')
    p.add_argument('--ground-truth-folder', help='default: <cascade-folder>/Ground_truth')
    p.add_argument('--sampling-rate', type=float, default=7.8125, help='Hz (default 7.8125)')
    p.add_argument('--smoothing', type=float, default=0.2,
                   help='SD of the Gaussian smoothing of the ground truth spike rate in s (default 0.2)')
    kernel = p.add_mutually_exclusive_group()
    kernel.add_argument('--causal-kernel', dest='causal_kernel', action='store_true', default=True,
                        help='causal smoothing kernel (default)')
    kernel.add_argument('--symmetric-kernel', dest='causal_kernel', action='store_false',
                        help='symmetric smoothing kernel')
    p.add_argument('--datasets', nargs='+', help='replace the default dataset list (names in the ground truth folder)')
    p.add_argument('--add-datasets', nargs='+',
                   help='add datasets: names in the ground truth folder or paths to folders with *_mini.mat files')
    p.add_argument('--exclude-datasets', nargs='+', help='remove datasets from the list')
    p.add_argument('--ensemble-size', type=int, help='networks per noise level (Cascade default 5)')
    p.add_argument('--epochs', type=int, help='max. training epochs per network (Cascade default 20)')
    p.add_argument('--batch-size', type=int, help='(Cascade default 1024)')
    p.add_argument('--verbose', type=int, choices=[0, 1, 2, 3], help='Cascade verbosity (default 1)')
    p.add_argument('--dry-run', action='store_true', help='check settings and ground truth, train nothing')
    p.add_argument('--allow-old-cascade', action='store_true',
                   help='train even if the Cascade checkout predates the fix of issue #90')
    p.set_defaults(func=cmd_train)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
