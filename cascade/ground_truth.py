"""Prepare Cascade ground truth that is preprocessed exactly like the traces Cascade gets in djimaging.

`CascadeTraces` (djimaging/tables/spike_estimation/cascade.py) does not compute dF/F. It detrends each trace with a
Savitzky-Golay filter and scales it so that its 2.5th percentile is 0 and its 80th percentile is 1
(`compute_cascade_firing_rate`), like Theis et al. 2016. Cascade's own ground truth is dF/F, so a model trained on it
sees our traces on a different scale. This script writes ground truth in Cascade's format whose traces went through
the same function at our frame rate, so that training data and model input match.

Subcommands:

    spikefinder   convert a Spikefinder dataset (e.g. 4: mouse retina, OGB-1, 7.8 Hz; Theis et al. 2016) to Cascade
                  ground truth files, preprocessed like CascadeTraces
    preprocess    write preprocessed copies of Cascade ground truth datasets (resampled to the frame rate first)
    info          summarize ground truth folders: neurons, duration, frame rate, spike rate, noise level

Each written dataset folder gets a preprocessing.json; train_cascade_model.py prints it and warns when the datasets of
a model were preprocessed differently.
"""

import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio
from scipy.signal import resample

from train_cascade_model import DEFAULT_DATASETS

EPHYS_UNIT = 1e-4  # Cascade's events_AP are in units of 0.1 ms
DEFAULT_RATE = 7.8125


# ----------------------------------------------------------------------------------------------------------------------
# Preprocessing (same function as CascadeTraces)
# ----------------------------------------------------------------------------------------------------------------------

def preprocessing_params(args):
    return dict(function='djimaging.tables.spike_estimation.cascade.compute_cascade_firing_rate',
                frame_rate=args.frame_rate, window_length=args.window_length, poly_order=args.poly_order,
                q_lower=args.q_lower, q_upper=args.q_upper, f_cutoff=args.f_cutoff)


def preprocess(trace, frame_rate, params):
    """Preprocess one trace exactly like CascadeTraces.make."""
    from djimaging.tables.spike_estimation.cascade import compute_cascade_firing_rate
    return compute_cascade_firing_rate(
        np.asarray(trace, dtype=float), trace_dt=1. / frame_rate, window_len_seconds=params['window_length'],
        poly_order=params['poly_order'], q_lower=params['q_lower'], q_upper=params['q_upper'],
        f_cutoff=params['f_cutoff'])


def resample_to_rate(trace, times, frame_rate):
    """Resample a trace to `frame_rate` like Cascade does (Fourier method); returns (trace, times)."""
    trace, times = np.asarray(trace, dtype=float), np.asarray(times, dtype=float)
    rate = 1. / np.mean(np.diff(times))
    if abs(rate - frame_rate) / frame_rate < 1e-6:
        return trace, times
    n = int(round(trace.size * frame_rate / rate))
    new_trace = resample(trace, n)
    new_times = times[0] + np.arange(n) / frame_rate
    return new_trace, new_times


# ----------------------------------------------------------------------------------------------------------------------
# Cascade ground truth files
# ----------------------------------------------------------------------------------------------------------------------

def read_ground_truth_file(path):
    """Trials of a Cascade ground truth file as dicts with fluo_time (s), fluo_mean and events_AP (0.1 ms units)."""
    cell = sio.loadmat(path)['CAttached'][0]
    trials = []
    for trial in cell:
        rec = trial[0][0]
        names = rec.dtype.names
        if not all(k in names for k in ('fluo_time', 'fluo_mean', 'events_AP')):
            continue
        fluo_time = np.squeeze(np.asarray(rec['fluo_time'], dtype=float)).ravel()
        fluo_mean = np.squeeze(np.asarray(rec['fluo_mean'], dtype=float)).ravel()[:fluo_time.size]
        events = np.asarray(rec['events_AP'], dtype=float).ravel()
        valid = ~np.isnan(fluo_time)
        trials.append(dict(fluo_time=fluo_time[valid], fluo_mean=fluo_mean[valid], events_AP=events[~np.isnan(events)]))
    return trials


def write_ground_truth_file(path, trials):
    """Write trials in the layout Cascade reads: a cell array 'CAttached' of structs (see calibrated_ground_truth...)."""
    dtype = [('fluo_time', object), ('fluo_mean', object), ('events_AP', object)]
    cell = np.empty((1, len(trials)), dtype=object)
    for i, t in enumerate(trials):
        rec = np.empty((1, 1), dtype=dtype)
        rec[0, 0] = tuple(np.asarray(t[k], dtype=float).reshape(-1, 1) for k in ('fluo_time', 'fluo_mean', 'events_AP'))
        cell[0, i] = rec
    sio.savemat(path, {'CAttached': cell}, do_compression=True)


def write_dataset_info(folder, params, source, extra=None):
    info = dict(preprocessing=params, source=source, created=datetime.datetime.now().isoformat(timespec='seconds'),
                command=' '.join(sys.argv), **(extra or {}))
    with open(os.path.join(folder, 'preprocessing.json'), 'w') as f:
        json.dump(info, f, indent=2)


def make_output_folder(folder):
    if os.path.exists(folder) and os.listdir(folder):
        sys.exit(f'{folder} exists and is not empty; remove it or choose another output folder.')
    os.makedirs(folder, exist_ok=True)


def noise_level(trace, frame_rate):
    """Cascade's noise level (utils.calculate_noise_levels)."""
    return float(np.nanmedian(np.abs(np.diff(trace))) / np.sqrt(frame_rate) * 100)


# ----------------------------------------------------------------------------------------------------------------------
# spikefinder
# ----------------------------------------------------------------------------------------------------------------------

def load_spikefinder_split(folder, dataset, split):
    """Calcium (100 Hz), spike counts per 10 ms bin and, if available, spike times in s for one split."""
    import pandas as pd
    calcium_file = os.path.join(folder, f'{dataset}.{split}.calcium.csv')
    spikes_file = os.path.join(folder, f'{dataset}.{split}.spikes.csv')
    if not (os.path.isfile(calcium_file) and os.path.isfile(spikes_file)):
        return None
    calcium, spikes = pd.read_csv(calcium_file), pd.read_csv(spikes_file)

    # Spike times at 1 ms resolution exist for the test splits (data.<dataset>.test.preprocessed.mat, in ms)
    spike_times = None
    mat_file = os.path.join(folder, f'data.{dataset}.{split}.preprocessed.mat')
    if os.path.isfile(mat_file):
        data = sio.loadmat(mat_file, squeeze_me=True, struct_as_record=False)['data']
        spike_times = [np.atleast_1d(np.asarray(d.spike_times, dtype=float)) / 1000. for d in np.atleast_1d(data)]

    cells = []
    for i, col in enumerate(calcium.columns):
        trace = calcium[col].dropna().values
        counts = spikes[col].values[:trace.size]
        counts = np.nan_to_num(counts).astype(int)
        if spike_times is not None:
            times = spike_times[i]
            times = times[times < trace.size / 100.]
        else:  # bin i covers [10 i, 10 (i + 1)) ms (checked against the 1 ms spike times of the test split)
            times = (np.repeat(np.arange(counts.size), counts) + 0.5) / 100.
        cells.append(dict(trace=trace, spike_times=times, n_binned=int(counts.sum())))
    return cells


def cmd_spikefinder(args):
    params = preprocessing_params(args)
    out = os.path.join(args.out_folder, args.name)
    splits = {s: load_spikefinder_split(args.spikefinder_folder, args.dataset, s) for s in args.splits}
    if not any(splits.values()):
        sys.exit(f'No {args.dataset}.<split>.calcium.csv / spikes.csv files in {args.spikefinder_folder}.')
    make_output_folder(out)

    cells_info = []
    for split, cells in splits.items():
        if cells is None:
            print(f'{split}: no files, skipped')
            continue
        for i, c in enumerate(cells):
            # Spikefinder traces were upsampled from the native frame rate to 100 Hz (scipy.signal.resample);
            # resampling back recovers the native frames, frame k at k / native_rate
            n_native = c['trace'].size * args.native_rate / 100.
            if abs(n_native - round(n_native)) > 0.1:
                print(f'WARNING: {split} cell {i}: {c["trace"].size} samples at 100 Hz are not a whole number of '
                      f'frames at {args.native_rate} Hz ({n_native:.2f})')
            n_native = int(round(n_native))
            trace = resample(c['trace'], n_native)
            times = np.arange(n_native) / args.native_rate
            trace, times = resample_to_rate(trace, times, args.frame_rate)
            pp = preprocess(trace, args.frame_rate, params)
            name = f'{args.prefix}_{split}{i:02d}'
            write_ground_truth_file(os.path.join(out, f'{name}_mini.mat'),
                                    [dict(fluo_time=times, fluo_mean=pp, events_AP=c['spike_times'] / EPHYS_UNIT)])
            duration = times[-1] + 1. / args.frame_rate
            cells_info.append(dict(name=name, split=split, duration_s=round(float(duration), 2),
                                   n_spikes=int(c['spike_times'].size), n_spikes_binned=c['n_binned'],
                                   noise_level=round(noise_level(pp, args.frame_rate), 2)))
            print(f'{name}: {duration:6.1f} s, {c["spike_times"].size:5d} spikes '
                  f'({c["spike_times"].size / duration:.2f} Hz), noise level {noise_level(pp, args.frame_rate):.2f}')

    write_dataset_info(out, params, source=dict(spikefinder_folder=os.path.abspath(args.spikefinder_folder),
                                                dataset=args.dataset, native_rate=args.native_rate),
                       extra=dict(cells=cells_info))
    print(f'\n{len(cells_info)} cells written to {out}')


# ----------------------------------------------------------------------------------------------------------------------
# preprocess
# ----------------------------------------------------------------------------------------------------------------------

def cmd_preprocess(args):
    params = preprocessing_params(args)
    datasets = args.datasets or DEFAULT_DATASETS
    missing = [ds for ds in datasets if not glob.glob(os.path.join(args.source_folder, ds, '*_mini.mat'))]
    if missing:
        sys.exit(f'No *_mini.mat files for {missing} in {args.source_folder}.')

    min_frames = int(np.ceil(args.min_duration * args.frame_rate))
    for ds in datasets:
        out = os.path.join(args.out_folder, ds)
        make_output_folder(out)
        n_files, n_trials, n_skipped, noise = 0, 0, 0, []
        for path in sorted(glob.glob(os.path.join(args.source_folder, ds, '*_mini.mat'))):
            new_trials = []
            for t in read_ground_truth_file(path):
                trace, times = t['fluo_mean'], t['fluo_time']
                if trace.size < 3 or not np.all(np.isfinite(times)):
                    n_skipped += 1
                    continue
                bad = ~np.isfinite(trace)
                if bad.mean() > 0.05:
                    n_skipped += 1
                    continue
                if bad.any():  # a few missing samples: interpolate
                    trace = np.interp(times, times[~bad], trace[~bad])
                trace, times = resample_to_rate(trace, times, args.frame_rate)
                if trace.size < min_frames:
                    n_skipped += 1
                    continue
                pp = preprocess(trace, args.frame_rate, params)
                new_trials.append(dict(fluo_time=times, fluo_mean=pp, events_AP=t['events_AP']))
                noise.append(noise_level(pp, args.frame_rate))
            if new_trials:
                write_ground_truth_file(os.path.join(out, os.path.basename(path)), new_trials)
                n_files += 1
                n_trials += len(new_trials)
        write_dataset_info(out, params, source=dict(folder=os.path.abspath(os.path.join(args.source_folder, ds))),
                           extra=dict(n_neurons=n_files, n_trials=n_trials, n_trials_skipped=n_skipped))
        noise_txt = f', noise level median {np.median(noise):.2f}' if noise else ''
        print(f'{ds:45s} {n_files:4d} neurons, {n_trials:4d} trials ({n_skipped} skipped){noise_txt}')


# ----------------------------------------------------------------------------------------------------------------------
# info
# ----------------------------------------------------------------------------------------------------------------------

def cmd_info(args):
    for folder in args.folders:
        files = sorted(glob.glob(os.path.join(folder, '*_mini.mat')))
        if not files:
            print(f'{folder}: no *_mini.mat files')
            continue
        dur, spikes, rates, noise = 0., 0, [], []
        for path in files:
            for t in read_ground_truth_file(path):
                fr = 1. / np.nanmean(np.diff(t['fluo_time']))
                dur += t['fluo_time'][-1] - t['fluo_time'][0]
                spikes += t['events_AP'].size
                rates.append(fr)
                noise.append(noise_level(t['fluo_mean'], fr))
        info_file = os.path.join(folder, 'preprocessing.json')
        prep = 'preprocessed' if os.path.isfile(info_file) else 'dF/F'
        print(f'{os.path.basename(os.path.normpath(folder)):45s} {len(files):4d} neurons, {dur / 60:6.1f} min, '
              f'{spikes:6d} spikes ({spikes / max(dur, 1e-9):.2f} Hz), frame rate {np.median(rates):7.2f} Hz, '
              f'noise level {np.percentile(noise, 5):.2f}-{np.median(noise):.2f}-{np.percentile(noise, 95):.2f} '
              f'(5/50/95%), {prep}')


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------

def add_preprocessing_args(p):
    g = p.add_argument_group('preprocessing (defaults = CascadeTracesParams.add_default)')
    g.add_argument('--frame-rate', type=float, default=DEFAULT_RATE, help=f'Hz (default {DEFAULT_RATE})')
    g.add_argument('--window-length', type=float, default=60, help='Savitzky-Golay window in s (default 60)')
    g.add_argument('--poly-order', type=int, default=3, help='Savitzky-Golay order (default 3)')
    g.add_argument('--q-lower', type=float, default=2.5, help='percentile mapped to 0 (default 2.5)')
    g.add_argument('--q-upper', type=float, default=80., help='percentile mapped to 1 (default 80)')
    g.add_argument('--f-cutoff', type=float, default=None, help='low-pass cutoff in Hz (default none)')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('spikefinder', help='convert a Spikefinder dataset')
    p.add_argument('--spikefinder-folder', required=True,
                   help='folder with <dataset>.<split>.calcium.csv / .spikes.csv (and data.<dataset>.test.preprocessed'
                        '.mat for 1 ms spike times)')
    p.add_argument('--out-folder', required=True, help='ground truth root folder; the dataset folder is created in it')
    p.add_argument('--dataset', type=int, default=4, help='Spikefinder dataset number (default 4: retina, OGB-1)')
    p.add_argument('--splits', nargs='+', default=['train', 'test'], help='default: train test')
    p.add_argument('--native-rate', type=float, default=7.8125,
                   help='frame rate before Spikefinder upsampled to 100 Hz (default 7.8125)')
    p.add_argument('--name', default='DS90-OGB1-m-retina-Theis2016', help='dataset folder name')
    p.add_argument('--prefix', default='Theis2016_retina', help='file name prefix')
    add_preprocessing_args(p)
    p.set_defaults(func=cmd_spikefinder)

    p = sub.add_parser('preprocess', help='write preprocessed copies of Cascade ground truth datasets')
    p.add_argument('--source-folder', required=True, help='Cascade ground truth folder, e.g. <Cascade>/Ground_truth')
    p.add_argument('--out-folder', required=True, help='new ground truth root folder')
    p.add_argument('--datasets', nargs='+', help='default: the default datasets of train_cascade_model.py')
    p.add_argument('--min-duration', type=float, default=10., help='skip shorter trials, in s (default 10)')
    add_preprocessing_args(p)
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser('info', help='summarize ground truth folders')
    p.add_argument('folders', nargs='+')
    p.set_defaults(func=cmd_info)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
