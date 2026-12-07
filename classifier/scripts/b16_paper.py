"""Recompute the Baden 2016 chirp traces as described in the paper's Methods, then rerun the Q3 classification.

Baden et al. 2016, Methods ("Data analysis"): "we de-trended the Ca2+ traces by high-pass filtering above ~0.1Hz.
[...] we then subtracted the baseline (median of first eight samples), computed the median activity r(t) across
stimulus repetitions [...] and normalized it such that max(|r(t)|) = 1."
b16_timebase.py instead used a Savitzky-Golay detrend (60 s, order 3), the mean over repetitions, and interpolation
at line-precise times. To see which step matters, every combination is computed:

  detrend   sg60    trace minus Savitzky-Golay (60 s, order 3), as b16_timebase.py
            hp      high-pass 0.1 Hz, Butterworth order 2, zero phase (sosfiltfilt): the paper's description
            hpc     high-pass 0.01 Hz, Butterworth order 1, causal (sosfilt); the best of a sweep on fields
                    8, 58, 78, 94 (0.005-0.05 Hz, order 1/2, zero phase/causal, SG 20-300 s, linear). Stronger
                    high-passes (>= 0.05 Hz) lower the agreement with chirp_avg clearly.
  sampling  interp  each repetition read at trigger + s * chirp_time + c (s, c fitted per field in b16_timebase.py)
            frames  each repetition = 249 frames from the trigger frame + d, no interpolation (Igor-like); the
                    integer frame shift d is chosen per field by the best mean correlation with chirp_avg
  average   mean / median over repetitions; per repetition the baseline (median of the first 8 samples) is
            subtracted first, and the average is normalized to max |x| = 1.

Variant names are <detrend>_<sampling>_<average>, e.g. hp_frames_median (the paper's description).
Some fields (e.g. 58, 78) have repetitions with large slow deflections that a weak detrend leaves in; the mean over
repetitions then fails (r ~ 0) and the median does not.

Usage:
    uv run --no-sync python scripts/b16_paper.py traces all|3,4,22 [--workers 4]
        per field: CACHE_DIR/paper_fields/<k>.pkl (skips existing). Needs fields/<k>.pkl from b16_timebase.py and
        read access to the raw data (b16_paths.DATA_ROOT).
    uv run --no-sync python scripts/b16_paper.py classify [--n-jobs N] [--n-estimators 20] [--folds 5]
        correlation with chirp_avg and out-of-fold classifier accuracy per variant (training data and classifier
        hyperparameters from b16_paths.CLASSIFIER_DIR, the 4.1 GB shipped model is not needed). Writes
        RESULTS_DIR/paper_summary.txt and paper_summary.csv.
"""
import argparse, glob, os, pickle, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, butter, sosfilt, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_paths as P

N = 249
DT = 0.128
N_BASE = 8
HP_HZ = 0.1
HPC_HZ = 0.01
FRAME_SHIFTS = np.arange(-3, 4)
DETRENDS = ['sg60', 'hp', 'hpc']
SAMPLINGS = ['interp', 'frames']
AVERAGES = ['mean', 'median']
VARIANTS = [f'{d}_{s}_{a}' for d in DETRENDS for s in SAMPLINGS for a in AVERAGES]
OUT_SUB = 'paper_fields'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def detrend(tr, kind, fs):
    if kind == 'sg60':
        win = int(round(60 * fs)) | 1
        return tr - savgol_filter(tr, min(win, (tr.size // 2) * 2 - 1), 3)
    if kind == 'hp':
        return sosfiltfilt(butter(2, HP_HZ, 'highpass', fs=fs, output='sos'), tr)
    if kind == 'hpc':
        sos = butter(1, HPC_HZ, 'highpass', fs=fs, output='sos')
        return sosfilt(sos, tr - tr[:int(round(5 * fs))].mean())  # start near 0 to limit the onset transient
    raise ValueError(kind)


def average(reps, kind):
    """reps: (n_rep, N), baseline subtracted per repetition first; then mean / median, max abs 1."""
    reps = reps - np.median(reps[:, :N_BASE], axis=1, keepdims=True)
    a = np.mean(reps, 0) if kind == 'mean' else np.median(reps, 0)
    return a / np.abs(a).max()


def mean_corr(X, M):
    Xz = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
    Mz = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-12)
    return np.mean(Xz * Mz, 1)


def process_field(k, fp_timebase):
    import b16_timebase as TB  # needs the raw data and dji_allgcl2; imported here so 'classify' runs without them
    from djimaging.utils.scanm.recording import ScanMRecording
    r0 = pickle.load(open(fp_timebase, 'rb'))
    if 'A' not in r0 or not np.isfinite(r0.get('r', np.nan)):
        return dict(k=k, skipped='no fit in timebase pickle')
    # the stored path is from the machine that ran b16_timebase.py: find the same file name under DATA_ROOT
    name = os.path.basename(r0['file'].replace('\\', '/'))
    f = [c for c in TB.chirp_candidates(k) if os.path.basename(c) == name]
    if not f:
        return dict(k=k, skipped=f'{name} not found under {P.DATA_ROOT}')
    f = f[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rec = ScanMRecording(filepath=f, setup_id=2, date=r0['date'], stimulator_delay=0., scan_width_um=71.5,
                             npixartifact=0, trigger_threshold=20000)
    st = rec.ch_stacks['wDataCh0'].astype(float)
    fn = TB.ORIENTATIONS[r0['orient']]
    line_idx = fn(np.tile(np.arange(st.shape[1])[None, :], (st.shape[0], 1)).astype(float))
    stack = np.stack([fn(st[:, :, i]) for i in range(st.shape[2])], -1)
    nf = st.shape[2]
    line_dur = rec.scan_line_duration
    frame_dt = st.shape[1] * line_dur
    ft = np.arange(nf) * frame_dt
    fs = 1 / frame_dt
    t1 = np.asarray(r0['tt'])[::2]
    s, c = r0['s'], r0['c']
    rois = TB.B['rois'][:, :, k]
    cells = np.asarray(r0['cells'])
    M = TB.B['chirp_avg'][:, cells].T
    tau = s * TB.CT + c  # mat sample times after the trigger

    raw = np.array([stack[rois == TB.B['cell_id'][cc, 6]].mean(0) for cc in cells])  # (n_cells, nf)
    roi_t0 = np.array([line_idx[rois == TB.B['cell_id'][cc, 6]].mean() * line_dur for cc in cells])
    # repetitions complete for both samplings
    trig_frames = np.floor(t1 / frame_dt).astype(int)
    ok_rep = (t1 + tau[-1] + 0.2 < ft[-1]) & (trig_frames + FRAME_SHIFTS.max() + N <= nf) \
        & (trig_frames + FRAME_SHIFTS.min() >= 0)
    t1, trig_frames = t1[ok_rep], trig_frames[ok_rep]
    res = dict(k=k, file=f, cells=cells, n_reps=int(ok_rep.sum()), s=s, c=c, field_r_timebase=r0['r'])
    if len(t1) < 2:
        res['skipped'] = f'{len(t1)} complete repetitions'
        return res

    for dk in DETRENDS:
        D = np.array([detrend(tr, dk, fs) for tr in raw])
        # interp: line-precise time of each ROI
        reps_i = np.array([[np.interp(t + tau, ft + t0, d) for t in t1] for d, t0 in zip(D, roi_t0)])
        # frames: choose the frame shift per field (mean average, mean corr over cells)
        r_shift = []
        for sh in FRAME_SHIFTS:
            X = np.array([average(np.array([d[f0 + sh:f0 + sh + N] for f0 in trig_frames]), 'mean') for d in D])
            r_shift.append(np.mean(mean_corr(X, M)))
        sh = FRAME_SHIFTS[int(np.argmax(r_shift))]
        res[f'frame_shift_{dk}'] = int(sh)
        res[f'frame_shift_r_{dk}'] = np.array(r_shift)
        reps_f = np.array([[d[f0 + sh:f0 + sh + N] for f0 in trig_frames] for d in D])
        for sk, reps in [('interp', reps_i), ('frames', reps_f)]:
            for ak in AVERAGES:
                X = np.array([average(rp, ak) for rp in reps])
                res[f'{dk}_{sk}_{ak}'] = X.astype(np.float32)
                res[f'r__{dk}_{sk}_{ak}'] = np.array([np.corrcoef(x, m)[0, 1] for x, m in zip(X, M)])
    return res


def run_one(args):
    k, fp, out_fp = args
    t0 = time.time()
    try:
        res = process_field(k, fp)
    except Exception as e:
        res = dict(k=k, fatal=repr(e)[:300])
    pickle.dump(res, open(out_fp, 'wb'))
    msg = res.get('skipped') or res.get('fatal') or ' '.join(
        f'{v}={np.median(res["r__" + v]):.3f}' for v in ['sg60_interp_mean', 'hp_interp_median', 'hp_frames_median'])
    return f'{k:3d} n={len(res.get("cells", []))} reps={res.get("n_reps")} ' \
           f'shift={res.get("frame_shift_hp")} {msg} ({time.time() - t0:.0f} s)'


def main_traces(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('fields', help="'all' or comma-separated mat field indices k (0-based)")
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args(argv)
    files = {int(os.path.basename(f)[:3]): f for f in sorted(glob.glob(os.path.join(P.CACHE_DIR, 'fields', '*.pkl')))}
    ks = sorted(files) if a.fields == 'all' else [int(x) for x in a.fields.split(',')]
    out_dir = os.path.join(P.CACHE_DIR, OUT_SUB)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(k, files[k], os.path.join(out_dir, f'{k:03d}.pkl')) for k in ks
            if k in files and not os.path.exists(os.path.join(out_dir, f'{k:03d}.pkl'))]
    log(f'{len(jobs)} fields to do -> {out_dir}')
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for msg in pool.imap_unordered(run_one, jobs):
                log(msg)
    else:
        for j in jobs:
            log(run_one(j))


def main_classify(argv):
    import b16_q3 as Q
    from djimaging.utils.baden16_utils import load_baden_data
    from djimaging.tables.classifier_v2.celltype_assignment_v2 import extract_features
    from sklearn.model_selection import StratifiedKFold
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-estimators', type=int, default=None, help='override for quick tests')
    a = ap.parse_args(argv)
    lines = []

    def out(*x):
        s_ = ' '.join(str(v) for v in x); lines.append(s_); log(s_)

    cl, _, _, chirp, chirp_qi, bar, bar_qi, _, bar_dp, area = load_baden_data(
        os.path.join(P.CLASSIFIER_DIR, 'RGCData_postprocessed.mat'), quality_filter=False)
    in_train = (cl > 0) & ((bar_qi > 0.6) | (chirp_qi > 0.45))
    B = np.load(os.path.join(P.CACHE_DIR, 'b16.npz'))
    assert np.array_equal(cl, B['cluster_idx'].ravel())
    year = B['cell_id'][:, 0].astype(int)
    n = len(cl)

    V = {v: np.full((n, N), np.nan) for v in VARIANTS}
    R = {v: np.full(n, np.nan) for v in VARIANTS}
    field_r, shift = np.full(n, np.nan), {}
    files = sorted(glob.glob(os.path.join(P.CACHE_DIR, OUT_SUB, '*.pkl')))
    for fp in files:
        r = pickle.load(open(fp, 'rb'))
        if 'skipped' in r or 'fatal' in r:
            out(f'field {r["k"]}: {r.get("skipped") or r.get("fatal")}')
            continue
        cells = r['cells']
        field_r[cells] = r['field_r_timebase']
        shift[r['k']] = r['frame_shift_hp']
        for v in VARIANTS:
            V[v][cells] = r[v]
            R[v][cells] = r['r__' + v]
    common = in_train & np.isfinite(V[VARIANTS[0]]).all(1)
    rep = common & (field_r >= Q.LOW_R)
    out(f'{len(files)} field pickles; training cells with traces {common.sum()}, in reproducing fields {rep.sum()}')
    sh = pd.Series(shift)
    out(f'frame shift (hp) per field: {sh.value_counts().sort_index().to_dict()}')

    rows = []
    for v in VARIANTS:
        rows.append(dict(variant=v, r_median_all=np.median(R[v][common]), r_median_reproduce=np.median(R[v][rep]),
                         r_p25_reproduce=np.percentile(R[v][rep], 25)))
    out('\n== correlation with chirp_avg (training cells) ==\n' + pd.DataFrame(rows).set_index('variant').round(3)
        .to_string())

    V = {'mat': chirp.astype(float), **V}
    cell_r = R['sg60_interp_mean']
    chirp_feats = np.load(os.path.join(P.CLASSIFIER_DIR, 'chirp_feats.npz'))
    bar_feats = np.load(os.path.join(P.CLASSIFIER_DIR, 'bar_feats.npz'))
    X = {k: extract_features(v, bar, bar_dp, area, chirp_feats, bar_feats)[0] for k, v in V.items()}

    idx = np.flatnonzero(in_train)
    oof = {k: np.full((n, Q.CLUSTER_IDS.size), np.nan, dtype=np.float32) for k in V}
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    for f, (tr, te) in enumerate(skf.split(idx, cl[idx])):
        t0 = time.time()
        model = Q.make_oof_model(None, a.n_estimators, a.n_jobs)
        model.fit(X['mat'][idx[tr]], cl[idx[tr]])
        for k in V:
            oof[k][idx[te]] = Q.predict(model, X[k][idx[te]])
        log(f'fold {f + 1}/{a.folds}: {time.time() - t0:.0f} s')
        del model
    out(f'out-of-fold: {a.folds}-fold stratified (seed {a.seed}), n_estimators {a.n_estimators or 600}')

    table, preds = [], {}
    for k, P_ in oof.items():
        pred, rws = Q.summarize(P_, cl, year, field_r, cell_r, in_train, common)
        preds[k] = pred
        table += [dict(variant=k, **rw) for rw in rws]
    for k in VARIANTS:
        m = common & (preds[k] > 0)
        table.append(dict(variant=k, subset='common:same_as_mat_pred', n=int(m.sum()),
                          acc_cluster=np.mean(preds[k][m] == preds['mat'][m])))
    df = pd.DataFrame(table)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 1000)
    cols = ['common', 'common_reproduce', 'common_low_r', 'common_reproduce_2013', 'common_reproduce_2014_15',
            'common_cell_r>0.8', 'common:same_as_mat_pred']
    for val in ['acc_cluster', 'acc_group']:
        piv = df.pivot_table(index='variant', columns='subset', values=val, sort=False)
        out(f'\n== oof: {val} vs final_idx ==\n' + piv[[c for c in cols if c in piv]].round(3).to_string())
    out('\n== n per subset ==\n' + df.drop_duplicates('subset').set_index('subset').n.to_string())

    os.makedirs(P.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(P.RESULTS_DIR, 'paper_summary.txt'), 'w') as fh:
        fh.write(' '.join(sys.argv) + '\n' + '\n'.join(lines) + '\n')
    df.to_csv(os.path.join(P.RESULTS_DIR, 'paper_summary.csv'), index=False)
    log('written', os.path.join(P.RESULTS_DIR, 'paper_summary.txt'))


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('traces', 'classify'):
        sys.exit(__doc__)
    {'traces': main_traces, 'classify': main_classify}[sys.argv[1]](sys.argv[2:])
