"""Q3: RGC classifier v2 predictions for the recomputed Baden 2016 chirp traces.

Chirp variants (bar time component, DS p-value and ROI area always from RGCData_postprocessed.mat):
  mat             training chirp (= chirp_avg / max|chirp_avg|), sanity check
  recomp_fit      recomputed trace at the per-field fitted time base (recomputed_at_mat_times)
  recomp_nominal  recomputed trace at the nominal time base (sample i at trigger time 0.128 * i)
  ppv2_d27        recomputed trace through emulated preprocess_chirp_v2, stimulator delay 27 ms (table, setup 2)
  ppv2_d65        same, delay 65 ms (measured display latency)
  ppv2_dfield     same, delay = the field's measured OFF-step latency of the light artifact
Models: the shipped classifier (in-sample on the training cells) and out-of-fold predictions (clone of the shipped
model, stratified k-fold over the training cells; each cell is predicted by the model that did not see it).

Run (cluster, needs ~16 GB RAM for the shipped model plus one fold model):
    uv run --no-sync python scripts/b16_q3.py [--n-jobs N] [--folds 5] [--skip-shipped] [--skip-oof]
Test with a small model: --skip-shipped --n-estimators 20
Writes RESULTS_DIR/q3_summary.txt, RESULTS_DIR/q3_predictions.npz (predicted cluster per variant / model) and
CACHE_DIR/q3_probs.npz (all probabilities).
"""
import argparse, gc, glob, os, pickle, sys, time
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_paths as P
from djimaging.utils.baden16_utils import load_baden_data, BADEN_CLUSTER_INFO
from djimaging.tables.classifier_v2.celltype_assignment_v2 import extract_features

GRID_DT = 0.002
GRID = np.arange(-0.6, 33.6, GRID_DT)  # as in b16_timebase.py: time after the first trigger of a repetition
N = 249
DT = 0.128
LOW_R = 0.4  # field r below which a field "does not reproduce" (README Q2)

CLUSTER_IDS = BADEN_CLUSTER_INFO[:, 0].astype(int)
GROUP_OF = dict(zip(CLUSTER_IDS, BADEN_CLUSTER_INFO[:, 2].astype(int)))
SUPER_OF = dict(zip(CLUSTER_IDS, BADEN_CLUSTER_INFO[:, 3].astype(str)))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def norm_amp_one(x):
    return x / np.abs(x).max(axis=-1, keepdims=True)


def norm_like_mat(x, n_base=8):
    """Recomputed trace (arbitrary offset) -> like the training chirp: baseline (median of the first 8 samples,
    ~1 s dark) subtracted, max abs 1. The mat chirp_avg has this baseline already (median of its first 8 samples
    ~0), and the training traces are chirp_avg / max|chirp_avg|."""
    return norm_amp_one(x - np.median(x[..., :n_base], axis=-1, keepdims=True))


def baden16like_times():
    """Exactly as preprocess_chirp_v2."""
    d1, d2 = 0.128, 1. / 7.5
    ts1 = np.arange(0, 80) * d1
    ts2 = ts1[-1] + np.arange(1, 1 + 80) * d2
    ts3 = ts2[-1] + np.arange(1, 1 + N - len(ts1) - len(ts2)) * d1
    return np.concatenate([ts1, ts2, ts3])


BADEN16LIKE_TIMES = baden16like_times()


def emulate_ppv2(a, delay, stim_dur):
    """preprocess_chirp_v2 on a rep-averaged trace a (GRID, raw trigger time). The pipeline adds the stimulator
    delay to the triggers, cuts snippets from the delayed trigger, subtracts the median of the first 8 * 0.128 s,
    samples the average at 7.8125 Hz (average_times = 0.128 * j), normalizes, and reads it at
    baden16like_times - 0.128 (edges held), then normalizes again."""
    n = int(np.ceil(stim_dur / DT))
    avg_t = np.arange(n) * DT
    base = np.median(a[(GRID >= delay) & (GRID < delay + 8 * DT)])
    avg = norm_amp_one(np.interp(delay + avg_t, GRID, a) - base)
    out = interp1d(avg_t + 0.128, avg, assume_sorted=True, bounds_error=False,
                   fill_value=(avg[0], avg[-1]))(BADEN16LIKE_TIMES)
    return norm_amp_one(out)


def load_fields(cache_dir, n_cells):
    """Recomputed chirp variants per mat cell (NaN rows where there is none) and per-cell field info."""
    names = ['recomp_fit', 'recomp_nominal', 'ppv2_d27', 'ppv2_d65', 'ppv2_dfield']
    V = {k: np.full((n_cells, N), np.nan) for k in names}
    info = pd.DataFrame(dict(field_r=np.full(n_cells, np.nan), cell_r=np.full(n_cells, np.nan),
                             delay_field=np.full(n_cells, np.nan)))
    files = sorted(glob.glob(os.path.join(cache_dir, 'fields', '*.pkl')))
    if not files:
        raise FileNotFoundError(f'no field pickles in {cache_dir}/fields (run b16_timebase.py first)')
    tn = DT * np.arange(N)
    for fp in files:
        r = pickle.load(open(fp, 'rb'))
        if 'A' not in r or not np.isfinite(r.get('r', np.nan)):
            continue
        A, cells = np.asarray(r['A']), np.asarray(r['cells'])
        assert A.shape[1] == GRID.size, (fp, A.shape)
        t1 = np.asarray(r['tt'])[::2]
        stim_dur = np.median(np.diff(t1)) if len(t1) > 1 else 32.77
        lat = r.get('art', {}).get('lat_off_ms', np.nan)
        lat = lat / 1e3 if np.isfinite(lat) else 0.065
        V['recomp_fit'][cells] = norm_like_mat(np.asarray(r['recomputed_at_mat_times']))
        V['recomp_nominal'][cells] = norm_like_mat(np.array([np.interp(tn, GRID, a) for a in A]))
        for name, d in [('ppv2_d27', 0.027), ('ppv2_d65', 0.065), ('ppv2_dfield', lat)]:
            V[name][cells] = np.array([emulate_ppv2(a, d, stim_dur) for a in A])
        info.loc[cells, 'field_r'] = r['r']
        info.loc[cells, 'cell_r'] = r['cell_r']
        info.loc[cells, 'delay_field'] = lat
    log(f'{len(files)} field pickles, {np.isfinite(info.field_r).sum()} cells with recomputed traces')
    return V, info


def set_n_jobs(model, n_jobs):
    for cc in getattr(model, 'calibrated_classifiers_', []):
        if hasattr(cc.estimator, 'n_jobs'):
            cc.estimator.n_jobs = n_jobs
    return model


def predict(model, X):
    """Probabilities (n, 75) in cluster order 1..75; NaN rows where a feature is NaN."""
    out = np.full((len(X), CLUSTER_IDS.size), np.nan, dtype=np.float32)
    ok = np.isfinite(X).all(1)
    if ok.any():
        p = model.predict_proba(X[ok])
        cols = np.searchsorted(CLUSTER_IDS, model.classes_.astype(int))
        out[np.ix_(np.flatnonzero(ok), cols)] = p
    return out


def summarize(P_, y, year, field_r, cell_r, in_train, common):
    pred = np.where(np.isfinite(P_).all(1), np.nanargmax(np.nan_to_num(P_, nan=-1), 1) + 1, 0)
    rows = []
    subsets = {
        'train_all': in_train,
        'common': common,
        'common_2013': common & (year == 2013),
        'common_2014_15': common & (year >= 2014),
        'common_reproduce': common & (field_r >= LOW_R),
        'common_low_r': common & (field_r < LOW_R),
        'common_reproduce_2013': common & (field_r >= LOW_R) & (year == 2013),
        'common_reproduce_2014_15': common & (field_r >= LOW_R) & (year >= 2014),
        'common_cell_r>0.8': common & (cell_r > 0.8),
    }
    for sname, m in subsets.items():
        m = m & (pred > 0)
        if not m.any():
            continue
        g = np.array([GROUP_OF[c] for c in pred[m]]); gy = np.array([GROUP_OF[c] for c in y[m]])
        s = np.array([SUPER_OF[c] for c in pred[m]]); sy = np.array([SUPER_OF[c] for c in y[m]])
        rows.append(dict(subset=sname, n=int(m.sum()), acc_cluster=np.mean(pred[m] == y[m]), acc_group=np.mean(g == gy),
                         acc_super=np.mean(s == sy), p_max=np.nanmean(np.nanmax(P_[m], 1))))
    return pred, rows


def make_oof_model(template, n_estimators, n_jobs):
    from sklearn.base import clone
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    if template is not None:
        model = clone(template)
    else:  # dev_new_classifier.ipynb
        model = CalibratedClassifierCV(estimator=RandomForestClassifier(
            ccp_alpha=1e-4, max_depth=20, max_features=4, min_samples_leaf=2, min_samples_split=5, n_estimators=600,
            random_state=765), method='sigmoid', cv=5)
    params = dict(estimator__n_jobs=n_jobs)
    if n_estimators:
        params['estimator__n_estimators'] = n_estimators
    model.set_params(**params)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip-shipped', action='store_true', help='do not load the 4.1 GB shipped model')
    ap.add_argument('--skip-oof', action='store_true')
    ap.add_argument('--n-estimators', type=int, default=None, help='override for quick tests (OOF models only)')
    ap.add_argument('--clf-file', default=os.path.join(P.CLASSIFIER_DIR, 'rgc_classifier_v2_sklearn_1_7.pkl'))
    args = ap.parse_args()
    os.makedirs(P.RESULTS_DIR, exist_ok=True)
    lines = []

    def out(*a):
        s = ' '.join(str(x) for x in a); lines.append(s); log(s)

    # --- training data (all 11210 cells, same order as BadenEtAl_RGCs_2016_v1.mat)
    cl, _, _, chirp, chirp_qi, bar, bar_qi, _, bar_dp, area = load_baden_data(
        os.path.join(P.CLASSIFIER_DIR, 'RGCData_postprocessed.mat'), quality_filter=False)
    in_train = (cl > 0) & ((bar_qi > 0.6) | (chirp_qi > 0.45))
    B = np.load(os.path.join(P.CACHE_DIR, 'b16.npz'))
    cell_id, M = B['cell_id'], B['chirp_avg'].T
    assert len(cl) == len(M) == len(cell_id), (len(cl), len(M), len(cell_id))
    assert np.array_equal(cl, B['cluster_idx'].ravel()), 'cell order of RGCData_postprocessed != BadenEtAl mat'
    okm = np.isfinite(M).all(1)
    d = np.abs(norm_amp_one(M[okm]) - chirp[okm]).max()
    out(f'cells {len(cl)}, training {in_train.sum()}; chirp_avg/max|.| vs training chirp max|diff| {d:.2e}')
    year = cell_id[:, 0].astype(int)
    chirp_feats = np.load(os.path.join(P.CLASSIFIER_DIR, 'chirp_feats.npz'))
    bar_feats = np.load(os.path.join(P.CLASSIFIER_DIR, 'bar_feats.npz'))

    # --- chirp variants
    V, info = load_fields(P.CACHE_DIR, len(cl))
    V = {'mat': chirp.astype(float), **V}
    field_r, cell_r = info.field_r.values, info.cell_r.values
    common = in_train & np.isfinite(V['recomp_fit']).all(1)
    out(f'training cells with recomputed traces: {common.sum()} '
        f'(2013 {np.sum(common & (year == 2013))}, 2014-15 {np.sum(common & (year >= 2014))}; '
        f'field r < {LOW_R}: {np.sum(common & (field_r < LOW_R))})')
    for k in V:
        if k == 'mat':
            continue
        r = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(V[k][common], V['mat'][common])])
        out(f'  {k:15s} corr with training chirp: median {np.median(r):.3f}, '
            f'reproducing fields {np.median(r[field_r[common] >= LOW_R]):.3f}')
    X = {k: extract_features(v, bar, bar_dp, area, chirp_feats, bar_feats)[0] for k, v in V.items()}

    probs, preds, table = {}, {}, []

    # --- shipped model
    template = None
    if not args.skip_shipped:
        log('loading', args.clf_file)
        clf_dict = pickle.load(open(args.clf_file, 'rb'))
        model = clf_dict['classifier']
        assert np.array_equal(model.classes_.astype(int), CLUSTER_IDS), model.classes_
        tx, ty = clf_dict['train_x'], np.asarray(clf_dict['train_y']).astype(int)
        same_x = tx.shape == X['mat'][in_train].shape and np.allclose(tx, X['mat'][in_train])
        out(f'shipped train_x {tx.shape} == features of training cells: {same_x}; '
            f'train_y == labels: {np.array_equal(ty, cl[in_train])}; '
            f'feature bases equal: {np.allclose(clf_dict["chirp_feats"], chirp_feats)}, '
            f'{np.allclose(clf_dict["bar_feats"], bar_feats)}')
        if not same_x:
            out('  WARNING: features differ from train_x, max|diff|',
                np.abs(tx - X['mat'][in_train]).max() if tx.shape == X['mat'][in_train].shape else 'shape')
        set_n_jobs(model, args.n_jobs)
        for k in V:
            t0 = time.time()
            probs[f'shipped/{k}'] = predict(model, X[k])
            log(f'shipped {k}: {time.time() - t0:.0f} s')
        from sklearn.base import clone
        template = clone(model)
        del clf_dict, model, tx, ty
        gc.collect()

    # --- out-of-fold
    if not args.skip_oof:
        from sklearn.model_selection import StratifiedKFold
        idx = np.flatnonzero(in_train)
        oof = {k: np.full((len(cl), CLUSTER_IDS.size), np.nan, dtype=np.float32) for k in V}
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        for f, (tr, te) in enumerate(skf.split(idx, cl[idx])):
            t0 = time.time()
            model = make_oof_model(template, args.n_estimators, args.n_jobs)
            model.fit(X['mat'][idx[tr]], cl[idx[tr]])
            assert np.array_equal(model.classes_.astype(int), CLUSTER_IDS)
            for k in V:
                oof[k][idx[te]] = predict(model, X[k][idx[te]])
            log(f'fold {f + 1}/{args.folds}: {time.time() - t0:.0f} s')
            del model
            gc.collect()
        for k in V:
            probs[f'oof/{k}'] = oof[k]
        out(f'out-of-fold: {args.folds}-fold stratified (seed {args.seed}), '
            f'n_estimators {args.n_estimators or "as shipped"}')

    # --- summary
    for name, P_ in probs.items():
        model_name, variant = name.split('/')
        pred, rows = summarize(P_, cl, year, field_r, cell_r, in_train, common)
        preds[name] = pred.astype(np.int16)
        for row in rows:
            table.append(dict(model=model_name, variant=variant, **row))
        ref = f'{model_name}/mat'
        if ref in preds and name != ref:
            m = common & (pred > 0)
            table.append(dict(model=model_name, variant=variant, subset='common:same_as_mat_pred', n=int(m.sum()),
                              acc_cluster=np.mean(pred[m] == preds[ref][m]),
                              acc_group=np.mean([GROUP_OF[a] == GROUP_OF[b] for a, b in zip(pred[m], preds[ref][m])])))
    df = pd.DataFrame(table)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 1000)
    for model_name, dm in df.groupby('model', sort=False):
        piv = dm.pivot_table(index='variant', columns='subset', values='acc_cluster', sort=False)
        out(f'\n== {model_name}: cluster accuracy vs final_idx (rows: chirp variant) ==\n' + piv.round(3).to_string())
        piv = dm.pivot_table(index='variant', columns='subset', values='acc_group', sort=False)
        out(f'\n== {model_name}: group accuracy ==\n' + piv.round(3).to_string())
    out('\n== n per subset ==\n' + df.drop_duplicates('subset').set_index('subset').n.to_string())
    out('\n== all rows ==\n' + df.round(4).to_string())

    with open(os.path.join(P.RESULTS_DIR, 'q3_summary.txt'), 'w') as fh:
        fh.write(' '.join(sys.argv) + '\n' + '\n'.join(lines) + '\n')
    df.to_csv(os.path.join(P.RESULTS_DIR, 'q3_summary.csv'), index=False)
    np.savez_compressed(os.path.join(P.RESULTS_DIR, 'q3_predictions.npz'), labels=cl, in_train=in_train,
                        common=common, year=year, field_r=field_r, cell_r=cell_r,
                        **{k.replace('/', '__'): v for k, v in preds.items()})
    np.savez_compressed(os.path.join(P.CACHE_DIR, 'q3_probs.npz'),
                        **{k.replace('/', '__'): v for k, v in probs.items()},
                        **{f'chirp__{k}': v.astype(np.float32) for k, v in V.items()})
    log('written', os.path.join(P.RESULTS_DIR, 'q3_summary.txt'))


if __name__ == '__main__':
    main()
