"""Per Baden 2016 field: recompute ROI chirp traces from the raw .smp with the mat ROI masks, measure the light
artifact and fit the time base of the mat export (tau_trigger = s * chirp_time + c). Read-only on U:."""
import os, re, sys, warnings, pickle
import numpy as np
from scipy.signal import savgol_filter

sys.path.insert(0, 'C:/Users/joesterle/github/eulerlab/djimaging-all_gcl_v2')
from dji_allgcl2.utils.baden16_data_dict import baden16_data_dict as DD
from dji_allgcl2.scripts.match_baden16_fields import ORIENTATIONS, zscore
from djimaging.utils.scanm.recording import ScanMRecording
from djimaging.utils import light_artifact as la

ROOT = 'U:/Data/'
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')  # b16.npz, fields/
B = np.load(os.path.join(S, 'b16.npz'))
CT = B['chirp_time']
GRID_DT = 0.002
GRID = np.arange(-0.6, 33.6, GRID_DT)


def chirp_candidates(k):
    raw = os.path.dirname(ROOT + DD[k]); prefix = os.path.basename(DD[k]).split('_')[0]
    return [os.path.join(raw, f) for f in sorted(os.listdir(raw))
            if f.endswith('.smp') and f.split('_')[0] == prefix and 'chirp' in f.lower()]


def date_of(k):
    m = re.search(r'/(\d{8})/', DD[k]); d = m.group(1)
    return f'{d[:4]}-{d[4:6]}-{d[6:]}'


def artifact_info(f):
    art = la.load_light_artifact(f)
    reps = la.chirp_step_latencies(art)
    tt = art['triggertimes']
    t1 = tt[::2]
    rep_dur = np.median(np.diff(t1)) if len(t1) > 1 else np.nan
    # gamma check and contrast chirp frequency, from rep-averaged artifact on GRID
    ys = []
    for t in t1:
        if t + 32.4 < art['times'][-1]:
            ys.append(np.interp(GRID, art['times'] - t, art['trace']))
    out = dict(lat_on_ms=reps.lat_on_ms.median(), lat_off_ms=reps.lat_off_ms.median(),
               lat_off_range=np.ptp(reps.lat_off_ms) if len(reps) else np.nan,
               frame_ms=reps.frame_ms.median(), trig_gap=np.median(tt[1::2][:len(t1)] - t1[:len(tt[1::2])]),
               rep_dur=rep_dur, n_reps=len(reps))
    if ys:
        y = np.mean(ys, 0)
        md = lambda a, b: np.median(y[(GRID >= a) & (GRID < b)])
        dark, on, mid = md(0.5, 1.8), md(2.6, 4.6), md(8.4, 9.6)
        out['mid_frac'] = (mid - dark) / (on - dark)
        # contrast chirp frequency (20.5-27.5 s nominal): peak of the spectrum
        seg = y[(GRID >= 21) & (GRID < 27)] - mid
        fr = np.fft.rfftfreq(seg.size * 8, GRID_DT); sp = np.abs(np.fft.rfft(seg * np.hanning(seg.size), seg.size * 8))
        w = (fr > 1.5) & (fr < 2.5); out['contrast_hz'] = fr[w][np.argmax(sp[w])]
        out['artifact_avg'] = y
    return out


def roi_traces(f, date, k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rec = ScanMRecording(filepath=f, setup_id=2, date=date, stimulator_delay=0., scan_width_um=71.5,
                             npixartifact=0, trigger_threshold=20000)
    st = rec.ch_stacks['wDataCh0'].astype(float)  # (x, y, t)
    img = np.median(st, axis=-1)
    ref = B['rois'][:, :, k] * 0  # shape check
    structural = None
    # orientation by structural image of the mat
    import scipy.io  # noqa
    return rec, st, img


def fit_timebase(A, M, idxs=None, s_grid=np.arange(0.985, 1.035, 0.0005), c_grid=np.arange(-0.4, 0.4, 0.002)):
    """A: (n_roi, GRID) averaged traces in trigger time; M: (n_roi, 249) mat traces. Max mean corr."""
    idxs = np.arange(CT.size) if idxs is None else idxs
    Mz = M[:, idxs]; Mz = (Mz - Mz.mean(1, keepdims=True)) / Mz.std(1, keepdims=True)
    best = (-np.inf, None, None); surf = np.full((s_grid.size, c_grid.size), np.nan)
    for i, s in enumerate(s_grid):
        for j, c in enumerate(c_grid):
            tau = s * CT[idxs] + c
            gi = np.clip(np.round((tau - GRID[0]) / GRID_DT).astype(int), 0, GRID.size - 1)
            X = A[:, gi]; X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)
            r = np.mean(np.mean(X * Mz, 1)); surf[i, j] = r
            if r > best[0]:
                best = (r, s, c)
    return best, surf


def process_field(k, structural):
    cells = np.flatnonzero(B['cell_id'][:, 4] == k + 1)
    rois = B['rois'][:, :, k]
    res = dict(k=k, date=date_of(k), file=None)
    best_any = None
    for f in chirp_candidates(k):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                rec = ScanMRecording(filepath=f, setup_id=2, date=res['date'], stimulator_delay=0.,
                                     scan_width_um=71.5, npixartifact=0, trigger_threshold=20000)
        except Exception as e:
            res.setdefault('errors', []).append(f'{os.path.basename(f)}: {e!r}'[:200]); continue
        st = rec.ch_stacks['wDataCh0'].astype(float)
        img = np.median(st, axis=-1)
        if img.shape != structural.shape:
            res.setdefault('errors', []).append(f'{os.path.basename(f)}: shape {img.shape}'); continue
        rs = {o: float((zscore(fn(img)) * zscore(structural)).mean()) for o, fn in ORIENTATIONS.items()}
        o = max(rs, key=rs.get); fn = ORIENTATIONS[o]
        line_idx = fn(np.tile(np.arange(st.shape[1])[None, :], (st.shape[0], 1)).astype(float))
        stack = np.stack([fn(st[:, :, i]) for i in range(st.shape[2])], -1)
        art_raw = la.load_light_artifact(f)
        tt = art_raw['triggertimes']
        ft = np.arange(st.shape[2]) * st.shape[1] * rec.scan_line_duration  # frame start, line clock
        assert np.isclose(st.shape[1] * rec.scan_line_duration, rec.scan_period), (rec.scan_period,)
        line_dur = rec.scan_line_duration
        t1 = tt[::2]
        A, M, rois_used, qis = [], [], [], []
        fs = 1 / np.median(np.diff(ft))
        win = int(round(60 * fs)) | 1
        for c in cells:
            rn = B['cell_id'][c, 6]
            m = rois == rn
            if not m.any():
                continue
            tr = stack[m].mean(0)
            tr = tr - savgol_filter(tr, min(win, (tr.size // 2) * 2 - 1), 3)
            t_roi = ft + line_idx[m].mean() * line_dur
            ys = [np.interp(GRID, t_roi - t, tr, left=np.nan, right=np.nan) for t in t1 if t + 32.4 < t_roi[-1]]
            if len(ys) < 2:
                continue
            A.append(np.nanmean(ys, 0)); M.append(B['chirp_avg'][:, c]); rois_used.append(c)
        if not A:
            continue
        A = np.nan_to_num(np.array(A)); M = np.array(M)
        (r, s, cc), _ = fit_timebase(A, M, s_grid=np.arange(0.99, 1.03, 0.002), c_grid=np.arange(-0.4, 0.4, 0.008))
        if best_any is None or r > best_any['r_coarse']:
            best_any = dict(file=f, orient=o, orient_r=rs[o], A=A, M=M, cells=np.array(rois_used), r_coarse=r,
                            tt=tt, n_trig=len(tt), line_dur=line_dur, frame_dt=np.median(np.diff(ft)))
    if best_any is None:
        return res
    res.update({k_: v for k_, v in best_any.items()})
    A, M = best_any['A'], best_any['M']
    qi = B['chirp_qi'][best_any['cells']]
    (r, s, c), surf = fit_timebase(A, M)
    res.update(r=r, s=s, c=c)
    # with s fixed to the global best: offset per segment (mat time windows)
    for name, (a, b) in dict(steps=(0, 8), freq=(10, 18.5), contrast=(20, 28.5), freq_early=(10, 14),
                             freq_late=(14, 18.5), contr_early=(20, 24), contr_late=(24, 28.5)).items():
        idxs = np.flatnonzero((CT >= a) & (CT < b))
        (rr, _, cc), _ = fit_timebase(A, M, idxs=idxs, s_grid=np.array([s]), c_grid=np.arange(-0.4, 0.4, 0.002))
        res[f'c_{name}'] = cc; res[f'r_{name}'] = rr
    # per-cell correlation at best fit
    tau = s * CT + c
    X = np.array([np.interp(tau, GRID, a) for a in A])
    res['cell_r'] = np.array([np.corrcoef(x, m)[0, 1] for x, m in zip(X, M)])
    res['recomputed_at_mat_times'] = X
    try:
        res['art'] = artifact_info(best_any['file'])
    except Exception as e:
        res['art_error'] = repr(e)[:200]
    return res


if __name__ == '__main__':
    import scipy.io as sio
    structural = sio.loadmat('C:/Users/joesterle/github/imaging_2p_data/BadenEtAl_RGCs_2016_v1.mat',
                             variable_names=['structural'])['structural']
    ks = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 and sys.argv[1] != 'all' else sorted(DD)
    out_dir = os.path.join(S, 'fields'); os.makedirs(out_dir, exist_ok=True)
    for k in ks:
        fp = os.path.join(out_dir, f'{k:03d}.pkl')
        if os.path.exists(fp):
            continue
        try:
            res = process_field(k, structural[:, :, k])
        except Exception as e:
            res = dict(k=k, fatal=repr(e)[:300])
        pickle.dump(res, open(fp, 'wb'))
        print(k, res.get('date'), os.path.basename(str(res.get('file'))), 'n', len(res.get('cells', [])),
              'r=%.3f s=%.4f c=%+.0fms' % (res.get('r', np.nan), res.get('s', np.nan), 1e3 * res.get('c', np.nan)),
              {kk: round(1e3 * res[kk]) for kk in res if kk.startswith('c_')},
              {kk: (round(v, 1) if isinstance(v, float) else '') for kk, v in res.get('art', {}).items()
               if kk != 'artifact_avg'}, res.get('errors', ''), res.get('fatal', ''), flush=True)
