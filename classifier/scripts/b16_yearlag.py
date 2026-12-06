import os, sys, numpy as np
from scipy.interpolate import interp1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_paths as P
B = np.load(os.path.join(P.cache_dir_from_argv(), 'b16.npz'))
yr = B['cell_id'][:, 0]; cl = B['cluster_idx']; X = B['chirp_avg'].T; qi = B['chirp_qi']
i = np.arange(249); up = 10; iu = np.arange(0, 248, 1 / up)
wins = dict(steps=(8, 62), freq_early=(80, 110), freq_late=(110, 140), contrast_early=(157, 188), contrast_late=(188, 220), end=(222, 248))
def lag(a, b, lo, hi, maxlag=6):
    fa, fb = interp1d(i, a, 'cubic'), interp1d(i, b, 'cubic')
    seg = iu[(iu >= lo) & (iu < hi)]
    lags = np.arange(-maxlag, maxlag + 1e-9, 1 / up)
    rs = [np.corrcoef(fa(np.clip(seg + l, 0, 248)), fb(seg))[0, 1] for l in lags]
    return lags[int(np.argmax(rs))], max(rs)
res = {k: [] for k in wins}; w = []
for c in np.unique(cl[cl > 0]):
    a = (cl == c) & (yr == 2013) & (qi > 0.45); b = (cl == c) & (yr >= 2014) & (qi > 0.45)
    if a.sum() < 15 or b.sum() < 15: continue
    ma, mb = X[a].mean(0), X[b].mean(0)
    for k, (lo, hi) in wins.items():
        l, r = lag(ma, mb, lo, hi)
        if r > 0.6: res[k].append(l)
print('lag of 2013 vs 2014/15 cluster means, in Baden samples (+ = feature at higher index in 2013), median [IQR] n:')
for k, v in res.items():
    v = np.array(v); print(f'  {k:15s} {np.median(v):+.2f} [{np.percentile(v,25):+.2f}, {np.percentile(v,75):+.2f}] n={len(v)}')
# model prediction: position in new time of sample i
def old_to_new(j):
    j = np.asarray(j, float); out = np.empty_like(j)
    for lo, hi, t0, k in [(-1e9, 600, 0, 1/60), (600, 1070, 10, .017), (1070, 1190, 18, 1/60), (1190, 1660, 20, .017), (1660, 1e9, 28, 1/60)]:
        m = (j >= lo) & (j < hi); out[m] = t0 + (j[m] - max(lo, 0)) * k
    return out
fine = np.arange(-2, 252, 0.01)
T13 = old_to_new((0.128 * fine - 0.008 - 0.066) / 0.016853); T14 = old_to_new((0.128 * fine - 0.008 - 0.063) / 0.016580)
print('model prediction (same c0):')
for k, (lo, hi) in wins.items():
    ii = np.arange(lo, hi)
    # for sample i in 2014 -> new time T14(i) -> 2013 index with same new time
    i13 = np.interp(np.interp(ii, fine, T14), T13, fine)
    print(f'  {k:15s} {np.median(i13 - ii):+.2f}')
