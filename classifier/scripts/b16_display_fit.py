"""Fit the displayed chirp (frames held for fd, latency t0, gamma) to the rep-averaged light artifact of each Baden
field, for two script variants: QDS2 (Fduration 0.017 s -> 470-frame chirps) and exact 60 Hz (480-frame chirps)."""
import glob, os, pickle, sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_paths as P
S = P.CACHE_DIR  # b16.npz, fields/
GRID_DT = 0.002
GRID = np.arange(-0.6, 33.6, GRID_DT)


def frames(f_script):
    I, H = 254, 127
    out = []
    n = lambda d: int(round(d * 60))
    out += [0] * (1 + n(2.0 - f_script)) + [I] * n(3.0) + [0] * (1 + n(3.0 - f_script)) + [H] * n(2.0)
    nc = int(8 / f_script)
    out += [int(np.sin(3.141 * (i * f_script) ** 2) * 127 + 127) for i in range(nc)]
    out += [H] * n(2.0)
    out += [int(np.sin(2 * 3.141 * 2 * (i * f_script)) * int(127 * i * f_script / 8) + 127) for i in range(nc)]
    out += [H] * n(2.0) + [0] * n(3.0)
    return np.array(out, float)


VARIANTS = {'qds2_470': frames(0.017), 'exact_480': frames(1 / 60)}


def model(x, F, t, w):
    t0, fd, b, a, lg = x
    edges = t0 + np.arange(F.size + 1) * fd
    vals = b + a * np.clip(F / 254, 0, None) ** np.exp(lg)
    # boxcar of zero-order hold: integrate the step function
    cum = np.concatenate([[0], np.cumsum(vals * fd)])
    def integ(tt):
        idx = np.clip(np.searchsorted(edges, tt, side='right') - 1, 0, F.size)
        base = np.where(idx < F.size, cum[idx] + (tt - edges[np.minimum(idx, F.size - 1)]) * vals[np.minimum(idx, F.size - 1)], cum[-1])
        base = np.where(tt < edges[0], 0., base)
        dark = np.where(tt < edges[0], (tt - edges[0]) * b, np.where(tt > edges[-1], (tt - edges[-1]) * b, 0.))
        return base + dark
    return (integ(t + w / 2) - integ(t - w / 2)) / w


def fit(y, F, fd0):
    w = 3 * fd0
    n = max(int(round(w / GRID_DT)), 1)
    ys = np.convolve(y, np.ones(n) / n, mode='same')
    m = (GRID > 0.3) & (GRID < 32.2)
    t, ys = GRID[m], ys[m]
    lo, hi = np.percentile(ys, 2), np.percentile(ys, 98)
    best = None
    for t0 in np.arange(0.02, 0.12, 0.01):
        x0 = [t0, fd0, lo, hi - lo, np.log(1.5)]
        r = least_squares(lambda x: model(x, F, t, w) - ys, x0, x_scale=[0.01, 1e-4, 1, 1, 0.3],
                          bounds=([-0.1, 0.0160, -np.inf, 0, np.log(0.3)], [0.3, 0.0175, np.inf, np.inf, np.log(5)]))
        if best is None or r.cost < best.cost:
            best = r
    rmse = np.sqrt(np.mean(best.fun ** 2)) / best.x[3]
    return dict(t0=best.x[0], fd=best.x[1], gamma=np.exp(best.x[4]), rmse=rmse)


if __name__ == '__main__':
    rows = []
    for fp in sorted(glob.glob(os.path.join(S, 'fields', '*.pkl'))):
        r = pickle.load(open(fp, 'rb'))
        art = r.get('art')
        if not art or 'artifact_avg' not in art:
            continue
        row = dict(k=r['k'], date=r['date'], frame_ms=art['frame_ms'], rep_dur=art['rep_dur'])
        for name, F in VARIANTS.items():
            f = fit(art['artifact_avg'], F, art['frame_ms'] / 1e3)
            row.update({f'{name}_{kk}': v for kk, v in f.items()})
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(S, 'display_fit.csv'), index=False)
