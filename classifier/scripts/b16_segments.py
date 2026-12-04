import sys, glob, pickle, numpy as np
from scipy.signal import hilbert
GRID = np.arange(-0.6, 33.6, 0.002)
def segs(y, fd):
    n = int(round(3 * fd / 0.002)); ys = np.convolve(y, np.ones(n) / n, 'same')
    md = lambda a, b: np.median(ys[(GRID >= a) & (GRID < b)])
    dark, on = md(0.5, 1.8), md(2.6, 4.6); z = (ys - dark) / (on - dark)
    mid = np.median(z[(GRID >= 8.6) & (GRID < 9.6)])
    def cross(a, b, lvl, up):
        m = (GRID >= a) & (GRID < b); t, v = GRID[m], z[m]
        i = np.argmax(v > lvl) if up else np.argmax(v < lvl)
        return t[i]
    out = dict(on=cross(1.5, 3, .5, True), off=cross(4.5, 6, .5, False), mid_on=cross(7, 9, mid / 2, True))
    # chirp envelope: deviation from mid
    dev = np.abs(z - mid)
    env = np.convolve(dev, np.ones(100) / 100, 'same')
    m = (GRID > 9.5) & (GRID < 20.5); t = GRID[m]
    act = t[env[m] > 0.15]; out['f_start'], out['f_end'] = act.min(), act.max()
    m = (GRID > 19.5) & (GRID < 31); t = GRID[m]; act = t[env[m] > 0.05]
    out['c_end'] = act.max()
    out['dark_end'] = cross(28, 32.2, mid / 2, False)
    # frequency-chirp instantaneous phase via zero crossings of (z - mid) in 10.3-14 s
    m = (GRID > out['f_start'] + 0.3) & (GRID < out['f_start'] + 5)
    zz = z[m] - mid; t = GRID[m]
    zc = t[1:][(zz[:-1] < 0) & (zz[1:] >= 0)]
    # upward crossings of sin(pi K tau^2) at tau = sqrt(2n/K): fit tau0 and K
    out['f_upcross'] = zc
    m = (GRID > 21) & (GRID < 28); zz = z[m] - mid; t = GRID[m]
    zc2 = t[1:][(zz[:-1] < 0) & (zz[1:] >= 0)]
    out['contrast_hz'] = (len(zc2) - 1) / (zc2[-1] - zc2[0])
    out['mid_frac'] = mid
    return out
for fp in sys.argv[1:]:
    r = pickle.load(open(fp, 'rb')); a = r.get('art')
    if not a or 'artifact_avg' not in a: continue
    o = segs(a['artifact_avg'], a['frame_ms'] / 1e3)
    zc = o.pop('f_upcross')
    # tau_n = t_n - f_start; sin(pi K tau^2) upward zero crossing when K tau^2 = 2n
    tau = zc - o['f_start']; n = np.round(tau ** 2 / 2).astype(int)
    print(r['k'], r['date'], 'frame %.3f' % a['frame_ms'], 'rep %.3f' % a['rep_dur'], {k: round(float(v), 3) for k, v in o.items()},
          'K est %.3f' % np.median(2 * n[n > 0] / tau[n > 0] ** 2))
