import sys, pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
GRID = np.arange(-0.6, 33.6, 0.002)
fig, axs = plt.subplots(4, 1, figsize=(16, 13))
for fp, col in zip(sys.argv[2:], ['C0', 'C1']):
    r = pickle.load(open(fp, 'rb')); a = r['art']; y = a['artifact_avg']
    fd, t0 = a['frame_ms'] / 1e3, a['lat_off_ms'] / 1e3
    nfr = int((GRID[-1] - t0) / fd)
    v = np.array([y[(GRID >= t0 + j * fd + 0.15 * fd) & (GRID < t0 + (j + 0.85) * fd)].mean() for j in range(nfr)])
    z = (v - np.median(v[30:110])) / (np.median(v[130:290]) - np.median(v[30:110]))
    lab = f"{r['date']} fd={1e3*fd:.3f} ms"
    for ax, (a_, b_) in zip(axs, [(0, 2000), (560, 1200), (1050, 1300), (1550, 2000)]):
        ax.plot(np.arange(nfr), z, col, lw=.8, label=lab); ax.set_xlim(a_, b_); ax.grid(alpha=.3)
for x in [600, 1070, 1080, 1190, 1200, 1660, 1680, 1780, 1800]:
    for ax in axs: ax.axvline(x, color='k', lw=.5, ls=':')
axs[0].legend(); axs[-1].set_xlabel('frame after frame 0 (fd, latency from the artifact)')
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=70)
