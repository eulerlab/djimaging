import sys, glob, pickle, numpy as np
GRID = np.arange(-0.6, 33.6, 0.002)
for fp in sys.argv[1:]:
    r = pickle.load(open(fp, 'rb')); a = r['art']; y = a['artifact_avg']
    fd, t0 = a['frame_ms'] / 1e3, a['lat_off_ms'] / 1e3
    nfr = int((GRID[-1] - t0) / fd)
    v = np.array([y[(GRID >= t0 + j * fd + 0.15 * fd) & (GRID < t0 + (j + 0.85) * fd)].mean() for j in range(nfr)])
    dark, on = np.median(v[30:110]), np.median(v[130:290]); z = (v - dark) / (on - dark)
    mid = np.median(z[490:590])
    dev = np.abs(z - mid)
    # end of freq chirp: last frame with dev > 0.25 before frame 1150; contrast end: last with dev > 0.25 before 1900
    f_end = 600 + np.flatnonzero(dev[600:1150] > 0.3).max()
    c_start_guess = f_end + 121
    c_end = np.flatnonzero(dev[:1900] > 0.3).max()
    dark_on = c_end + 1 + np.argmax(z[c_end + 1:] < mid / 2)
    print(r['k'], r['date'], 'fd %.3f lat %.1f' % (1e3 * fd, 1e3 * t0), 'mid %.2f' % mid,
          'freq chirp last active frame', f_end, '-> n_f ~', f_end - 600 + 1, '| contrast last active', c_end,
          '| dark from frame', dark_on, '| rep frames %.1f' % (a['rep_dur'] / fd),
          '| ON first frame', np.argmax(z > 0.5), 'OFF', 120 + np.argmax(z[120:] < 0.5), 'MID', 300 + np.argmax(z[300:] > mid / 2))
