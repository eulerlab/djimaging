import sys, os, glob, pickle, numpy as np, scipy.io as sio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_timebase as m
st = sio.loadmat('C:/Users/joesterle/github/imaging_2p_data/BadenEtAl_RGCs_2016_v1.mat', variable_names=['structural'])['structural']
for k in [int(x) for x in sys.argv[1].split(',')]:
    raw = os.path.dirname(m.ROOT + m.DD[k])
    files = [os.path.join(raw, f) for f in sorted(os.listdir(raw)) if f.endswith('.smp') and 'chirp' in f.lower()]
    m.chirp_candidates = lambda kk, files=files: files
    best = []
    for f in files:
        m.chirp_candidates = lambda kk, f=f: [f]
        try:
            r = m.process_field(k, st[:, :, k])
            best.append((r.get('r', np.nan), os.path.basename(f), r.get('orient_r', np.nan), np.median(r.get('cell_r', [np.nan]))))
        except Exception as e:
            best.append((np.nan, os.path.basename(f), repr(e)[:80], np.nan))
    best.sort(key=lambda x: -np.nan_to_num(x[0], nan=-9))
    print(k, m.DD[k], 'best:', [(round(a, 3), b, round(c, 2) if isinstance(c, float) else c, round(d, 2)) for a, b, c, d in best[:3]], flush=True)
