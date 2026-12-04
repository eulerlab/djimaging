import sys, os, warnings, numpy as np, scipy.io as sio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_timebase as m
from djimaging.utils.scanm.recording import ScanMRecording
from scipy.signal import savgol_filter
st_all = sio.loadmat('C:/Users/joesterle/github/imaging_2p_data/BadenEtAl_RGCs_2016_v1.mat', variable_names=['structural'])['structural']
B = m.B
for k in [int(x) for x in sys.argv[1].split(',')]:
    f = m.chirp_candidates(k)[0] if len(sys.argv) < 3 else sys.argv[2]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rec = ScanMRecording(filepath=f, setup_id=2, date=m.date_of(k), stimulator_delay=0., scan_width_um=71.5, npixartifact=0, trigger_threshold=20000)
    st = rec.ch_stacks['wDataCh0'].astype(float); tt = m.la.load_light_artifact(f)['triggertimes']
    ft = np.arange(st.shape[2]) * st.shape[1] * rec.scan_line_duration
    cells = np.flatnonzero(B['cell_id'][:, 4] == k + 1); rois = B['rois'][:, :, k]
    sel = cells[B['chirp_qi'][cells] > 0.3][:40]
    M = B['chirp_avg'][:, sel].T
    tau = 0.128 * np.arange(249) + 0.0  # trigger-time grid, offset scanned below
    res = []
    for o, fn in m.ORIENTATIONS.items():
        stack = np.stack([fn(st[:, :, i]) for i in range(st.shape[2])], -1)
        if stack.shape[:2] != rois.shape: continue
        flat = stack.reshape(-1, stack.shape[2])
        flat = flat - savgol_filter(flat, 469, 3, axis=1)
        stack = flat.reshape(stack.shape)
        for dx in range(-6, 7, 2):
            for dy in range(-6, 7, 2):
                rr = []
                sh = np.roll(np.roll(rois, dx, 0), dy, 1)
                A = []
                for c in sel:
                    msk = sh == B['cell_id'][c, 6]
                    tr = stack[msk].mean(0)
                    ys = [np.interp(m.GRID, ft - t, tr) for t in tt[::2] if t + 32.4 < ft[-1]]
                    A.append(np.mean(ys, 0))
                A = np.array(A)
                (r, s, c), _ = m.fit_timebase(A, M, s_grid=np.array([0.9975]), c_grid=np.arange(-0.15, 0.1, 0.01))
                res.append((r, o, dx, dy, c))
    res.sort(key=lambda x: -x[0])
    print(k, os.path.basename(f), 'n', len(sel), 'best', [(round(r, 3), o, dx, dy) for r, o, dx, dy, c in res[:4]],
          'id/0/0:', [round(r, 3) for r, o, dx, dy, c in res if dx == 0 and dy == 0][:8], flush=True)
