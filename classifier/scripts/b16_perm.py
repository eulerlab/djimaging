import sys, os, warnings, numpy as np, scipy.io as sio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_timebase as m
from djimaging.utils.scanm.recording import ScanMRecording
from scipy.signal import savgol_filter
B = m.B
st_all = sio.loadmat('C:/Users/joesterle/github/imaging_2p_data/BadenEtAl_RGCs_2016_v1.mat', variable_names=['structural'])['structural']
for k in [int(x) for x in sys.argv[1].split(',')]:
    f = m.chirp_candidates(k)[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rec = ScanMRecording(filepath=f, setup_id=2, date=m.date_of(k), stimulator_delay=0., scan_width_um=71.5, npixartifact=0, trigger_threshold=20000)
    st = rec.ch_stacks['wDataCh0'].astype(float); tt = m.la.load_light_artifact(f)['triggertimes']
    ft = np.arange(st.shape[2]) * st.shape[1] * rec.scan_line_duration
    img = np.median(st, -1); structural = st_all[:, :, k]
    rs = {o: float((m.zscore(fn(img)) * m.zscore(structural)).mean()) for o, fn in m.ORIENTATIONS.items()}
    o = max(rs, key=rs.get); fn = m.ORIENTATIONS[o]
    stack = np.stack([fn(st[:, :, i]) for i in range(st.shape[2])], -1)
    flat = stack.reshape(-1, stack.shape[2]); flat = flat - savgol_filter(flat, 469, 3, axis=1); stack = flat.reshape(stack.shape)
    rois = B['rois'][:, :, k]; labels = [l for l in np.unique(rois) if l > 0]
    cells = np.flatnonzero(B['cell_id'][:, 4] == k + 1)
    tau = 0.9975 * B['chirp_time'] - 0.06
    R = []
    for l in labels:
        tr = stack[rois == l].mean(0)
        ys = [np.interp(tau, ft - t, tr) for t in tt[::2] if t + 32.4 < ft[-1]]
        R.append(np.mean(ys, 0))
    R = np.array(R); M = B['chirp_avg'][:, cells].T
    C = np.corrcoef(np.vstack([R, M]))[:len(R), len(R):]   # labels x cells
    cn = B['cell_id'][cells, 6]
    good = B['chirp_qi'][cells] > 0.4
    best_l = np.array(labels)[np.argmax(C, 0)]
    print(k, os.path.basename(f), 'orient', o, '%.2f' % rs[o], 'n labels', len(labels), 'n cells', len(cells), 'max label', max(labels), 'max cell_num', cn.max())
    print('  diag r (label==cell_num) median, good cells: %.2f' % np.median([C[labels.index(c), j] for j, c in enumerate(cn) if c in labels and good[j]]))
    print('  best-matching label r median, good cells: %.2f' % np.median(C.max(0)[good]))
    print('  best label - cell_num for good cells:', np.unique(best_l[good] - cn[good], return_counts=True))
