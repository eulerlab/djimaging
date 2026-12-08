import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_paths as P
B = np.load(os.path.join(P.cache_dir_from_argv(), 'b16.npz'))
ids = B['cell_id']; yr = ids[:, 0]
print('cells per year:', {y: int((yr == y).sum()) for y in np.unique(yr)},
      ' classified (cluster>0):', {y: int(((yr == y) & (B['cluster_idx'] > 0)).sum()) for y in np.unique(yr)})
# classifier mapping (preprocess_chirp_v2): Baden sample i -> new light time b_i - 0.128
d1, d2 = 0.128, 1 / 7.5
ts1 = np.arange(80) * d1; ts2 = ts1[-1] + np.arange(1, 81) * d2; ts3 = ts2[-1] + np.arange(1, 90) * d1
used = np.concatenate([ts1, ts2, ts3]) - 0.128
i = np.arange(249)

def old_frame_to_new_time(j):
    """QDS2 frame index (float) -> modern QDSpy scene time (s, 60 Hz frames). Segments: 0-600 steps (same),
    chirp 470 frames shown at design time 0.017*k (modern: k/60, 480 frames), mid 120, contrast 470, mid, dark."""
    j = np.asarray(j, float); out = np.empty_like(j)
    a = j < 600; out[a] = j[a] / 60
    b = (j >= 600) & (j < 1070); out[b] = 10 + (j[b] - 600) * 0.017
    c = (j >= 1070) & (j < 1190); out[c] = 18 + (j[c] - 1070) / 60
    d = (j >= 1190) & (j < 1660); out[d] = 20 + (j[d] - 1190) * 0.017
    e = j >= 1660; out[e] = 28 + (j[e] - 1660) / 60
    return out

for name, fd, lat in [('2013', 0.016853, 0.066), ('2014', 0.016580, 0.063)]:
    for c0 in [-0.008, -0.072, 0.056]:
        tau = 0.128 * i + c0  # old trigger time of Baden sample i (measured: c0 median -8 ms, field spread +-64 ms)
        true = old_frame_to_new_time((tau - lat) / fd)
        err = used - true
        segs = dict(ON_2s=16, OFF_5s=40, gray_7s=58, freq_start=80, freq_mid=110, freq_end=140, mid_19s=150,
                    contr_start=160, contr_mid=190, contr_end=218, end=240)
        print(name, 'c0=%+.0f ms' % (1e3 * c0), {k: int(round(1e3 * err[v])) for k, v in segs.items()})
# what correction would be needed in Baden samples (128 ms units) per segment
