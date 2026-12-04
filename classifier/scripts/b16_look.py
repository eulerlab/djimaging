import sys, numpy as np
d = np.load(sys.argv[1])
np.set_printoptions(linewidth=200, precision=4, suppress=True)
print('chirp_time', d['chirp_time'][:5], d['chirp_time'][-3:], np.unique(np.round(np.diff(d['chirp_time']),5)))
print('stim_time', d['chirp_stim_time'][:3], d['chirp_stim_time'][-3:], np.unique(np.round(np.diff(d['chirp_stim_time']),6))[:5])
cs = d['chirp_stim']; t = d['chirp_stim_time']
print('stim range', cs.min(), cs.max())
# edges
for lo, hi in [(0,3),(3,6),(6,9.5)]:
    m = (t>lo)&(t<hi); dd = np.diff(cs[m]); i = np.argmax(np.abs(dd)); print('edge', lo, hi, t[m][i], dd[i])
print('mid gray level', np.median(cs[(t>8.5)&(t<9.5)]), 'on', np.median(cs[(t>3)&(t<4.5)]))
print('cell_id rows', d['cell_id'][:3]); print(d['cell_id'][-2:])
for f in ['nt_date','nt_mouse_id','nt_eye_id','nt_scan_num','nt_stim_num','nt_cell_num']:
    print(f, d[f][:3], len(np.unique(d[f])))
print('sel', np.bincount(d['sel_idx']), 'clusters', np.unique(d['cluster_idx'])[:10], d['cluster_idx'].max(), 'groups', d['group_idx'].min(), d['group_idx'].max())
print('dates', np.unique(d['nt_date']))
print('rois', d['rois'].shape, d['rois'].max())
