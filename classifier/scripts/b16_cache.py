import sys, numpy as np, scipy.io as sio
d = sio.loadmat(sys.argv[1], squeeze_me=True, variable_names=['noise_time','cell_id','chirp_avg','chirp_byrepeat','chirp_time','chirp_stim','chirp_stim_time','chirp_qi','cluster_idx','group_idx','sel_idx','bar_tc','bar_time','cell_dp','rois','c2g'])
nt = d['noise_time']
out = {k: d[k] for k in d if not k.startswith('__') and k != 'noise_time'}
for f in nt.dtype.names:
    out['nt_'+f] = np.array([str(x) for x in nt[f]])
np.savez(sys.argv[2], **out)
