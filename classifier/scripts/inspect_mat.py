import sys, numpy as np
f = sys.argv[1]
try:
    import scipy.io as sio
    d = sio.loadmat(f, squeeze_me=True)
    for k, v in d.items():
        if k.startswith('__'): continue
        print(k, type(v).__name__, getattr(v, 'shape', None), getattr(v, 'dtype', None))
except NotImplementedError:
    import h5py
    with h5py.File(f) as h:
        h.visit(lambda n: print(n, getattr(h[n], 'shape', None), getattr(h[n], 'dtype', None)))
