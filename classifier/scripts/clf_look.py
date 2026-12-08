import pickle, sys, numpy as np
d = pickle.load(open(sys.argv[1],'rb'))
print(type(d), list(d.keys()) if isinstance(d, dict) else '')
if isinstance(d, dict):
    for k,v in d.items(): print(k, type(v).__name__, getattr(v,'shape',None) if not isinstance(v,(list,dict)) else len(v))
    print(d.get('feature_names')[:5], d['train_x'].shape, np.unique(d['train_y'])[:5])
