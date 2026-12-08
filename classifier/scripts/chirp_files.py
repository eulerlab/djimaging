import os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_paths as P
P.add_allgcl2_to_path()
from dji_allgcl2.utils.baden16_data_dict import baden16_data_dict as dd
root = P.DATA_ROOT
cnt = collections.Counter(); out = {}
for k, v in dd.items():
    raw = os.path.dirname(root + v); fn = os.path.basename(v)
    prefix = re.split(r'_', fn)[0]
    files = [f for f in os.listdir(raw) if f.endswith('.smp') and f.split('_')[0] == prefix and 'chirp' in f.lower()]
    out[k] = files
    cnt[len(files)] += 1
print(cnt)
for k in list(out)[::12]: print(k, dd[k], out[k])
print([ (k, dd[k], v) for k, v in out.items() if len(v) != 1][:20])
