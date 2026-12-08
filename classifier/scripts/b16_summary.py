"""Summarize per-field results: time base of the mat export, display (light artifact), per-cell agreement."""
import glob, os, pickle, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b16_paths as P
S = P.cache_dir_from_argv()
B = np.load(os.path.join(S, 'b16.npz'))
rows = []
cell_r = np.full(B['cell_id'].shape[0], np.nan)
for fp in sorted(glob.glob(os.path.join(S, 'fields', '*.pkl'))):
    r = pickle.load(open(fp, 'rb'))
    row = dict(k=r['k'], date=r.get('date'), file=os.path.basename(str(r.get('file'))), n=len(r.get('cells', [])),
               orient=r.get('orient'), orient_r=r.get('orient_r'), r=r.get('r'), s=r.get('s'),
               fatal=r.get('fatal'), errors=r.get('errors'), n_trig=r.get('n_trig'))
    for kk in r:
        if kk.startswith('c'):
            if kk in ('cells', 'cell_r'):
                continue
            row[kk] = r[kk]
    for kk, v in r.get('art', {}).items():
        if kk != 'artifact_avg':
            row['art_' + kk] = v
    if 'cell_r' in r:
        cell_r[r['cells']] = r['cell_r']
        row['cell_r_med'] = np.median(r['cell_r'])
        qi = B['chirp_qi'][r['cells']]
        row['cell_r_med_qi'] = np.median(r['cell_r'][qi > 0.45]) if (qi > 0.45).any() else np.nan
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(S, 'fields_summary.csv'), index=False)
np.save(os.path.join(S, 'cell_r.npy'), cell_r)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)
ok = df[df.r.notna()]
print(len(df), 'fields;', len(ok), 'with fit;', 'failed:', df[df.r.isna()][['k', 'date', 'fatal', 'errors']].to_string())
cols = ['k', 'date', 'file', 'n', 'orient_r', 'r', 's', 'c', 'c_steps', 'c_freq', 'c_contrast', 'art_lat_off_ms',
        'art_lat_off_range', 'art_frame_ms', 'art_rep_dur', 'art_trig_gap', 'art_mid_frac', 'art_contrast_hz',
        'cell_r_med', 'cell_r_med_qi']
print(ok[[c for c in cols if c in ok]].round(4).to_string())
fit_ok = ok[ok.n >= 5]
print('\nfields with >=5 cells:', len(fit_ok))
for c in ['s', 'c', 'c_steps', 'c_freq', 'c_contrast', 'c_freq_late', 'c_contr_late', 'art_lat_off_ms',
          'art_frame_ms', 'art_rep_dur', 'art_mid_frac']:
    if c in fit_ok:
        print(f'{c:16s} median {fit_ok[c].median():.4f}  IQR {fit_ok[c].quantile(.25):.4f}..{fit_ok[c].quantile(.75):.4f}')
fit_ok = fit_ok.assign(year=fit_ok.date.str[:4], c_minus_lat=fit_ok.c - fit_ok.art_lat_off_ms / 1e3)
print(fit_ok.groupby('year')[['s', 'c', 'art_lat_off_ms', 'art_frame_ms', 'art_rep_dur', 'c_minus_lat']].median())
print('per-cell r (recomputed vs mat), all cells with fit:', np.nanpercentile(cell_r, [10, 25, 50, 75, 90]).round(3),
      'n', np.isfinite(cell_r).sum())
sel = B['chirp_qi'] > 0.45
print('per-cell r, chirp_qi>0.45:', np.nanpercentile(cell_r[sel], [10, 25, 50, 75, 90]).round(3))
