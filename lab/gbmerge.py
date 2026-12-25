"""실험 결과(p_*.npz)를 작게 모음(연구용): 시드마다 날짜별 순위를 내어 평균(1/65535 단위), 날마다 위 20개의 예측값. python gbmerge.py <폴더> <이름>"""
import glob, json, os, sys
import numpy as np, pandas as pd
D, tag = sys.argv[1], sys.argv[2]; M = np.load(f'{D}/gb_meta.npz'); i = M['i']; out, cur, size, part, zs = {}, None, 0, 0, {}
def flush():
    global out, size, part
    if out: np.savez(f'gb_{tag}_{part}.npz', **out); print('저장', part, len(out), round(size / 1e6), 'MB'); out, size, part = {}, 0, part + 1
for f in sorted(glob.glob(f'{D}/**/p_*.npz', recursive=True)):
    n = os.path.basename(f)[2:-4]; Z = np.load(f); z = Z['z']; ks = [k for k in Z.files if k != 'z']; h = f'{len(z)}_{int(z[0])}_{int(z[-1])}'
    if h not in zs: zs[h] = f'z{len(zs)}'; np.savez_compressed(f'gbz_{tag}_{zs[h]}.npz', z=z)
    d = i[z]; r = np.zeros(len(z)); raw = np.zeros(len(z))
    for k in ks: v = pd.Series(Z[k]); r += v.groupby(d).rank(pct=True).values; raw += Z[k]
    r /= len(ks); raw /= len(ks); o = np.lexsort((-r, d)); p = np.arange(len(o)) - np.searchsorted(d[o], d[o], side='left'); t = o[p < 20]
    out[f'{n}|{zs[h]}'] = np.round(r * 65535).astype(np.uint16); out[f'{n}|top'] = t.astype(np.int32); out[f'{n}|raw'] = raw[t].astype(np.float32); size += len(z) * 2 + len(t) * 8
    if size > 7.5e7: flush()
flush(); print('끝', len(glob.glob('gb_*.npz')))
