"""급등 두 방식(화면에 나오는 새 방식 surge, 뒤에서 도는 예전 방식 surge3)을 같은 자료로 함께 다시 배운 뒤 견줍니다: python relearn.py <받은 결과 폴더> <자른 날>

자른 날까지로만 다시 배운 모델과 지금 앱에 있는 모델을, 둘 다 배우지 않은 그 뒤 날들에서 같은 규칙으로 채점합니다. 결과는 relearn.json.
앱에 넣을 모델은 끝난 자료 전부로 따로 배운 것(m_*)입니다. 바꿀지는 사람이 정합니다: 화면의 방식은 만든 이에게 여쭙고, 뒤에서 도는 방식은 나빠지지 않았으면 바꿉니다.
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanner import cells, surge

T4 = ('fp20m', 'fp15m', 'fp20b', 'ym'); ALL, GOOD = '{}_tgqsnlc_lgb', '{}_h_lgb_T_O_W10'
WAYS = dict(surge=(('sbm',), 'sb', .15, .10, 5), surge3=(T4, 'fp20', .20, .10, 10)); COST = .0043      # 모델 정답들, 채점할 수익, 규칙


def main(got, cut):
    M = np.load('gb_meta.npz'); i, j, idx, lock = M['i'], M['j'], M['idx'], M['lock']; last = int(np.searchsorted(idx, cut, 'right')) - 1; z = np.flatnonzero((i > last) & ~lock); day = i[z]
    names = json.load(open('gb_cols.json')); hn = json.load(open('gbin/gh_cols.json')); X = np.load('gb_X.npy', mmap_mode='r'); H = np.load('gbin/gh_X.npz')['X'][z]; gate = np.unpackbits(np.load('gbin/gh_gate.npz')['g20'])[:len(i)].astype(bool)[z]
    A = np.asarray(X[z]).astype(np.float32); A[A == 255] = np.nan; H = H.astype(np.float32); H[H == 255] = np.nan; col = {n: A[:, q] for q, n in enumerate(names)} | {n: H[:, q] for q, n in enumerate(hn)}
    Y = dict(sb=np.load('gbin/y_sg.npz')['sb'][:len(i)][z] - COST, fp20=M['y_fp20'][z] - COST); rk = lambda v: pd.Series(v).groupby(day).rank(pct=True).values
    P = {}
    for f in glob.glob(f'{got}/**/p_*.npz', recursive=True):
        d = np.load(f); v = np.full(len(i), np.nan); v[d['z']] = sum(rk_(d[k], i[d['z']]) for k in d.files if k != 'z'); P[Path(f).stem[2:]] = v[z]
    out = dict(cut=str(cut), until=str(idx[i.max()]), days=int(len(np.unique(day))))
    for k, (T, y, up, down, hold) in WAYS.items():
        m = cells.load(k)['models']; app = {n: rk(sum(rk(b.predict(np.column_stack([col[c] for c in x['cols']]).astype(np.float64))) for b in x['m'])) for n, x in m.items()}; new = {n: rk(P[n]) for n in app}
        mix = lambda s: .85 * rk(sum(s[ALL.format(t)] for t in T)) + .15 * rk(sum(s[GOOD.format(t)] for t in T)); S = dict(app=mix(app), re=mix(new)); r = {}; hit = {}
        for w, s in S.items():
            q = pd.DataFrame(dict(d=day, s=np.where(gate, s, np.nan), y=Y[y], j=j[z])).dropna(subset=['s']).sort_values(['d', 's'], ascending=[True, False]).groupby('d').head(3); hit[w] = set(zip(q.d, q.j)); v = np.sort(q.y.dropna().values)
            free, one = {}, []                                    # 이미 들고 있는 종목을 또 고른 것은 뺀 값
            for d, jj, yy in q[['d', 'j', 'y']].dropna().values:
                if free.get(jj, -1) < d: one.append(yy); free[jj] = d + hold
            r[w] = dict(n=len(v), avg=round(float(v.mean()) * 100, 2), trim=round(float(v[:int(len(v) * .98)].mean()) * 100, 2), win=round(float((v > 0).mean()), 3), bad=round(float((v <= -down - COST + 1e-6).mean()), 3), once=round(float(np.mean(one)) * 100, 2), n_once=len(one))
        r['same'] = round(len(hit['app'] & hit['re']) / max(1, len(hit['app'])), 3); r['corr'] = round(float(pd.DataFrame(dict(a=S['app'], b=S['re'])).corr('spearman').iloc[0, 1]), 3); r['until'] = max(x['until'] for x in cells.load(k)['models'].values()); out[k] = r; print(k, r, flush=True)
    json.dump(out, open('relearn.json', 'w'), ensure_ascii=False, indent=1)


def rk_(v, d): return pd.Series(v).groupby(d).rank(pct=True).values


if __name__ == '__main__':
    main(*sys.argv[1:3])
