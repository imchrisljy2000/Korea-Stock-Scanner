"""급등 연구용 자료: 호재 변수(공시 제목과 발표 뒤 반응만), 좁은 호재 조건, 짧은 급등 정답. gbrows.py가 만든 줄(i, j)에 맞춰 gbin/에 저장합니다.

변수의 뜻과 식은 앱의 scanner/good.py와 같습니다(여기서는 모든 날을 한꺼번에 계산). 칸 번호는 앱과 같은 경계(assets/new/edges.npz)를 씁니다.
"""
import json, os
import numpy as np, pandas as pd
from scanner.good import KINDS, NARROW, WIDE


def filings(got, raw, codes):
    """2012년 10월부터 어제까지의 공시 목록(d, c, t, no): 옛 목록 두 개 + 앱이 날마다 받는 최근 목록."""
    import io
    rd = lambda f, **k: pd.read_csv(f if os.path.exists(str(f)) else io.BytesIO(got(raw.format(k.pop('url')))), dtype=str, **{a: b for a, b in k.items() if a != 'url'})
    L = [rd(f.split('/')[-1], url=f, header=None, names=['d', 'c', 'ty', 'cls', 't', 'no'], compression='gzip') for f in ('lab/dart_old.csv.gz', 'lab/dart.csv.gz')]
    new = rd('filings.csv', url='shadow/filings.csv'); end = L[1].d.max(); L.append(new[new.d >= end][['d', 'c', 't', 'no']])
    f = pd.concat(L).drop_duplicates('no'); return f[f.c.isin(set(codes))], end, new.d.min(), new.d.max()


def good(f, C, i, j, idx, codes, edges, out='gbin'):
    """호재 변수 70개(1바이트)와 좁은 호재가 10·20·30거래일 안에 있는지"""
    nd, nc = C.shape; dn = np.array([d.replace('-', '') for d in idx]); cj = {c: k for k, c in enumerate(codes)}
    cf = pd.DataFrame(np.asarray(C, np.float64)).ffill(limit=10).values.astype(np.float32)
    with np.errstate(all='ignore'): r = np.vstack([np.full((1, nc), np.nan), cf[1:] / cf[:-1] - 1])
    r[np.abs(r) > .305] = np.nan; ex = np.nan_to_num(r - np.nanmedian(r, 1)[:, None]).astype(np.float32); cex = np.cumsum(ex, 0, dtype=np.float64).astype(np.float32); del r, cf
    f = f[~f.t.str.contains('정정')]; x = f.t.str.replace(r'^(\[[^\]]+\]\s*)+', '', regex=True); d = f.d.values; k = np.searchsorted(dn, d); I = np.where(np.isin(d, dn), k, k - 1); J = f.c.map(cj).values; ok = (I >= 0) & (I < nd)      # 쉬는 날 나온 공시는 앞 거래일 저녁에 안 셈
    rs = lambda z, w: (lambda c: np.concatenate([c[:w], c[w:] - c[:-w]]).astype(np.float32))(np.cumsum(z, 0, dtype=np.float64)); cols = []; Q = []

    def put(n, g):
        v = g[i, j].astype(np.float32); cols.append(n); Q.append(np.where(np.isfinite(v), np.searchsorted(edges[n], v, side='left').clip(0, 254), 255).astype(np.uint8))
    wide, kinds, narrow = (np.zeros((nd, nc), np.float32) for _ in range(3)); n_ = np.arange(nd, dtype=np.float32)[:, None]; jj = np.arange(nc)[None, :]
    for n, p in KINDS.items():
        h = x.str.contains(p, regex=True).values & ok; z = np.zeros((nd, nc), np.float32); np.add.at(z, (I[h], J[h]), 1); z = np.minimum(z, 3)
        for w in (1, 5, 20): put(f'h_{n}{w}', rs(z, w))
        if n in WIDE: wide += z > 0; kinds += rs(z, 20) > 0
        if n in NARROW: narrow += z > 0

    def after(g, pre):
        last = pd.DataFrame(np.where(g > 0, n_, np.nan)).ffill(limit=59).values.astype(np.float32); h = np.isfinite(last); li = np.where(h, last, 0).astype(np.int32)
        put(pre + 'age', n_ - last); put(pre + 'react', np.where(h, ex[li, jj], np.nan)); put(pre + 'since', np.where(h, cex - cex[li, jj], np.nan)); put(pre + 'pre5', np.where(h & (li > 5), cex[np.maximum(li - 1, 0), jj] - cex[np.maximum(li - 6, 0), jj], np.nan))
    put('h_kinds20', kinds); after(wide, 'h_'); after(narrow, 'hn_'); put('hn_n20', rs(narrow, 20))
    os.makedirs(out, exist_ok=True); g = {f'g{w}': rs((narrow > 0).astype(np.float32), w)[i, j] > 0 for w in (10, 20, 30)}
    np.savez_compressed(f'{out}/gh_X.npz', X=np.stack(Q, 1)); json.dump(cols, open(f'{out}/gh_cols.json', 'w')); np.savez_compressed(f'{out}/gh_gate.npz', **{k: np.packbits(v) for k, v in g.items()}); return g['g20']


def targets(O, H, L, C, i, j, gate, out='gbin'):
    """sa 3일 안 +10%가 -5%보다 먼저(0/1), sb +15% / -10% / 5거래일 규칙의 수익(비용 전), sc 3일 안에 하루 +10% 넘는 종가(0/1), 장기용 25·30거래일 뒤 시가"""
    O, H, L, C = (np.asarray(a, np.float64) for a in (O, H, L, C)); nd = len(O); a = i + 1; e = np.where(a < nd, O[np.minimum(a, nd - 1), j], np.nan); live0 = np.isfinite(e) & (e > 0)

    def run(tg, sp, hold):
        o_ = np.full(len(i), np.nan); hit = np.zeros(len(i), bool); live = live0 & (a + hold - 1 < nd); base = live.copy()
        for d in range(hold):
            q = np.minimum(a + d, nd - 1); o, h, l = O[q, j], H[q, j], L[q, j]; k = live & np.isfinite(o) & (o > 0)
            if d: m = k & ((o >= e * (1 + tg)) | (o <= e * (1 - sp))); o_[m] = o[m] / e[m] - 1; hit |= m & (o > e); live &= ~m; k &= ~m
            m = k & (l <= e * (1 - sp)); o_[m] = -sp; live &= ~m; k &= ~m; m = k & (h >= e * (1 + tg)); o_[m] = tg; hit |= m; live &= ~m
        c = C[np.minimum(a + hold - 1, nd - 1), j]; m = live & np.isfinite(c); o_[m] = c[m] / e[m] - 1; return o_, hit, base
    with np.errstate(all='ignore'):
        o_, hit, base = run(.10, .05, 3); sa = np.where(base & np.isfinite(o_), hit.astype(np.float32), np.nan); sb = run(.15, .10, 5)[0]; sc = np.zeros(len(i), np.float32); p = C[i, j]
        for d in range(3): c = C[np.minimum(a + d, nd - 1), j]; sc[np.nan_to_num(c / p - 1) >= .0999] = 1; p = np.where(np.isfinite(c), c, p)
        sc = np.where((a + 2 >= nd) | ~live0, np.nan, sc); of = pd.DataFrame(np.where(O > 0, O, np.nan)).bfill(limit=5).values; far = {f'co{k}': np.round(np.where(i + k < nd, of[np.minimum(i + k, nd - 1), j], np.nan) / C[i, j] - 1, 4).astype(np.float32) for k in (25, 30)}
    b1 = lambda v: np.where(np.isnan(v), 255, v).astype(np.uint8); np.savez_compressed(f'{out}/y_sg.npz', sa=b1(sa), sc=b1(sc), sb=np.round(sb, 4).astype(np.float32)); np.savez_compressed(f'{out}/y_extra.npz', gate=np.packbits(gate), **far); return {k: round(float(np.nanmean(v)), 4) for k, v in dict(sa=sa, sb=sb, sc=sc).items()}
