"""공개된 차트 AI(Kronos) 둘째 시험: 급등 후보 안에서 우리 점수에 더하면 나아지는지. 공개 자료로만, 요약 숫자만 적음
cand 폴더 자른날   : 자른 날까지로 배운 점수(p_*.npz)로 그 뒤 날마다의 후보와 우리 점수 → cand.csv.gz
run 몇번째 모두몇개 : 후보마다 5일 뒤 예상 → out/k2-<n>.csv.gz
eval 폴더          : 규칙(결과 보기 전에 정함)대로 채점"""
import glob, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
COST, LAST = .0043, "2026-11-30"


def cand(got, cut):
    M = np.load("gb_meta.npz"); i, j, idx, codes, lock = M["i"], M["j"], M["idx"].astype(str), M["codes"].astype(str), M["lock"]
    gate = np.unpackbits(np.load("gbin/gh_gate.npz")["g20"])[:len(i)].astype(bool); rk = lambda v, d: pd.Series(v).groupby(d).rank(pct=True).values; S = {}
    for f in glob.glob(f"{got}/**/p_*.npz", recursive=True):
        d = np.load(f); v = np.full(len(i), np.nan); v[d["z"]] = sum(rk(d[k], i[d["z"]]) for k in d.files if k != "z"); S["h" if "_h_" in f else "a"] = v
    z = np.flatnonzero((idx[i] > cut) & (idx[i] <= LAST) & ~lock & np.isfinite(S["a"]) & np.isfinite(S["h"])); s = .85 * rk(S["a"][z], i[z]) + .15 * rk(S["h"][z], i[z]); q = gate[z]
    K = pd.DataFrame(dict(d=idx[i[z]][q], c=codes[j[z]][q], s=np.round(s[q], 5))); K.to_csv("cand.csv.gz", index=False); print("후보", len(K), K.d.min(), K.d.max(), K.d.nunique(), "날, 하루", round(len(K) / K.d.nunique()))


def run(n, of):
    import torch
    sys.path.insert(0, "kr")
    from model import Kronos, KronosPredictor, KronosTokenizer
    from kronos_run import AHEAD, BACK, prices
    torch.set_num_threads(4); torch.manual_seed(7)
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base"); net = Kronos.from_pretrained("NeoQuasar/Kronos-small"); tok.eval(); net.eval(); P = KronosPredictor(net, tok, device="cpu", max_context=512)
    days, codes, M, _ = prices(); K = pd.read_csv("cand.csv.gz", dtype={"c": str}); at = sorted(K.d.unique())[n::of]; out = []; cj = {c: q for q, c in enumerate(codes)}; di = {d: q for q, d in enumerate(days)}
    for q, d in enumerate(at):
        if d not in di: continue
        t = di[d]; js = [cj[c] for c in K.c[K.d == d] if c in cj]; js = [j for j in js if np.isfinite(M["Close"][t - BACK + 1:t + 1, j]).all()]; xt = pd.Series(pd.to_datetime(days[t - BACK + 1:t + 1])); yt = pd.Series(pd.bdate_range(d, periods=AHEAD + 1)[1:])
        for s in range(0, len(js), 50):
            g = js[s:s + 50]; L = [pd.DataFrame({c.lower(): np.nan_to_num(M[c][t - BACK + 1:t + 1, j]) for c in ("Open", "High", "Low", "Close", "Volume", "Amount")}) for j in g]
            R = P.predict_batch(L, [xt] * len(g), [yt] * len(g), AHEAD, T=.6, top_p=.9, sample_count=5, verbose=False)
            out += [(d, codes[j], round(z.close.values[-1] / M["Close"][t, j] - 1, 5), round((z.high.max() - z.low.min()) / M["Close"][t, j], 5)) for j, z in zip(g, R)]
        if q % 10 == 9: print(q + 1, "/", len(at), d, flush=True)
    Path("out").mkdir(exist_ok=True); pd.DataFrame(out, columns=["d", "c", "k", "w"]).to_csv(f"out/k2-{n}.csv.gz", index=False)


def sell(O, H, L, C, t, j, tg=.15, sl=.10, hard=.12, hold=5):
    """다음 날 시가에 사서 전령의 지금 규칙으로 판 수익(비용 빼기 전)"""
    N = len(O)
    if t + 1 >= N or not O[t + 1, j] > 0: return np.nan
    e, out, c = O[t + 1, j], False, 0.
    for k in range(hold + 3):
        q = t + 1 + k
        if q >= N: return np.nan
        o, h, l, c_ = (X[q, j] / e - 1 for X in (O, H, L, C))
        if not np.isfinite(o): continue
        if out or k >= hold: return o
        if k and (o <= -hard or o >= tg): return o
        if l <= -hard: return -hard
        if h >= tg: return tg
        c = c_; out = c <= -sl
    return np.nan


def evaluate(path):
    from kronos_run import prices
    rng = np.random.default_rng(0); days, codes, M, bad = prices(); O, H, L, C = (np.where(bad, np.nan, M[k]) for k in ("Open", "High", "Low", "Close")); cj = {c: q for q, c in enumerate(codes)}; di = {d: q for q, d in enumerate(days)}
    K = pd.read_csv("cand.csv.gz", dtype={"c": str}).merge(pd.concat([pd.read_csv(f, dtype={"c": str}) for f in glob.glob(path + "/**/k2-*.csv.gz", recursive=True)]), on=["d", "c"], how="left"); K = K[K.d.isin(di) & K.c.isin(cj)].reset_index(drop=True); K["t"], K["j"] = K.d.map(di), K.c.map(cj)
    print(f"후보 {len(K)}, {K.d.nunique()}날, 예상이 있는 몫 {K.k.notna().mean():.3f}"); K["r"] = [sell(O, H, L, C, t, j) for t, j in zip(K.t, K.j)]; K["r"] -= COST; K["g"] = [O[t + 1, j] / C[t, j] - 1 if t + 1 < len(O) else np.nan for t, j in zip(K.t, K.j)]
    K["vol"] = pd.DataFrame(np.log(C)).diff().rolling(20, min_periods=15).std().values[K.t, K.j]; K = K[np.isfinite(K.r) & (K.g < .29)].copy(); T = K.t.values; rk = lambda v, t=T: pd.Series(np.asarray(v, float)).groupby(t).rank(pct=True).values
    K["rs"], K["rk"], K["rv"] = rk(K.s), np.nan_to_num(rk(K.k), nan=.5), np.nan_to_num(rk(K.vol), nan=.5);      # 값이 없으면 가운데로
    blk = lambda d: pd.Index(sorted(K.t.unique())).get_indexer(d) // 10; half = np.where(K.d < "2025-09", 0, 1)

    def rng_(v, t):
        g = pd.Series(v).groupby(blk(t)); a, n = g.sum().values, g.size().values; b = rng.integers(0, len(a), (4000, len(a))); m = a[b].sum(1) / n[b].sum(1); return np.quantile(m, [.05, .95]) * 100
    for nm, v in (("우리 점수", K.rs), ("Kronos", K.rk), ("변동폭", K.vol)):
        x = pd.DataFrame(dict(t=T, v=np.asarray(v, float), r=K.r.values)).groupby("t").apply(lambda g: g.v.rank().corr(g.r.rank()) if len(g) > 19 else np.nan, include_groups=False).dropna(); q = rng_(x.values * .01, x.index.values); print(f"후보 안 순위 상관 {nm}: {x.mean():+.4f} ({q[0]:+.4f}~{q[1]:+.4f})")
    co = []
    for t, g in K.groupby("t"):
        if len(g) > 19 and g.rk.std() > 0: A = np.column_stack([g.rk - .5, g.rs - .5, g.rv - .5, np.ones(len(g))]); co.append((t, np.linalg.lstsq(A, g.r.rank(pct=True).values - .5, rcond=None)[0][0]))
    co = np.array(co); q = rng_(co[:, 1] * .01, co[:, 0].astype(int)); print(f"우리 점수와 변동폭을 빼고 남는 Kronos의 힘: {co[:, 1].mean():+.4f} ({q[0]:+.4f}~{q[1]:+.4f})")

    def top(v):
        o = pd.Series(v, K.index).groupby(K.t).rank(ascending=False, method="first") <= 3; return K[o.values]
    st = lambda x: f"{x.r.mean() * 100:+.2f}% 승 {(x.r > 0).mean() * 100:.0f}% 가운데 {x.r.median() * 100:+.2f} 2%뺀 {np.sort(x.r.values)[:int(len(x) * .98)].mean() * 100:+.2f} 크게 잃음 {(x.r <= -.09).mean() * 100:.0f}%"
    B = top(K.rs); bd = B.groupby("t").r.mean(); print("우리 점수만", len(B), st(B), "| 앞", st(B[B.d < "2025-09"]), "| 뒤", st(B[B.d >= "2025-09"])); print("Kronos만", st(top(K.rk)), "| 후보 전체", st(K))
    gap = {}
    for w in (.25, .5, 1.):
        X = top(K.rs + w * K.rk); d = (X.groupby("t").r.mean() - bd).dropna(); q = rng_(d.values, d.index.values); f = np.array([days[t] < "2025-09" for t in d.index]); gap[w] = d.mean(); print(f"우리 + {w}×Kronos: {st(X)} | 하루 짝 차이 {d.mean() * 100:+.3f}%p ({q[0]:+.3f}~{q[1]:+.3f}) 앞 {d[f].mean() * 100:+.3f} 뒤 {d[~f].mean() * 100:+.3f} | 바뀐 몫 {1 - len(set(zip(X.t, X.j)) & set(zip(B.t, B.j))) / len(B):.0%}")
    F = []
    for _ in range(200):
        v = K.rk.values.copy(); u = rng.random(len(v)); a, b = np.lexsort((u, T)), np.lexsort((np.arange(len(v)), T)); z = np.empty(len(v)); z[b] = v[a]; F.append((top(K.rs + .5 * z).groupby("t").r.mean() - bd).mean())
    print(f"섞은 가짜 200번: 가운데 {np.median(F) * 100:+.3f}%p, 위 5% {np.quantile(F, .95) * 100:+.3f}%p, 진짜보다 나은 몫 {(np.array(F) >= gap[.5]).mean():.0%}")
    X = top(K.rs - .5 * K.rv); d = (X.groupby("t").r.mean() - bd).dropna(); q = rng_(d.values, d.index.values); f = np.array([days[t] < "2025-09" for t in d.index]); print(f"참고, 우리 + 0.5×덜 출렁임: {st(X)} | 하루 짝 차이 {d.mean() * 100:+.3f}%p ({q[0]:+.3f}~{q[1]:+.3f}) 앞 {d[f].mean() * 100:+.3f} 뒤 {d[~f].mean() * 100:+.3f}")
    lo = top(K.rs - .5 * K.rk); d = (lo.groupby("t").r.mean() - bd).dropna(); print(f"거꾸로(Kronos가 나쁘게 본 쪽): 하루 짝 차이 {d.mean() * 100:+.3f}%p")


if __name__ == "__main__":
    a = sys.argv[1:]; cand(a[1], a[2]) if a[0] == "cand" else run(int(a[1]), int(a[2])) if a[0] == "run" else evaluate(a[1])
