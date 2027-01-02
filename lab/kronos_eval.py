"""공개된 차트 AI(Kronos)의 예상값을 실제 수익과 견줘 요약 숫자만 적음. 규칙은 결과를 보기 전에 정함: 다음 날 시가에 사서 5거래일째 종가, 비용 0.43%
쓰는 법: python lab/kronos_eval.py 예상값폴더"""
import glob, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from kronos_run import prices

COST, rng = .0043, np.random.default_rng(0)
K = pd.concat([pd.read_csv(f, dtype={"c": str}) for f in sorted(glob.glob(sys.argv[1] + "/**/*.csv.gz", recursive=True))], ignore_index=True)
days, codes, M, bad = prices(); O, C = M["Open"], M["Close"]; N = len(days)
K["i"], K["j"] = np.searchsorted(days, K.d.values), np.searchsorted(codes, K.c.str.zfill(6).values); K = K[K.i + 5 < N].copy(); i, j = K.i.values, K.j.values
K["r"], K["r1"], K["gap"] = C[i + 5, j] / O[i + 1, j] - 1, C[i + 1, j] / O[i + 1, j] - 1, O[i + 1, j] / C[i, j] - 1
K["m5"], K["m20"], K["m60"] = C[i, j] / C[i - 5, j] - 1, C[i, j] / C[i - 20, j] - 1, C[i, j] / C[i - 60, j] - 1
lr = pd.DataFrame(np.log(C)).diff(); K["vol"] = lr.rolling(20, min_periods=15).std().values[i, j]; K["rg"] = K.h - K.l
ok = np.isfinite(K.r) & np.isfinite(K.p5) & ~bad[i + 1, j] & (K.gap < .29); K = K[ok].copy()
print(f"채점 {len(K)}줄, {K.d.min()}~{K.d.max()}, {K.d.nunique()}날, 하루 {len(K) / K.d.nunique():.0f}종목 | 5일 예상 평균 {K.p5.mean():+.4f}, 종목 사이 흔들림 {K.groupby('d').p5.std().mean():.4f} | 실제 평균 {K.r.mean():+.4f}, 흔들림 {K.groupby('d').r.std().mean():.4f}")


def ic(a, b="r"):
    return K.groupby("d").apply(lambda t: t[a].rank().corr(t[b].rank()), include_groups=False).dropna()


def rep(nm, v):
    b = v.values[rng.integers(0, len(v), (5000, len(v)))].mean(1); h = [v[(v.index >= a) & (v.index < z)].mean() for a, z in (("2024-07", "2025-01"), ("2025-01", "2025-07"), ("2025-07", "2026-01"), ("2026-01", "2026-07"), ("2026-07", "2027-01"))]
    print(f"{nm:30s} {v.mean():+.4f} ({np.quantile(b, .05):+.4f}~{np.quantile(b, .95):+.4f}) t {v.mean() / v.std() * len(v) ** .5:+.1f} 플러스인 날 {(v > 0).mean() * 100:.0f}% | 반년마다", " ".join(f"{x:+.3f}" for x in h))


print("\n1. 순위 상관(다음 날 시가 → 5일째 종가)")
for nm, a in (("Kronos 5일 예상", "p5"), ("Kronos 1일 예상", "p1"), ("견줌: 5일 수익", "m5"), ("견줌: 20일 수익", "m20"), ("견줌: 60일 수익", "m60"), ("견줌: 변동폭", "vol")):
    rep(nm, ic(a))
rep("Kronos 1일 → 첫날 낮", ic("p1", "r1")); rep("Kronos 1일 → 다음 날 갭", ic("p1", "gap"))
K["ar"] = K.r.abs(); rep("Kronos 고저 폭 → 움직인 크기", ic("rg", "ar")); rep("변동폭 → 움직인 크기", ic("vol", "ar"))
print("\n2. 단순한 차트 값과 겹치는 정도(순위 상관)", {a: round(ic("p5", a).mean(), 2) for a in ("m5", "m20", "m60", "vol")})
print("\n3. 단순한 차트 값을 빼고 남는 힘(날마다 순위끼리 함께 넣은 회귀의 계수)")


def part(xs):
    out, ds = [], []
    for d, t in K.dropna(subset=xs).groupby("d"):
        A = np.column_stack([t[x].rank(pct=True) - .5 for x in ["p5"] + xs] + [np.ones(len(t))]); out.append(np.linalg.lstsq(A, t.r.rank(pct=True).values - .5, rcond=None)[0][0]); ds.append(d)
    return pd.Series(out, index=ds)


rep("5·20·60일 수익과 변동폭을 빼고", part(["m5", "m20", "m60", "vol"]))
print("\n4. 위쪽 n종목(비용 뺀 평균과, 그날 500종목 평균보다 더 번 몫)")
m = K.groupby("d").r.mean()
for n in (3, 10, 50, 100):
    for nm, a, s in (("Kronos 위", "p5", 1), ("Kronos 아래", "p5", -1), ("견줌: 5일 많이 내린", "m5", -1)):
        t = K[(s * K[a]).groupby(K.d).rank(ascending=False, method="first") <= n]; v = t.groupby("d").r.mean(); e = v - m.reindex(v.index); b = e.values[rng.integers(0, len(e), (5000, len(e)))].mean(1)
        print(f"  {nm} {n}종목: {(v.mean() - COST) * 100:+.2f}% 승 {((t.r - COST) > 0).mean() * 100:.0f}% 가운데 {(t.r.median() - COST) * 100:+.2f}% | 평균보다 {e.mean() * 100:+.2f}%p ({np.quantile(b, .05) * 100:+.2f}~{np.quantile(b, .95) * 100:+.2f})")
print(f"  500종목 평균 {(m.mean() - COST) * 100:+.2f}%")
K["q"] = K.groupby("d").p5.rank(pct=True).mul(5).clip(upper=4.999).astype(int); print("\n5. 예상 순위 다섯 칸의 실제 평균(%)", {int(a): round(b * 100, 2) for a, b in K.groupby("q").r.mean().items()})
