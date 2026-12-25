"""급등 후보: 10거래일 안에 +20%가 -10%보다 먼저 올 종목을 찾습니다. 다른 매매보다 자주 지는 대신 이길 때 크게 이깁니다.

- 모델 넷의 순위를 더함: ① +20%가 -10%보다 먼저(열흘) ② +15%가 -8%보다 먼저(닷새)를 닮은 종목과 견준 것 ③ ①이 될지 여부 ④ 앱의 파는 규칙으로 닮은 종목보다 더 번 몫.
- 과거: 하루 3종목 중 +20%가 먼저 온 것 32%(2020~23)·31%(2024~26), 아무 종목이나 고르면 11~13%. -10%가 먼저 온 것 45%·53%. 회당 +1.86%·+0.75%.
  한 번도 안 본 2005~14년에도 27%·23%(아무거나 11%·6%), 회당 +1.70%·+0.99%로 17해 모두 플러스였습니다.
- 고른 종목의 절반은 최근 5거래일에 이미 크게 오른 종목(한 달 상승률 가운데 +50%쯤). 오르기 전에 찾는 것이 아니라, 움직이기 시작한 종목이 한 번 더 가는 것을 고름.
사는 법은 다음 거래일 시가, 파는 법은 +20% 또는 -10%에 먼저 닿는 쪽, 열흘째까지 안 닿으면 그날 종가입니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cells

N, UP, DOWN, HOLD = 3, .20, .10, 10


def prepare(W: pd.DataFrame) -> dict:
    v = cells.load("surge")
    lost = [c for x in v["models"].values() for c in x["cols"] if c[:2] not in ("t_", "g_") and c not in W]
    if lost:
        raise RuntimeError(f"변수 없음: {lost[:3]}")
    return dict(v=v, W=W)


def pick(more: dict, tech, ok: pd.Series, group: pd.DataFrame, out=()) -> dict:
    """{종목: 고른 이유}. out: 투자경고 등으로 먼저 뺄 종목."""
    v, codes = more["v"], ok.index[ok.fillna(False)]
    if not len(codes):
        return {}
    X = cells.table(more["W"], tech, group, codes)
    E = cells.encode(X, v["edges"])
    s, _ = cells.score(v, E)
    best = list(s[~s.index.isin(list(out))].sort_values(ascending=False).index[:N])
    return cells.reasons(v, X, E, best)


def result(O, H, L, C, j: int, n: int, last: int):
    """n일 시가에 산 뒤 언제 얼마에 팔렸는지: (산 값에 견준 수익, 이유, 날짜 위치). 아직이면 None."""
    e = O[n, j]
    for d in range(n, min(n + HOLD - 1, last) + 1):
        o, h, l, c = (x[d, j] for x in (O, H, L, C))
        if not np.isfinite(o):
            continue
        if d > n and (o >= e * (1 + UP) or o <= e * (1 - DOWN)):
            return o / e - 1, "목표" if o > e else "손절", d
        if l <= e * (1 - DOWN):
            return -DOWN, "손절", d
        if h >= e * (1 + UP):
            return UP, "목표", d
        if d == n + HOLD - 1:
            return c / e - 1, "기간", d
    return None
