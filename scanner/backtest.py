"""최근 추천을 규칙대로 샀다면? 비용을 빼고, 손절과 목표에 모두 닿은 날은 손절로 봅니다.

여러 해에 걸친 본 검증 결과는 assets/calib.json 에 있습니다(학습에 쓰지 않은 기간의 성적).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import Market


def swing_exit(O, H, L, j: int, n: int, last: int, s: float, t: float, buy: float | None = None, steps=None, tick=None):
    """n일 시가에 산 뒤 언제 얼마에 팔렸는지: (가격, 이유, 날짜 위치). 아직 끝나지 않았으면 None.

    t는 1일째 팔 가격. steps가 있으면 날마다 buy + (t - buy) × steps[날]/steps[0]로 낮아집니다. 없으면 고정(2026-12-24 전 추천).
    tick: 값을 호가 단위에 맞추는 함수(실전 채점용). 정리하는 날 거래가 멈춰 있으면 다시 열린 첫 시가에 팝니다."""
    snap = tick or (lambda v: v)
    end, first, s, t = n + config.SWING_HOLD, t, snap(s), snap(t)      # 6일째 아침 시가에는 무조건 정리
    for d in range(n, last + 1):
        if not np.isfinite(O[d, j]):
            continue
        if steps:
            t = snap(buy + (first - buy) * steps[min(d - n, len(steps) - 1)] / steps[0])
        if d > n and (O[d, j] <= s or O[d, j] >= t or d >= end):
            return O[d, j], "손절" if O[d, j] <= s else "목표" if O[d, j] >= t else "기간", d
        if L[d, j] <= s:
            return s, "손절", d
        if H[d, j] >= t:
            return t, "목표", d
    return None


def simulate(m: Market, kind: str, chosen, plan) -> pd.DataFrame:
    """chosen: [(날짜 위치, 종목코드, 확률)]. 오버나잇은 종가 매수·다음 시가 매도, 스윙은 다음 시가가 지정가(entry) 이하일 때만 그 시가에 매수."""
    O, H, L, C = (m.px[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    col, last = {k: j for j, k in enumerate(m.px["Close"].columns)}, len(m.dates) - 1
    E, S, T = (plan[k].to_numpy() for k in ("entry", "stop", "target"))
    rows = []
    for i, code, p in chosen:
        j, n = col[code], i + 1
        if n > last or not np.isfinite(O[n, j]):
            continue
        if kind == "overnight":
            buy, sell, why = C[i, j], O[n, j], "시가"
        else:
            end = n + config.SWING_HOLD                     # 6일째 아침 시가에는 무조건 정리
            if end > last:
                continue
            buy = O[n, j]
            if not buy <= E[i, j]:                          # 시가가 지정가보다 높으면 체결되지 않음
                continue
            s, t = buy * S[i, j] / E[i, j], buy * T[i, j] / E[i, j]
            done = swing_exit(O, H, L, j, n, end, s, t, buy, config.SWING_STEPS)      # 과거 시험은 정리하는 날까지만 봄
            if done:
                sell, why = done[:2]
            else:
                why = "기간"
                x = C[n:end + 1, j]
                sell = x[np.isfinite(x)][-1]
        rows.append((m.dates[i], code, p, buy, sell, sell / buy - 1 - config.ROUND_TRIP, why))
    return pd.DataFrame(rows, columns=["date", "code", "prob", "buy", "sell", "ret", "why"])


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(n=0)
    return dict(n=int(len(t)), win=float((t.ret > 0).mean()), avg=float(t.ret.mean()))
