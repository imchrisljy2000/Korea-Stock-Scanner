"""같은 규칙으로 과거에 골랐다면? 비용을 빼고, 애매하면 불리한 쪽으로 계산합니다."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import Market


def picks(prob: pd.DataFrame, allowed: pd.DataFrame, n: int) -> list[tuple[int, str, float]]:
    s = prob.where(allowed)
    return [(i, code, v) for i in range(len(s)) for code, v in s.iloc[i].dropna().nlargest(n).items()]


def simulate(m: Market, kind: str, chosen, plan, pessimistic: bool = True) -> pd.DataFrame:
    o, h, l, c = (m.px[k] for k in ["Open", "High", "Low", "Close"])
    O, H, L, C = (x.to_numpy() for x in (o, h, l, c))
    col = {k: j for j, k in enumerate(c.columns)}
    E, S, T = (plan[k].to_numpy() for k in ("entry", "stop", "target"))
    rows, last = [], len(c) - 1
    for i, code, sc in chosen:
        j = col[code]
        e, s, t = E[i, j], S[i, j], T[i, j]
        if i + 1 > last or not np.isfinite(e + s + t):
            continue
        n = i + 1
        if not np.isfinite(O[n, j]):                       # 다음 날 거래정지
            continue
        if kind == "overnight":                            # 종가 매수 → 다음 날 시가 매도
            buy, sell, held, why = C[i, j], O[n, j], 1, "시가"
        elif kind == "day":                                # 다음 날 시가 매수, 당일 청산
            buy = O[n, j]
            s, t = buy * s / e, buy * t / e
            hit_s, hit_t = L[n, j] <= s, H[n, j] >= t      # 둘 다 닿은 날은 순서를 몰라 불리한 쪽(손절)으로
            if hit_s and (pessimistic or not hit_t): sell, why = s, "손절"
            elif hit_t: sell, why = t, "목표"
            else: sell, why = C[n, j], "종가"
            held = 0
        else:                                              # 다음 날 시가 매수, 최대 SWING_HOLD일
            buy = O[n, j]
            s, t = buy * s / e, buy * t / e
            end = n + config.SWING_HOLD - 1
            if end > last:
                continue
            sell, why, held = None, "기간", config.SWING_HOLD
            for d in range(n, end + 1):
                if not np.isfinite(O[d, j]):
                    continue
                if d > n and O[d, j] <= s: sell, why, held = O[d, j], "손절", d - n; break
                if L[d, j] <= s: sell, why, held = s, "손절", d - n; break
                if d > n and O[d, j] >= t: sell, why, held = O[d, j], "목표", d - n; break
                if H[d, j] >= t: sell, why, held = t, "목표", d - n; break
            if sell is None:
                x = C[n:end + 1, j]
                sell = x[np.isfinite(x)][-1]
        rows.append((c.index[i], code, sc, buy, sell, sell / buy - 1 - config.ROUND_TRIP, why, held))
    return pd.DataFrame(rows, columns=["date", "code", "score", "buy", "sell", "ret", "why", "held"])


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(n=0)
    r = t.ret
    win, loss = r[r > 0], r[r <= 0]
    se = t.groupby("date").ret.mean()
    return dict(n=int(len(r)), win=float((r > 0).mean()), avg=float(r.mean()), median=float(r.median()),
                avg_win=float(win.mean()) if len(win) else 0.0, avg_loss=float(loss.mean()) if len(loss) else 0.0,
                worst=float(r.min()), days=int(len(se)),
                t=float(se.mean() / (se.std(ddof=1) / np.sqrt(len(se)))) if len(se) > 2 and se.std() > 0 else 0.0)


def baseline(m: Market, kind: str, allowed: pd.DataFrame, first: int = 0) -> tuple[float, float]:
    """비교 기준: 같은 조건의 종목을 아무거나 샀을 때 평균(비용 차감)."""
    o, c = m.px["Open"], m.px["Close"]
    allowed = allowed & (np.arange(len(c)) >= first)[:, None]
    if kind == "overnight": r = o.shift(-1) / c - 1
    elif kind == "day": r = c.shift(-1) / o.shift(-1) - 1
    else: r = c.shift(-config.SWING_HOLD) / o.shift(-1) - 1
    r = r.where(allowed).stack().dropna() - config.ROUND_TRIP
    return float(r.mean()), float((r > 0).mean())


def run(m: Market, probs, plan, ok, n: int = config.PICK_N):
    """확률 상위 n개를 매일 규칙대로 샀을 때. 확률은 그 전 자료로만 학습한 값입니다."""
    res, trades = {}, {}
    for k in probs:
        chosen = picks(probs[k], ok[k], n)
        trades[k] = simulate(m, k, chosen, plan[k])
        first = min((i for i, _, _ in chosen), default=0)
        avg, win = baseline(m, k, ok[k], first)
        res[k] = summary(trades[k]) | dict(base=avg, base_win=win)
        if k == "day":
            res[k]["best_case"] = summary(simulate(m, k, chosen, plan[k], pessimistic=False)).get("avg", 0.0)
        # 예측 확률이 실제와 맞는지: 5등분해서 비교
        o, c = m.px["Open"], m.px["Close"]
        r = {"day": (c / o - 1).shift(-1), "overnight": o.shift(-1) / c - 1,
             "swing": c.ffill(limit=5).shift(-config.SWING_HOLD) / o.shift(-1) - 1}[k]
        q = pd.DataFrame({"p": probs[k].where(ok[k]).stack(), "r": r.stack()}).dropna()
        if len(q) > 500:
            g = q.groupby(pd.qcut(q.p, 5, labels=False, duplicates="drop"))
            res[k]["calib"] = [[float(a), float(b)] for a, b in zip(g.p.mean(), g.r.apply(lambda x: (x > config.ROUND_TRIP).mean()))]
    return res, trades
