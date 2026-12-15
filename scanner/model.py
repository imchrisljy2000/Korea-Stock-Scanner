"""오를 확률 추정.

'비용을 빼고도 이익이었나(1/0)'를 과거 데이터로 학습한 로지스틱 회귀입니다.
  단타: 다음 날 시가 → 종가 · 오버나잇: 종가 → 다음 날 시가 · 스윙: 다음 날 시가 → 10거래일째 종가
검증용 확률은 그날까지 결과가 나온 자료로만 학습합니다(미래 정보 사용 금지).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import Market

KINDS = {"day": "단타", "overnight": "오버나잇", "swing": "스윙"}
# 특징: (값이 시장에서 높은 편일 때 설명, 낮은 편일 때 설명)
LABELS = {
    "amt": ("거래대금이 크다", "거래대금이 작다"),
    "amt_ratio": ("평소보다 거래가 몰렸다", "평소보다 거래가 적다"),
    "ret1": ("당일 많이 올랐다", "당일 약했다"),
    "ret5": ("5일 동안 많이 올랐다", "5일 동안 쉬었다"),
    "ret20": ("한 달 동안 강했다", "한 달 동안 약했다"),
    "atr": ("하루 움직임이 크다", "하루 움직임이 차분하다"),
    "clv": ("고가 근처에서 마감했다", "저가 근처에서 마감했다"),
    "wick": ("윗꼬리가 길다", "윗꼬리가 짧다"),
    "sector": ("업종이 함께 강하다", "업종이 약하다"),
    "dry": ("최근 거래량이 늘었다", "최근 거래량이 줄었다"),
    "ma20_up": ("20일선이 오르는 중이다", "20일선이 내려가는 중이다"),
    "ma20gap": ("20일선보다 많이 위에 있다", "20일선 아래쪽에 있다"),
    "hi20": ("20일 고점에 가깝다", "20일 고점에서 멀다"),
}
NAMES = list(LABELS)
SQUARES = ["atr", "ret1"]            # 너무 크거나 작은 값을 따로 보는 항목
START, REFIT, RIDGE = 100, 10, 50.0  # 검증 시작 위치(거래일), 다시 학습하는 간격, 과적합 억제


def inputs(m: Market, f) -> np.ndarray:
    """(날짜, 종목, 특징) 배열. 값은 그날 시장 안에서의 순위(-0.5~0.5)."""
    c = m.px["Close"]
    x = dict(f, ma20gap=c / f["ma20"] - 1, hi20=c / f["high20"] - 1, amt=m.px["Amount"])
    r = [(x[k].rank(axis=1, pct=True) - .5).to_numpy() for k in NAMES]
    r += [r[NAMES.index(k)] ** 2 - 1 / 12 for k in SQUARES]
    return np.stack([np.ones_like(r[0]), *r], axis=2)


def outcomes(m: Market) -> dict[str, np.ndarray]:
    o, c = m.px["Open"], m.px["Close"]
    h = config.SWING_HOLD
    return {"day": (c / o - 1).shift(-1).to_numpy(copy=True), "overnight": (o.shift(-1) / c - 1).to_numpy(copy=True),
            "swing": (c.ffill(limit=5).shift(-h) / o.shift(-1) - 1).to_numpy(copy=True)}


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    w = np.zeros(x.shape[1])
    pen = RIDGE * np.eye(len(w))
    pen[0, 0] = 0
    for _ in range(12):
        p = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + pen + 1e-9 * np.eye(len(w)), x.T @ (p - y) + pen @ w)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def estimate(m: Market, f, ok: dict[str, pd.DataFrame], partial: bool = False):
    """매매별 확률표, 마지막 날 가중치, 마지막 날 입력값."""
    x, ys = inputs(m, f), outcomes(m)
    if partial:                                             # 장중: 오늘 종가가 아직 아니므로 결과로 쓰지 않음
        ys["day"][-2] = np.nan
        ys["swing"][-(config.SWING_HOLD + 1)] = np.nan
    n, idx, cols = len(m.dates), m.dates, m.px["Close"].columns
    full = np.isfinite(x).all(axis=2)
    probs, weights = {}, {}
    for k in KINDS:
        lag = config.SWING_HOLD if k == "swing" else 1
        good = full & ok[k].to_numpy() & np.isfinite(ys[k])
        out = np.full(full.shape, np.nan)
        w = None
        for start in [*range(START, n - 1, REFIT), n - 1]:
            known = good.copy()
            known[max(0, start - lag + 1):] = False           # start일 종가 시점에 결과를 아는 날까지만
            if known.sum() < 2000 and w is None and known.sum() < 10 * x.shape[2]:
                continue
            w = fit(x[known], (ys[k][known] > config.ROUND_TRIP).astype(float))
            end = n if start == n - 1 else min(start + REFIT, n - 1)
            seg = slice(start, end)
            out[seg] = np.where(full[seg], 1 / (1 + np.exp(-np.nan_to_num(x[seg]) @ w)), np.nan)
        probs[k], weights[k] = pd.DataFrame(out, idx, cols), w
    return probs, weights, x[-1]


def reasons(w: np.ndarray, row: np.ndarray, p: float, n: int = 6) -> list[list]:
    """확률을 가장 많이 움직인 항목 [설명, %p]."""
    if w is None or not np.isfinite(row).all():
        return []
    part = {k: w[1 + i] * row[1 + i] for i, k in enumerate(NAMES)}
    for j, k in enumerate(SQUARES):
        part[k] += w[1 + len(NAMES) + j] * row[1 + len(NAMES) + j]
    top = sorted(part, key=lambda k: -abs(part[k]))[:n]
    return [[LABELS[k][0 if row[1 + NAMES.index(k)] >= 0 else 1], round(float(part[k] * p * (1 - p) * 100), 1)] for k in top]
