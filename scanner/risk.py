"""호가단위, 손절·목표가, 수량 계산."""
from __future__ import annotations

import math

import numpy as np

from . import config

TICKS = [(2_000, 1), (5_000, 5), (20_000, 10), (50_000, 50), (200_000, 100), (500_000, 500), (math.inf, 1_000)]


def tick(price: float) -> int:
    return next(t for lim, t in TICKS if price < lim)


def to_tick(price: float, up: bool = False) -> int:
    t = tick(price)
    n = price / t
    n = math.ceil(n - 1e-9) if up else math.floor(n + 1e-9)
    return int(n * t)


def steps(p: list) -> list[int]:
    """스윙·주도 테마 계획 [살 가격, 손절가, 1일째 팔 가격] → 1~5일째 팔 가격."""
    w = config.SWING_STEPS
    return [int(p[2]), *(to_tick(p[0] + (p[2] - p[0]) * x / w[0]) for x in w[1:])]


def net_return(entry, exit_):
    """수수료·세금·체결 오차를 뺀 수익률."""
    return np.asarray(exit_) / np.asarray(entry) - 1 - config.ROUND_TRIP


def position_size(capital: float, risk_pct: float, entry: float, stop: float, max_weight: float = 0.3) -> int:
    """한 번 틀렸을 때 잃는 돈이 capital × risk_pct 를 넘지 않는 수량(비용 포함)."""
    loss = entry - stop + entry * config.ROUND_TRIP
    if loss <= 0 or entry <= 0:
        return 0
    return max(0, int(min(capital * risk_pct / loss, capital * max_weight / entry)))
