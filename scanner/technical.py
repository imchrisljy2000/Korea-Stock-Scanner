"""차트 기법을 숫자로 옮긴 특징들.

학습(여러 해 자료)과 매일의 스캔이 똑같은 이 코드를 씁니다. 모두 그날 종가까지의 정보만 사용하고,
가장 긴 되돌아보기는 120거래일입니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = {   # 화면 설명용 묶음: (이름, 특징들)
    "유동성": ["amt", "amt_r20", "amt_r5", "turnover", "marcap"],
    "추세": ["gap5", "gap20", "gap60", "gap120", "slope5", "slope20", "slope60", "align", "ret60", "ret20"],
    "눌림과 되돌림": ["ret1", "ret2", "ret3", "ret5", "ret10", "rsi14", "rsi2", "boll", "pull_big", "since_big"],
    "돌파와 신고가": ["hi20", "hi60", "hi120", "lo20", "lo60", "since_hi20", "brk60"],
    "변동성": ["atr", "range_atr", "squeeze", "vol20"],
    "캔들": ["clv", "body", "up_wick", "low_wick", "gap_open", "engulf", "hammer", "streak"],
    "거래량 흐름": ["dry", "updown_vol", "obv20", "macd"],
    "종목 습성": ["on20", "id20", "limit20"],
    "시장 상태": ["m_b20", "m_b60", "m_ret1", "m_ret5", "m_ret20", "m_vol", "m_adv", "m_limit", "kosdaq", "dow", "long_gap"],
}
NAMES = [x for g in GROUPS.values() for x in g]
RANKED = ["amt", "ret1", "ret5", "ret20", "atr", "gap20", "amt_r20", "clv", "on20"]      # 그날 시장 안 순위도 함께 사용
ALL = NAMES + ["r_" + x for x in RANKED]


def compute(px: dict[str, pd.DataFrame], marcap: pd.DataFrame, kosdaq: pd.Series, next_gap: pd.Series) -> dict:
    """px: 수정주가 Open/High/Low/Close/Volume, 원래 Amount. next_gap: 다음 거래일까지 달력 일수."""
    f32 = lambda d: d.astype("float32")
    o, h, l, c, v, a = (px[k] for k in ["Open", "High", "Low", "Close", "Volume", "Amount"])
    cf = c.ffill(limit=5)
    prev = cf.shift()
    F = {}
    for n in (1, 2, 3, 5, 10, 20, 60):
        F[f"ret{n}"] = cf / cf.shift(n) - 1
    r1 = F["ret1"]
    rng = (h - l).where(h > l)
    tr = np.maximum(h - l, np.maximum((h - prev).abs(), (l - prev).abs())) / prev
    F["atr"] = tr.rolling(14, min_periods=10).mean()
    F["range_atr"] = tr / F["atr"].shift()
    F["vol20"] = r1.rolling(20, min_periods=15).std()
    F["clv"] = ((c - l) / rng).fillna(.5).where(c.notna())
    F["body"] = ((c - o) / rng).fillna(0).where(c.notna())
    F["up_wick"] = ((h - np.maximum(o, c)) / rng).fillna(0).where(c.notna())
    F["low_wick"] = ((np.minimum(o, c) - l) / rng).fillna(0).where(c.notna())
    F["gap_open"] = o / prev - 1
    a0 = a.fillna(0)
    a20 = a0.rolling(20, min_periods=10).mean()
    F["amt"] = np.log10(a.where(a > 0))
    F["amt_r20"] = (a / a20.shift()).clip(upper=50)
    F["amt_r5"] = (a / a0.rolling(5, min_periods=3).mean().shift()).clip(upper=50)
    F["turnover"] = (a / marcap).clip(upper=5)
    F["marcap"] = np.log10(marcap.where(marcap > 0))
    ma = {n: cf.rolling(n, min_periods=n).mean() for n in (5, 20, 60, 120)}
    for n in ma:
        F[f"gap{n}"] = cf / ma[n] - 1
    for n in (5, 20, 60):
        F[f"slope{n}"] = ma[n] / ma[n].shift(5) - 1
    F["align"] = (cf > ma[5]).astype("float32") + (ma[5] > ma[20]) + (ma[20] > ma[60]) + (ma[60] > ma[120])
    for n in (20, 60, 120):
        F[f"hi{n}"] = cf / h.rolling(n, min_periods=n // 2).max() - 1
    for n in (20, 60):
        F[f"lo{n}"] = cf / l.rolling(n, min_periods=n // 2).min() - 1
    F["brk60"] = ((c > h.rolling(60, min_periods=40).max().shift()) & (F["amt_r20"] > 1.5)).astype("float32")
    day = pd.Series(np.arange(len(c), dtype="float32"), c.index)
    at = lambda cond: cond.astype("float32").where(cond).mul(day, axis=0).ffill()
    F["since_hi20"] = (at(h >= h.rolling(20, min_periods=15).max()) * -1).add(day, axis=0).clip(upper=60)
    # 세력봉(거래 3배 이상, 8% 이상 상승 장대양봉) 뒤 눌림: 그 봉 고가 대비 위치와 지난 날수
    big = (r1 > .08) & (F["amt_r20"] > 3) & (F["body"] > .4)
    F["since_big"] = (at(big) * -1).add(day, axis=0).clip(upper=40).fillna(40)
    F["pull_big"] = (cf / h.where(big).ffill(limit=20) - 1).fillna(-1)
    up, dn = r1.clip(lower=0), -r1.clip(upper=0)
    for n in (2, 14):
        u, d = up.ewm(alpha=1 / n, min_periods=n).mean(), dn.ewm(alpha=1 / n, min_periods=n).mean()
        F[f"rsi{n}"] = 100 * u / (u + d).where((u + d) > 0)
    sd = cf.rolling(20, min_periods=20).std()
    F["boll"] = (cf - ma[20]) / (2 * sd).where(sd > 0)
    bw = sd / ma[20]
    F["squeeze"] = bw / bw.rolling(60, min_periods=40).mean()
    macd = cf.ewm(span=12, min_periods=26).mean() - cf.ewm(span=26, min_periods=26).mean()
    F["macd"] = (macd - macd.ewm(span=9, min_periods=9).mean()) / cf
    pb, po = c.shift(), o.shift()
    F["engulf"] = ((pb < po) & (c > o) & (c >= po) & (o <= pb)).astype("float32") - ((pb > po) & (c < o) & (c <= po) & (o >= pb))
    F["hammer"] = ((F["low_wick"] > .55) & (F["up_wick"] < .15) & (F["ret5"] < -.03)).astype("float32")
    s = np.sign(r1.fillna(0))
    same = s.eq(s.shift()) & s.ne(0)
    idx = at(~same)
    F["streak"] = ((idx * -1).add(day, axis=0) + 1).clip(upper=10) * s
    F["dry"] = v.rolling(3, min_periods=2).mean() / v.rolling(20, min_periods=10).mean()
    vu = v.where(r1 > 0, 0).rolling(20, min_periods=10).sum()
    F["updown_vol"] = vu / v.rolling(20, min_periods=10).sum()
    F["obv20"] = (v * s).rolling(20, min_periods=10).sum() / v.rolling(20, min_periods=10).sum()
    F["on20"] = (o / prev - 1).rolling(20, min_periods=12).mean()
    F["id20"] = (c / o - 1).rolling(20, min_periods=12).mean()
    F["limit20"] = (r1 > .28).astype("float32").rolling(20, min_periods=1).sum()
    ones = pd.DataFrame(1., c.index, c.columns)
    wide = lambda s_: ones.mul(s_, axis=0)
    live = c.notna()
    F["m_b20"] = wide((cf > ma[20]).where(ma[20].notna() & live).mean(axis=1))
    F["m_b60"] = wide((cf > ma[60]).where(ma[60].notna() & live).mean(axis=1))
    mk = (r1.clip(-.3, .3) * marcap.shift()).sum(axis=1) / marcap.shift().where(r1.notna()).sum(axis=1)
    F["m_ret1"] = wide(mk)
    F["m_ret5"], F["m_ret20"] = wide(mk.rolling(5).sum()), wide(mk.rolling(20).sum())
    F["m_vol"] = wide(mk.rolling(20).std())
    F["m_adv"] = wide((r1 > 0).where(live).mean(axis=1))
    F["m_limit"] = wide((r1 > .28).sum(axis=1).astype(float))
    F["kosdaq"] = ones.mul(kosdaq.reindex(c.columns).astype(float), axis=1)
    F["dow"] = wide(pd.Series(pd.to_datetime(c.index).dayofweek.astype(float), c.index))
    F["long_gap"] = wide(next_gap.reindex(c.index).astype(float))
    for k in RANKED:
        F["r_" + k] = F[k].where(live).rank(axis=1, pct=True)
    return {k: f32(F[k]) for k in ALL}
