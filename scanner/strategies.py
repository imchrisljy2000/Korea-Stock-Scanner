"""지표, 제외 기준, 손절·목표 가격.

모든 계산은 '그날 종가까지' 알 수 있는 값만 씁니다(미래 정보 사용 금지).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import Market


def features(m: Market) -> dict[str, pd.DataFrame]:
    o, h, l, c, v, a = (m.px[k] for k in ["Open", "High", "Low", "Close", "Volume", "Amount"])
    cf = c.ffill(limit=5)
    prev = cf.shift()
    f: dict[str, pd.DataFrame] = {}
    f["ret1"] = c / prev - 1
    f["ret5"] = c / cf.shift(5) - 1
    f["ret20"] = c / cf.shift(20) - 1
    tr = np.maximum(h - l, np.maximum((h - prev).abs(), (l - prev).abs()))
    f["atr"] = (tr / prev).rolling(14, min_periods=10).mean()
    f["amt20"] = a.fillna(0).rolling(20, min_periods=10).mean()
    f["amt_ratio"] = a / f["amt20"].shift()
    rng = (h - l)
    f["clv"] = ((c - l) / rng.where(rng > 0)).fillna(0.5).where(c.notna())      # 1이면 고가 마감
    for n in (5, 20, 60):
        f[f"ma{n}"] = cf.rolling(n, min_periods=n).mean()
    f["ma20_up"] = f["ma20"] / f["ma20"].shift(5) - 1
    f["high20"] = h.rolling(20, min_periods=15).max()
    f["high60"] = h.rolling(60, min_periods=40).max()
    f["prev_high60"] = f["high60"].shift()
    f["low5"] = l.rolling(5, min_periods=3).min()
    f["dry"] = v.rolling(3, min_periods=2).mean() / v.rolling(20, min_periods=10).mean()
    f["rs"] = f["ret20"].rank(axis=1, pct=True)
    f["amt_rank"] = a.rank(axis=1, pct=True)
    f["hist"] = c.notna().cumsum()
    f["wick"] = ((h - np.maximum(o, c)) / rng.where(rng > 0)).fillna(0)
    # 업종 강도: 같은 업종 평균 등락률의 순위 (3종목 이상일 때만)
    ind = m.info.Industry
    big = ind.map(ind.value_counts()).ge(3) & ind.ne("")
    sec = f["ret1"].clip(-0.3, 0.3).T.groupby(ind.where(big)).transform("mean").T
    f["sector"] = (sec - f["ret1"].median(axis=1).values[:, None])
    # 시장 상태: 20일선 위에 있는 종목 비율
    up = (cf > f["ma20"]).where(f["ma20"].notna())
    f["breadth"] = up.mean(axis=1)
    return f


def exclusions(m: Market, f) -> dict[str, pd.DataFrame]:
    """제외 사유별 True/False 표."""
    c, idx = m.px["Close"], m.px["Close"].index
    info = m.info
    wide = lambda s: pd.DataFrame(np.repeat(s.values[None, :], len(idx), 0), idx, c.columns)
    return {
        "거래정지": c.isna(),
        "관리·투자주의환기 종목": wide(info.Dept.str.contains("관리종목|투자주의환기")),
        "스팩": wide(info.Dept.str.contains("SPAC") | info.Name.str.contains(r"스팩\d*호?$|스팩$")),
        "우선주": wide(pd.Series(~info.index.str.endswith("0"), info.index)),
        "상장 초기": f["hist"] < config.MIN_HISTORY,
        "주가 1,000원 미만": c < config.MIN_PRICE,
        "시가총액 500억 미만": wide(info.Marcap < config.MIN_MARCAP),
        "거래대금 부족": f["amt20"] < config.MIN_AMOUNT20,
    }


def overheated(m: Market, f) -> pd.DataFrame:
    """투자경고 지정 가능성이 있는 급등(추정): 5일 +60% 또는 15일 +100%."""
    c = m.px["Close"]
    return (c / c.shift(5) > 1.6) | (c / c.shift(15) > 2.0)


def allowed(m: Market, f) -> dict[str, pd.DataFrame]:
    """추천해도 되는 종목 표. 상한가 마감은 종가에 살 수 없으므로 오버나잇에서 뺍니다."""
    ok = ~sum(v.fillna(True).astype(int) for v in exclusions(m, f).values()).astype(bool) & ~overheated(m, f)
    return {"day": ok, "overnight": ok & (f["ret1"] < .29), "swing": ok}


def plans(m: Market, f) -> dict[str, dict[str, pd.DataFrame]]:
    """매매별 진입·손절·목표 가격(호가단위 반올림 전)."""
    c = m.px["Close"]
    atr = f["atr"].clip(.015, .12)
    out = {}
    out["day"] = dict(entry=c, stop=c * (1 - (.6 * atr).clip(.015, .04)), target=c * (1 + (1.0 * atr).clip(.024, .08)))
    out["overnight"] = dict(entry=c, stop=c * (1 - (.6 * atr).clip(.02, .04)), target=c * (1 + (.6 * atr).clip(.02, .05)))
    s = np.maximum(c * (1 - (2.0 * atr).clip(.04, .10)), np.minimum(f["ma20"] * .97, c * .96))
    out["swing"] = dict(entry=c, stop=s, target=c + 2 * (c - s))
    return out
