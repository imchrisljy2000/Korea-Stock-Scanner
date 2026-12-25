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
    wide = lambda s: pd.DataFrame(np.repeat(s.to_numpy(bool)[None, :], len(idx), 0), idx, c.columns)
    return {
        "거래정지": c.isna(),
        "관리·투자주의환기 종목": wide(info.Dept.str.contains("관리종목|투자주의환기")),
        "스팩·리츠": wide(info.Dept.str.contains("SPAC") | info.Name.str.contains(r"스팩\d*호?$|스팩$|리츠$")),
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


def universe(m: Market, f) -> pd.DataFrame:
    """제외 조건에 걸리지 않은 종목 표(상한가 마감 포함). 무리를 찾을 때 씁니다."""
    return ~sum(v.fillna(True).astype(int) for v in exclusions(m, f).values()).astype(bool) & ~overheated(m, f)


def allowed(m: Market, f) -> dict[str, pd.DataFrame]:
    """추천해도 되는 종목 표. 상한가로 마감한 종목은 살 수 없어 뺍니다. 단타는 검증에서 손실이라 추천하지 않습니다."""
    top = (f["clv"] > .97) | (m.px["Close"] >= m.px["High"] * .9985)      # 하루 종일 상한가 한 값이던 날은 고가와 저가가 같아 마감 위치(clv)로는 못 거름
    ok = universe(m, f) & ~((f["ret1"] > .285) & top)
    return {"swing": ok, "overnight": ok}


def market_return(tech, day: int = -1) -> float:
    """그날 시장 전체 등락."""
    return float(tech["m_ret1"].iloc[day].median())


def close_type(tech, day: int = -1) -> pd.Series:
    """종가에 사는 쪽이 나았던 강한 종목: 60일 고점 2% 안쪽이거나, 2% 넘게 올라 고가 근처에서 마감. 시장 급락일에는 없음."""
    t = {k: tech[k].iloc[day] for k in ("hi60", "ret1", "clv")}
    strong = (t["hi60"] >= -.02) | ((t["ret1"] > .02) & (t["clv"] > .7))
    return strong & (market_return(tech, day) > config.MARKET_DROP)


def plans(m: Market, f) -> dict[str, dict[str, pd.DataFrame]]:
    """매매별 살 가격·손절·목표(호가단위 반올림 전). 스윙은 다음 날 아침 동시호가에 넣는 지정가입니다."""
    c, atr = m.px["Close"], f["atr"].clip(.015, .12)
    e = c * (1 - config.SWING_LIMIT * atr)
    return {"swing": dict(entry=e, stop=e * (1 - (config.SWING_STOP * atr).clip(upper=config.SWING_STOP_MAX)), target=e * (1 + config.SWING_STEPS[0] * atr)),
            "overnight": dict(entry=c, stop=c * (1 - (.6 * atr).clip(.02, .04)), target=c * (1 + (.6 * atr).clip(.02, .05)))}
