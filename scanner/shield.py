"""하락장 방패(선택 안내): 시장이 20일선 아래에 있는 동안 들고 있는 금액의 30%만큼 인버스 ETF를 함께 드는 방법. 추천과 성적에는 넣지 않습니다.

- 시장: KODEX 200과 KODEX 코스닥150의 하루 등락을 반씩 섞어 이은 값.
- 켤 때: 그 값이 20일 평균보다 1% 넘게 낮게 끝난 날. 끌 때: 1% 넘게 높게 끝난 날. 그 사이에서는 그대로 둡니다(켜고 끄기를 더해 한 해 열여덟 번쯤).
- 하는 일: 바뀐 다음 거래일 아침 시가에 KODEX 인버스와 KODEX 코스닥150선물인버스를 반씩 사거나 팝니다. 켤 때 한 번만 금액을 맞춥니다.
- 과거(2018~2026년, 네 방식을 모두 따라 한 계좌, 비용과 묶이는 돈까지 셈): 한 해 수익은 평균 2.5%p 줄었고(90% 범위 -4.7~+0.3),
  가장 크게 줄었을 때는 2018~19년 -15→-10%, 2020~23년 -19→-15%, 2024~26년 -23→-20%. 수익을 늘리는 방법이 아니라 보험입니다.
  절반을 사면 수익이 해마다 4.3%p 줄어서 30%로 정했습니다.
"""
from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd

from .data import CACHE
from .flows import KST

FILE = CACHE / "marks" / "shield.json"
MARKET = ("069500", "229200")                                # KODEX 200, KODEX 코스닥150
BUY = (("114800", "KODEX 인버스"), ("251340", "KODEX 코스닥150선물인버스"))
N, BAND, PART = 20, .01, .3


def walk(a: pd.Series, b: pd.Series) -> dict | None:
    """두 ETF의 종가 → d 마지막 날, on 켜 둘 때면 1, since 그렇게 바뀐 날, gap 20일 평균에서 벗어난 정도."""
    c = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(c) < 3 * N:
        return None
    x = (1 + c.pct_change().mean(axis=1).fillna(0)).cumprod()
    gap, on, since = x / x.rolling(N).mean() - 1, None, None
    for d, g in gap.dropna().items():
        now = 1 if g < -BAND else 0 if g > BAND else on if on is not None else int(g < 0)
        if now != on:
            on, since = now, str(d)[:10]
    return dict(d=str(c.index[-1])[:10], on=on, since=since, gap=round(float(gap.iloc[-1]), 4))


def today(asof: str, now: datetime | None = None, load=None) -> dict | None:
    """그날 종가까지로 다시 셈. 받은 값이 그날 것이 아니거나 아직 장중 값일 수 있으면(저녁 6시 전) 지난번 것을 그대로 씁니다."""
    from .longterm import etf_close
    now, old = now or datetime.now(KST), read(asof)
    if old and old["d"] >= asof or now.strftime("%Y-%m-%d") == asof and now.hour < 18:
        return old
    a, b = ((load or etf_close)(c) for c in MARKET)
    if a is None or b is None:
        return old
    v = walk(a[a.index <= asof], b[b.index <= asof])
    if not v or v["d"] != asof:
        return old
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(v), encoding="utf-8")
    return v


def read(asof: str, days: int = 10) -> dict | None:
    """지난번에 셈한 것. 열흘 넘게 지났으면 없는 것으로(화면에서 숨김)."""
    try:
        v = json.loads(FILE.read_text(encoding="utf-8"))
        return v if (date.fromisoformat(asof) - date.fromisoformat(v["d"])).days <= days and v["on"] in (0, 1) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
