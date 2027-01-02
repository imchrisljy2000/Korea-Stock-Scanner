"""지수 편입(한 해 두 번, 6월과 12월): 코스피200·코스닥150에 새로 들어가는 종목을 발표 다음 거래일 시가에 사서 반영 전날 종가에 파는 안내. 다른 추천과 섞지 않습니다.

- 까닭: 지수를 따르는 펀드가 반영 전날 마감 무렵에 한꺼번에 사기 때문에, 발표와 반영 사이에 값이 오르는 일이 많습니다.
- 과거(2019년 5월~2026년 11월, 15번 263종목, 비용 포함): 평균 +6.7%, 이긴 몫 61%, 가운데 값 +2.9%. 같은 때 비슷한 종목보다 +5.7%p(90% 범위 +2.9~+8.2).
  모두 같은 금액으로 나눠 샀을 때 15번 가운데 10번 이익, 가장 나쁜 때 -7.6%. 2021~22년 세 번은 모두 잃었습니다.
- 그 안에서 더 나은 종목을 고르는 법은 찾지 못했습니다. 그래서 모두 같은 금액으로 나눠 삽니다. 발표 전에 짐작해 미리 사는 것은 이득이 없었고, 반영된 뒤 10일은 시장보다 약했습니다.
- 명단은 거래소가 발표하면 assets/joins.json에 손으로 적습니다: [{told 발표일, in 반영일, K 코스피200에 새로 든 코드들, Q 코스닥150에 새로 든 코드들}].
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import config, surge

FILE = Path(__file__).with_name("assets") / "joins.json"


def before(day: str) -> str:
    """바로 앞 거래일."""
    d = date.fromisoformat(day) - timedelta(1)
    while d.weekday() > 4 or d.isoformat() in config.HOLIDAYS:
        d -= timedelta(1)
    return d.isoformat()


def events() -> list[dict]:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def view(asof: str, m, names: dict[str, str], ev: list[dict] | None = None) -> dict | None:
    """발표한 날 저녁부터 반영 전날까지 보여 줄 것. 아니면 None. 산 뒤에는 시가에 산 값과 지금까지의 수익도."""
    e = next((e for e in (events() if ev is None else ev) if e["told"] <= asof <= before(e["in"])), None)
    if not e:
        return None
    buy, sell, O, C = surge.next_open(e["told"]), before(e["in"]), m.px["Open"], m.px["Close"]
    col, at = set(C.columns), {str(d)[:10]: i for i, d in enumerate(m.dates)}
    rows = []
    for k in "KQ":
        for c in e.get(k, []):
            if c not in col or c not in names:
                continue
            x = dict(c=c, n=names[c], k=k, px=int(round(C[c].ffill().iloc[-1])))
            if buy in at and np.isfinite(O[c].iloc[at[buy]]):
                b = float(O[c].iloc[at[buy]])
                x |= dict(b=int(round(b)), r=round(float(C[c].ffill().iloc[-1]) / b - 1, 4))
            rows.append(x)
    return dict(told=e["told"], buy=buy, sell=sell, on=e["in"], rows=rows) if rows else None
