"""하루 거래량 가운데 몇 %가 그 시각까지 거래됐는지. 장중에 그때까지의 거래량을 하루치로 늘려 잡을 때 씁니다.

확률 모델은 하루 전체 거래량으로 배웠습니다. 장중 거래량을 그대로 넣으면 실제보다 조용한 종목으로 보여 확률이 어긋납니다.
처음 값은 5분봉(16종목 2일)에서 얻었고, 날마다 실제로 재어 조금씩 맞춰 갑니다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .data import CACHE

FILE, SNAP, DAYS, PRIOR = CACHE / "pace.json", CACHE / "pace", 40, 3
T = [540, 550, 570, 600, 630, 660, 690, 720, 780, 810, 840, 870, 885, 900, 915, 930]       # 9:00부터의 분
S = [.02, .07, .14, .25, .36, .44, .50, .53, .63, .70, .76, .86, .89, .93, .97, 1.]
OFFICIAL = .93                                          # 공식 거래량에는 시간외 거래 등이 더해짐


def _minute(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[-2:])


def _past() -> dict:
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def share(hm: str, day: str = "") -> float:
    """hm: "14:47". 그 시각까지 거래된 비율(종목들의 가운데 값). 늦게 여는 날(day)은 장이 열려 있는 시간 가운데 얼마나 지났는지로 옮겨 봄."""
    t, gap = _minute(hm), config.late(day)
    if gap:
        t = 540 + max(0, t - 540 - gap) * 390 / (390 - gap)
    base = float(np.interp(t, T, S)) * OFFICIAL
    near = []
    for day in _past().values():                        # 날마다 앞뒤 20분 안에 잰 값
        got = [(abs(_minute(k) - t), k, v) for k, v in day.items() if abs(_minute(k) - t) <= 20]
        if got:
            _, k, v = min(got)
            near.append(v * np.interp(t, T, S) / np.interp(_minute(k), T, S))
    return float(np.clip((base * PRIOR + sum(near)) / (PRIOR + len(near)), .02, 1.))


def keep(day: str, hm: str, amount: pd.Series) -> None:
    """장중에 받은 거래대금을 잠시 보관. 30분마다 하나면 충분합니다."""
    if config.late(day):                                 # 늦게 여는 날의 비율은 다른 날에 쓸 수 없어 재지 않음
        return
    SNAP.mkdir(parents=True, exist_ok=True)
    t = _minute(hm)
    amount.dropna().round().astype("int64").to_csv(SNAP / f"{day}_{t // 30 * 30:04d}_{hm.replace(':', '')}.csv", header=False)


def learn(px: dict[str, pd.DataFrame]) -> None:
    """공식 거래대금이 나온 날의 보관 자료로 비율을 재고 보관 자료는 지움."""
    past, A = _past(), px["Amount"]
    for f in sorted(SNAP.glob("*.csv")) if SNAP.exists() else []:
        day, _, hm = f.stem.split("_")
        if day not in A.index[:-1]:                      # 마지막 날은 덜 끝난 시세일 수 있어 하루 뒤에 잼
            continue
        a = pd.read_csv(f, header=None, index_col=0, dtype={0: str})[1]
        full = A.loc[day].reindex(a.index)
        r = (a / full)[full > 1e9]                      # 하루 10억 원 넘게 거래된 종목만
        if len(r) > 300 and 0 < r.median() <= 1.02:
            past.setdefault(day, {})[f"{hm[:2]}:{hm[2:]}"] = round(float(r.median()), 3)
        f.unlink()
    FILE.write_text(json.dumps({d: past[d] for d in sorted(past)[-DAYS:]}))
