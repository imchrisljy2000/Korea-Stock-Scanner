"""투심: 네이버에서 시장 낱말을 얼마나 찾는지로 본 공포·탐욕과 '투심 예보'(시험 중). 추천에는 쓰지 않습니다.

- 공포·탐욕: 낱말 묶음마다 최근 7일 평균이 지난 1년의 7일 평균들 가운데 몇 번째인지(0~1)를 재어 평균합니다. 1/3 아래면 낮음, 2/3 위면 높음.
  2020년 3월 0.95, 2022년 6월 0.82, 2024년 8월 0.94, 2025년 4월 0.84로 알려진 급락 때와 맞습니다. 그 뒤 지수가 오르거나 내린다는 뜻은 아닙니다(시험에서 탈락).
- 예보: 2026-12-27에 얼린 무게(lab/mood_fc.json)로 앞 20거래일 코스피200을 어림하고, 그 값이 지난 756거래일 가운데 아래 30%면 '흐림', 아니면 '보통'.
  2019~2026년에 흐림이던 날 뒤 20거래일은 -0.07%, 나머지는 +2.03%. 여덟 해 가운데 여섯 해 맞고 2019·2025년은 틀렸습니다. 실전 채점은 2027-02-24부터.
- 저녁에 하루 한 번, 열두 번쯤 묻습니다(한 달 300번쯤, 무료 한도 5만 번). 원래 값은 남기지 않고 계산한 눈금과 순위만 남깁니다.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from lab import mood_fc

from . import naver
from .data import CACHE
from .flows import KST

FILE = CACHE / "marks" / "mood.json"
FEAR = ["공포_폭락", "공포_손절", "공포_반대매매", "공포_서킷", "공포_인버스", "공포_하락장", "공포_존버"]
GREED = ["탐욕_빚투", "탐욕_급등주", "탐욕_추천주", "탐욕_테마주", "탐욕_레버리지", "탐욕_공모주", "탐욕_영끌", "탐욕_익절"]      # '상승장' 묶음은 해마다 12월에 산타랠리로 늘어서 뺌
BACK = 1550                                                # 맞추는 데 756거래일, 변화를 재는 데 196일이 필요
LOW, SHOW = .3, 60
HIST = mood_fc.F["models"]["k200_20"]["hist"]["days"]        # 얼린 예보가 있는 거래일(2026-12-01까지)


def names() -> list[str]:
    return list(dict.fromkeys([*mood_fc.F["words"], *FEAR, *GREED]))


def fetch(want: list[str], to: str, limit: float = 90) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """(날 × 낱말 묶음) 검색 비율과 날짜. 다 모이지 않은 마지막 날은 뺍니다. limit초 안에 받지 못하면 Stop."""
    W, end = json.loads(naver.WORDS.read_text("utf-8"))["mood"], time.time() + limit
    a = (date.fromisoformat(to) - timedelta(BACK)).isoformat()
    cal = pd.date_range(a, to)
    V, at = np.zeros((len(cal), len(want))), {d.strftime("%Y-%m-%d"): q for q, d in enumerate(cal)}

    def one(ix):
        if time.time() > end:
            raise naver.Stop("시간이 모자랍니다")
        return naver.ask([(f"g{q}", W[want[q]]) for q in ix], a, to, tries=3, wait=25)
    jobs = [range(q, min(q + 5, len(want))) for q in range(0, len(want), 5)]
    with ThreadPoolExecutor(3) as ex:
        for ix, L in zip(jobs, ex.map(one, jobs)):
            for q, x in zip(ix, L):
                for d, v in x.items():
                    if d in at:
                        V[at[d], q] = float(f"{v:.4g}")
    return trim(V, cal)


def trim(V: np.ndarray, cal: pd.DatetimeIndex) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """아직 모이지 않은 마지막 날들을 뺍니다: 값이 아예 없거나, 낱말 절반이 앞 이레 평균의 4분의 1에도 못 미치는 날."""
    n = len(cal)
    for _ in range(4):
        old = V[n - 8:n - 1].mean(0)
        if (V[n - 1] > 0).any() and np.median(V[n - 1][old > 0] / old[old > 0]) >= .25:
            return V[:n], cal[:n]
        n -= 1
    raise naver.Stop("요 며칠 값이 없습니다")


def level(V: np.ndarray) -> np.ndarray:
    """낱말마다 최근 7일 평균이 지난 365일의 7일 평균들 가운데 몇 번째인지(0~1). 최근에 아무도 찾지 않은 낱말은 빈칸."""
    S = np.vstack([np.zeros(V.shape[1]), np.cumsum(V, 0)])
    R = (S[7:] - S[:-7])[-365:]
    return np.where((V[-63:-7] > 0).sum(0) >= 28, (R <= R[-1] + 1e-9).mean(0), np.nan)


def make(V: np.ndarray, cal: pd.DatetimeIndex, want: list[str], days: list[str]) -> dict:
    """검색 값과 거래일 → 눈금과 날마다의 예보 순위. 예보하는 날은 검색 자료 마지막 날의 다음 날."""
    L = pd.Series(level(V), want)
    on = (cal[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    r = mood_fc.forecast(V, cal, want, pd.DatetimeIndex(sorted({*HIST, on, *(d for d in days if d <= on)})))["rank"]      # 지난 3년의 거래일이 모두 있어야 얼릴 때와 같은 값
    return dict(to=str(cal[-1].date()), f=round(float(L[FEAR].mean()), 3), g=round(float(L[GREED].mean()), 3), low=int(r.iloc[-1] <= LOW), p=round(float(r.iloc[-1]), 3),
                rank={str(d.date()): round(float(v), 3) for d, v in r.tail(SHOW + 40).items()})


def line(rank: dict, close: dict, days: list[str]) -> list:
    """최근 60거래일 [날짜, 종가, 흐림이면 1]."""
    return [[d, round(float(close[d]), 2), int(rank[d] <= LOW)] for d in days if d in rank and d in close][-SHOW:]


def today(dates: list[str], close: dict | None = None, now: datetime | None = None) -> dict | None:
    """저녁 계산 때 하루 한 번 새로 만들고, 화면에 쓸 것을 돌려줍니다. 키가 없거나 받지 못하면 지난번에 만든 것.

    close: 코스피200 지수의 하루 종가. 없으면 지수를 따르는 KODEX 200으로 그리고 화면에도 그렇게 적습니다."""
    now = now or datetime.now(KST)
    old = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
    days = [d for d in sorted({*HIST, *old.get("days", []), *(str(d)[:10] for d in dates)}) if d >= HIST[0]]
    want, new = (now - timedelta(1)).strftime("%Y-%m-%d"), old
    if os.getenv("NAVER_CLIENT_ID") and old.get("to", "") < want:
        try:
            new = make(*fetch(names(), want), names(), days)
            print(f"  투심: {new['to']}까지의 검색, 공포 {new['f']} 탐욕 {new['g']}, 예보 {'흐림' if new['low'] else '보통'}({new['p']})")
        except (naver.Stop, OSError, ValueError, KeyError, IndexError) as e:
            print("  투심을 새로 만들지 못해 지난 것을 씁니다:", type(e).__name__, str(e)[:120])
    if not new:
        return None
    etf = days[-1] not in (close or {})
    if etf:
        from .longterm import etf_close
        c = etf_close("069500")
        close = {} if c is None else c.to_dict()
    L, log = line(new["rank"], close, days), old.get("log", {})
    log.setdefault(new["to"], [new["p"], new["f"], new["g"], now.strftime("%Y-%m-%d %H:%M")])      # 처음 적은 값은 고치지 않음(나중에 실제와 견줌)
    new = {k: new[k] for k in ("to", "f", "g", "low", "p", "rank")} | dict(line=L or old.get("line", []), etf=int(etf) if L else old.get("etf", 0), days=[d for d in days if d > HIST[-1]], log=log)
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(new, ensure_ascii=False), encoding="utf-8")
    return read(now)


def read(now: datetime | None = None, days: int = 10) -> dict | None:
    """만들어 둔 것 가운데 화면에 쓰는 칸만. 열흘 넘게 새로 만들지 못했으면 없는 것으로(화면에서 숨김)."""
    try:
        v = json.loads(FILE.read_text(encoding="utf-8"))
        if ((now or datetime.now(KST)).date() - date.fromisoformat(v["to"])).days > days:
            return None
        return {k: v[k] for k in ("to", "f", "g", "low", "p", "line", "etf")}
    except (OSError, ValueError, KeyError):
        return None
