"""오늘 스윙이 유리한 날인가.

모델이 보는 가장 좋은 다섯 종목의 기대 수익(비슷하게 출렁이는 종목들보다 얼마나 더 벌지)의 평균을 최근 1년(250거래일)의 자기 값들과 견줍니다.
아래쪽 3분의 1이면 '유리함이 낮은 날'이고, 이런 날 고른 스윙은 네 기간(2005~09, 2010~14, 2020~23, 2024~26) 모두 비용을 빼면 남는 것이 없었습니다
(+0.12, -0.10, -0.22, -0.03%). 나머지 날은 +2.45, +1.70, +1.28, +1.91%. 시장이 며칠 오른 뒤처럼 눌린 종목이 적을 때 많습니다.
주도 테마·급등·오버나잇에는 이 차이가 뚜렷하지 않아 쓰지 않습니다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import cells, config

LOOK, LEAST, CUT, TOP = 250, 60, 1 / 3, 5
PAST = Path(__file__).resolve().parent / "assets" / "odds_past.json"      # 바꾸기 전 1년 남짓의 값. 앱에 넣은 것과 같은 모델로 계산


def due(day: str) -> bool:
    return bool(config.ODDS_FROM) and str(day)[:10] >= config.ODDS_FROM or bool(os.getenv("ODDS_NOW"))


def past(rec: dict | None = None) -> dict[str, float]:
    """날짜 → 유리함 값. 미리 계산해 둔 것과 날마다 적어 둔 것(record의 odds)."""
    old = json.loads(PAST.read_text(encoding="utf-8"))["days"] if PAST.exists() else {}
    return old | ((rec or {}).get("odds") or {})


def edge(raw: pd.DataFrame, models: dict, out=()) -> float:
    """모델마다 예측이 가장 높은 다섯 종목의 평균을 평소 폭으로 나눠 더한 값. out: 뺄 종목(영업적자)."""
    r = raw[~raw.index.isin(list(out))]
    return float(sum(r[k].nlargest(TOP).mean() / x["sd"] for k, x in models.items()))


def place(value: float, day: str, old: dict[str, float]) -> float | None:
    """최근 250거래일 가운데 오늘보다 낮은 날의 비율. 60일이 안 되면 None."""
    a = [v for d, v in sorted(old.items()) if d < day][-LOOK:]
    return float(np.mean(np.array(a) < value)) if len(a) >= LEAST and np.isfinite(value) else None


def prepare(W: pd.DataFrame, rec: dict | None = None) -> dict:
    v = cells.load("swing")
    lost = [c for x in v["models"].values() for c in x["cols"] if c[:2] not in ("t_", "g_") and c not in W]
    if lost:
        raise RuntimeError(f"변수 없음: {lost[:3]}")
    return dict(v=v, W=W, old=past(rec))


def today(more: dict, tech, ok: pd.Series, group: pd.DataFrame, day: str, loss=frozenset()) -> dict:
    """그날의 유리함: e 값, p 최근 1년에서 오늘보다 낮은 날의 비율, low 아래 3분의 1이면 1."""
    v, codes = more["v"], ok.index[ok.fillna(False)]
    if not len(codes):
        return dict(e=None, p=None, low=0)
    _, raw = cells.score(v, cells.encode(cells.table(more["W"], tech, group, codes), v["edges"]))
    e = edge(raw, v["models"], loss)
    p = place(e, day, more["old"])
    return dict(e=round(e, 4), p=None if p is None else round(p, 3), low=int(p is not None and p < CUT))


def low_days(old: dict[str, float]) -> set[str]:
    """지난 날 가운데 유리함이 낮았던 날(최근 추천 성적을 같은 기준으로 다시 셀 때 씀)."""
    return {d for d, e in old.items() if (p := place(e, d, old)) is not None and p < CUT}
