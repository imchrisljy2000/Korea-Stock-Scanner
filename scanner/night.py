"""오버나잇 새 순서: 밤사이 수익을 새로 배운 모델 여섯 가지의 순위를 더해 고릅니다.

- 정답 둘: ① 그날 종목들의 가운데보다 밤사이 더 올랐는지 ② 같은 날 비슷하게 출렁이는 종목들의 평균보다 얼마나 더 벌었는지.
- 보는 것: 차트, 무리 강도, 새 시세 변수(밤사이 버릇, 평균 매입가 등)와 하루 늦은 공시·재무·수급. 나무 모델 두 종류, 씨앗 다섯 개씩.
- 하루 상위 2종목 가운데 모델들의 확신이 기준을 넘은 것만. 없으면 쉽니다.
자료를 받지 못한 날은 예전 순서로 고르고, 어느 순서였는지 기록에 남깁니다(by=2가 새 순서). 예전 순서로 골랐을 종목도 night0으로 나란히 적어 나중에 견줍니다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import cells, config, model


PAST = Path(__file__).resolve().parent / "assets" / "night_past.json"      # 바꾸기 전 날들에 이 순서로 골랐을 종목. 2025년까지만 배운 모델로 계산


def due(day: str) -> bool:
    return bool(config.NIGHT_FROM) and str(day)[:10] >= config.NIGHT_FROM or bool(os.getenv("NIGHT_NOW"))


def prepare(W: pd.DataFrame) -> dict:
    """W: cells.base()의 표(전 종목의 새 시세 변수, 공시·재무, 하루 늦은 수급)."""
    v = cells.load("night")
    lost = [c for x in v["models"].values() for c in x["cols"] if c[:2] not in ("t_", "g_") and c not in W]
    if lost:
        raise RuntimeError(f"변수 없음: {lost[:3]}")
    return dict(v=v, W=W)


def order(more: dict, tech, ok: pd.Series, group: pd.DataFrame, out=()) -> tuple[pd.DataFrame, tuple]:
    """(순위표, 이유를 만들 표). out: 투자경고 등으로 먼저 뺄 종목."""
    v, codes = more["v"], ok.index[ok.fillna(False)]
    if not len(codes):
        return pd.DataFrame(columns=["s", "prob", "conf", "gate"]), (None, None)
    X = cells.table(more["W"], tech, group, codes)
    E = cells.encode(X, v["edges"])
    s, raw = cells.score(v, E)
    t = pd.DataFrame({"s": s})
    t["conf"] = sum((raw[k] - x["mid"]) / x["sd"] for k, x in v["models"].items())
    t["prob"] = np.interp(t.s.rank(pct=True), v["pct"], v["win"])
    t = t[~t.index.isin(list(out))].sort_values("s", ascending=False)
    t["gate"] = (np.arange(len(t)) < config.SHOW_N) & (t.conf >= v["gate"])
    t.loc[t.gate, "prob"] = np.maximum(t.prob[t.gate], v["gate_win"])
    return t, (X, E)


def reasons(more: dict, grid: tuple, codes: list[str]) -> dict[str, list]:
    return cells.reasons(more["v"], *grid, codes)


def past(rec: dict) -> dict[str, list[str]]:
    """날짜마다 이 순서로 고른 종목: 실제로 추천한 날은 그 목록(쉰 날은 빈 목록), 그 전은 미리 계산해 둔 것."""
    out = json.loads(PAST.read_text(encoding="utf-8"))["days"] if PAST.exists() else {}
    real: dict[str, list] = {d: [] for d in rec.get("days", []) if config.NIGHT_FROM and d >= config.NIGHT_FROM}
    for x in rec.get("rows", []):
        if x["k"] == "overnight" and x["d"] in real:
            real[x["d"]].append(x["c"])
    return out | real
