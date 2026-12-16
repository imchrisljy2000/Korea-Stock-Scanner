"""실전 채점: 추천을 장이 열리기 전에 적어 두고, 나중에 실제 시세로 이겼는지 채점합니다.

- 한 번 적은 추천은 고치지 않습니다. GitHub의 record 브랜치에 날마다 쌓여 바뀐 흔적이 남습니다.
- 다음 거래일 아침 8시 30분이 지나서 나온 목록은 적지 않습니다. 결과를 보고 고른 것처럼 되기 때문입니다.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np

from . import backtest, config
from .data import CACHE, Market

FILE = CACHE / "record.json"
KINDS = ("lead", "swing", "overnight")
DONE = ("목표", "손절", "기간", "시가")


def load() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else dict(days=[], rows=[])


def save(rec: dict) -> None:
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(rec, ensure_ascii=False, indent=0, allow_nan=False), encoding="utf-8")


def deadline(asof: str) -> datetime:
    """다음 평일 아침 8시 30분(동시호가 시작)."""
    d = datetime.strptime(asof, "%Y-%m-%d") + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.replace(hour=8, minute=30)


def add(rec: dict, r: dict, now: datetime) -> bool:
    """오늘 목록을 적습니다. now: 한국 시간. 이미 적은 날이거나 늦었으면 False."""
    now = now.replace(tzinfo=None)
    if r["mode"] != "close" or r["asof"] in rec["days"] or now >= deadline(r["asof"]):
        return False
    names = {s[0]: s for s in r["stocks"]}
    rec["days"].append(r["asof"])
    for k in KINDS:
        for rank, c in enumerate(r["gate"][k][:r["cfg"]["lead"] if k == "lead" else r["cfg"]["pick"]], 1):
            e, s, t = r["detail"][c][k]["p"]
            rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k=k, r=rank, c=c, n=names[c][1], px=names[c][3], e=e, s=s, t=t, st="대기"))
    return True


def score(rec: dict, m: Market) -> None:
    """끝나지 않은 추천을 실제 시세로 채점. 결과 칸만 채우고 추천 내용은 건드리지 않습니다."""
    O, H, L, C = (m.px[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    col, day, last = {c: j for j, c in enumerate(m.px["Close"].columns)}, {d: i for i, d in enumerate(m.dates)}, len(m.dates) - 1
    for x in rec["rows"]:
        if x["st"] in DONE or x["st"] == "미체결" or x["c"] not in col or x["d"] not in day:
            continue
        i, j, n = day[x["d"]], col[x["c"]], day[x["d"]] + 1
        if n > last:
            continue
        f = C[i, j] / x["px"] if np.isfinite(C[i, j]) else 1.
        f = f if abs(f - 1) > .15 else 1.                   # 액면분할 등으로 과거 시세가 크게 조정된 경우만 맞춤
        o = O[n, j] / f
        buy = x["px"] if x["k"] == "overnight" else o
        if not np.isfinite(o) or (x["k"] != "overnight" and o > x["e"]):
            x["st"] = "미체결"
            continue
        if x["k"] == "overnight":
            done = (O[n, j], "시가", n)
        else:
            done = backtest.swing_exit(O, H, L, j, n, last, buy * f * x["s"] / x["e"], buy * f * x["t"] / x["e"])
        x["b"] = round(float(buy))
        if done:
            x.update(st=done[1], x=round(float(done[0] / f)), xd=m.dates[done[2]], ret=round(float(done[0] / f / buy - 1 - config.ROUND_TRIP), 4))
        else:
            c = C[n:last + 1, j]
            c = c[np.isfinite(c)]
            x.update(st="보유", ret=round(float(c[-1] / f / buy - 1 - config.ROUND_TRIP), 4) if len(c) else 0.)


def view(rec: dict, recent: int = 40) -> dict:
    """앱이 보여 줄 요약."""
    out = dict(since=rec["days"][0] if rec["days"] else None, days=len(rec["days"]), sum={}, rows=rec["rows"][-recent:][::-1])
    for k in KINDS:
        a = [x for x in rec["rows"] if x["k"] == k]
        v = np.array([x["ret"] for x in a if x["st"] in DONE])
        out["sum"][k] = dict(picks=len(a), wait=sum(x["st"] == "대기" for x in a), hold=sum(x["st"] == "보유" for x in a), miss=sum(x["st"] == "미체결" for x in a), n=len(v),
                             win=round(float((v > 0).mean()), 4) if len(v) else None, avg=round(float(v.mean()), 4) if len(v) else None,
                             rest=len(rec["days"]) - len({x["d"] for x in a}))
    return out
