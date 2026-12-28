"""급등 후보(하루 3종목): 최근 한 달 안에 뚜렷한 호재 공시가 나온 종목 가운데, 10거래일 안에 +20%가 -10%보다 먼저 올 만한 것.

- 후보: 공급계약·자사주 취득·무상증자·소각·특허·시설투자·기업가치 제고 공시가 20거래일 안에 나온 종목만.
  고르는 날까지 사흘(달력) 안에 큰 악재 공시(유상증자·전환사채·횡령 등, 앱이 '사지 마세요'로 표시하는 것)가 나온 종목은 처음부터 뺌.
  과거 추천의 1~2%가 그런 종목이었고(회당 +0.36%·+0.66%, 나머지는 +0.80%·+1.07%), 빼고 다음 순위로 채워도 전체 성적은 같았음.
- 점수: 호재 50(공시의 종류, 나온 지 며칠인지, 발표한 날과 그 뒤 시장의 반응) + 차트 30(시세, 함께 움직이는 무리) + 수급 20(외국인·기관·연기금·공매도).
  갈래마다 모델 넷(+20%가 -10%보다 먼저, +15%가 -8%보다 먼저, 앱의 파는 규칙으로 닮은 종목보다 더 번 몫, 먼저 올지 여부)의 순위를 더함.
- 과거: 하루 3종목 중 +20%가 먼저 온 것 22%(2020~23)·26%(2024~26), -10%가 먼저 온 것 38%·42%, 회당 +0.79%·+1.06%. 일곱 해 중 여섯 해가 플러스(2021년은 -0.1%).
  호재만 보고 다음 날 따라 사면 남는 것이 없었음(이미 값에 담김). 그래서 발표 뒤 시장의 반응, 차트, 수급을 함께 봄.
- 호재 조건 없이 차트 위주로 고르던 방법(surge0)은 2020~23년에는 더 벌고(+1.86%) 2024~26년에는 덜 벌었음(+0.75%). 이미 크게 오른 종목을 많이 골랐음. 나란히 적어 나중에 견줌.
- 개선안(surge1): 호재 50은 2013년 공시부터 배운 것으로, 나머지 50은 차트·수급·실적을 한꺼번에 보는 예전 점수로. 하루 3종목 회당 +1.35%(2020~23)·+1.04%(2024~26)로 최근 3년은 지금과 같고,
  미리 정한 검사 넷 중 둘(안 본 2016~17년, 이웃한 설정)을 통과하지 못해 쓰지 않음. 1순위만 보면 두 기간 모두 나아서(+0.86→+2.20, +0.84→+1.94) 실제로도 그런지 보려고 나란히 적기만 함.
사는 법은 다음 거래일 시가, 파는 법은 +20% 또는 -10%에 먼저 닿는 쪽, 열흘째까지 안 닿으면 그날 종가입니다.
공시는 저녁 6시까지 나오므로 저녁 계산에서 한 번만 고르고 바꾸지 않습니다.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import cells, config, good, news as wire

N, UP, DOWN, HOLD, BARS, LOOK = 3, .20, .10, 10, 44, 130
OPEN = "18:30"                                           # 이 시각부터 그날 공시가 다 나온 것으로 봄
HURT = 3                                                 # 이 날수(달력) 안에 나온 큰 악재 공시. 앱의 소식이 보여 주는 기간과 같음


def next_open(day: str) -> str:
    d = date.fromisoformat(day) + timedelta(1)
    while d.weekday() > 4 or d.isoformat() in config.HOLIDAYS:
        d += timedelta(1)
    return d.isoformat()


def ready(day: str, now) -> bool:
    """그날(day) 공시가 다 나왔는지: 그날 저녁부터, 또는 날이 바뀐 뒤."""
    return now.strftime("%Y-%m-%d") > day or now.strftime("%H:%M") >= OPEN


def hurt(filed: pd.DataFrame, day: str) -> set[str]:
    """고르는 날(day)까지 사흘 안에 큰 악재 공시가 나온 종목. 기준은 소식 칸(news.filed)과 같음."""
    f = filed[filed.d >= (date.fromisoformat(day) - timedelta(HURT)).strftime("%Y%m%d")]
    return {c for c, t in zip(f.c, f.t) if (k := wire.filed(t)) and k[0] < 0 and k[1] == 2}


def prepare(W: pd.DataFrame, filed: pd.DataFrame, wide) -> dict:
    """W: cells.base()의 표, filed: 최근 공시 목록(d, c, t, no), wide: 1년 반 넘는 시세."""
    v, old = cells.load("surge"), cells.load("surge0")
    day = str(wide.dates[-1])[:10]
    close = wide.px["Close"].iloc[-LOOK:]
    f = filed[filed.d < next_open(day).replace("-", "")]          # 쉬는 날 나온 공시까지, 다음 거래일 것은 뺌
    H, gate, said = good.features(f, [str(d)[:10].replace("-", "") for d in close.index], list(close.columns), close.to_numpy(float))
    W = W.join(H)
    lost = [c for m in (v, old) for x in m["models"].values() for c in x["cols"] if c[:2] not in ("t_", "g_") and c not in W]
    if lost:
        raise RuntimeError(f"변수 없음: {lost[:3]}")
    try:                                                      # 견주려고 적어만 두는 개선안. 문제가 있어도 추천은 그대로
        new = cells.load("surge1")
        new = None if [c for x in new["models"].values() for c in x["cols"] if c[:2] not in ("t_", "g_") and c not in W] else new
    except Exception as e:
        print("  급등 개선안(기록용)을 읽지 못했습니다:", type(e).__name__)
        new = None
    return dict(v=v, old=old, new=new, W=W, gate=gate & ~gate.index.isin(list(hurt(f, day))), said=said)


def blend(v: dict, X: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.Series]:
    """(칸 번호 표, 갈래마다 그날 순위, 갈래 비중대로 더한 점수)."""
    E = cells.encode(X, v["edges"])
    part = {k: cells.score(dict(models={n: v["models"][n] for n in p["use"]}), E)[0].rank(pct=True) for k, p in v["parts"].items()}
    return E, part, sum(p["w"] * part[k] for k, p in v["parts"].items())


def pick(more: dict, tech, ok: pd.Series, group: pd.DataFrame, out=()) -> tuple[list[dict], dict[str, list[str]]]:
    """(고른 종목마다 c 코드, mix 갈래마다의 몫(%), w 이유, said 호재 공시, 견주려고 적어만 두는 다른 방법의 종목 {surge0: 호재 조건 없는 예전 방법, surge1: 개선안}).
    more["next"]에는 다음 순위 다섯 종목. out: 투자경고 등으로 먼저 뺄 종목."""
    v, codes = more["v"], ok.index[ok.fillna(False)]
    if not len(codes):
        return [], {}
    X = cells.table(more["W"], tech, group, codes)
    E, part, s = blend(v, X)
    free = ~s.index.isin(list(out))
    can = free & more["gate"].reindex(s.index).fillna(False).to_numpy(bool)
    best = list(s[can].sort_values(ascending=False).index[:N + 5])
    best, more["next"] = best[:N], best[N:]
    ret = {k: [n for n in p["use"] if v["models"][n]["unit"] == "ret"] for k, p in v["parts"].items()}
    why = cells.reasons(v, X, E, best, share={n: v["parts"][k]["w"] / len(ns) for k, ns in ret.items() for n in ns})
    rows = []
    for c in best:
        a = {k: p["w"] * max(float(part[k][c]) - .5, 0.) for k, p in v["parts"].items()}        # 가운데보다 얼마나 위인지로 나눈 몫
        tot = sum(a.values()) or 1.
        rows.append(dict(c=c, mix={k: round(100 * x / tot) for k, x in a.items()}, w=why.get(c, []), said=[x for x in more["said"].get(c, []) if x[0] in good.NARROW] + [x for x in more["said"].get(c, []) if x[0] not in good.NARROW]))
    side = {}
    if more.get("old"):
        s0, _ = cells.score(more["old"], cells.encode(X, more["old"]["edges"]))
        side["surge0"] = list(s0[free].sort_values(ascending=False).index[:N])
    if more.get("new"):
        try:
            side["surge1"] = list(blend(more["new"], X)[2][can].sort_values(ascending=False).index[:N])
        except Exception as e:
            print("  급등 개선안(기록용)을 계산하지 못했습니다:", type(e).__name__)
    return rows, side


def news(rows: list[dict], names: dict[str, str], load=None, n: int = 2) -> None:
    """고른 종목의 호재 공시를 짧은 말과 쉬운 문장으로: nw [[짧은 말, 날짜, 쉬운 문장, 접수번호]...]. 원문을 읽지 못하면 종류와 날짜만."""
    from . import filing
    use = {x["c"]: x["said"][:n] for x in rows}
    read = (load or filing.load)([s[2] for v in use.values() for s in v if s[2]], {s[2]: s[3] for v in use.values() for s in v if s[2]}, names)
    for x in rows:
        x["nw"] = [[good.chip(k, read.get(no)), f"{d[:4]}-{d[4:6]}-{d[6:]}", next((e for e in (read.get(no) or {}).get("e") or [] if re.search("[가-힣]", e)), ""), no] for k, d, no, _ in use[x["c"]]]


def result(O, H, L, C, j: int, n: int, last: int):
    """n일 시가에 산 뒤 언제 얼마에 팔렸는지: (산 값에 견준 수익, 이유, 날짜 위치). 아직이면 None."""
    e = O[n, j]
    for d in range(n, min(n + HOLD - 1, last) + 1):
        o, h, l, c = (x[d, j] for x in (O, H, L, C))
        if not np.isfinite(o):
            continue
        if d > n and (o >= e * (1 + UP) or o <= e * (1 - DOWN)):
            return o / e - 1, "목표" if o > e else "손절", d
        if l <= e * (1 - DOWN):
            return -DOWN, "손절", d
        if h >= e * (1 + UP):
            return UP, "목표", d
        if d == n + HOLD - 1:
            return c / e - 1, "기간", d
    return None


def view(rows: list[dict], m, seen: dict | None = None) -> dict | None:
    """기록(record의 k="surge" 줄, 하루치)을 화면용으로: 최근 두 달 봉과, 산 뒤라면 실제 시가·지금 상태까지. seen: 이어서 고른 종목(record.again)."""
    if not rows:
        return None
    day, out = rows[0]["d"], []
    O, H, L, C = (m.px[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    col, dates = {c: j for j, c in enumerate(m.px["Close"].columns)}, [str(d)[:10] for d in m.dates]
    n = next((i for i, d in enumerate(dates) if d > day), None)
    for x in rows:
        j, y = col.get(x["c"]), x.get("y") or {}
        z = dict(c=x["c"], n=x["n"], px=x["px"], mix=y.get("mix") or {}, nw=y.get("nw") or [], w=y.get("w") or [], k=[]) | (dict(rep=seen[x["c"]]) if x["c"] in (seen or {}) else {})
        if j is not None:
            z["k"] = [[int(round(v)) for v in b] for b in zip(*(a[-BARS:, j] for a in (O, H, L, C))) if np.isfinite(b).all()]
            if n is not None and np.isfinite(O[n, j]):
                done = result(O, H, L, C, j, n, len(dates) - 1)
                z |= dict(b=int(round(O[n, j])), st=done[1] if done else "보유", ret=round(float((done[0] if done else C[-1, j] / O[n, j] - 1)), 4) if done or np.isfinite(C[-1, j]) else None)
        out.append(z)
    return dict(day=day, buy=dates[n] if n is not None else next_open(day), rows=out)
