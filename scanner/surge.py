"""급등 후보(하루 3종목): 최근 한 달 안에 뚜렷한 호재 공시가 나온 종목 가운데, 5거래일 안에 +15%까지 갈 만하고 덜 떨어질 것.

- 후보: 공급계약·자사주 취득·무상증자·소각·특허·시설투자·기업가치 제고 공시가 20거래일 안에 나온 종목만. 해지 공시와, 그 사이 맺었다가 해지한 공급계약은 세지 않음.
  고르는 날까지 사흘(달력) 안에 큰 악재 공시(유상증자·전환사채·횡령 등, 앱이 '사지 마세요'로 표시하는 것)가 나온 종목은 처음부터 뺌.
- 점수: 차트·무리·공시와 실적·수급·시장을 한꺼번에 보는 모델의 순위 85 + 호재(공시의 종류, 나온 지 며칠인지, 발표한 날과 그 뒤 시장의 반응) 모델의 순위 15.
  둘 다 '+15% / -10% / 5거래일' 규칙(닿자마자 팔기)으로 닮은 종목보다 더 번 몫을 맞히도록 배움.
- 파는 법(2027-01-04 저녁에 고르는 것부터): 다음 거래일 시가에 사서 +15%에 닿으면 바로. 손절은 종가로 확인해 -10% 이하면 다음 날 시가에, 장중에 -12%까지 밀리면 바로.
  5거래일을 채우면 그다음 날 시가에 정리. 추천할 때의 규칙을 함께 적어(ru), 규칙이 바뀌어도 그때 규칙으로 채점.
- 과거(하루 3종목, 비용을 뺀 값): 2018~19년 +1.01%, 2020~23년 +1.27%, 2024~26년 +0.97%, 아홉 해 모두 플러스. 손절로 끝난 것 10·15·20%, 평균 4.3일 보유.
  닿자마자 손절하고 5일째 종가에 정리하던 법(OLD)은 +0.87·+1.10·+0.81%. 같은 종목끼리 +0.17%p(90% 범위 +0.11~+0.23), 아홉 해 모두 나았지만 2024·2026년은 거의 같음(+0.05, +0.03).
  까닭: 장중 -10%에 닿은 날의 절반(51%)은 종가가 그 위로 돌아왔음. 손절로 끝나는 것은 20→16%로 줄지만, 한 번 손절할 때 잃는 폭은 평균 -10.3→-12.0%로 커짐.
  예전 방식(+20% / -10% / 10거래일)과 견주면(닿자마자 손절하던 때) 계좌로 200번 굴렸을 때 전체로는 98%에서 이겼지만, 2024~26년만 보면 63%로 거의 비김.
  장대 양봉을 더 잘 찾는 것은 아니고(닷새 안에 하루 +10%는 둘 다 다섯 번에 한 번쯤), 크게 지는 일이 줄고 빨리 끝나는 것이 이득임.
- 나란히 적기만 하고 화면에는 넣지 않는 것(규칙은 모두 +20% / -10% / 10거래일):
  surge2 2026-12-30까지 화면에 나오던 방식 그대로(호재 50 + 차트 30 + 수급 20).
  surge3 그 방식을 지금 방식과 똑같은 자료와 학습법으로 다시 배운 것(정답 넷마다 한꺼번에 보는 모델 85 + 호재 15). 과거 회당 +1.27%·+1.24%·+1.25%로 surge2(+0.42%·+0.75%·+1.12%)보다 나음.
  surge1 앞서 만든 개선안(호재 50 + 한꺼번에 50), surge0 호재 조건 없이 차트 위주로 고르던 처음 방법.
- 호재만 보고 다음 날 따라 사면 남는 것이 없었음(이미 값에 담김). 그래서 발표 뒤 시장의 반응, 차트, 수급을 함께 봄.
공시는 저녁 6시까지 나오므로 저녁 계산에서 한 번만 고르고 바꾸지 않습니다.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import cells, config, filing, good, news as wire, risk

N, BARS, LOOK = 3, 44, 130
RULE = (.15, .10, 5, .12)                                # 지금 파는 법: 목표, 손절(종가로 확인해 다음 날 시가에), 거래일(채우면 다음 날 시가에), 장중에 바로 파는 폭
OLD = RULE[:3]                                           # 네 번째 값이 없으면 손절에 닿자마자 팔고 마지막 날 종가에 정리. 2027-01-02까지의 파는 법이라 같은 추천을 이것으로도 채점해 둠(record의 o)
PREV = (.20, .10, 10)                                    # 2026-12-30까지 고른 것(규칙을 따로 적지 않음)과 나란히 적기만 하는 옛 방식들
SIDE = ("surge0", "surge1", "surge2", "surge3")          # 나란히 적기만 하는 방식
OPEN = "18:30"                                           # 이 시각부터 그날 공시가 다 나온 것으로 봄
HURT = 3                                                 # 이 날수(달력) 안에 나온 큰 악재 공시. 앱의 소식이 보여 주는 기간과 같음


def rule(x: dict) -> tuple:
    """추천 한 줄(또는 화면용 묶음)의 파는 법: (목표, 손절, 거래일) 또는 (목표, 손절, 거래일, 장중에 바로 파는 폭)."""
    return tuple(x.get("ru") or PREV)


def last_day(buy: str, ru) -> tuple[str, str]:
    """산 날(buy)과 파는 법 → 목표와 손절에 닿지 않았을 때 파는 날과 때."""
    return (till(buy, ru[2] + 1), "아침 시가") if len(ru) > 3 else (till(buy, ru[2]), "종가")


def till(buy: str, n: int) -> str:
    """산 날(buy)을 하루째로 세어 n일째 되는 거래일."""
    for _ in range(n - 1):
        buy = next_open(buy)
    return buy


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
    v = cells.load("surge")
    day = str(wide.dates[-1])[:10]
    close = wide.px["Close"].iloc[-LOOK:]
    f = filed[filed.d < next_open(day).replace("-", "")]          # 쉬는 날 나온 공시까지, 다음 거래일 것은 뺌
    days = [str(d)[:10].replace("-", "") for d in close.index]
    void = filing.undone(f, days[-good.SPAN])                     # 맺은 지 한 달이 안 돼 해지된 계약은 호재로 세지 않음
    H, gate, said = good.features(f, days, list(close.columns), close.to_numpy(float), void)
    W = W.join(H)
    lost = lambda m: [c for x in m["models"].values() for c in x["cols"] if c[:2] not in ("t_", "g_") and c not in W]
    if lost(v):
        raise RuntimeError(f"변수 없음: {lost(v)[:3]}")
    side = {}
    for k in SIDE:                                            # 견주려고 적기만 하는 방식. 문제가 있어도 추천은 그대로
        try:
            m = cells.load(k)
            if lost(m):
                raise RuntimeError(lost(m)[0])
            side[k] = m
        except Exception as e:
            print(f"  급등 기록용 {k}을(를) 읽지 못했습니다:", type(e).__name__)
    return dict(v=v, side=side, W=W, gate=gate & ~gate.index.isin(list(hurt(f, day))), said=said)


def blend(v: dict, X: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.Series]:
    """(칸 번호 표, 갈래마다 그날 순위, 갈래 비중대로 더한 점수)."""
    E = cells.encode(X, v["edges"])
    part = {k: cells.score(dict(models={n: v["models"][n] for n in p["use"]}), E)[0].rank(pct=True) for k, p in v["parts"].items()}
    return E, part, sum(p["w"] * part[k] for k, p in v["parts"].items())


def group_of(c: str) -> str | None:
    """변수 이름 → '고른 이유' 막대의 갈래. 시장 전체를 보는 칸은 그날 모든 종목이 같아 뺌(None)."""
    if c[:4] == "t_m_" or c in ("t_dow", "t_long_gap"):
        return None
    return "호재" if c[:2] in ("h_", "q_") or c[:3] == "hn_" or c[:4] == "p_f_" else "수급" if c[:2] in ("s_", "l_") else "차트"      # q_는 공시와 실적


def shares(v: dict, E: pd.DataFrame, part: dict, c: str) -> dict[str, int]:
    """'고른 이유' 막대에 쓸 몫(%). 갈래마다 순위가 가운데보다 얼마나 위인지로 나누고, 여러 갈래를 한꺼번에 보는 모델의 몫은 그 모델이 실제로 본 변수대로 다시 나눔."""
    out = dict.fromkeys(("호재", "차트", "수급"), 0.)
    for k, p in v["parts"].items():
        w = p["w"] * max(float(part[k][c]) - .5, 0.)
        if k in out:
            out[k] += w
            continue
        seen = {}
        for n in p["use"]:
            x = v["models"][n]
            for q, a in zip(x["cols"], np.abs(np.mean([b.predict(E.loc[[c], x["cols"]].to_numpy("float64"), pred_contrib=True)[0, :-1] for b in x["m"]], 0))):
                if g := group_of(q):
                    seen[g] = seen.get(g, 0.) + a
        for g, a in seen.items():
            out[g] += w * a / (sum(seen.values()) or 1.)
    tot = sum(out.values()) or 1.
    return {k: round(100 * x / tot) for k, x in out.items()}


def pick(more: dict, tech, ok: pd.Series, group: pd.DataFrame, out=()) -> tuple[list[dict], dict[str, list[str]]]:
    """(고른 종목마다 c 코드, mix 갈래마다의 몫(%), w 이유, said 호재 공시, 견주려고 적어만 두는 다른 방식의 종목 {surge0: [코드...], ...}).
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
    rows = [dict(c=c, mix=shares(v, E, part, c), w=why.get(c, []), said=[x for x in more["said"].get(c, []) if x[0] in good.NARROW] + [x for x in more["said"].get(c, []) if x[0] not in good.NARROW]) for c in best]
    side = {}
    for k, m in (more.get("side") or {}).items():
        try:
            if m.get("parts"):
                side[k] = list(blend(m, X)[2][can].sort_values(ascending=False).index[:N])
            else:                                             # surge0: 호재 조건 없이
                side[k] = list(cells.score(m, cells.encode(X, m["edges"]))[0][free].sort_values(ascending=False).index[:N])
        except Exception as e:
            print(f"  급등 기록용 {k}을(를) 계산하지 못했습니다:", type(e).__name__)
    return rows, side


def news(rows: list[dict], names: dict[str, str], load=None, n: int = 2) -> None:
    """고른 종목의 호재 공시를 짧은 말과 쉬운 문장으로: nw [[짧은 말, 날짜, 쉬운 문장, 접수번호]...]. 원문을 읽지 못하면 종류와 날짜만."""
    use = {x["c"]: x["said"][:n] for x in rows}
    read = (load or filing.load)([s[2] for v in use.values() for s in v if s[2]], {s[2]: s[3] for v in use.values() for s in v if s[2]}, names)
    for x in rows:
        x["nw"] = [[good.chip(k, read.get(no)), f"{d[:4]}-{d[4:6]}-{d[6:]}", next((e for e in (read.get(no) or {}).get("e") or [] if re.search("[가-힣]", e) and not re.match(r"\d+\. ?\S{1,8}$", e)), ""), no] for k, d, no, _ in use[x["c"]]]


def result(O, H, L, C, j: int, n: int, last: int, ru=PREV, tick=None):
    """n일 시가에 산 뒤 언제 얼마에 팔렸는지: (산 값에 견준 수익, 이유, 날짜 위치). 아직이면 None.

    ru: 파는 법. (목표, 손절, 거래일)이면 손절에 닿자마자 팔고 마지막 날 종가에 정리합니다.
    네 번째 값(장중에 바로 파는 폭)이 있으면 손절은 종가로 확인합니다. 종가가 손절선 이하면 다음 날 시가에 팔고, 장중에 네 번째 값까지 밀리면 바로 팔고, 거래일을 채우면 다음 날 시가에 정리합니다.
    tick: 값을 호가 단위에 맞추는 함수(실전 채점과 화면). 파는 날 거래가 멈춰 있으면 다시 열린 첫 시가에 팝니다."""
    done, _ = follow(O, H, L, C, j, n, last, ru, tick)
    return done


def due(O, H, L, C, j: int, n: int, last: int, ru=PREV, tick=None) -> str:
    """last일 장이 끝났을 때 다음 날 시가에 팔기로 정해졌는지: "손절"(종가가 손절선 이하), "기간"(거래일을 채움), 아니면 빈 글."""
    done, next_ = follow(O, H, L, C, j, n, last, ru, tick)
    return "" if done else next_


def follow(O, H, L, C, j: int, n: int, last: int, ru, tick):
    """(판 결과 또는 None, 다음 날 시가에 팔 까닭)."""
    e, (up, down, hold), hard = O[n, j], ru[:3], ru[3] if len(ru) > 3 else None
    if tick:
        up, down = tick(e * (1 + up)) / e - 1, 1 - tick(e * (1 - down)) / e
        hard = hard and 1 - tick(e * (1 - hard)) / e
    cut, out = down if hard is None else hard, ""           # 장중에 닿으면 바로 파는 폭, 다음 시가에 팔 까닭
    for d in range(n, last + 1):
        o, h, l, c = (x[d, j] for x in (O, H, L, C))
        if not np.isfinite(o):
            out = out or ("기간" if hard is not None and d >= n + hold - 1 else "")
            continue
        if out:
            return (o / e - 1, out, d), ""
        if d > n and (o >= e * (1 + up) or o <= e * (1 - cut)):
            return (o / e - 1, "목표" if o > e else "손절", d), ""
        if d > n + hold - 1:
            return (o / e - 1, "기간", d), ""
        if l <= e * (1 - cut):
            return (-cut, "손절", d), ""
        if h >= e * (1 + up):
            return (up, "목표", d), ""
        if hard is None and d == n + hold - 1:
            return (c / e - 1, "기간", d), ""
        if hard is not None:
            out = "손절" if c <= e * (1 - down) else "기간" if d == n + hold - 1 else ""
    return None, out


def view(rows: list[dict], m, seen: dict | None = None, final: bool = True) -> dict | None:
    """기록(record의 k="surge" 줄, 하루치)을 화면용으로: 최근 두 달 봉과, 산 뒤라면 실제 시가·지금 상태까지. seen: 이어서 고른 종목(record.again).
    final: 장이 끝난 뒤의 시세인지. 장중에는 지금 가격이 종가가 아니므로 '다음 날 아침에 팔기'(go)를 정하지 않습니다."""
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
                done = result(O, H, L, C, j, n, len(dates) - 1, rule(x), risk.to_tick)
                if why := final and due(O, H, L, C, j, n, len(dates) - 1, rule(x), risk.to_tick):
                    z["go"] = why
                z |= dict(b=int(round(O[n, j])), st=done[1] if done else "보유", ret=round(float((done[0] if done else C[-1, j] / O[n, j] - 1)), 4) if done or np.isfinite(C[-1, j]) else None)
        out.append(z)
    return dict(day=day, buy=dates[n] if n is not None else next_open(day), ru=list(rule(rows[0])), rows=out)
