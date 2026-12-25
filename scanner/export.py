"""스캔 결과를 휴대폰 화면(site/)이 읽는 파일로 저장."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, config, finance, lead, model, night, odds, risk, surge
from .data import ROOT, Market
from .model import CAL, KINDS, PARTS, SCORED
from .strategies import allowed, close_type, exclusions, features, market_return, overheated, plans, universe

SITE = ROOT / "site"
KST = timezone(timedelta(hours=9))


def _n(x, d=4):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


ST60 = pd.Series(dtype=float)


def strong60(m: Market, near, days: int = 60) -> pd.Series:
    """최근 60거래일 중 강한 무리(주도 테마와 같은 기준)에 든 날의 비율. 장기 칸이 씁니다."""
    global ST60
    c, n = CAL["lead"], len(m.dates)
    st = pd.Series(0.0, index=m.info.index)
    for d in range(max(0, n - days), n):
        g = near.at(d)[0]
        st[st.index.isin(g.index[(g.p_rank20 > c["rank20"]) & (g.p_rank5 > c["rank5"])])] += 1
    ST60 = st / days
    return ST60


SEEN = None                                                  # 마지막 계산에 쓴 (시세, 특징, 무리). why_at이 씁니다


def why_at(day: str, code: str, kind: str) -> dict | None:
    """지난 추천을 고른 이유를 그날까지의 자료로 다시 계산. w: 모델이 본 점과 기대 수익 기여(%p), g: 함께 움직이는 무리의 한 달 강도(위에서 몇 %)."""
    m, tech, near = SEEN or (None, None, None)
    if m is None or day not in m.dates or code not in m.px["Close"].columns:
        return None
    i = list(m.dates).index(day)
    if i < config.MIN_HISTORY:
        return None
    group = near.at(i)[0]
    w = model.reasons(tech, [code], "swing" if kind == "lead" else kind, i, group=group).get(code) or []
    return dict(w=w, g=_n(1 - group.p_rank20[code], 3) if code in group.index else None)


def improved(earn: dict, fin: dict, dates) -> set[str]:
    """최근 5거래일 안에 잠정실적을 냈고, 가장 최근 분기 영업이익이 1년 전 같은 분기보다 늘어난 종목.
    1년 합계가 바로 앞 분기보다 늘었으면 이번 분기가 1년 전 같은 분기보다 많다는 뜻입니다."""
    since, out = dates[-5] if len(dates) >= 5 else dates[0], set()
    for c, d in earn.items():
        rows = [x for x in fin.get(c) or [] if x[0] <= dates[-1]]
        if d >= since and len(rows) >= 2 and rows[-1][1] is not None and rows[-2][1] is not None and rows[-1][1] > rows[-2][1]:
            out.add(c)
    return out


def scan(m: Market, mode: str = "close", warnings: dict[str, str] | None = None, partial: bool | None = None, fin: dict | None = None, earn: dict | None = None, more: dict | None = None, past: dict | None = None, nite: dict | None = None, npast: dict | None = None, odd: dict | None = None, up20: dict | None = None) -> dict:
    """마지막 날 기준으로 전 종목 확률과 추천을 계산하고, 같은 방식으로 과거를 검증.
    more: 주도 테마 새 순서에 쓸 자료(lead.prepare). 없으면 예전 순서. past: 새 순서로 고른 지난 종목들. nite·npast: 오버나잇도 같음(night.prepare). odd: 스윙이 유리한 날인지 볼 자료(odds.prepare). up20: 급등 후보(surge.prepare)."""
    warnings = warnings or {}
    f = features(m)
    pl, ok, ex, hot = plans(m, f), allowed(m, f), exclusions(m, f), overheated(m, f)
    partial = mode == "live" if partial is None else partial
    tech = model.features(m)
    near = model.Peers(m, tech, universe(m, f))
    global SEEN
    SEEN = m, tech, near
    group, mates = near.at(-1)
    if mode != "live":
        strong60(m, near)
    up = improved(earn or {}, fin or {}, m.dates)
    table = {k: model.score(tech, ok[k].iloc[-1], k, -1, group, up if k == "swing" else ()) for k in PARTS}
    loss = finance.losses(fin or {}, m.dates[-1])
    table["lead"], lead0 = model.leaders(table["swing"], group, loss), []
    if more:                                                  # 예전 순서로 골랐을 종목도 남겨 나중에 견줌
        t = table["swing"]
        t = model.leaders(t[~t.index.isin(list(warnings))], group, loss)
        lead0 = list(t.index[t.gate])
        table["lead"], grid = lead.order(more, tech, ok["swing"].iloc[-1], group, loss, warnings)
    night0 = []
    if nite:                                                  # 오버나잇도 예전 순서로 골랐을 종목을 남김
        t = table["overnight"]
        t = model.daily(t.drop(index=[x for x in warnings if x in t.index]), "overnight", loss)
        night0 = list(t.index[t.gate])
        table["overnight"], ngrid = night.order(nite, tech, ok["overnight"].iloc[-1], group, warnings)
    exp = finance.expect(fin or {}, m.info.Marcap, f["amt20"].iloc[-1], m.dates[-1])
    for k in ("swing", "overnight"):                          # 투자경고 등은 먼저 빼고 그날의 추천을 정함
        if k in table:
            table[k] = model.daily(table[k].drop(index=[x for x in warnings if x in table[k].index]), k, loss)
    luck, swing0 = None, []
    if odd:                                                   # 유리함이 낮은 날은 스윙을 쉼. 쉬지 않았다면 골랐을 종목은 남겨 나중에 견줌
        luck = odds.today(odd, tech, ok["swing"].iloc[-1], group, str(m.dates[-1])[:10], loss)
        if luck["low"]:
            t = table["swing"]
            swing0 = list(t.index[t.gate])
            t["gate"], t["spare"] = False, 0
    names, i, strong, mret = list(ex), -1, close_type(tech), market_return(tech)
    c = m.px["Close"].ffill().iloc[i].copy()
    last = {k: f[k].iloc[i] for k in ("ret1", "ret5", "ret20", "atr", "amt_ratio", "amt20", "sector")}
    amt = m.px["Amount"].iloc[i] * m.part                     # 화면에는 실제로 거래된 만큼만
    industries = sorted(set(m.info.Industry) - {""})
    ind_id = {n: j for j, n in enumerate(industries)}

    stocks, detail, picks = [], {}, {}
    for code, info in m.info.iterrows():
        if not np.isfinite(c[code]):              # 오래 거래정지된 종목도 목록에는 남김
            if not np.isfinite(info.Close):
                continue
            c[code] = info.Close
        why = [j for j, n in enumerate(names) if bool(ex[n].iloc[i][code])]
        warn = warnings.get(code, "")
        s = [_n(table[k].prob.get(code, np.nan) * 100, 1) if k in table else None for k in SCORED]
        stocks.append([code, info.Name, "P" if info.Market == "KOSPI" else "Q", int(c[code]), _n(last["ret1"][code]),
                       _n(last["ret5"][code]), _n(last["ret20"][code]), _n(last["atr"][code]),
                       _n(amt[code] / 1e8, 1), _n(last["amt_ratio"][code], 2), _n(info.Marcap / 1e8, 0),
                       ind_id.get(info.Industry, -1), s, why, int(bool(hot.iloc[i][code])), warn])
        if not why:
            d = {}
            for k in PARTS:
                e, st, t = (pl[k][x].iloc[i][code] for x in ("entry", "stop", "target"))
                if np.isfinite(e + st + t):
                    d[k] = dict(p=[risk.to_tick(e) if k == "swing" else int(c[code]), risk.to_tick(st), risk.to_tick(t)], why=[])
                    if k == "swing":
                        d[k]["close"] = int(bool(strong.get(code, False)))      # 1 종가형, 0 아침 지정가형
            if code in mates:                                  # 함께 움직이는 종목과 그 무리의 강도(위에서 몇 %)
                d["mates"] = dict(c=mates[code], r5=_n(1 - group.p_rank5[code], 3), r20=_n(1 - group.p_rank20[code], 3))
            if code in table["lead"].index and "swing" in d:
                d["lead"] = dict(d["swing"], pr=_n(table["lead"].prob[code] * 100, 1))
            if x := finance.at((fin or {}).get(code), m.dates[i]):
                d["fin"] = x                                  # [접수일, 1년 영업이익(억), 1년 매출(억), 부채비율(%)]
            detail[code] = d
    gate, spare = {}, {}
    for k in KINDS:
        t = table[k].drop(index=[x for x in warnings if x in table[k].index]) if k in table else pd.DataFrame(columns=["gate"])
        picks[k] = [x for x in t.index if k in detail.get(x, {})][:config.RESERVE_N]
        gate[k] = [x for x in picks[k] if t.gate[x]]          # 오늘의 추천
        if k == "swing" and "spare" in t:
            spare[k] = sorted((x for x in picks[k] if t.spare[x] > 0), key=lambda x: t.spare[x])      # 예비 후보(3·4등)
        said = {} if k not in table else lead.reasons(more, grid, tech, picks[k], group) if k == "lead" and more else night.reasons(nite, ngrid, picks[k]) if k == "overnight" and nite else model.reasons(tech, picks[k], "swing" if k == "lead" else k, group=group)
        for code, why in said.items():
            detail[code][k]["why"] = why
        for w in warnings:
            detail.get(w, {}).pop(k, None)

    show = dict.fromkeys(x for k in KINDS for x in [*gate[k][:3], *picks[k][:2]])
    mini = {x: [int(v) for v in m.px["Close"][x].dropna().iloc[-60:]] for x in show}      # 홈 화면 추천 카드의 작은 차트
    r = last["ret1"]
    live = m.px["Close"].iloc[i].notna()
    sec = pd.DataFrame({"i": m.info.Industry, "r": r, "a": amt})[live & m.info.Industry.ne("") & (last["amt20"] > 1e9)]
    g = sec.groupby("i").agg(r=("r", "mean"), n=("r", "count"), a=("a", "sum"))
    g = g[(g.n >= 4) & (g.a > 3e10)].sort_values("r", ascending=False)
    return dict(
        asof=m.dates[i], mode=mode, generated=datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
        cfg=dict(fee=config.FEE, tax=config.TAX, slip=config.SLIPPAGE, hold=config.SWING_HOLD, steps=list(config.SWING_STEPS), zone=config.SWING_ZONE, size=config.SWING_SIZE, pick=config.PICK_N, lead=CAL["lead"]["pick"], lead2=int(bool(more)), off=config.HOLIDAYS, fin=len(fin or {})),
        market=dict(breadth=[_n(x, 3) for x in f["breadth"].iloc[-60:]], up=int((r[live] > 0).sum()), down=int((r[live] < 0).sum()),
                    flat=int((r[live] == 0).sum()), median=_n(r[live].median()), ret=_n(mret), drop=int(mret <= config.MARKET_DROP)),
        sectors=[[n, _n(x.r), int(x.n)] for n, x in g.head(6).iterrows()],
        reasons=names, industries=industries, stocks=stocks, detail=detail, picks=picks, gate=gate, spare=spare, mini=mini, exp={c: [None if v is None else int(v) for v in (_n(x.pv * 100, 0), _n(x.rk * 100, 0))] + [_n(x.gq * 100, 1)] for c, x in exp.iterrows()}, flows={}, by=2 if more else 1, lead0=lead0, nby=2 if nite else 1, night0=night0, luck=luck, swing0=swing0, surge=surge.pick(up20, tech, ok["swing"].iloc[-1], group, warnings) if up20 else {},
        valid={k: CAL["valid"]["lead2" if k == "lead" and more else "night" if k == "overnight" and nite else "swing2" if k == "swing" and odd else k] for k in CAL["valid"] if k not in ("lead2", "night", "swing2")},
        perf=_perf(m, tech, pl, ok, partial, near, fin or {}, past={k: v for k, v, on in (("lead", past, more), ("overnight", npast, nite)) if on and v is not None}, rest=odds.low_days(odd["old"]) if odd else ()))


def _perf(m: Market, tech, pl, ok, partial, near, fin, days: int = 40, past: dict | None = None, rest=()) -> dict:
    """최근 추천의 실제 결과. 모델은 2025년까지만 학습했으므로 2026년 결과는 모두 처음 보는 자료입니다.
    past: {매매: 새 순서로 고른 날짜별 종목}(lead.past, night.past). 있으면 다시 고르지 않고 그대로 채점. rest: 스윙을 쉬었을 날."""
    n = len(m.dates) - (1 if partial else 0)                  # 끝나지 않은 오늘은 성적에서 제외
    out = {}
    for k in KINDS:
        out[k] = dict(n=0, recent=[])
        if k == "day":
            continue
        base = "swing" if k == "lead" else k
        chosen = []
        for i in range(max(config.MIN_HISTORY + 5, n - days), n):
            if k == "swing" and str(m.dates[i])[:10] in rest:
                continue
            if k in (past or {}):
                chosen += [(i, c, 0.) for c in past[k].get(str(m.dates[i])[:10], []) if c in m.px["Close"].columns]
                continue
            g = near.at(i)[0]
            t = model.score(tech, ok[base].iloc[i], base, i, g)
            lost = finance.losses(fin, m.dates[i])
            t = model.leaders(t, g, lost) if k == "lead" else model.daily(t, k, lost)
            chosen += [(i, code, p) for code, p in t.prob[t.gate].items()]
        t = backtest.simulate(m.upto(n), base, chosen, {a: b.iloc[:n] for a, b in pl[base].items()})
        if not len(t):
            continue
        out[k] = {a: _n(b) if isinstance(b, float) else b for a, b in backtest.summary(t).items()}
        out[k]["recent"] = [[x.date, x.code, m.info.Name.get(x.code, x.code), 1, _n(x.ret), x.why] for x in t.tail(25).itertuples()][::-1]
        out[k]["from"], out[k]["to"] = t.date.min(), t.date.max()
    return out


def pack(o, h, l, c, v) -> list:
    """일봉을 작게 묶음: 종가는 앞날과의 차이, 시·고·저는 종가와의 차이, 거래량은 단위를 줄여 적음(앞 세 자리쯤)."""
    c = [None if not np.isfinite(x) else int(round(x)) for x in c]
    unit = 10 ** max(0, int(np.log10(max(1.0, np.nanmedian(v) if np.isfinite(v).any() else 1.0))) - 2)
    out, prev = [unit, [], [], [], [], []], 0
    for q, x in enumerate(c):
        if x is None:
            for a in out[1:]:
                a.append(None)
            continue
        for a, y in zip(out[1:], (o[q] - x, h[q] - x, l[q] - x, x - prev, v[q] / unit)):
            a.append(int(round(y)))
        prev = x
    return out


def charts(m: Market, codes, yearly: dict | None = None, minute: dict | None = None, n: int = 190) -> dict:
    """일봉(d), 연봉(y), 5분봉(m, 한국투자증권을 연결했을 때만). 앞의 20일은 이동평균 계산에만 씁니다."""
    p = {k: m.px[k].iloc[-n:] for k in ("Open", "High", "Low", "Close", "Volume")}
    if m.part < 1:                                            # 화면에는 실제로 거래된 만큼만
        p["Volume"] = p["Volume"].copy()
        p["Volume"].iloc[-1] *= m.part
    d = {c: pack(*(p[k][c].to_numpy(float) for k in p)) for c in codes}
    return dict(v=2, dates=list(m.dates[-n:]), d=d, y=yearly or {}, m=minute or {})


def stamp(site: Path) -> str:
    """GitHub에서 게시할 때 index.html의 지문을 페이지 안(APPV)에 적고 돌려줍니다. 폰에 설치한 앱이 이 값을 version.json과 비교해 새 화면을 받습니다.
    내 PC에서 돌릴 때는 저장소 파일을 바꾸지 않도록 건너뜁니다."""
    f = site / "index.html"
    if not (os.getenv("GITHUB_ACTIONS") and f.exists()):
        return ""
    s = f.read_text(encoding="utf-8")
    base = re.sub(r"const APPV='[^']*'", "const APPV=''", s, count=1)
    if "const APPV=''" not in base:
        return ""
    h = hashlib.sha256(base.encode()).hexdigest()[:12]
    f.write_text(base.replace("const APPV=''", f"const APPV='{h}'", 1), encoding="utf-8")
    return h


def save(result: dict, chart: dict, site: Path = SITE) -> None:
    site.mkdir(exist_ok=True)
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (site / "data.json").write_text(dump(result), encoding="utf-8")
    (site / "charts.json").write_text(dump(chart), encoding="utf-8")
    (site / "version.json").write_text(dump(dict(v=result["asof"] + " " + result["generated"], a=stamp(site))), encoding="utf-8")
