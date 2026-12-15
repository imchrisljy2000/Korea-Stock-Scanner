"""스캔 결과를 휴대폰 화면(site/)이 읽는 파일로 저장."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, config, risk
from .data import ROOT, Market
from .model import KINDS, estimate, reasons
from .strategies import allowed, exclusions, features, overheated, plans

SITE = ROOT / "site"
KST = timezone(timedelta(hours=9))


def _n(x, d=4):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def scan(m: Market, mode: str = "close", warnings: dict[str, str] | None = None, partial: bool | None = None) -> dict:
    """마지막 날 기준으로 전 종목 확률과 추천을 계산하고, 같은 방식으로 과거를 검증."""
    warnings = warnings or {}
    f = features(m)
    pl, ok, ex, hot = plans(m, f), allowed(m, f), exclusions(m, f), overheated(m, f)
    partial = mode == "live" if partial is None else partial
    probs, weights, row = estimate(m, f, ok, partial)
    names, i = list(ex), -1
    pos = {x: j for j, x in enumerate(m.px["Close"].columns)}
    c = m.px["Close"].ffill().iloc[i].copy()
    last = {k: f[k].iloc[i] for k in ("ret1", "ret5", "ret20", "atr", "amt_ratio", "amt20", "sector")}
    amt = m.px["Amount"].iloc[i]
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
        s = [None if why else _n(probs[k].iloc[i][code] * 100, 1) for k in KINDS]
        stocks.append([code, info.Name, "P" if info.Market == "KOSPI" else "Q", int(c[code]), _n(last["ret1"][code]),
                       _n(last["ret5"][code]), _n(last["ret20"][code]), _n(last["atr"][code]),
                       _n(amt[code] / 1e8, 1), _n(last["amt_ratio"][code], 2), _n(info.Marcap / 1e8, 0),
                       ind_id.get(info.Industry, -1), s, why, int(bool(hot.iloc[i][code])), warn])
        if not why:
            d = {}
            for k in KINDS:
                e, st, t = (pl[k][x].iloc[i][code] for x in ("entry", "stop", "target"))
                if not np.isfinite(e + st + t):
                    continue
                p = probs[k].iloc[i][code]
                d[k] = dict(p=[int(c[code]), risk.to_tick(st), risk.to_tick(t)], why=reasons(weights[k], row[pos[code]], p) if np.isfinite(p) else [])
            detail[code] = d
    for k in KINDS:
        s = probs[k].iloc[i].where(ok[k].iloc[i]).drop(labels=[x for x in warnings if x in pos], errors="ignore")
        picks[k] = [x for x in s.dropna().nlargest(config.RESERVE_N).index if k in detail.get(x, {})]

    r = last["ret1"]
    live = m.px["Close"].iloc[i].notna()
    sec = pd.DataFrame({"i": m.info.Industry, "r": r, "a": amt})[live & m.info.Industry.ne("") & (last["amt20"] > 1e9)]
    g = sec.groupby("i").agg(r=("r", "mean"), n=("r", "count"), a=("a", "sum"))
    g = g[(g.n >= 4) & (g.a > 3e10)].sort_values("r", ascending=False)
    return dict(
        asof=m.dates[i], mode=mode, generated=datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
        cfg=dict(fee=config.FEE, tax=config.TAX, slip=config.SLIPPAGE, hold=config.SWING_HOLD, pick=config.PICK_N),
        market=dict(breadth=[_n(x, 3) for x in f["breadth"].iloc[-60:]], up=int((r[live] > 0).sum()), down=int((r[live] < 0).sum()),
                    flat=int((r[live] == 0).sum()), median=_n(r[live].median())),
        sectors=[[n, _n(x.r), int(x.n)] for n, x in g.head(6).iterrows()],
        reasons=names, industries=industries, stocks=stocks, detail=detail, picks=picks, flows={}, perf=_perf(m, probs, pl, ok, partial))


def _perf(m: Market, probs, pl, ok, partial) -> dict:
    if partial:                                             # 끝나지 않은 오늘은 성적 계산에서 제외
        cut = lambda d: {k: v.iloc[:-1] for k, v in d.items()}
        m, probs, ok, pl = m.upto(len(m.dates) - 1), cut(probs), cut(ok), {k: cut(v) for k, v in pl.items()}
    res, trades = backtest.run(m, probs, pl, ok)
    out = {}
    for k, r in res.items():
        t = trades[k]
        if not len(t):
            out[k] = dict(n=0, avg=None, recent=[], **{"from": "", "to": ""})
            continue
        rows = [[x.date, x.code, m.info.Name.get(x.code, x.code), _n(x.score * 100, 1), _n(x.ret), x.why] for x in t.tail(25).itertuples()][::-1]
        out[k] = {a: (_n(b) if isinstance(b, float) else b) for a, b in r.items()} | dict(recent=rows)
        cal = r.get("calib") or []
        out[k]["calib"] = [[_n(a, 3), _n(b, 3)] for a, b in cal]
        out[k]["trust"] = bool(cal) and cal[-1][1] > cal[0][1]        # 확률이 높을수록 실제로도 더 올랐나
        out[k]["from"], out[k]["to"] = t.date.min(), t.date.max()
    return out


def charts(m: Market, codes, n: int = 60) -> dict:
    p = {k: m.px[k].iloc[-n:] for k in ("Open", "High", "Low", "Close", "Volume")}
    out = {}
    for code in codes:
        cols = [p[k][code] for k in p]
        out[code] = [[None if not np.isfinite(v) else int(round(v)) for v in s] for s in cols]
    return dict(dates=list(m.dates[-n:]), bars=out)


def save(result: dict, chart: dict, site: Path = SITE) -> None:
    site.mkdir(exist_ok=True)
    dump = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (site / "data.json").write_text(dump(result), encoding="utf-8")
    (site / "charts.json").write_text(dump(chart), encoding="utf-8")
    (site / "version.json").write_text(dump(dict(v=result["asof"] + " " + result["generated"])), encoding="utf-8")
