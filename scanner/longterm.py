"""장기 보유(3~5개월) 칸: 매달 마지막 거래일에 8종목과 ETF 1~2개를 고르고 비중을 나눕니다.

고르는 방법(2018~2023년으로 정하고 2024~2026년으로 확인):
- 시가총액 1조 원 이상, 주가 2천 원 이상, 최근 1년 영업흑자, 부채비율 200% 미만, 하루 거래대금 20억 원 이상
- 6개월 상승률(최근 한 달 제외), 덜 흔들림(60일 변동), 우량(영업이익률 높고 부채 적음) 세 순위의 평균이 높은 8종목
- 이미 들고 있는 종목은 20위 안이면 그대로 둠(사고팔기를 줄임)
- ETF 1: 코스피200이 200일선 위면 KODEX 200, 아래면 KODEX 국고채3년(20%)
- ETF 2: TIGER 미국나스닥100이 200일선 위일 때만 10%. 아래면 넣지 않음
공시·실적 성장 같은 재료를 더하면 두 기간 모두 성적이 나빠져 넣지 않았습니다.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta

import pandas as pd
import requests

from . import config
from .data import CACHE

FILE = CACHE / "marks" / "long.json"
N, BUF, ETF1, ETF2 = 8, 20, .2, .1
ETFS = {"069500": "KODEX 200", "114260": "KODEX 국고채3년", "133690": "TIGER 미국나스닥100"}
RESULT = dict(dev=dict(cagr=4.4, mdd=-24.5, k200=3.8, k200mdd=-34), seal=dict(cagr=28.0, mdd=-25.1, k200=34.3, k200mdd=-41))  # 해마다 %, 최대 낙폭 %(월말 기준). 비용 포함, 종목 배당 제외


def etf_close(code: str) -> pd.Series | None:
    """ETF 일봉 종가(배당 반영 전). 받지 못하면 None."""
    for k in range(3):
        try:
            x = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS", params=dict(range="2y", interval="1d"),
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json()["chart"]["result"][0]
            s = pd.Series(x["indicators"]["quote"][0]["close"], index=pd.to_datetime(x["timestamp"], unit="s")).dropna()
            return s if len(s) > 220 else None
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
            time.sleep(3)
    return None


def month_end(day: str) -> bool:
    """그달의 마지막 거래일인지."""
    d = date.fromisoformat(day) + timedelta(1)
    while d.weekday() > 4 or d.isoformat() in config.HOLIDAYS:
        d += timedelta(1)
    return d.month != date.fromisoformat(day).month


def next_end(day: str) -> str:
    """다음에 다시 고르는 날: 오늘이 그달 마지막 거래일이면 다음 달 마지막 거래일, 아니면 이번 달 마지막 거래일."""
    d = date.fromisoformat(day)
    if month_end(day):
        d = (d.replace(day=28) + timedelta(10)).replace(day=1)
    while not (d.weekday() < 5 and d.isoformat() not in config.HOLIDAYS and month_end(d.isoformat())):
        d += timedelta(1)
    return d.isoformat()


def pick(m, fin: dict, held: list[str] = ()) -> list[str]:
    """종목 8개를 순서대로."""
    C = m.px["Close"].astype(float)
    C = C.where(C > 0)
    r = C.ffill().pct_change(fill_method=None).where(C.notna())
    r = r.where(~((r.abs() > .305) & C.shift().notna()), 0)        # 액면분할 같은 날은 0
    ap = (1 + r.fillna(0)).cumprod()
    if len(ap) < 130:
        return []
    mom = ap.iloc[-22] / ap.iloc[-127] - 1
    vol = r.iloc[-60:].std()
    amt = m.px["Amount"].iloc[-20:].mean()
    day = m.dates[-1]
    row = {c: [x for x in v if x[0] <= day][-1] for c, v in fin.items() if any(x[0] <= day for x in v)}
    op = pd.Series({c: x[1] for c, x in row.items()}, dtype=float)
    rev = pd.Series({c: x[2] for c, x in row.items()}, dtype=float)
    debt = pd.Series({c: x[3] for c, x in row.items()}, dtype=float)
    info = m.info
    ok = (info.Marcap >= 1e12) & (C.iloc[-1] >= 2000) & (amt >= 2e9) & ~info.Halted.astype(bool)
    ok &= op.reindex(info.index) > 0
    ok &= debt.reindex(info.index) < 200
    ok = ok.fillna(False)
    u = ok[ok].index
    if len(u) < N:
        return []
    rk = lambda s: s.reindex(u).rank(pct=True)
    qual = pd.concat([rk(op / rev), rk(-debt)], axis=1).mean(axis=1)
    sc = pd.concat([rk(mom), rk(-vol), qual], axis=1).mean(axis=1).dropna().sort_values(ascending=False)
    rank = {c: q for q, c in enumerate(sc.index)}
    keep = [c for c in held if rank.get(c, 999) < BUF][:N]
    return keep + [c for c in sc.index if c not in keep][:N - len(keep)]


def above(s: pd.Series | None) -> bool | None:
    return None if s is None else bool(s.iloc[-1] > s.iloc[-200:].mean())


def build(m, fin: dict, old: dict | None = None) -> dict | None:
    """새 포트폴리오. ETF 시세를 못 받으면 지난번 ETF 판단을 그대로 씁니다."""
    held = [x[0] for x in (old or {}).get("stocks", [])]
    codes = pick(m, fin, held)
    if not codes:
        return None
    s = {c: etf_close(c) for c in ETFS}
    up, nq = above(s["069500"]), above(s["133690"])
    if up is None:
        up = (old or {}).get("up", True)
    if nq is None:
        nq = (old or {}).get("nq", False)
    w2 = ETF2 if nq else 0
    ws, w1 = (1 - ETF1) * (1 - w2) / len(codes), ETF1 * (1 - w2)
    e1 = "069500" if up else "114260"
    etfs = [[e1, ETFS[e1], round(w1, 4), "코스피200이 200일선 위" if up else "코스피200이 200일선 아래라 채권으로"]]
    if nq:
        etfs.append(["133690", ETFS["133690"], round(w2, 4), "나스닥100이 200일선 위"])
    for e in etfs:
        if s.get(e[0]) is not None:
            e.append(round(float(s[e[0]].iloc[-1])))
    c = m.px["Close"].ffill().iloc[-1]
    return dict(day=m.dates[-1], month=m.dates[-1][:7], up=up, nq=nq, etfs=etfs,
                stocks=[[x, m.info.Name[x], round(ws, 4), int(c[x]), x in held] for x in codes],
                out=[[x, m.info.Name.get(x, x)] for x in held if x not in codes])


def read() -> dict | None:
    if not FILE.exists():
        return None
    old = json.loads(FILE.read_text(encoding="utf-8"))
    return dict(old, new=False, next=next_end(old["day"]), res=RESULT)


def message(p: dict, site: str = "") -> str:
    """새로 고른 장기 보유 칸을 텔레그램으로."""
    import html
    esc = html.escape
    first = not any(x[4] for x in p["stocks"]) and not p.get("out")
    out = [f"🏛️ <b>KOSCAN 장기 보유 칸{'' if first else '이 바뀌었습니다'}</b>", f"📅 {p['day']} 종가 기준 · 다음 교체 {p['next'][5:].replace('-', '/')} 장 마감 뒤", "", "📌 <b>종목 8개</b>"]
    out += [f"{'▫️' if x[4] else '🆕'} <b>{esc(x[1])}</b>  {x[2] * 100:.1f}%" for x in p["stocks"]]
    out += ["", "🧺 <b>ETF</b>", *[f"▫️ <b>{esc(e[1])}</b>  {e[2] * 100:.1f}% ({esc(e[3])})" for e in p["etfs"]]]
    if p.get("out"):
        out += ["", "👋 <b>이번에 뺀 종목</b>", "▫️ " + ", ".join(esc(x[1]) for x in p["out"])]
    out += ["", "💡 비중대로 나눠 사고, 다음 달에는 바뀐 것만 사고팝니다.", "⚠️ 과거 검증에서 코스피200 ETF를 늘 이기지는 못했습니다. 대신 덜 빠졌습니다."]
    if site:
        out += ["", f'📱 <a href="{esc(site)}">앱에서 자세히 보기</a>']
    return "\n".join(out)


def update(m, fin: dict, log=print) -> dict | None:
    """그달 마지막 거래일 밤(또는 처음 쓸 때)에만 새로 고르고, 그 밖에는 보관한 것을 씁니다. 돌려준 dict에 new=True면 이번에 바뀐 것."""
    old = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else None
    day = m.dates[-1]
    want = day[:7] if month_end(day) else (date.fromisoformat(day).replace(day=1) - timedelta(1)).isoformat()[:7]      # 이번에 들고 있어야 할 묶음을 정한 달
    due = old is None or old["month"] < want or (month_end(day) and old["day"] < day)
    if not due:
        return dict(old, new=False, next=next_end(old["day"]), res=RESULT)
    got = build(m, fin, old)
    if got is None:
        log("  장기 보유 칸을 새로 고르지 못해 지난번 것을 씁니다.")
        return dict(old, new=False, next=next_end(old["day"]), res=RESULT) if old else None
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    log(f"  장기 보유 칸을 새로 골랐습니다: {', '.join(x[1] for x in got['stocks'])}")
    return dict(got, new=True, next=next_end(got["day"]), res=RESULT)
