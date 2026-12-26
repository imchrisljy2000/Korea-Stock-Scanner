"""미국 종목 추천(스윙, 장기 시험): 날마다 점수와 순위를 내고, 정해진 규칙대로 살 종목·팔 종목과 모의 기록을 만듭니다.

규칙은 lab/us_swing/NOTES.md에 고정한 그대로입니다. 스윙은 2024~2026년 검증에 합격했고, 장기는 불합격이라 모의로만 기록합니다.
결과는 uspick 브랜치에 둡니다: uspick.json(앱 화면), uspick_st.json(종목 창), state.json(모의 계좌), ranks.npz(최근 순위), syms.json(계산할 종목).

    python -m scanner.uspick run <uspick 폴더> <모델 폴더>      모두 계산(저녁)
    python -m scanner.uspick mark <uspick 폴더>                 들고 있는 종목 가격만(아침)
    python -m scanner.uspick due <uspick 폴더>                  지금 계산하거나 알릴 것이 있는지
    python -m scanner.uspick send <uspick 폴더>                 저녁 텔레그램(그날 밤 장이 열릴 때, 하루 한 번)
    python -m scanner.uspick build <사이트 폴더> <data 브랜치 폴더> <공개용 폴더> <uspick 폴더>
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np

KST, NY = timezone(timedelta(hours=9)), ZoneInfo("America/New_York")
FILES = ("uspick.json", "uspick_st.json", "uspick_px.json")
RAW = "https://raw.githubusercontent.com/" + os.getenv("GITHUB_REPOSITORY", "imchrisljy2000/Korea-Stock-Scanner") + "/uspick/"
G7 = "Y20_l Y20_X Y20_L ZM_l ZM_X ZM_L YM_l Z20_l".split()                    # 스윙 나무 8개
H5 = "ZL_l ZL_X ZL_L YL_l YL_X".split()                                      # 장기에 더하는 나무 5개
MIN_AMT, COST = 5e7, .0015
SW = dict(K=10, ex=100, stop=.15, cap=3, cool=20, lim=40)
LG = dict(K=15, ex=100, stop=.25, cap=4, cool=0, lim=30, mn=20, mx=126, rev=20)
BOOK = dict(sw=SW, keep=LG, trend=LG)
KEEP_RANK = 60


# ── 점수 ──
def zr(v):
    """순위 → 정규 점수"""
    n, r = len(v), np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    f = NormalDist().inv_cdf
    return np.array([f((x + .5) / n) for x in r])


def zc(u):
    """0~255 순위 신호 → 정규 점수(빈칸은 0)"""
    f = NormalDist().inv_cdf
    t = np.array([0.] + [f(min(max(x / 255 - .002, .004), .996)) for x in range(1, 256)])
    return t[u]


def scores(X, EX, cols, model, weak: bool) -> dict:
    """하루치 신호표 → {sw, keep, trend: 점수, z: 모델 점수}"""
    from .ustree import predict
    X = np.where(X == 0, 128, X).astype(np.uint8)
    P = {k: zr(predict(model(k), X)) for k in G7 + H5}
    at = {c: q for q, c in enumerate(cols)}
    c = lambda k: zc(np.where(X[:, at[k]] == 128, 0, X[:, at[k]]))
    s = lambda k: zc(EX["S:" + k])
    vol, mom, im, lv = c("1:vol250"), c("1:m12_1"), c("6:i_m12_1"), c("3:lvV20")
    z7, z12 = zr(np.mean([P[k] for k in G7], 0)), zr(np.mean([P[k] for k in G7 + H5], 0))

    def mean(*a):
        a = np.stack([np.where(x == 0, np.nan, x) for x in a])
        return np.nan_to_num(np.where(np.isfinite(a).any(0), np.nansum(a, 0) / np.maximum(np.isfinite(a).sum(0), 1), 0))
    slow = zr(mean(-s("c_iss3"), -s("f_iss"), s("c_ny")) + mean(s("f_gpa"), s("c_fcfa")) + np.maximum(s("f_rdp"), 0) + .25 * (mom + im) + .5 * c("A:a_sum4"))
    tilt = .15 * (mom + im + lv)
    return dict(sw=z7 - .3 * vol + tilt, keep=z12 + .35 * slow - (1.5 if weak else .3) * vol + tilt, trend=z12 + .35 * slow - .3 * vol + tilt, z=z7)


# ── 미국 거래일 ──
def holidays(y: int) -> set:
    nth = lambda m, w, n: date(y, m, 1) + timedelta((w - date(y, m, 1).weekday()) % 7 + 7 * (n - 1))
    last = lambda m, w: (lambda d: d - timedelta((d.weekday() - w) % 7))(date(y + m // 12, m % 12 + 1, 1) - timedelta(1))
    a, b, c = y % 19, y // 100, y % 100                                       # 부활절(성금요일)
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * k) // 451
    e = date(y, (h + k - 7 * m + 114) // 31, (h + k - 7 * m + 114) % 31 + 1)
    obs = lambda d: d - timedelta(1) if d.weekday() == 5 else d + timedelta(1) if d.weekday() == 6 else d
    ny = date(y, 1, 1)
    out = {nth(1, 0, 3), nth(2, 0, 3), e - timedelta(2), last(5, 0), obs(date(y, 6, 19)), obs(date(y, 7, 4)), nth(9, 0, 1), nth(11, 3, 4), obs(date(y, 12, 25))}
    return out | ({ny + timedelta(1)} if ny.weekday() == 6 else {ny} if ny.weekday() < 5 else set())      # 새해가 토요일이면 쉬지 않음


def sessions(d: int, n: int) -> list[date]:
    """d(YYYYMMDD) 다음의 n거래일"""
    x, out = date(d // 10000, d // 100 % 100, d % 100), []
    while len(out) < n:
        x += timedelta(1)
        if x.weekday() < 5 and x not in holidays(x.year):
            out.append(x)
    return out


def opening(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY)


# ── 모의 계좌 ──
class Px:
    """{기호: (일봉 표, 정보)} → 그날 시가·종가·배당"""

    def __init__(s, got: dict, spy):
        s.cal = [int(x) for x in spy.d]
        s.spy = dict(zip(s.cal, spy.a.astype(float)))
        s.b = {k: {int(d): (float(o) if o == o and o > 0 else float(c), float(c)) for d, o, c in zip(v[0].d, v[0].o, v[0].c)} for k, v in got.items()}
        s.div = {k: {int(d): a for d, a in v[1]["div"]} for k, v in got.items()}

    def at(s, k, d):
        return s.b.get(k, {}).get(d)


def empty(day: int) -> dict:
    return dict(cash=1., pos={}, ban={}, nav=[[day, 1., 1.]], tr=[], start=day, k=0, q=None)


def value(a: dict) -> float:
    return a["cash"] + sum(p["n"] * p["l"] for p in a["pos"].values())


def step(a: dict, P: dict, px: Px, d: int) -> None:
    """거래일 하나 나아가기: 시작 가격에 주문(a['q'])을 처리하고 종가로 값을 매김"""
    pos, c, q = a["pos"], COST, a.pop("q", None) or {}
    ld = a["nav"][-1][0]
    for s, p in pos.items():                                                 # 그사이 분할이 있었으면 산 값과 주식 수를 맞춤
        b = px.at(s, ld)
        if b and p["ld"] == ld and abs(b[1] / p["l"] - 1) > .02:
            f = b[1] / p["l"]
            p.update(p=p["p"] * f, n=p["n"] / f, l=b[1])
    a["k"] += 1
    v0 = a["cash"] + sum(p["n"] * ((px.at(s, d) or (p["l"],))[0]) for s, p in pos.items())
    for s, why in q.get("sell", []):
        p = pos.get(s)
        if not p:
            continue
        o = (px.at(s, d) or (p["l"],))[0]
        a["cash"] += p["n"] * o * (1 - c)
        a["tr"].append(dict(s=s, b=p["e"], e=d, p=round(p["p"], 4), o=round(o, 4), r=round((o * (1 - c) + p["dv"]) / (p["p"] * (1 + c)) - 1, 4), w=why, k=a["k"] - p["k"], **({"pre": 1} if p.get("pre") else {})))
        del pos[s]
        if why == 2 and P["cool"]:
            a["ban"][s] = a["k"] + P["cool"]
    n0 = {}
    for p in pos.values():
        n0[p["sec"]] = n0.get(p["sec"], 0) + 1
    for s, sec in q.get("cand", []):
        if len(pos) >= P["K"]:
            break
        b = px.at(s, d)
        if s in pos or not b or n0.get(sec, 0) >= P["cap"] or a["ban"].get(s, 0) > a["k"]:
            continue
        left = P["K"] - len(pos)
        w = min(v0 / P["K"], a["cash"] / (1 + c)) if "rev" not in P else min(a["cash"] / left, a["cash"] / (1 + c), v0 / P["K"] * 2)
        if w <= v0 / P["K"] * (.2 if "rev" not in P else .1):
            continue
        pos[s] = dict(e=d, p=b[0], n=w / b[0], l=b[0], ld=d, sec=sec, dv=0., k=a["k"])
        a["cash"] -= w * (1 + c)
        n0[sec] = n0.get(sec, 0) + 1
    for s, p in pos.items():
        g = px.div.get(s, {}).get(d)
        if g and p["e"] < d:
            a["cash"] += p["n"] * g
            p["dv"] += g
        b = px.at(s, d)
        if b:
            p.update(l=b[1], ld=d)
        if p["l"] / p["p"] - 1 <= -P["stop"]:
            p["f"] = 1
    l0 = a["nav"][-1]                                                        # 배당 때문에 지난 값이 통째로 바뀌므로 비율로 이어 붙임
    a["nav"].append([d, round(value(a), 6), round(l0[2] * px.spy[d] / px.spy[ld], 6) if ld in px.spy else l0[2]])
    a["ban"] = {s: k for s, k in a["ban"].items() if k > a["k"]}


def order(a: dict, P: dict, rank: dict, sec: dict, d: int, seen: set) -> dict:
    """그날 종가 뒤의 순위로 다음 장 주문 만들기. seen: 그날 시세가 있는 종목(자료만 빠진 종목은 팔지 않음)"""
    review = "rev" not in P or a["k"] % P["rev"] == 0
    sell = []
    for s, p in a["pos"].items():
        age, r = a["k"] + 1 - p["k"], rank.get(s)
        why = 2 if p.get("f") else 4 if age >= P.get("mx", 1e9) else 3 if review and age >= P.get("mn", 0) and (r > P["ex"] if r else s in seen) else 0
        if not why and p["ld"] != d and px_gone(p["ld"], d):
            why = 5
        if why:
            sell.append([s, why])
    out = {s for s, _ in sell}
    stay = [s for s in a["pos"] if s not in out]
    L = sorted((r, s) for s, r in rank.items() if r <= P["lim"] and s not in stay and not (s in out and dict(sell)[s] == 2))
    cand = [[s, sec.get(s, -1)] for _, s in L if a["ban"].get(s, 0) <= a["k"] + 1]
    n0, buy = {}, []
    for s in stay:
        n0[a["pos"][s]["sec"]] = n0.get(a["pos"][s]["sec"], 0) + 1
    for s, x in cand:
        if len(stay) + len(buy) >= P["K"]:
            break
        if n0.get(x, 0) < P["cap"]:
            buy.append(s)
            n0[x] = n0.get(x, 0) + 1
    back = {s for s in buy if s in out}                                      # 팔고 바로 다시 사게 되는 것은 그냥 들고 감
    return dict(d=d, sell=[x for x in sell if x[0] not in back], buy=[s for s in buy if s not in back], cand=[x for x in cand if x[0] not in back], rv=int(review and "rev" in P))


def px_gone(ld: int, d: int) -> bool:
    return (date(d // 10000, d // 100 % 100, d % 100) - date(ld // 10000, ld // 100 % 100, ld % 100)).days > 9


def advance(st: dict, px: Px) -> int:
    """마지막으로 처리한 날 뒤의 거래일을 차례로 처리"""
    n = 0
    for d in px.cal:
        if d > st["done"]:
            for k, P in BOOK.items():
                step(st[k], P, px, d)
            st["done"] = d
            n += 1
    return n


# ── 화면 자료 ──
r1 = lambda x, n=1: round(float(x), n) + 0.
iso = lambda d: f"{d // 10000}-{d // 100 % 100:02d}-{d % 100:02d}"


def reasons(i: int, S: dict) -> list:
    """고른 이유: 모델 순위와, 점수에 들어가는 성질 가운데 절반 안에 드는 것 [이름, 값, 0~100]"""
    n = len(S["zrk"])
    out = [["앞으로 한 달 점수", f"{n:,}종목 중 {S['zrk'][i]:,}위", r1(100 - S["zrk"][i] / n * 100)]]
    L = [("1년 동안 흔들림이 작음", S["vol"][i] / 255), ("지난 1년 오름폭이 큼", 1 - S["mom"][i] / 255), ("같은 업종이 많이 오름", 1 - S["im"][i] / 255), ("공매도가 아닌 장외 거래가 많음", 1 - S["lv"][i] / 255)]
    raw = (S["vol"][i], S["mom"][i], S["im"][i], S["lv"][i])
    for (nm, p), u in sorted(zip(L, raw), key=lambda z: z[0][1]):
        if u and p <= .5:
            out.append([nm, f"상위 {max(1, round(p * 100))}%", r1(100 - p * 100)])
    return out[:4]


def chips(i: int, S: dict, hi: float) -> list:
    out = []
    if S["vol"][i] and S["vol"][i] <= 51:
        out.append(["흔들림 작음", "g"])
    if S["age"][i] and S["agev"][i] <= 5:
        out.append(["최근 실적 발표", "b"])
    if S["mom"][i] >= 217:
        out.append([f"1년 오름폭 상위 {max(1, round(100 - S['mom'][i] / 2.55))}%", "b"])
    if hi >= .9:
        out.append([f"1년 최고가의 {hi * 100:.0f}%", "b"])
    return out[:2]


def screen(st: dict, nm: dict, now: datetime) -> dict:
    """state → uspick.json. 가격만 새로 매긴 아침에도 같은 함수로 만듦"""
    J = st["see"]                                                            # 마지막 계산 때의 순위·이유
    nx = sessions(st["done"], 1)[0]
    A = st["sw"]
    fresh = A.get("q") is not None                                           # 다음 장 주문이 나와 있음
    card = lambda s, rk=None: dict(s=s, n=nm.get(s, s), g=J["ind"].get(s, ""), r=(J["rk"] if rk is None else rk).get(s), **({"p": J["pr"].get(s)} if rk is None else {}))
    px = st["px"]

    def row(a, s, rk=None):
        p, x = a["pos"][s], px.get(s) or [None, None]
        return card(s, rk) | dict(b=iso(p["e"]), bp=r1(p["p"], 2), c=r1(p["l"], 2), v=r1((p["l"] / p["p"] - 1) * 100), ch=x[1], **({"f": 1} if p.get("f") else {}))
    q = A.get("q") or {}
    out = {x[0]: x[1] for x in q.get("sell", [])}
    buys = [card(s) | dict(c=px[s][0], ch=px[s][1], k=J["chip"].get(s, []), sl=r1(px[s][0] * .85, 2)) for s in q.get("buy", []) if s in px]
    hold = sorted((row(A, s) for s in A["pos"] if s not in out), key=lambda z: z["r"] or 999)
    sold = [dict(s=t["s"], n=nm.get(t["s"], t["s"]), b=iso(t["b"]), e=iso(t["e"]), v=r1(t["r"] * 100), w=t["w"]) for t in A["tr"][-8:][::-1]]

    def rec(a):
        real = [t for t in a["tr"] if not t.get("pre")]
        return dict(start=iso(a["start"]), nav=[[iso(d), r1((v / a["nav"][0][1] - 1) * 100, 2), r1((s / a["nav"][0][2] - 1) * 100, 2)] for d, v, s in thin(a["nav"])], n=len(real), win=sum(t["r"] > 0 for t in real))

    def long(b):
        a, rk = st[b], (J.get("rl") or {}).get(b, {})
        q = a.get("q") or {}
        o = {x[0]: x[1] for x in q.get("sell", [])}
        f = lambda s: row(a, s, rk)
        left = LG["rev"] - a["k"] % LG["rev"]
        w = {}
        for s, p in a["pos"].items():
            w[J["ind"].get(s, "그 밖")] = w.get(J["ind"].get(s, "그 밖"), 0) + p["n"] * p["l"]
        return dict(hold=sorted((f(s) for s in a["pos"] if s not in o), key=lambda z: -z["v"]), out=[f(s) | dict(w=o[s]) for s in o if s in a["pos"]], new=[card(s, rk) for s in q.get("buy", [])], rv=q.get("rv", 0), left=left, rec=rec(a), cash=r1(a["cash"] / value(a) * 100), mix=sorted(([k, r1(v / value(a) * 100)] for k, v in w.items()), key=lambda z: -z[1]))
    keep, trend = long("keep"), long("trend")
    far = sessions(st["done"], max(1, keep["left"] + 1))
    return dict(v=1, d=iso(st["done"]), sig=iso(J["d"]), at=now.astimezone(KST).strftime("%Y-%m-%d %H:%M"), nx=dict(d=nx.isoformat(), t=opening(nx).astimezone(KST).strftime("%Y-%m-%d %H:%M")), n=J["n"], ix=st["ix"], fresh=int(fresh), weak=J["weak"],
                sw=dict(buy=buys, sell=[row(A, s) | dict(w=w) for s, w in q.get("sell", []) if s in A["pos"]], hold=hold, sold=sold, rec=rec(A)), lg=dict(rv=(nx if keep["rv"] else far[-1]).isoformat(), keep=keep, trend=trend))


def thin(nav: list, n: int = 160) -> list:
    if len(nav) <= n:
        return nav
    i = sorted({0, len(nav) - 1, *np.linspace(0, len(nav) - 1, n).astype(int).tolist()})
    return [nav[k] for k in i]


def details(D, st: dict, rk: dict, S: dict, names: dict) -> dict:
    """종목 창 자료: 최근 60일 일봉·20일 평균·순위 흐름·고른 이유"""
    at, out = {s: j for j, s in enumerate(D.tick)}, {}
    want = {s for k in BOOK for s in st[k]["pos"]} | {s for k in BOOK for s in (st[k].get("q") or {}).get("buy", [])} | {t["s"] for t in st["sw"]["tr"][-8:]}
    f = lambda a: [None if not np.isfinite(x) else r1(x, 2) for x in a]
    m = __import__("pandas").DataFrame(D.C).rolling(20, min_periods=15).mean().to_numpy()[-60:]
    for s in sorted(want):
        j = at.get(s)
        if j is None:
            continue
        i = S["i"].get(s)
        h = np.nanmax(D.H[-250:, j])
        out[s] = dict(n=names.get(s, s), g=st["see"]["ind"].get(s, ""), o=f(D.O[-60:, j]), h=f(D.H[-60:, j]), l=f(D.L[-60:, j]), c=f(D.C[-60:, j]), m=f(m[:, j]), hi=r1(h, 2), r=rk.get(s, []), **({"y": reasons(i, S)} if i is not None else {}))
    return dict(d=[iso(int(x)) for x in D.cal[-60:]], s=out)


def prices(tick, c, p, rk: dict, nm: dict, day: int, split: dict | None = None) -> dict:
    """전 종목 [종가, 하루 등락, 스윙 순위(순위를 매기지 않은 종목은 0)]와 이름, 1년 안의 주식 분할(매매일지·관심 종목·보유 알림용)"""
    q = {str(s): [r1(a, 2), r1((a / b - 1) * 100) if np.isfinite(b) and b else None, rk.get(str(s), 0)] for s, a, b in zip(tick, c, p) if np.isfinite(a)}
    sp = {s: [[iso(d), round(a / b, 6)] for d, a, b in v if a and b and day - 10000 <= d <= day] for s, v in (split or {}).items() if s in q}
    return dict(d=iso(day), q=q, n={s: nm.get(s, s) for s in q}, sp={s: v for s, v in sp.items() if v})


# ── 실행 ──
def names_of(info: dict) -> dict:
    from .usnames import NAMES, short
    return {s: NAMES.get(s) or short(v["nm"], s) for s, v in info.items()}


def index_change(D) -> list:
    return [[n, r1((D.E[e][-1, 3] / D.E[e][-2, 3] - 1) * 100)] for n, e in (("S&P 500", "SPY"), ("나스닥100", "QQQ"))]


def marks(px: Px, syms, d: int) -> dict:
    i = px.cal.index(d)
    out = {}
    for s in syms:
        a, b = px.at(s, d), px.at(s, px.cal[i - 1])
        if a:
            out[s] = [r1(a[1], 2), r1((a[1] / b[1] - 1) * 100) if b else None]
    return out


def run(root: Path, models: Path) -> int:
    import pandas as pd

    from . import usdata, usfeat
    from .usnames import KRIND
    t0 = time.time()
    log = lambda *a: print(*a, f"({time.time() - t0:.0f}초)", flush=True)
    st = json.loads((root / "state.json").read_text())
    syms = json.loads((root / "syms.json").read_text())
    full = bool(os.getenv("FULL")) or (datetime.now(KST).weekday() == 5 and not os.getenv("CHECK"))      # 토요일에는 계산할 종목을 새로 고름
    held = {s for k in BOOK for s in [*st[k]["pos"], *(st[k].get("q") or {}).get("buy", [])]}
    if full:
        syms = usdata.symbols(syms, 0, True, log)
        (root / "syms.json").write_text(json.dumps(syms, separators=(",", ":")))
    D, info, ind, short, a, b, items, fund, ok = usdata.everything(sorted({*syms, *held}), log)
    day = int(D.cal[-1])
    if not ok["finra"]:
        log(f"{day} 공매도 자료가 아직 없습니다. 다음 실행에서 다시 합니다.")
        if not os.getenv("FORCE"):
            return 3
    if D.ok[-1].sum() < 1500:
        raise RuntimeError(f"{day} 시세를 받은 종목이 적습니다: {int(D.ok[-1].sum())}")
    cols = (models / "cols.txt").read_text().split()
    M = usfeat.cikmap(D, a, b)
    log(f"신호 계산 시작: {day}, {D.T}일 × {D.N}종목, 후보 {int(D.ok[-1].sum())}, 회사 번호 {len(M)}")
    ts = [D.T - 1]
    z, j, X, EX, aux = usfeat.build(D, cols, short, M, items, ind, ts, fund, log=log)
    yr = max(int(p.stem.split("_")[1]) for p in models.glob("m_*.npz") if int(p.stem.split("_")[1]) <= sessions(day, 1)[0].year)
    pack = np.load(models / f"m_{yr}.npz")
    model = lambda k: {q: pack[f"{k}.{q}"] for q in "fqlrvs"}
    spy = D.E["SPY"][:, 3]
    weak = bool(spy[-1] <= spy[-200:].mean())
    V = scores(X, EX, cols, model, weak)
    amt = D.amt[-1, j]
    g = np.flatnonzero(amt >= MIN_AMT)
    tick = D.tick[j]

    def rank(v):
        o = g[np.argsort(-v[g], kind="stable")]
        return {str(tick[i]): n + 1 for n, i in enumerate(o)}
    R = {k: rank(V[k]) for k in ("sw", "keep", "trend")}
    sec = {str(tick[i]): int(aux["sector"][ts[0]][j[i]]) for i in range(len(j))}
    log(f"모델 {yr}, 순위 {len(g)}종목: {' '.join(list(R['sw'])[:12])}")
    (root / "check.npz").unlink(missing_ok=True)
    if os.getenv("CHECK"):                                                   # 연구 때 값과 견줄 때만
        np.savez_compressed(root / "check.npz", tick=tick, X=X, day=day, amt=amt, **{"S_" + k[2:]: v for k, v in EX.items()}, **{"V_" + k: v for k, v in V.items()})
    # 모의 계좌
    spyf = pd.DataFrame(dict(d=D.cal, a=D.adj))
    px = Px({s: D.got[s] for s in {*held, *(s for r in R.values() for s, n in r.items() if n <= 40)} if s in D.got}, spyf)
    n = advance(st, px)
    if st["done"] != day:
        raise RuntimeError(f"계좌 날짜 {st['done']}와 시세 날짜 {day}가 다릅니다")
    seen = set(D.tick[np.isfinite(D.C[-1])])
    H = Ranks(root / "ranks.npz")
    prev = H.last(day)
    if not (st["see"]["d"] == day and os.getenv("ONCE")):
        for k, P in BOOK.items():
            st[k]["q"] = order(st[k], P, R[k], sec, day, seen)
    H.add(day, R["sw"])
    H.save()
    nm = names_of(info) | {s: v for s, v in st.get("nm", {}).items() if s not in info}
    at = {c: q for q, c in enumerate(cols)}
    u = lambda k: X[g][:, at[k]]
    zo = np.empty(len(g), int)
    zo[np.argsort(-V["z"][g], kind="stable")] = np.arange(len(g)) + 1
    S = dict(i={str(tick[i]): n for n, i in enumerate(g)}, zrk=zo, vol=u("1:vol250"), mom=u("1:m12_1"), im=u("6:i_m12_1"), lv=u("3:lvV20"), age=u("A:a_age"), agev=aux["raw"]["A:a_age"][0, j[g]])
    use = {s for k in BOOK for s in [*st[k]["pos"], *st[k]["q"]["buy"], *(x[0] for x in st[k]["q"]["sell"])]} | {t["s"] for t in st["sw"]["tr"][-8:]}
    hi = {str(tick[i]): float(D.C[-1, j[i]] / np.nanmax(D.H[-250:, j[i]])) for i in g if str(tick[i]) in use}
    kr = {s: KRIND.get(str(ind[q]), "") for q, s in enumerate(D.tick) if s in use}
    st["see"] = dict(d=day, n=len(g), weak=int(weak), ind=kr, rk={s: R["sw"].get(s) for s in use}, rl={k: {s: R[k].get(s) for s in use} for k in ("keep", "trend")}, pr={s: prev.get(s) for s in use}, chip={s: chips(S["i"][s], S, hi[s]) for s in use if s in S["i"]}, m=yr, k8=ok["k8"])
    st["nm"] = {s: nm.get(s, s) for s in use}
    st["ix"] = index_change(D)
    st["px"] = marks(px, use, day)
    now = datetime.now(KST)
    write(root, st, now)
    (root / "uspick_st.json").write_text(json.dumps(details(D, st, H.table(use), S, st["nm"]), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (root / "uspick_px.json").write_text(json.dumps(prices(D.tick, D.C[-1], D.C[-2], R["sw"], nm, day, {s: v[1]["split"] for s, v in D.got.items() if v[1].get("split")}), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"{day} 처리한 거래일 {n}, 살 종목 {st['sw']['q']['buy']}, 팔 종목 {st['sw']['q']['sell']}")
    return 0


class Ranks:
    """최근 60거래일의 스윙 순위"""

    def __init__(s, f: Path):
        s.f = f
        z = np.load(f) if f.exists() else None
        s.d = [int(x) for x in z["d"]] if z is not None else []
        s.r = {str(k): z["r"][:, q].astype(int).tolist() for q, k in enumerate(z["s"])} if z is not None else {}

    def last(s, day):
        i = [q for q, d in enumerate(s.d) if d < day]
        return {k: v[i[-1]] for k, v in s.r.items() if v[i[-1]]} if i else {}

    def add(s, day, rank):
        if day in s.d:
            q = s.d.index(day)
            for k in s.r:
                s.r[k][q] = 0
        else:
            q = len(s.d)
            s.d.append(day)
            for k in s.r:
                s.r[k].append(0)
        for k, v in rank.items():
            s.r.setdefault(k, [0] * len(s.d))[q] = v
        s.d, s.r = s.d[-KEEP_RANK:], {k: v[-KEEP_RANK:] for k, v in s.r.items() if any(v[-KEEP_RANK:])}

    def save(s):
        k = sorted(s.r)
        np.savez_compressed(s.f, d=np.array(s.d, np.int32), s=np.array(k), r=np.array([s.r[x] for x in k], np.uint16).T)

    def table(s, syms):
        return {k: s.r[k] for k in syms if k in s.r}


def write(root: Path, st: dict, now: datetime) -> None:
    (root / "state.json").write_text(json.dumps(st, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (root / "uspick.json").write_text(json.dumps(screen(st, st["nm"], now), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def mark(root: Path) -> int:
    """아침: 간밤 시작 가격에 주문을 처리하고 종가로 값을 매김. 새 순위와 주문은 저녁에 나옴"""
    from . import usdata
    st = json.loads((root / "state.json").read_text())
    held = {s for k in BOOK for s in [*st[k]["pos"], *(x[0] for x in (st[k].get("q") or {}).get("cand", []))]}
    got = usdata.many(sorted({*held, "SPY", "QQQ"}), int(time.time()) - 86400 * 40)
    if "SPY" not in got or len(got) < len(held) * .9:
        raise RuntimeError("시세를 받은 종목이 적습니다")
    spy = got["SPY"][0]
    px = Px(got, spy)
    n = advance(st, px)
    if not n:
        print("새로 끝난 미국 장이 없습니다.")
        return 3
    use = {s for k in BOOK for s in st[k]["pos"]} | {t["s"] for t in st["sw"]["tr"][-8:]}
    st["px"] = marks(px, use, st["done"])
    st["ix"] = [[n_, r1((got[e][0].a.iloc[-1] / got[e][0].a.iloc[-2] - 1) * 100)] for n_, e in (("S&P 500", "SPY"), ("나스닥100", "QQQ"))]
    write(root, st, datetime.now(KST))
    print(f"{st['done']} 가격 반영, 처리한 거래일 {n}")
    return 0


# ── 앱에 올리기·알림 ──
def good(j) -> bool:
    return isinstance(j, dict) and j.get("v") == 1 and bool(j.get("sw")) and bool(j.get("d"))


def latest(f: str):
    """uspick 브랜치에 올라가 있는 파일. 받지 못하면 None"""
    import requests
    try:
        r = requests.get(RAW + f, params=dict(t=int(time.time())), timeout=12)
        return r.json() if r.ok else None
    except (requests.RequestException, ValueError):
        return None


def attach(pub: Path, root: Path | None = None) -> bool:
    """앱을 올리는 모든 실행이 부릅니다. 받지 못하면 조용히 넘어가 다른 자료에는 영향이 없습니다."""
    if root is None and not os.getenv("GITHUB_ACTIONS"):
        return False
    try:
        got = {}
        for f in FILES:
            got[f] = latest(f) if not root else json.loads((root / f).read_text(encoding="utf-8")) if (root / f).exists() else None
    except (ValueError, OSError):
        return False
    if not good(got[FILES[0]]) or not got[FILES[1]]:
        return False
    for f, j in got.items():
        if j:
            (Path(pub) / f).write_text(json.dumps(j, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return True


def last_session(now: datetime) -> int:
    """가장 최근에 끝난 미국 정규장의 날짜(끝난 뒤 30분은 지나야 함)"""
    t = now.astimezone(NY)
    d = t.date() - timedelta(0 if (t.hour, t.minute) >= (16, 30) else 1)
    while d.weekday() > 4 or d in holidays(d.year):
        d -= timedelta(1)
    return d.year * 10000 + d.month * 100 + d.day


def tonight(root: Path, now: datetime) -> bool:
    """오늘 밤 열리는 장의 주문이 나와 있고 아직 알리지 않았는지. 저녁 6시부터"""
    try:
        j = json.loads((root / FILES[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    t, sent = now.astimezone(KST), root / "sent.txt"
    return good(j) and bool(j.get("fresh")) and j["nx"]["t"][:10] == t.strftime("%Y-%m-%d") and t.hour >= 18 and t.strftime("%Y-%m-%d %H:%M") < j["nx"]["t"] and not (sent.exists() and sent.read_text().strip() == j["nx"]["d"])


def due(root: Path, now: datetime) -> dict:
    st = json.loads((root / "state.json").read_text())
    send, see = tonight(root, now), st["see"]
    old = send and see.get("k8", "") < iso(see.get("d", 0)) + " 21:00"         # 주말·휴일 전에 계산해 마지막 날 공시가 빠졌으면, 알리기 전에 한 번 더 계산
    return dict(ok=int(see.get("d", 0) < last_session(now) or old or bool(os.getenv("FORCE"))), send=int(send))


def when(t: str) -> str:
    """'2026-12-28 23:30' → '12/28(월) 밤 11:30'"""
    d = datetime.strptime(t, "%Y-%m-%d %H:%M")
    return f"{d.month}/{d.day}({'월화수목금토일'[d.weekday()]}) 밤 {d.hour - 12}:{d.minute:02d}"


def message(j: dict, site: str = "") -> str:
    """저녁 텔레그램. 사고팔 종목이 있는 날만"""
    if not good(j) or not j.get("fresh") or not (j["sw"]["buy"] or j["sw"]["sell"]):
        return ""
    W = {2: "손절선 아래로 내려감", 3: "순위가 100위 밖으로 밀림", 4: "오래 들고 있음", 5: "거래가 멈춤"}
    L = ["🇺🇸 <b>오늘 밤 미국 스윙</b>", f"⏰ {when(j['nx']['t'])} 시작 가격에 주문", ""]
    for x in j["sw"]["buy"]:
        L += [f"🔴 매수 <b>{x['n']}</b> ({x['s']})", f"   💵 종가 ${x['c']:,.2f} · 투자금의 10%", f"   🛑 손절 산 값의 -15%(${x['sl']:,.2f}쯤)"]
    for x in j["sw"]["sell"]:
        L += [f"🔵 매도 <b>{x['n']}</b> ({x['s']})", f"   📈 산 뒤 {x['v']:+.1f}% · {W.get(x['w'], '')}"]
    L += ["", f"📦 그대로 들고 가는 종목 {len(j['sw']['hold'])}개"]
    if site:
        L += ["", f'<a href="{site}">앱에서 보기</a>']
    return "\n".join(L)


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "run":
        return run(Path(argv[1]), Path(argv[2]))
    if len(argv) == 2 and argv[0] == "mark":
        return mark(Path(argv[1]))
    if len(argv) == 2 and argv[0] == "due":
        o = due(Path(argv[1]), datetime.now(KST))
        print(o)
        if os.getenv("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                f.write("".join(f"{k}={v}\n" for k, v in o.items()))
        return 0
    if len(argv) == 2 and argv[0] == "send":
        from .telegram import send
        root = Path(argv[1])
        if not tonight(root, datetime.now(KST)):
            print("지금 알릴 것이 없습니다.")
            return 0
        j = json.loads((root / FILES[0]).read_text(encoding="utf-8"))
        t = message(j, os.getenv("SITE_URL", ""))
        print("알림 보냄" if t and send(t) else "사고팔 종목이 없어 보내지 않습니다.")
        (root / "sent.txt").write_text(j["nx"]["d"])
        return 0
    if len(argv) == 5 and argv[0] == "build":
        from .quotes import build
        site, data, pub, root = map(Path, argv[1:])
        build(site, data, pub, None)
        return 0 if attach(pub, root) else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
