"""장기 보유 칸: 주도 테마 대표주를 추세가 살아 있는 동안 들고 갑니다. 종목마다 따로 사고팝니다.

고르는 방법(2018~2023년으로 찾고 2024~2026년으로 확인, 비용 포함):
- 시가총액 1조 원 이상, 주가 2천 원 이상인 회사 중 시가총액 상위 150개, 최근 1년 영업흑자
- 점수: 최근 60거래일 동안 강한 무리(주도 테마)에 든 날의 비율, 6개월 상승률(최근 한 달 제외), 회사 크기 세 순위의 평균
- 시장이 오름세(KODEX 200이 200일 평균 위)일 때: 200일선 위, 200일선이 한 달 전보다 높음, 1년 고점에서 25% 안쪽인 종목만.
  매주 마지막 거래일에 빈 자리(8칸, 한 칸 10%)를 채움. 한 종목이 20%를 넘으면 20%로 덜어냄
- 시장이 내림세일 때: 주도 테마에 들었던 대표주를 반 칸(5%)씩 최대 3종목까지만. 나머지는 단기채권
- 파는 때(매일 확인): 200일선 아래, 최고점에서 25% 하락, 산 값에서 20% 하락, 영업적자 전환, 20일 넘는 거래정지.
  내림세에 반 칸으로 산 종목은 최고점에서 20%, 산 값에서 15% 하락이면 정리하고, 시장이 오름세로 돌아서면 보통 규칙을 따름
- 빈 자리는 오름세면 KODEX 200, 내림세면 KODEX 단기채권
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from . import config
from .data import CACHE

FILE = CACHE / "marks" / "long2.json"
N, SLOT, CAP, BIG, CAPMIN, ENTRY_GAP = 8, .10, .20, 150, 1e12, 10
DIP = dict(n=3, size=.5, trail=.2, loss=.15)
RULE = dict(trail=.25, loss=.2)
ETFS = {"069500": "KODEX 200", "153130": "KODEX 단기채권"}
RESULT = dict(dev=dict(cagr=1.1, mdd=-47, k200=3.7, k200mdd=-38, n=153, win=35, avg=2.5, hold=52),
              seal=dict(cagr=47.1, mdd=-40, k200=36.0, k200mdd=-51, n=55, win=47, avg=19.9, hold=62))  # 해마다 %, 최대 낙폭 %. 비용 포함, 배당 제외


def etf_close(code: str) -> pd.Series | None:
    """ETF 일봉 종가. 받지 못하면 None."""
    for _ in range(3):
        try:
            x = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS", params=dict(range="2y", interval="1d"),
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json()["chart"]["result"][0]
            s = pd.Series(x["indicators"]["quote"][0]["close"], index=pd.to_datetime(x["timestamp"], unit="s")).dropna()
            return s if len(s) > 220 else None
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
            time.sleep(3)
    return None


def history(m, days: int = 320) -> pd.DataFrame:
    """날짜×종목 종가. 화면용 시세(m)보다 오래된 날은 공식 연도별 자료로 채웁니다."""
    start = (date.fromisoformat(m.dates[0]) - timedelta(int(days * 1.5))).isoformat()
    parts = []
    for p in sorted(CACHE.glob("official-*.parquet")):
        if int(p.stem[-4:]) < int(start[:4]):
            continue
        df = pd.read_parquet(p, columns=["Date", "Code", "Close"])
        df["Date"] = pd.to_datetime(df.Date).dt.strftime("%Y-%m-%d")
        parts.append(df[(df.Date >= start) & (df.Date < m.dates[0]) & df.Code.isin(m.info.index)])
    new = m.px["Close"].astype(float)
    if not parts:
        return new
    old = pd.concat(parts).pivot_table(index="Date", columns="Code", values="Close", aggfunc="last")
    c = pd.concat([old, new]).sort_index()
    return c[~c.index.duplicated(keep="last")].reindex(columns=m.info.index)


def index_of(c: pd.DataFrame) -> pd.Series:
    """정리된 수익률로 만든 수익 지수(액면분할처럼 하루 30.5% 넘게 움직인 날은 0으로)."""
    c = c.where(c > 0)
    r = c.ffill().pct_change(fill_method=None).where(c.notna())
    r = r.where(~((r.abs() > .305) & c.shift().notna()), 0)
    return (1 + r.fillna(0)).cumprod()


def week_end(day: str) -> bool:
    """그 주의 마지막 거래일인지(새 종목은 이날만 고릅니다)."""
    d = date.fromisoformat(day) + timedelta(1)
    while d.weekday() > 4 or d.isoformat() in config.HOLIDAYS:
        d += timedelta(1)
    return d.isocalendar()[1] != date.fromisoformat(day).isocalendar()[1]


def next_check(day: str) -> str:
    d = date.fromisoformat(day) + timedelta(1)
    while d.weekday() > 4 or d.isoformat() in config.HOLIDAYS or not week_end(d.isoformat()):
        d += timedelta(1)
    return d.isoformat()


def short(name: str) -> str:
    """테마 이름을 짧게. 괄호 안이 짧으면(보안(정보)) 남기고, 길면(2차전지(LEP,리튬인산철)) 뺍니다."""
    name = re.sub(r"\(([^)]{7,})\)", "", name)
    return re.sub(r"\s+", " ", name).strip()[:12]


def theme_of(codes, themes: list, r20: pd.Series) -> dict[str, str]:
    """종목마다 속한 테마 중 최근 한 달 가장 강한 테마 이름."""
    strength = [(short(n), float(r20.reindex(c).median())) for n, c in themes]
    best = {}
    for (n, s), (_, c) in zip(strength, themes):
        for x in c:
            if np.isfinite(s) and (x not in best or s > best[x][1]):
                best[x] = (n, s)
    return {c: best[c][0] for c in codes if c in best}


class Board:
    """그날의 지표판: 수익 지수, 이동평균, 고점, 점수 재료."""

    def __init__(self, c: pd.DataFrame, info: pd.DataFrame, fin: dict, st60: pd.Series, day: str):
        ap = index_of(c)
        self.ap, self.day, self.close = ap, day, c.ffill().iloc[-1]
        a = ap.iloc[-1]
        self.a = a
        self.ma50, self.ma200 = ap.iloc[-50:].mean(), ap.iloc[-200:].mean()
        self.ma200_ago = ap.iloc[-220:-20].mean()
        self.hi = ap.iloc[-252:].max()
        self.m6 = ap.iloc[-22] / ap.iloc[-127] - 1
        self.r20 = ap.iloc[-1] / ap.iloc[-21] - 1
        rows = {k: [x for x in v if x[0] <= day] for k, v in fin.items()}
        self.op = pd.Series({k: v[-1][1] for k, v in rows.items() if v and v[-1][1] is not None}, dtype=float)
        self.gop = pd.Series({k: v[-1][1] / v[-5][1] - 1 for k, v in rows.items() if len(v) >= 5 and v[-1][1] is not None and v[-5][1] and v[-5][1] > 0}, dtype=float)
        self.st60 = st60.reindex(c.columns).fillna(0)
        mc = info.Marcap.reindex(c.columns)
        base = (mc >= CAPMIN) & (self.close >= 2000) & ~info.Halted.reindex(c.columns).fillna(True).astype(bool) & a.notna()
        base &= mc.where(base, -1).rank(ascending=False) <= BIG
        self.mc, self.base = mc, base.fillna(False)
        self.ok = self.base & (self.op.reindex(c.columns) > 0)
        self.trend = (a > self.ma200) & (self.ma200 > self.ma200_ago) & (a >= .75 * self.hi)

    def at(self, c: str, d: str) -> float:
        """그 날짜(없으면 그 뒤 첫날) 수익 지수. 자료 창이 움직여도 같은 비율이 나오도록 날짜로 저장합니다."""
        s = self.ap[c]
        s = s[s.index >= d]
        return float(s.iloc[0]) if len(s) else float(self.ap[c].iloc[0])

    def peak(self, c: str, d: str) -> float:
        s = self.ap[c]
        s = s[s.index >= d]
        return float(s.max()) if len(s) else float(self.a[c])

    def rank(self, s: pd.Series, ok: pd.Series) -> pd.Series:
        return s.where(ok).rank(pct=True)

    def score(self, ok: pd.Series) -> pd.Series:
        s = pd.concat([self.rank(self.st60, ok), self.rank(self.m6, ok), self.rank(self.mc, ok)], axis=1).mean(axis=1)
        return s.where(ok).dropna().sort_values(ascending=False)

    def leaders(self) -> pd.Series:
        return self.score(self.ok & self.trend)

    def dips(self) -> pd.Series:
        return self.score(self.ok & (self.st60 > 0))


def market_up(m, c: pd.DataFrame, old: dict | None) -> tuple[bool, float | None]:
    """KODEX 200이 200일 평균 위인지와 그 거리. 받지 못하면 큰 종목 시가총액 가중으로 대신 계산."""
    s = etf_close("069500")
    if s is None:
        ap = index_of(c)
        w = m.info.Marcap.reindex(c.columns).fillna(0)
        w = w.where(w.rank(ascending=False) <= 200, 0)
        r = ap.pct_change().fillna(0) @ (w / w.sum())
        s = (1 + r).cumprod()
        if len(s) < 200:
            return (old or {}).get("up", True), None
    gap = float(s.iloc[-1] / s.iloc[-200:].mean() - 1)
    return gap > 0, gap


def shares(b: Board, pos: dict) -> dict[str, float]:
    """지금 비중: 기준일(산 날 또는 마지막으로 비중을 맞춘 날) 비중에 그 뒤 가격 변화를 반영. 빈 자리(ETF)는 그대로로 봅니다."""
    cur = {c: p["w"] * float(b.a.get(c, np.nan) / b.at(c, p.get("bd", p["in"]))) for c, p in pos.items()}
    cur = {c: v if np.isfinite(v) else pos[c]["w"] for c, v in cur.items()}
    tot = sum(cur.values()) + max(0., 1 - sum(p["w"] for p in pos.values()))
    return {c: v / tot for c, v in cur.items()}


def step(b: Board, state: dict, up: bool, check: bool, names: pd.Series) -> dict:
    """하루치 판단. state를 고치고 그날 바뀐 것(산 것, 판 것)을 돌려줍니다."""
    pos, day, bought, sold = state.setdefault("pos", {}), b.day, [], []
    for c, p in list(pos.items()):
        a = b.a.get(c, np.nan)
        if not np.isfinite(a):
            p["nan"] = p.get("nan", 0) + 1
            if p["nan"] > 20:
                sold.append((c, "20일 넘게 거래정지"))
            continue
        p["nan"] = 0
        if p["dip"] and up:
            p["dip"], p["pkd"] = False, day                    # 시장이 돌아서면 보통 규칙으로(고점은 이때부터)
        ea, pk = b.at(c, p["in"]), b.peak(c, p["pkd"])
        rule = DIP if p["dip"] else RULE
        why = None
        if not p["dip"] and a < b.ma200.get(c, np.nan):
            why = "200일선 아래로 내려감"
        elif a < pk * (1 - rule["trail"]):
            why = f"최고점에서 {rule['trail']:.0%} 넘게 빠짐"
        elif a < ea * (1 - rule["loss"]):
            why = f"산 값에서 {rule['loss']:.0%} 넘게 빠짐"
        elif b.op.get(c, 1) < 0:
            why = "영업적자로 돌아섬"
        if why:
            sold.append((c, why))
    for c, why in sold:
        p = pos.pop(c)
        state.setdefault("left", {})[c] = day
        ret = b.a.get(c, np.nan) / b.at(c, p["in"]) - 1 if "거래정지" not in why else -.5
        state.setdefault("trades", []).append([c, str(names.get(c, c)), p["in"], day, round(float(ret), 4), why])
    state["trades"] = state.get("trades", [])[-40:]
    now, trim = shares(b, pos), []
    if any(v > CAP for v in now.values()):                   # 한 종목이 20%를 넘으면 20%로 덜어내고 모두 오늘 비중으로 다시 맞춤
        for c, v in now.items():
            if v > CAP:
                trim.append((c, round(v, 4)))
            pos[c].update(w=round(min(v, CAP), 4), bd=day)
    if check:
        recent = {c for c, d in state.get("left", {}).items() if day_gap(d, day) < ENTRY_GAP}
        if up:
            order, room, w = b.leaders(), N - len(pos), SLOT
        else:
            order, room, w = b.dips(), min(N - len(pos), DIP["n"] - sum(p["dip"] for p in pos.values())), DIP["size"] * SLOT
        for c in order.index:
            if room <= 0:
                break
            if c in pos or c in recent:
                continue
            if sum(p["w"] for p in pos.values()) + w > 1 + 1e-9:
                break
            pos[c] = dict(**{"in": day}, pkd=day, e=float(b.close[c]), dip=not up, dip0=not up, w=w)
            bought.append(c)
            room -= 1
    state["left"] = {c: d for c, d in state.get("left", {}).items() if day_gap(d, day) < ENTRY_GAP}
    return dict(bought=bought, sold=sold, trim=trim)


def day_gap(a: str, b: str) -> int:
    """a 다음 날부터 b까지 거래일 수."""
    d, n = date.fromisoformat(a), 0
    while d < date.fromisoformat(b) and n < 400:
        d += timedelta(1)
        n += d.weekday() < 5 and d.isoformat() not in config.HOLIDAYS
    return n


def lines(b: Board, c: str, p: dict) -> list:
    """파는 가격선(지금 종가 기준 원). [이름, 가격, 지금보다 몇 % 아래]."""
    a, px, ea, pk = b.a[c], b.close[c], b.at(c, p["in"]), b.peak(c, p["pkd"])
    rule = DIP if p["dip"] else RULE
    out = [] if p["dip"] else [["200일선 아래로 내려가면", b.ma200[c] / a * px]]
    out += [[f"최고점에서 {rule['trail']:.0%} 빠지면", pk * (1 - rule["trail"]) / a * px], [f"산 값에서 {rule['loss']:.0%} 빠지면", ea * (1 - rule["loss"]) / a * px]]
    return [[n, int(round(v)), round(float(v / px - 1), 4)] for n, v in out]


def view(b: Board, state: dict, up: bool, gap, info: pd.DataFrame, themes: list, change: dict) -> dict:
    """화면과 알림에 쓰는 내용."""
    pos = state["pos"]
    now = shares(b, pos)
    th = theme_of(list(b.mc.index), themes, b.r20)
    rk = lambda s: s.where(b.base).rank(pct=True)
    lead, m6, size, trd = rk(b.st60), rk(b.m6), rk(b.mc), rk(b.a / b.ma200 - 1)
    rows = []
    for c, p in sorted(pos.items(), key=lambda x: (x[1]["dip"], x[1]["in"])):
        ln = lines(b, c, p)
        room = min(-x[2] for x in ln)
        r = float(b.a[c] / b.at(c, p["in"]) - 1)
        dd = float(b.a[c] / b.peak(c, p["pkd"]) - 1)
        name, t = str(info.Name.get(c, c)), th.get(c, str(info.Industry.get(c, ""))[:8] if "Industry" in info else "")
        status = 2 if room < .03 else 1 if room < .08 else 0
        if p["dip"]:
            one = f"내림세 속 {t} 대표주를 반 칸만. 고점에서 {DIP['trail']:.0%} 빠지면 정리"
        elif status:
            one = f"고점에서 {-dd:.0%} 내려옴. 정리선까지 {room:.0%}"
        else:
            one = f"{t} 대표, 6개월 {b.m6[c]:+.0%}" + (", 1년 고점 근처" if b.a[c] >= .95 * b.hi[c] else "")
        g = b.gop.get(c)
        rows.append(dict(c=c, n=name, th=t, w=round(now.get(c, p["w"]), 4), w0=p["w"], e=int(round(p["e"])), px=int(round(b.close[c])), d=p["in"], r=round(r, 4), dip=p["dip"], st=status, one=one, ln=ln, room=round(room, 4),
                         f=[["주도 테마", pct(lead.get(c))], ["6개월 강도", pct(m6.get(c))], ["회사 크기", pct(size.get(c))], ["추세", pct(trd.get(c))]],
                         op=None if g is None or not np.isfinite(g) else round(float(g), 3),
                         note=note(b, c, p, room, t)))
    used = sum(x["w"] for x in rows)
    etf = ["069500", ETFS["069500"], round(1 - used, 4), "시장 오름세: 빈 자리는 코스피200"] if up else ["153130", ETFS["153130"], round(1 - used, 4), "시장 내림세: 빈 자리는 단기채권"]
    held = set(pos)
    wait = []
    for c in (b.score(b.ok & (b.st60 > 0))).index:
        if c in held or len(wait) >= 5:
            continue
        a = b.a[c]
        if a < b.ma200[c]:
            cond = f"200일선 {int(round(b.ma200[c] / a * b.close[c])):,}원 회복"
        elif b.ma200[c] <= b.ma200_ago[c]:
            cond = "200일선이 다시 오를 때"
        elif a < .75 * b.hi[c]:
            cond = f"1년 고점에서 25% 안쪽({int(round(.75 * b.hi[c] / a * b.close[c])):,}원 위)"
        else:
            cond = "빈 자리가 나면" if up else "시장이 200일선을 되찾으면"
        wait.append(dict(c=c, n=str(info.Name.get(c, c)), th=th.get(c, ""), cond=cond, m6=round(float(b.m6[c]), 3)))
    tops = sorted(((short(n), float(b.r20.reindex(cs).median())) for n, cs in themes if len(cs) >= 5), key=lambda x: -x[1] if np.isfinite(x[1]) else 9)[:3]
    names = {c: str(info.Name.get(c, c)) for c in list(pos) + [x[0] for x in change["sold"]]}
    return dict(v=2, day=b.day, up=up, gap=None if gap is None else round(gap, 4), next=next_check(b.day), pos=rows, etf=etf, wait=wait,
                tops=[[n, round(s, 4)] for n, s in tops], sold=state.get("trades", [])[-6:][::-1],
                bought=[names.get(c, c) for c in change["bought"]], out=[[names.get(c, c), w] for c, w in change["sold"]],
                trim=[[str(info.Name.get(c, c)), v] for c, v in change.get("trim", [])], res=RESULT, n=N, slot=SLOT, cap=CAP)


def pct(x) -> int | None:
    return None if x is None or not np.isfinite(x) else int(round(x * 100))


def note(b: Board, c: str, p: dict, room: float, t: str) -> str:
    """규칙으로 만든 오늘의 읽기(소식과 일정은 화면에서 덧붙임)."""
    out = []
    r20 = b.r20.get(c, np.nan)
    if np.isfinite(r20):
        out.append(f"최근 한 달 {r20:+.1%}로 큰 종목 가운데 {'강한' if r20 > b.r20[b.base].median() else '약한'} 편입니다.")
    if b.st60.get(c, 0) >= .5:
        out.append(f"최근 석 달 중 {b.st60[c]:.0%}를 강한 무리({t or '같은 테마'}) 안에 있었습니다.")
    g = b.gop.get(c)
    if g is not None and np.isfinite(g):
        out.append(f"1년 영업이익은 1년 전보다 {g:+.0%}입니다.")
    out.append("정리선과 가깝습니다. 내일 종가를 꼭 확인하세요." if room < .05 else f"가장 가까운 정리선까지 {room:.0%} 여유가 있습니다.")
    return " ".join(out)


def read(path=None) -> dict | None:
    f = path or FILE
    return json.loads(f.read_text(encoding="utf-8")).get("view") if f.exists() else None


def update(m, fin: dict, st60: pd.Series, themes: list, hist: pd.DataFrame | None = None, log=print) -> dict | None:
    """그날 종가로 한 번만 판단하고(같은 날 다시 돌면 화면만 다시 만듦) 화면 내용을 돌려줍니다."""
    state = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
    for p in state.get("pos", {}).values():                  # 칸 크기를 12.5%·6.25%에서 10%·5%로 바꾼 때의 기록
        p["w"] = {.125: SLOT, .0625: DIP["size"] * SLOT}.get(p["w"], p["w"])
    c = hist if hist is not None else history(m)
    if len(c) < 240:
        log(f"  장기 칸: 시세가 {len(c)}일뿐이라 건너뜁니다(240일 필요).")
        return state.get("view")
    day = m.dates[-1]
    b = Board(c, m.info, fin, st60, day)
    up, gap = market_up(m, c, state)
    if state.get("day") == day:
        change = state.get("change", dict(bought=[], sold=[]))
    else:
        first = not state.get("pos") and not state.get("day")
        change = step(b, state, up, week_end(day) or first, m.info.Name)
        change["sold"] = [list(x) for x in change["sold"]]
        change["trim"] = [list(x) for x in change["trim"]]
        state.update(day=day, up=up, change=change)
    state["view"] = view(b, state, up, gap, m.info, themes, dict(bought=change["bought"], sold=[tuple(x) for x in change["sold"]], trim=[tuple(x) for x in change.get("trim", [])]))
    state["view"]["new"] = bool(change["bought"] or change["sold"] or change.get("trim"))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    log(f"  장기 칸: {'오름세' if up else '내림세'}, {len(state['pos'])}종목" + (f", 산 것 {len(change['bought'])}, 판 것 {len(change['sold'])}" if state["view"]["new"] else ""))
    return state["view"]


def message(v: dict, site: str = "") -> str:
    """그날 사고판 것을 텔레그램으로. 사기·팔기·덜어내기를 한눈에 보이게."""
    import html
    esc, num = html.escape, "①②③④⑤⑥⑦⑧⑨⑩"
    tag = lambda n: "#" + re.sub(r"[^0-9A-Za-z가-힣_]", "", n)
    bar = "🏛️🏛️🏛️🏛️🏛️🏛️"
    out = [bar, "", f"✅ <b>KOSCAN 장기 추천</b>  {v['day'][5:].replace('-', '/')} 종가 기준", f"시장 {'오름세 🟢' if v['up'] else '내림세 🔵'}"]
    buy = [x for x in v["pos"] if x["n"] in v["bought"]]
    if buy:
        out += ["", "➡️➡️ <b>매수</b> 👈👈", ""]
        for q, x in enumerate(buy):
            near = max(x["ln"], key=lambda z: z[1])
            out += [num[q % 10], f"🎯 종목명 : <b>{esc(tag(x['n']))}</b>", f"💵 매수가 : {x['px']:,}원 근처 (오늘 종가)",
                    f"😨 정리선 : {near[1]:,}원 ({esc(near[0].replace(' 빠지면', '').replace('아래로 내려가면', '아래'))})",
                    f"📊 비중 : {x['w'] * 100:.0f}%{' (반 칸)' if x['dip'] else ''}", f"💡 {esc(x['th'])} 대표주" + (" · 시장 내림세라 반 칸만" if x["dip"] else ""), ""]
    if v["out"]:
        out += ["", "⬅️⬅️ <b>매도</b> 👉👉", ""]
        sold = {t[1]: t for t in v.get("sold", [])}
        for q, (n, why) in enumerate(v["out"]):
            t = sold.get(n)
            out += [num[q % 10], f"🎯 종목명 : <b>{esc(tag(n))}</b>", "💵 매도 : 다음 거래일에 정리", f"📉 이유 : {esc(why)}"] + ([f"📊 결과 : 산 뒤 {t[4] * 100:+.1f}%"] if t else []) + [""]
    if v.get("trim"):
        out += ["", "✂️ <b>덜어내기</b> (한 종목 최대 20%)", ""] + [f"🎯 <b>{esc(tag(n))}</b> : 지금 약 {s_ * 100:.0f}% → 20%로" for n, s_ in v["trim"]] + [""]
    out += [f"🧺 빈 자리 : {esc(v['etf'][1])} {v['etf'][2] * 100:.0f}%", "", bar, "———————",
            "※ 장기 칸은 종목마다 정리선을 지키는 방식입니다. 정리선 아래로 내려가면 미루지 말고 정리하세요."]
    if site:
        out += ["", f'📱 <a href="{esc(site)}">앱에서 이유와 정리선 보기</a>']
    return "\n".join(out)


SLOTS = [("09:00", "장 시작"), ("10:30", "10시 반"), ("12:00", "12시"), ("13:30", "1시 반"), ("15:00", "3시")]


def slot(now) -> tuple[str, str] | None:
    """지금 보낼 시황 시각. 정한 시각부터 50분 안에만 보냅니다(GitHub 실행이 늦어지는 것을 감안)."""
    hm = now.hour * 60 + now.minute
    for t, n in reversed(SLOTS):
        m = int(t[:2]) * 60 + int(t[3:])
        if m <= hm < m + 50:
            return t, n
    return None


def quote(sym: str) -> tuple[float, float] | None:
    """야후 시세(지금 값, 어제 종가 대비). 받지 못하면 None."""
    try:
        x = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}", params=dict(range="1d", interval="5m"),
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json()["chart"]["result"][0]["meta"]
        p, prev = float(x["regularMarketPrice"]), float(x["chartPreviousClose"])
        return p, p / prev - 1
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError):
        return None


def brief(r: dict, when: tuple[str, str], now, quotes=None) -> str:
    """장기 추천방에 보내는 장중 시황(규칙으로 만든 글)."""
    import html
    quotes = quotes or quote
    esc, num = html.escape, "①②③④⑤⑥⑦⑧⑨⑩"
    rows, L, mk = {s[0]: s for s in r["stocks"]}, r.get("long") or {}, r.get("market", {})
    out = [f"📈 <b>KOSCAN 장기 시황</b> · {when[1]} ({now:%m/%d %H:%M})", "🟦🟦🟦🟦🟦🟦", "", "📊 <b>시장</b>"]
    ix = [(n, quotes(s)) for n, s in (("코스피", "^KS11"), ("코스닥", "^KQ11"))]
    if any(q for _, q in ix):
        out.append(" · ".join(f"{n} {q[0]:,.2f} ({q[1] * 100:+.2f}%)" for n, q in ix if q))
    if mk.get("up") is not None:
        out.append(f"오른 종목 {mk['up']:,} · 내린 종목 {mk['down']:,}")
    gap, k2 = L.get("gap"), quotes("069500.KS")
    if gap is not None:
        g = (1 + gap) * (1 + k2[1]) - 1 if k2 else gap
        out.append(f"시장 신호: {'오름세 🟢' if L.get('up') else '내림세 🔵'} (KODEX 200이 200일선보다 {abs(g) * 100:.0f}% {'위' if g > 0 else '아래'})")
    if when[0] == "09:00" and len(r.get("us") or []) >= 2:
        a, b = r["us"][-2][1], r["us"][-1][1]
        out.append(f"어젯밤 나스닥 {b / a * 100 - 100:+.2f}%")
    th = []
    for n, cs in r.get("themes") or []:
        v = [rows[c][4] for c in cs if c in rows and rows[c][4] is not None]
        if len(v) >= 5:
            th.append((short(n), float(np.median(v))))
    th.sort(key=lambda x: -x[1])
    if th:
        out += ["", "🔥 <b>강한 테마 (오늘)</b>", "  ".join(f"{num[q]} {esc(n)} {v * 100:+.1f}%" for q, (n, v) in enumerate(th[:3]))]
    warn = []
    if L.get("pos"):
        out += ["", "🏛️ <b>장기 보유 종목</b>"]
        for x in L["pos"]:
            s = rows.get(x["c"])
            if not s:
                continue
            px, r1 = s[3], s[4] or 0
            line = max((z[1] for z in x["ln"]), default=0)
            room = px / line - 1 if line else None
            bad = room is not None and room < 0
            warn += [x["n"]] if bad else []
            out.append(f"{'⚠️' if bad else '▫️'} <b>{esc(x['n'])}</b> {px:,}원 ({r1 * 100:+.1f}%) · 산 뒤 {(px / x['e'] - 1) * 100:+.1f}% · "
                       + (f"정리선({line:,}원) 아래" if bad else f"정리선까지 {room * 100:.0f}%" if room is not None else ""))
    if L.get("wait"):
        out += ["", "👀 <b>대표주 대기 명단</b>"]
        for x in L["wait"][:3]:
            s = rows.get(x["c"])
            out.append(f"▫️ {esc(x['n'])}" + (f" ({(s[4] or 0) * 100:+.1f}%)" if s else "") + f" — {esc(x['cond'])}")
    out += ["", "💡 <b>한 줄 판단</b>"]
    if warn:
        out.append(f"⚠️ {', '.join(map(esc, warn))}이(가) 정리선 아래에서 거래 중입니다. 오늘 종가가 이대로면 오늘 밤 정리 알림이 갑니다.")
    if L.get("up"):
        out.append("시장 오름세입니다. 빈 자리가 있으면 이번 주 마지막 거래일 밤에 주도 대표주를 담습니다.")
    elif gap is not None and gap > -.03:
        out.append("시장이 200일선 바로 아래입니다. 다시 올라서면 대표주 매수가 시작됩니다.")
    else:
        out.append("시장 내림세입니다. 새 종목은 대표주 반 칸 3종목까지만 담고, 들고 있는 종목은 정리선만 지키면 됩니다.")
    if when[0] == "15:00":
        out += ["", "🌙 <b>오늘 밤 예상</b>", (f"종가가 지금과 같으면 정리: {', '.join(map(esc, warn))}" if warn else "지금 가격이면 정리할 종목은 없습니다.")
                + (" 오늘은 이번 주 마지막 거래일이라 빈 자리에 새 종목을 고릅니다." if week_end(now.strftime("%Y-%m-%d")) else "")]
    out += ["", "※ 사고파는 판단은 장 마감 뒤 종가로 합니다. 매수·매도 알림은 따로 보냅니다."]
    return "\n".join(out)
