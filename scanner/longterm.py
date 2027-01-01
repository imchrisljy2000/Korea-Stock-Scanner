"""장기 칸: 대형 주도주 30%(2종목)와 테마 대표주 70%(4종목)를 4주(20거래일)마다 다시 고릅니다. 삼성전자·SK하이닉스는 뺍니다. ETF는 빈 자리만.

- 점수: 앞으로 20거래일 동안 비슷하게 출렁이는 종목들보다 얼마나 더 벌지를 2018년부터의 전 종목 자료로 배운 모델 두 종류(assets/new/lg_*)의 순위를 더함.
  차트, 함께 움직이는 무리, 새 시세 변수와 하루 늦은 공시·재무·수급을 봅니다.
- 대형: 보통주 시가총액 31위 안(두 회사 제외) 2종목, 15%씩. 테마: 그 아래에서 3천억 원 이상 4종목, 17.5%씩, 같은 업종은 1종목만. 영업적자 회사와 2천 원이 안 되는 종목은 뺌.
- 테마 네 자리 가운데 하나는 이슈 칸: 확인된 행사(CES, JP모건 헬스케어)가 다가오면 그 테마의 가장 큰 종목을 행사까지, 아니면 뉴스가 몰린 테마 안에서 점수가 가장 높은 종목.
- 다시 고르는 날에도 뽑히면 그대로 들고 갑니다(보통 24거래일, 5주쯤). 그 사이에는 값으로 팔지 않습니다. 손절을 넣으면 두 기간 모두 성적이 나빠졌습니다(-15~-30% 네 가지).
  사이에 파는 것은 행사 종목(행사 끝, 산 값에서 -10%)과 20일 넘게 거래가 멈춘 종목뿐. 한 종목이 20%를 넘으면 20%로 덜어냄.
- 정한 매매는 다음 거래일 시가에 한 것으로 장부에 적습니다.
- 과거(이슈 칸 없이, 순위를 조금씩 흔들고 시작 날을 바꿔 100번 돌린 평균, 비용 포함)는 아래 RESULT. 2005~2014년에는 시세만으로 배운 점수로도 40번 모두 지수보다 나았습니다.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from . import cells, config
from .data import CACHE

FILE = CACHE / "marks" / "long2.json"
LAST: dict = {}                                             # 마지막 계산에 쓴 것(숨은 장부 pine.py가 읽음)
VER = 7                                                     # 고르는 기준이 바뀌면 올림(바뀐 첫날 다시 고름). 7: 4주마다 새로 배운 점수로 다시 고르기
# 투자 성향을 나중에 넣을 때: 성향마다 아래 값을 하나씩 더하고(검증한 값만), 성향마다 상태 파일과 알림 방을 따로 두면 됩니다.
PROFILES = {"기본": dict(core=dict(n=2, w=.15, top=31), act=dict(n=4, w=.175, min_cap=3e11), cap=.20, every=20)}
EXCLUDE = {"005930", "000660"}                              # 삼성전자·SK하이닉스는 장기 칸에서 뺌
PROFILE = "기본"
_P = PROFILES[PROFILE]
CORE, ACT, CAP, EVERY = _P["core"], _P["act"], _P["cap"], _P["every"]
# 이슈 칸: 테마 칸 4개 중 하나. 확인된 행사가 있으면 그 행사까지만 들고 감
ISSUE = dict(w=ACT["w"], loss=.10)
# 두 기간(2018~2023, 2024~2026) 모두 행사 15거래일 전부터 그 테마 큰 종목이 같은 해 다른 때보다 더 올랐던 행사만. 값: 파는 때
# CES 로봇·AI·자율주행 큰 종목 5개(3천억 이상): 행사 끝까지 시장보다 +5.3%(6년 중 5년), +6.4%(3년 중 2년)
# JP모건 헬스케어 바이오 큰 종목: 시작 전날까지 +0.8%(6년 중 4년), +10.0%(3년 모두). 해마다 한 번이라 표본이 적음
PLAYS = {"CES": "end", "JP모건 헬스케어": "before"}
PLAY_LEAD = 21                                              # 달력 21일 ≈ 15거래일 전부터
N, SLOT = CORE["n"] + ACT["n"], ACT["w"]
SMALL, COST, FELL, LEAST, CASH = 2e11, .00215, .15, 50, .03      # 점수를 견주는 가장 작은 회사, 한쪽 비용, 화면에 '크게 빠짐'으로 알릴 폭, 점수가 있어야 하는 종목 수, 이만큼 돈이 있어야 새로 삼
ETFS = {"069500": "KODEX 200", "153130": "KODEX 단기채권"}
# 해마다 %, 최대 낙폭 %. lo~hi 100번 가운데 열에 여덟이 든 폭, beat 지수보다 나았던 몫(%), hold 거래일
RESULT = dict(dev=dict(cagr=18.4, lo=7, hi=31, beat=93, mdd=-50, k200=3.8, k200mdd=-38, win=50, avg=2.3, hold=24),
              seal=dict(cagr=46.9, lo=23, hi=72, beat=70, mdd=-52, k200=35.7, k200mdd=-51, win=47, avg=4.8, hold=24),
              years=[[2018, 2, -17], [2019, 22, 14], [2020, 35, 35], [2021, 11, 3], [2022, -20, -24], [2023, 106, 25], [2024, 36, -9], [2025, 85, 96], [2026, 4, 42]])


# 이슈 묶음 → 그 묶음에 드는 테마 이름(정규식). 테마 이름은 data.json의 테마 목록과 같은 표기
GROUPS = {"로봇": "로봇", "온디바이스AI": "온디바이스|인공지능", "자율주행": "자율주행|스마트카|전장", "스마트폰": "스마트폰|아이폰|폴더블|카메라모듈|갤럭시",
          "통신": "5G|통신장비|광통신", "반도체": "반도체|HBM|CXL|유리기판|3D낸드|SSD", "2차전지": "2차전지|배터리|전고체|ESS",
          "바이오": "바이오|신약|면역항암|유전자치료|위탁생산|제약", "비만": "비만치료제", "방산": "방위산업|T-50|드론", "우주": "우주",
          "원자력": "원자력|핵융합", "전력": "전력기기|전선|스마트그리드", "조선": "조선|LNG", "보안": "보안", "게임": "게임|P2E",
          "엔터": "엔터|콘텐츠|음원|영화", "화장품": "화장품|선크림|피부미용", "유통": "백화점|면세점|전자상거래", "의류": "섬유/의류",
          "가상화폐": "가상화폐|블록체인|전자결제|핀테크", "희토류": "희귀금속|자원개발", "데이터센터": "클라우드|전력기기|전선",
          "음식료": "음식료|라면|가정간편식", "건설": "건설|시멘트|건자재", "여행": "여행|항공|호텔|카지노", "수소": "수소",
          "태양광": "태양광|태양전지|풍력", "초전도체": "초전도체", "양자": "양자"}
# 뉴스 제목에서 찾는 낱말(최근 5일에 3번 넘게 나오면 이슈)
ISSUE_WORDS = {"보안": "해킹|사이버|랜섬|유출|보안", "방산": "전쟁|미사일|국방|방산|무기|휴전", "원자력": "원전|SMR|원자력|핵융합", "전력": "전력망|변압기|송전|전력기기|전력난",
               "로봇": "로봇|휴머노이드|피지컬 AI", "양자": "양자", "조선": "조선|LNG선|선박 수주|함정|마스가", "바이오": "임상|FDA|기술수출|신약", "비만": "비만|GLP",
               "2차전지": "배터리|2차전지|리튬|양극재|전고체", "반도체": "HBM|반도체|파운드리|D램|낸드", "엔터": "컴백|콘서트|엔터|K팝", "화장품": "화장품|K뷰티",
               "게임": "신작|게임", "우주": "우주|위성|발사체|누리호", "자율주행": "자율주행|로보택시", "데이터센터": "데이터센터|AI 인프라",
               "가상화폐": "스테이블코인|비트코인|가상자산|토큰증권", "희토류": "희토류|핵심광물", "온디바이스AI": "온디바이스|AI폰|AI PC",
               "음식료": "K푸드|라면|불닭", "건설": "재건|재건축|SOC|부동산 대책", "여행": "무비자|관광객|단체관광", "초전도체": "초전도", "수소": "수소"}
# (행사, 이슈 묶음, 대략 날짜(해마다 비슷), {해: 확인한 날짜}, 2년마다 여는 행사면 여는 해의 나머지)
EVENTS = [("CES", "로봇 온디바이스AI 자율주행 스마트폰", ("01-06", "01-09"), {2027: ("01-06", "01-09"), 2028: ("01-11", "01-14")}, None),
          ("JP모건 헬스케어", "바이오 비만", ("01-12", "01-15"), {2027: ("01-11", "01-14")}, None),
          ("세미콘코리아", "반도체", ("02-11", "02-13"), {2027: ("02-17", "02-19")}, None),
          ("MWC", "통신 스마트폰 온디바이스AI", ("03-02", "03-05"), {2027: ("03-01", "03-04")}, None),
          ("GDC", "게임", ("03-09", "03-13"), {2027: ("03-01", "03-04")}, None),
          ("인터배터리", "2차전지", ("03-11", "03-13"), {2027: ("03-10", "03-12")}, None),
          ("엔비디아 GTC", "반도체 로봇 온디바이스AI 데이터센터", ("03-16", "03-19"), {2027: ("03-15", "03-18")}, None),
          ("AACR", "바이오", ("04-17", "04-22"), {2027: ("04-02", "04-07")}, None),
          ("컴퓨텍스", "반도체 로봇 온디바이스AI", ("06-02", "06-05"), {2027: ("06-01", "06-04")}, None),
          ("ASCO", "바이오", ("05-29", "06-02"), {2027: ("06-04", "06-08")}, None),
          ("BIO USA", "바이오 비만", ("06-16", "06-19"), {2027: ("06-07", "06-10")}, None),
          ("애플 WWDC", "스마트폰 온디바이스AI", ("06-08", "06-12"), {}, None),
          ("IFA", "로봇 스마트폰", ("09-04", "09-08"), {2027: ("09-03", "09-07")}, None),
          ("애플 신제품 발표", "스마트폰", ("09-08", "09-12"), {}, None),
          ("도쿄게임쇼", "게임", ("09-24", "09-28"), {2027: ("09-16", "09-20")}, None),
          ("서울 ADEX", "방산 우주", ("10-19", "10-24"), {2027: ("10-19", "10-24")}, 1),
          ("지스타", "게임", ("11-13", "11-16"), {}, None)]


def black_friday(y: int) -> date:
    """11월 넷째 목요일(추수감사절) 다음 날."""
    d = date(y, 11, 1)
    return d + timedelta((3 - d.weekday()) % 7 + 21 + 1)


def events(y: int) -> list[tuple[date, date, str, list[str], bool]]:
    """그해 행사: (시작, 끝, 이름, 이슈 묶음, 날짜를 확인했는지)."""
    out = []
    for name, keys, rough, real, odd in EVENTS:
        if odd is not None and y % 2 != odd:
            continue
        a, b = real.get(y, rough)
        out.append((date.fromisoformat(f"{y}-{a}"), date.fromisoformat(f"{y}-{b}"), name, keys.split(), y in real))
    bf = black_friday(y)
    out.append((bf, bf + timedelta(3), "블랙프라이데이", ["유통", "화장품", "의류"], True))
    return out


def issues(day: str, news: dict | None) -> dict[str, str]:
    """이슈 묶음 → 이유: 30일 안에 시작하거나 진행 중인 큰 행사, 최근 5일 뉴스 제목에 3번 넘게 나온 낱말."""
    out, d0 = {}, date.fromisoformat(day)
    for s_, e_, name, keys, sure in sorted(events(d0.year) + events(d0.year + 1)):
        if 0 <= (s_ - d0).days <= 30 or s_ <= d0 <= e_:
            for k in keys:
                out.setdefault(k, f"{name}({s_.month}/{s_.day}{'' if sure else '쯤'}) 앞두고" if d0 < s_ else f"{name} 진행 중")
    since = (d0 - timedelta(5)).isoformat()
    titles = [x.get("t", "") for k in ("market", "stocks") for x in (news or {}).get(k, []) if str(x.get("w", ""))[:10] >= since]
    for key, pat in ISSUE_WORDS.items():
        n = sum(bool(re.search(pat, t)) for t in titles)
        if n >= 3:
            out.setdefault(key, f"최근 5일 관련 뉴스 {n}건")
    return out


def play(day: str) -> dict | None:
    """지금 들어갈 수 있는(또는 들고 있어야 하는) 확인된 행사: 이름, 이슈 묶음, 파는 날, 이유."""
    d0 = date.fromisoformat(day)
    for s_, e_, name, keys, sure in sorted(events(d0.year) + events(d0.year + 1)):
        if name not in PLAYS:
            continue
        out = e_ if PLAYS[name] == "end" else s_ - timedelta(1)
        while out.weekday() > 4:
            out -= timedelta(1)
        if s_ - timedelta(PLAY_LEAD) <= d0 < out:
            return dict(name=name, keys=keys, out=out.isoformat(), why=f"{name}({s_.month}/{s_.day}{'' if sure else '쯤'}) 앞두고",
                        how="행사 끝나는 날 정리" if PLAYS[name] == "end" else "행사 시작 전 정리")
    return None


def members(themes: list, keys: list[str]) -> set[str]:
    return {c for name, cs in themes for k in keys if re.search(GROUPS.get(k, re.escape(k)), name) for c in cs}


def issue_map(themes: list, iss: dict) -> dict[str, str]:
    """종목 → 이슈 이유. 테마 이름이 이슈 묶음에 들면 그 테마의 종목."""
    out = {}
    for name, cs in themes:
        hit = next((k for k in iss if re.search(GROUPS.get(k, re.escape(k)), name)), None)
        if hit:
            for c in cs:
                out.setdefault(c, f"{iss[hit]} {short(name)}")
    return out


def etf_close(code: str) -> pd.Series | None:
    """ETF 일봉 종가(한국 날짜). 받지 못하면 None."""
    for _ in range(3):
        try:
            x = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS", params=dict(range="2y", interval="1d"),
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json()["chart"]["result"][0]
            s = pd.Series(x["indicators"]["quote"][0]["close"], index=(pd.to_datetime(x["timestamp"], unit="s") + pd.Timedelta(hours=9)).strftime("%Y-%m-%d")).dropna()
            s = s[~s.index.duplicated(keep="last")]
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


def open_day(d: date) -> bool:
    return d.weekday() < 5 and d.isoformat() not in config.HOLIDAYS


def day_gap(a: str, b: str) -> int:
    """a 다음 날부터 b까지 거래일 수."""
    d, n = date.fromisoformat(a), 0
    while d < date.fromisoformat(b) and n < 400:
        d += timedelta(1)
        n += open_day(d)
    return n


def after(day: str, n: int = 1) -> str:
    """n거래일 뒤 날짜."""
    d = date.fromisoformat(day)
    while n > 0:
        d += timedelta(1)
        n -= open_day(d)
    return d.isoformat()


def short(name: str) -> str:
    """테마 이름을 짧게. 괄호 안이 짧으면(보안(정보)) 남기고, 길면(2차전지(LEP,리튬인산철)) 뺍니다."""
    name = re.sub(r"\(([^)]{7,})\)", "", name)
    return re.sub(r"\s+", " ", name).strip()[:12]


SECTORS = ["반도체", "전력", "원자력", "방산", "조선", "우주", "로봇", "2차전지", "바이오", "제약", "자동차", "MLCC", "화장품", "게임", "인터넷",
           "은행", "보험", "증권", "지주", "항공", "해운", "건설", "철강", "화학", "정유", "통신", "음식료", "유통", "엔터", "보안", "카지노", "AI"]


def theme_of(codes, themes: list, r20: pd.Series, ind: pd.Series | None = None) -> dict[str, str]:
    """종목의 대표 업종 이름: 속한 테마 이름에 큰 업종 낱말이 있으면 그 낱말(앞에 있을수록 먼저), 없으면 최근 한 달 가장 강한 테마."""
    strength = [(short(n), float(r20.reindex(c).median())) for n, c in themes]
    best, sect = {}, {}
    for (n, s), (raw, c) in zip(strength, themes):
        k = next((q for q, w in enumerate(SECTORS) if w in raw), None)
        for x in c:
            if k is not None and (x not in sect or k < sect[x]):
                sect[x] = k
            if np.isfinite(s) and (x not in best or s > best[x][1]):
                best[x] = (n, s)
    hold = set() if ind is None else set(ind.index[ind.astype(str).str.contains("기타 금융")])      # 지주회사는 업종 이름이 '기타 금융업'
    return {c: SECTORS[sect[c]] if c in sect else "지주사" if c in hold else best[c][0] for c in codes if c in sect or c in best or c in hold}


def etf_ret(s: pd.Series | None, a: str, b: str) -> float:
    """ETF a 날짜 종가 → b 날짜 종가 수익. 자료가 없으면 0."""
    if s is None:
        return 0.
    pa, pb = s[s.index <= a], s[s.index <= b]
    return float(pb.iloc[-1] / pa.iloc[-1] - 1) if len(pa) and len(pb) else 0.


def market_up(m, c: pd.DataFrame, old: dict | None, s: pd.Series | None = None) -> tuple[bool, float | None]:
    """KODEX 200이 200일 평균 위인지와 그 거리. 받지 못하면 큰 종목 시가총액 가중으로 대신 계산."""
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


# ── 점수 ──
def prepare(W: pd.DataFrame) -> dict:
    """W: cells.base()의 표(전 종목의 새 시세 변수, 공시·재무, 하루 늦은 수급)."""
    v = cells.load("long")
    lost = [c for x in v["models"].values() for c in x["cols"] if c[:2] not in ("t_", "g_") and c not in W]
    if lost:
        raise RuntimeError(f"변수 없음: {lost[:3]}")
    return dict(v=v, W=W)


def order(far: dict, tech, ok: pd.Series, group: pd.DataFrame) -> dict:
    """each: 살 수 있는 종목 × 모델마다의 그날 순위, why(종목들): 고른 이유."""
    v, codes = far["v"], ok.index[ok.fillna(False)]
    X = cells.table(far["W"], tech, group, codes)
    E = cells.encode(X, v["edges"])
    each = pd.DataFrame({k: cells.score(dict(models={k: x}), E)[0] for k, x in v["models"].items()})
    return dict(each=each, why=lambda cs: cells.reasons(v, X, E, cs))


class Board:
    """그날의 지표판: 수익 지수, 후보, 점수."""

    def __init__(self, c: pd.DataFrame, info: pd.DataFrame, fin: dict, day: str, each: pd.DataFrame | None = None):
        ap = index_of(c)
        self.ap, self.day, self.cf = ap, day, c.ffill()
        self.close, self.a = self.cf.iloc[-1], ap.iloc[-1]
        self.r20 = ap.iloc[-1] / ap.iloc[-21] - 1
        rows = {k: [x for x in v if x[0] <= day] for k, v in fin.items()}
        self.op = pd.Series({k: v[-1][1] for k, v in rows.items() if v and v[-1][1] is not None}, dtype=float).reindex(c.columns)
        self.gop = pd.Series({k: v[-1][1] / v[-5][1] - 1 for k, v in rows.items() if len(v) >= 5 and v[-1][1] is not None and v[-5][1] and v[-5][1] > 0}, dtype=float)
        mc = info.Marcap.reindex(c.columns)
        self.mc = mc
        self.ind = info.Industry.reindex(c.columns).fillna("").astype(str) if "Industry" in info else pd.Series("", c.columns)
        self.halt = info.Halted.reindex(c.columns).fillna(True).astype(bool)
        common = pd.Series(c.columns.str[-1] == "0", c.columns)       # 우선주(끝자리 0이 아님)는 뺌
        self.rank = mc.where(common & self.close.notna()).rank(ascending=False)
        pool = common & ~self.halt & (self.close >= 2000) & (mc >= SMALL) & ~(self.op <= 0) & ~pd.Series(c.columns.isin(list(EXCLUDE)), c.columns)
        s = None if each is None else each.reindex(c.columns).where(pool)
        self.s = pd.Series(np.nan, c.columns) if s is None else s.rank(pct=True).mean(axis=1, skipna=False)
        self.big = pool & (self.rank <= CORE["top"]) & self.s.notna()          # 대형 후보
        self.mid = pool & (self.rank > CORE["top"]) & (mc >= ACT["min_cap"]) & self.s.notna()      # 테마 후보

    def at(self, c: str, d: str) -> float:
        """그 날짜(없으면 그 뒤 첫날) 수익 지수. 자료 창이 움직여도 같은 비율이 나오도록 날짜로 저장합니다."""
        s = self.ap[c]
        s = s[s.index >= d]
        return float(s.iloc[0]) if len(s) else float(self.ap[c].iloc[0])

    def entry(self, c: str, p: dict) -> float:
        """산 값의 수익 지수. of: 산 날의 시가 ÷ 종가(시가에 샀으므로)."""
        return self.at(c, p["in"]) * p.get("of", 1.)

    def best(self, zone: pd.Series) -> list[str]:
        return list(self.s[zone].sort_values(ascending=False, kind="stable").index)


def choose(b: Board, hot: dict, ev: dict | None = None, mem: set | None = None, stay: str | None = None, skip=()) -> list[dict]:
    """지금 고른다면: [c, g(big, mid), k(issue, pick), why, ev, out]. stay: 행사까지 들고 가는 중인 이슈 칸 종목, skip: 오늘 판 종목."""
    got, used, free = [], set(), ~b.mc.index.isin(list(skip))

    def take(c, g, k="pick", **x):
        got.append(dict(c=c, g=g, k=k, **x))
        if g == "mid" and b.ind.get(c, ""):
            used.add(b.ind[c])
    if stay:
        used |= {b.ind.get(stay, "")} - {""}
    elif ev and mem and len(cand := b.mc[(b.big | b.mid) & free & b.mc.index.isin(list(mem))]):
        take(cand.idxmax(), "mid", "issue", ev=ev["name"], out=ev["out"], why=ev["why"])
    elif cand := b.best(b.mid & free & b.mc.index.isin(list(hot))):
        take(cand[0], "mid", why=hot[cand[0]])
    gone = {x["c"] for x in got} | {stay, *skip}
    for c in [x for x in b.best(b.big) if x not in gone][:CORE["n"]]:
        take(c, "big")
    room = ACT["n"] - bool(stay) - sum(x["g"] == "mid" for x in got)
    for c in b.best(b.mid):
        if room <= 0:
            break
        if c in gone or (b.ind[c] and b.ind[c] in used):
            continue
        take(c, "mid")
        room -= 1
    return got


# ── 하루치 판단과 장부 ──
def step(b: Board, state: dict, names: pd.Series, hot: dict | None = None, ev: dict | None = None, mem: set | None = None, why=None) -> dict:
    """오늘 종가로 정할 매매. state["pos"]를 고치고, 다음 거래일 시가에 할 일을 state["plan"]에 적습니다. 바뀐 것(산 것, 판 것, 덜어낼 것)을 돌려줍니다."""
    pos, day, hot, bought, sold = state.setdefault("pos", {}), b.day, hot or {}, [], []
    for c, p in pos.items():
        p["nan"] = 0 if np.isfinite(b.a.get(c, np.nan)) and not b.halt.get(c, True) else p.get("nan", 0) + 1
    ready = b.s.notna().sum() >= LEAST                           # 점수를 만들지 못한 날은 다시 고르지 않고 다음 날로 미룸
    turn = ready and (state.get("ver") != VER or not state.get("picked") or day_gap(state["picked"], day) >= EVERY)
    for c, p in pos.items():
        if p["nan"] > 20:
            sold.append((c, "20일 넘게 거래정지"))
        elif p.get("k") == "issue" and p.get("ev"):
            if day >= p["out"]:
                sold.append((c, f"{p['ev']} {'끝나' if PLAYS.get(p['ev']) == 'end' else '시작 전에'} 정리"))
            elif b.a[c] < b.entry(c, p) * (1 - ISSUE["loss"]):
                sold.append((c, f"산 값에서 {ISSUE['loss']:.0%} 넘게 빠짐"))
    gone = {c for c, _ in sold}
    bk = state.setdefault("book", dict(cash=1.0, hold={}, etf=None))
    nav = bk["cash"] + sum(bk["hold"].values())
    stay = next((c for c, p in pos.items() if p.get("k") == "issue" and p.get("ev") and c not in gone), None)
    for c in gone:                                               # 한 번 끝낸 행사에는 다시 들어가지 않음
        if pos[c].get("ev"):
            state["evdone"] = pos[c]["out"]
    if ev and ev["out"] == state.get("evdone"):
        ev = None
    if ready and (turn or len(pos) - len(gone) < N):
        pick = choose(b, hot, ev, mem, stay, gone)
        if turn:                                                 # 여섯 자리를 모두 다시. 또 뽑힌 종목은 그대로 들고 감
            new = {x["c"] for x in pick}
            sold += [(c, "4주마다 다시 고르기" if state.get("ver") == VER else "새 방식으로 다시 고름") for c in pos if c not in new | gone | {stay}]
            state["picked"] = day
        else:                                                    # 사이에 빈 자리만 채움
            held = set(pos) - gone
            room = {"big": CORE["n"] - sum(pos[c].get("g") == "big" for c in held), "mid": ACT["n"] - sum(pos[c].get("g") != "big" for c in held)}
            inds = {b.ind.get(c, "") for c in held if pos[c].get("g") != "big"} - {""}
            pick = [x for x in pick if x["c"] not in held | gone and (x["g"] == "big" or b.ind.get(x["c"], "") not in inds)]
            pick = [x for g in room for x in [y for y in pick if y["g"] == g][:max(0, room[g])]]
        out = {c for c, _ in sold}
        money = (bk["cash"] + sum(bk["hold"].get(c, 0.) for c in out)) / nav      # 새 종목을 살 수 있는 몫
        reason = why([x["c"] for x in pick]) if why and pick else {}
        for x in pick:
            c = x.pop("c")
            x["ws"] = [[t, v] for t, v in reason.get(c, []) if v > 0][:4]
            if c in pos and c not in out:                        # 또 뽑힌 종목: 산 날과 산 값은 그대로
                pos[c].pop("why", None)
                pos[c].update(x)
                continue
            w = CORE["w"] if x["g"] == "big" else ACT["w"]
            if money < CASH:
                continue
            money -= w
            pos[c] = dict({"in": day}, e=float(b.close[c]), w=w, new=1, **x)
            bought.append(c)
    was = {c: (names.get(c, c), float(b.a.get(c, np.nan) / b.entry(c, pos[c]) - 1)) for c, _ in sold}
    for c, _ in sold:
        pos.pop(c, None)
    late = (state.get("plan") or {}).get("sell", [])              # 거래가 멈춰 아직 팔지 못한 것
    trim = [(c, round(v / nav, 4)) for c, v in bk["hold"].items() if c in pos and v > CAP * nav]
    state["plan"] = dict(d=day, sell=[*late, *([c, why_] for c, why_ in sold)], buy=[[c, pos[c]["w"]] for c in bought], trim=[c for c, _ in trim])
    return dict(bought=bought, sold=[[c, w, round(was[c][1], 4) if np.isfinite(was[c][1]) else None] for c, w in sold], trim=trim)


def trade(bk: dict, plan: dict, px: dict) -> list[str]:
    """정한 매매를 장부에(장부는 이미 사고파는 값으로 맞춰 둔 상태). px: 종목 → 그날 시가. 빈칸이면 거래가 없는 날이라 넘어갑니다. 팔린 종목 코드를 돌려줍니다."""
    nav = bk["cash"] + sum(bk["hold"].values())
    can, done = (lambda c: np.isfinite(px.get(c, np.nan))), []
    for c, _ in plan["sell"]:
        if c in bk["hold"] and can(c):
            bk["cash"] += bk["hold"].pop(c) * (1 - COST)
            done.append(c)
    for c in plan["trim"]:
        x = bk["hold"].get(c, 0.) - CAP * nav
        if x > 0 and can(c):
            bk["hold"][c] -= x
            bk["cash"] += x * (1 - COST)
    for c, w in plan["buy"]:
        amt = min(nav * w, bk["cash"])
        if amt > 0 and can(c) and c not in bk["hold"]:
            bk["hold"][c], bk["cash"] = amt * (1 - COST), bk["cash"] - amt
    return done


def roll(state: dict, b: Board, px: dict, etfs: dict, names: pd.Series) -> None:
    """장부를 지난 판단일 종가에서 오늘 종가로. 지난밤 정한 매매는 그 다음 첫 거래일 시가에 한 것으로 적습니다. px: 화면용 시세(Open, Close)."""
    bk, prev, plan = state.get("book"), state.get("day"), state.get("plan")
    if not bk or not prev or prev >= b.day:
        return
    to = lambda c, x, y: y / x if np.isfinite(y / x) else 1.
    if plan and (plan["sell"] or plan["buy"] or plan["trim"]):
        e = next((str(d)[:10] for d in px["Open"].index if str(d)[:10] > plan["d"]), b.day)
        of = (px["Open"].loc[e] / px["Close"].loc[e]).reindex(b.ap.columns)                # 그날 시가 ÷ 종가. 거래가 없으면 빈칸
        at = {c: b.at(c, e) * of.get(c, np.nan) if c in b.ap.columns else np.nan for c in {*bk["hold"], *(c for c, _ in plan["buy"])}}
        for c in bk["hold"]:
            if np.isfinite(at[c]):
                bk["hold"][c] *= to(c, b.at(c, prev), at[c])
        why = dict(plan["sell"])
        ins = {c: state.get("left", {}).get(c) for c in why}
        for c in trade(bk, plan, at):
            p = ins.get(c)
            if p:                                                # 판 매매의 결과를 실제 시가로
                state.setdefault("trades", []).append([c, str(names.get(c, c)), p["in"], e, round(float(at[c] / (b.at(c, p["in"]) * p.get("of", 1.)) - 1), 4), why[c]])
        for c, _ in plan["buy"]:
            if c in bk["hold"]:
                state["pos"][c].update({"in": e}, of=round(float(of[c]), 6), e=float(px["Open"].loc[e][c]))
                state["pos"][c].pop("new", None)
            else:                                                # 사기로 한 날 거래가 멈춘 종목은 빈 자리로 돌림
                state["pos"].pop(c, None)
        for c in bk["hold"]:
            bk["hold"][c] *= to(c, at[c] if np.isfinite(at[c]) else b.at(c, prev), b.a[c]) if c in b.ap.columns else 1.
        state["plan"] = dict(d=plan["d"], sell=[x for x in plan["sell"] if x[0] in bk["hold"]], buy=[], trim=[])
        state["trades"] = state.get("trades", [])[-40:]
    else:
        for c in bk["hold"]:
            if c in b.ap.columns:
                bk["hold"][c] *= to(c, b.at(c, prev), b.a[c])
    bk["cash"] *= 1 + etf_ret(etfs.get(bk.get("etf")), prev, b.day)


def upto(s: pd.Series | None, day: str) -> float | None:
    """그 날짜까지의 마지막 값(그 뒤 값은 보지 않음)."""
    s = None if s is None else s[s.index <= day]
    return float(s.iloc[-1]) if s is not None and len(s) else None


def mend(state: dict, b: Board, etfs: dict) -> bool:
    """예전 판은 저녁 자료가 하루 앞의 것으로 되돌아가면 같은 날을 다시 굴려 수익을 두 번 셌습니다. 처음 산 뒤 바뀐 종목이 없을 때, 산 값부터 날마다 한 번씩만 다시 굴립니다."""
    nav, pos = state.get("nav", []), state.get("pos", {})
    days = [x[0] for x in nav]
    if days == sorted(set(days)) or state.get("trades") or not pos or any(p["in"] != days[0] or c not in b.ap.columns for c, p in pos.items()):
        return False
    first = next((i for i, d in enumerate(days) if d != days[0]), len(days))
    base, out = nav[first - 1][1], []                          # 산 날의 값(살 때 비용을 뺀 것)
    for d in sorted(set(days)):
        hold = {c: base * p["w"] * b.at(c, d) / b.at(c, days[0]) for c, p in pos.items()}
        cash = base * (1 - sum(p["w"] for p in pos.values()))
        out.append([d, round(cash + sum(hold.values()), 6), upto(etfs.get("069500"), d) or next(x[2] for x in nav if x[0] == d)])
    state["nav"], state["book"] = out, dict(cash=max(0., cash), hold=hold, etf=state["book"].get("etf"))
    return True


def shares(state: dict) -> dict[str, float]:
    """정한 매매까지 다 했다고 볼 때의 비중."""
    bk = json.loads(json.dumps(state.get("book") or dict(cash=1., hold={})))
    trade(bk, state.get("plan") or dict(sell=[], buy=[], trim=[]), {c: 1. for c in {*bk["hold"], *state.get("pos", {})}})
    nav = bk["cash"] + sum(bk["hold"].values())
    return {c: v / nav for c, v in bk["hold"].items()} if nav > 0 else {}


# ── 화면과 알림 ──
def lines(b: Board, c: str, p: dict) -> list:
    """파는 가격선(지금 종가 기준 원). [이름, 가격, 지금보다 몇 % 아래]. 행사까지 들고 가는 이슈 칸에만 있습니다."""
    if p.get("k") != "issue" or not p.get("ev"):
        return []
    v = b.entry(c, p) * (1 - ISSUE["loss"]) / b.a[c] * b.close[c]
    return [[f"산 값에서 {ISSUE['loss']:.0%} 빠지면", int(round(v)), round(float(v / b.close[c] - 1), 4)]]


def view(b: Board, state: dict, up: bool, gap, info: pd.DataFrame, themes: list, change: dict, hot: dict | None = None, iss: dict | None = None, soon: list | None = None) -> dict:
    """화면과 알림에 쓰는 내용. soon: 지금 다시 고른다면 뽑힐 종목(choose의 결과)."""
    pos, now, hot = state["pos"], shares(state), hot or {}
    th = theme_of(list(b.mc.index), themes, b.r20, info.Industry if "Industry" in info else None)
    tag = lambda c: th.get(c, "지주사" if "기타 금융" in b.ind.get(c, "") else str(b.ind.get(c, ""))[:8])
    nm, buy = (lambda c: str(info.Name.get(c, c))), after(b.day)
    rows = []
    for c, p in sorted(pos.items(), key=lambda x: (x[1].get("g", "mid") != "big", x[1].get("k") != "issue", x[1]["in"])):
        ln, r, n = lines(b, c, p), float(b.a[c] / b.entry(c, p) - 1), day_gap(p["in"], b.day)
        room = -ln[0][2] if ln else None
        st = 2 if room is not None and room < .03 else int(r <= -FELL)
        if p.get("new"):
            one = f"{buy[5:].replace('-', '/')} 아침 시가에 삽니다"
        elif p.get("k") == "issue":
            one = f"{p.get('why', '')} · {p['out'][5:].replace('-', '/')} {'행사 끝나는 날' if PLAYS.get(p.get('ev')) == 'end' else '행사 시작 전'} 정리"
        else:
            one = f"{n + 1}거래일째" + (f". 산 값에서 {-r:.0%} 빠졌지만 다시 고르는 날까지 들고 갑니다" if st else "")
        g = b.gop.get(c)
        rows.append(dict(c=c, n=nm(c), th=tag(c), w=round(now.get(c, p["w"]), 4), e=int(round(p["e"])), px=int(round(b.close[c])), d=p["in"], r=round(r, 4), st=st, one=one, ln=ln, room=None if room is None else round(room, 4),
                         k=p.get("k", "pick"), g=p.get("g", "mid"), new=int(bool(p.get("new"))), iss=hot.get(c), ev=p.get("ev"), out=p.get("out"), why=p.get("why"), ws=p.get("ws") or [],
                         op=None if g is None or not np.isfinite(g) else round(float(g), 3), note=note(b, c, p, r), sp=[int(round(v)) for v in b.cf[c].iloc[-63:].tolist() if np.isfinite(v)]))
    rest = round(1 - sum(x["w"] for x in rows), 4)
    etf = ["069500", ETFS["069500"], rest, "시장 오름세: 빈 자리는 코스피200"] if up else ["153130", ETFS["153130"], rest, "시장 내림세: 빈 자리는 단기채권"]
    wait = [dict(c=x["c"], n=nm(x["c"]), th=tag(x["c"]), cond="대형" if x["g"] == "big" else "테마", r20=round(float(b.r20[x["c"]]), 3)) for x in soon or [] if x["c"] not in pos][:5]
    tops = sorted(((short(n), float(b.r20.reindex(cs).median())) for n, cs in themes if len(cs) >= 5), key=lambda x: -x[1] if np.isfinite(x[1]) else 9)[:3]
    nav, live = state.get("nav", []), None
    if nav:
        k0 = next((x[2] for x in nav if x[2]), None)
        pts = [[d, round(v / nav[0][1] - 1, 4), round(k / k0 - 1, 4) if k and k0 else None] for d, v, k in nav]
        live = dict(start=nav[0][0], pts=pts[-260:], ret=pts[-1][1], k2=pts[-1][2])
        s = next((x for x in nav if x[0] >= state.get("since", "9")), None)      # 4주 방식으로 바꾼 뒤만 따로
        if s:
            live["now"] = dict(start=s[0], ret=round(nav[-1][1] / s[1] - 1, 4), k2=round(nav[-1][2] / s[2] - 1, 4) if nav[-1][2] and s[2] else None)
    due = after(state["picked"], EVERY) if state.get("picked") else None
    return dict(v=2, by=VER, day=b.day, buy=buy, up=up, gap=None if gap is None else round(gap, 4), next=due, left=day_gap(b.day, due) if due and due > b.day else 0, pos=rows, etf=etf, wait=wait,
                tops=[[n, round(s, 4)] for n, s in tops], sold=state.get("trades", [])[-6:][::-1], bought=[nm(c) for c in change["bought"]], out=[[nm(c), w, r] for c, w, r in change["sold"]],
                trim=[[nm(c), v] for c, v in change.get("trim", [])], res=RESULT, n=N, slot=SLOT, cap=CAP, every=EVERY, core=CORE, act=ACT, issue=ISSUE, issues=sorted(set((iss or {}).values()))[:6], live=live, profile=PROFILE)


def pct(x) -> int | None:
    return None if x is None or not np.isfinite(x) else int(round(x * 100))


def note(b: Board, c: str, p: dict, r: float) -> str:
    """규칙으로 만든 오늘의 읽기(소식과 일정은 화면에서 덧붙임)."""
    out, r20, g = [], b.r20.get(c, np.nan), b.gop.get(c)
    if np.isfinite(r20):
        out.append(f"최근 한 달 {r20:+.1%}로 장기 후보 가운데 {'강한' if r20 > b.r20[b.big | b.mid].median() else '약한'} 편입니다.")
    if g is not None and np.isfinite(g):
        out.append(f"1년 영업이익은 1년 전보다 {g:+.0%}입니다.")
    if r <= -FELL and not p.get("new"):
        out.append("많이 빠졌지만 값으로는 팔지 않습니다. 과거에는 손절을 넣으면 성적이 더 나빠졌습니다.")
    return " ".join(out)


def read(path=None) -> dict | None:
    f = path or FILE
    return json.loads(f.read_text(encoding="utf-8")).get("view") if f.exists() else None


EARN_FILE = CACHE / "marks" / "earn_next.json"
DEADLINES = ("03-31", "05-15", "08-14", "11-14")       # 사업·분기보고서 마감(이 날이 휴일이면 다음 영업일)


def guess_earn(past: list[str], day: str) -> tuple[str, bool]:
    """지난 잠정실적 공시일들로 다음 발표일 짐작: 지난해 같은 분기 날짜 + 52주(같은 요일). 이미 지난 분기는 건너뜀.
    잠정실적을 내지 않는 회사는 보고서 마감일(늦어도 이날까지)."""
    d0 = date.fromisoformat(day)
    done = [date.fromisoformat(p) for p in past]
    cand = sorted(p + timedelta(364) for p in done if p + timedelta(364) >= d0 and not any(0 <= (d0 - q).days <= 45 and abs((p + timedelta(364) - q).days) < 50 for q in done))
    if cand and (cand[0] - d0).days <= 120:
        return cand[0].isoformat(), True
    nxt = min(date.fromisoformat(f"{y}-{md}") for y in (d0.year, d0.year + 1) for md in DEADLINES if date.fromisoformat(f"{y}-{md}") >= d0)
    return nxt.isoformat(), False


def earn_next(codes: list[str], day: str) -> dict[str, tuple[str, bool]]:
    """들고 있는 종목의 다음 실적 발표 짐작 {코드: (날짜, 잠정실적 기준인지)}. DART 키가 없으면 비움. 하루 한 번만 조회."""
    import os
    from . import finance, news
    key = os.getenv("DART_API_KEY")
    old = json.loads(EARN_FILE.read_text(encoding="utf-8")) if EARN_FILE.exists() else {}
    if old.get("day") == day and set(codes) <= set(old.get("past", {})):
        past = old["past"]
    elif not key:
        return {}
    else:
        past, corp = dict(old.get("past", {}) if old.get("day") == day else {}), {}
        try:
            corp = finance.corps(key)
        except Exception as e:          # noqa: BLE001  DART가 안 되면 실적 날짜만 빠짐
            print(f"  실적 날짜: 회사 코드를 받지 못했습니다({type(e).__name__})")
        d0 = date.fromisoformat(day)
        for c in codes:
            if c in past or c not in corp:
                continue
            try:
                j = requests.get("https://opendart.fss.or.kr/api/list.json", timeout=15, params=dict(
                    crtfc_key=key, corp_code=corp[c], bgn_de=(d0 - timedelta(420)).strftime("%Y%m%d"), end_de=d0.strftime("%Y%m%d"),
                    pblntf_detail_ty="I002", page_count=100)).json()
            except (requests.RequestException, ValueError) as e:
                print(f"  실적 날짜를 받지 못했습니다: {type(e).__name__}")      # 주소에 키가 있어 내용은 적지 않음
                continue
            if j.get("status") not in ("000", "013"):
                continue
            past[c] = sorted({f"{x['rcept_dt'][:4]}-{x['rcept_dt'][4:6]}-{x['rcept_dt'][6:]}" for x in j.get("list", [])
                              if news.EARN.search(x.get("report_nm", "")) and "정정" not in x.get("report_nm", "")})
        EARN_FILE.parent.mkdir(parents=True, exist_ok=True)
        EARN_FILE.write_text(json.dumps(dict(day=day, past=past)), encoding="utf-8")
    return {c: guess_earn(past[c], day) for c in codes if c in past}


def update(m, fin: dict, themes: list, hist: pd.DataFrame | None = None, log=print, etfs: dict | None = None, rank: dict | None = None) -> dict | None:
    """그날 종가로 한 번만 판단하고(같은 날 다시 돌면 화면만 다시 만듦) 화면 내용을 돌려줍니다. rank: order()의 결과. 없으면 다시 고르지 않고 들고만 갑니다."""
    state = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
    c = hist if hist is not None else history(m)
    if len(c) < 60:
        log(f"  장기 칸: 시세가 {len(c)}일뿐이라 건너뜁니다(60일 필요).")
        return state.get("view")
    day = str(m.dates[-1])[:10]
    if state.get("day") and day < state["day"]:                # 저녁 자료가 아직 어제 것이면 건드리지 않음(같은 날을 두 번 세지 않게)
        log(f"  장기 칸: 자료가 {day}로 되돌아가 있어 {state['day']}에 정한 것을 그대로 둡니다.")
        return state.get("view")
    news_f = CACHE.parent / "site" / "news.json"
    iss = issues(day, json.loads(news_f.read_text(encoding="utf-8")) if news_f.exists() else None)
    hot, ev = issue_map(themes, iss), play(day)
    mem = members(themes, ev["keys"]) if ev else set()
    b = Board(c, m.info, fin, day, rank and rank["each"])
    etfs = etfs if etfs is not None else {k: etf_close(k) for k in ETFS}
    up, gap = market_up(m, c, state, etfs.get("069500"))
    if mend(state, b, etfs):
        log("  장기 칸: 같은 날을 두 번 센 실전 기록을 다시 계산했습니다.")
    ready = b.s.notna().sum() >= LEAST
    if state.get("day") == day and (state.get("ver") == VER or not ready):
        change = state.get("change", dict(bought=[], sold=[], trim=[]))
    else:
        for x, p in state.get("pos", {}).items():              # 판 뒤 결과를 적을 때 쓸 산 날과 산 값
            state.setdefault("left", {})[x] = {k: p[k] for k in ("in", "of") if k in p}
        roll(state, b, m.px, etfs, m.info.Name)
        change = step(b, state, m.info.Name, hot, ev, mem, rank and rank["why"])
        bk = state["book"]
        bk["etf"] = "069500" if up else "153130"
        row = [day, round(bk["cash"] + sum(bk["hold"].values()), 6), upto(etfs.get("069500"), day)]
        state["nav"] = [x for x in state.get("nav", []) if x[0] < day] + [row]
        if ready:
            if state.get("ver") != VER:
                state["since"] = day
            state["ver"] = VER
        keep = {*state["pos"], *(x for x, _ in state["plan"]["sell"])}
        state["left"] = {k: v for k, v in state.get("left", {}).items() if k in keep and isinstance(v, dict)}
        state.update(day=day, up=up, change=change)
    now = choose(b, hot, ev if ev and ev["out"] != state.get("evdone") else None, mem) if ready else None      # 오늘 다시 고른다면
    LAST.clear()
    LAST.update(b=b, day=day, state=state, etfs=etfs, up=up, ready=ready, hot=hot, ev=ev, mem=mem)
    v = state["view"] = view(b, state, up, gap, m.info, themes, change, hot, iss, now)
    v["new"] = bool(change["bought"] or change["sold"] or change.get("trim"))
    ed = earn_next([x["c"] for x in v["pos"]], day)
    for x in v["pos"]:
        if x["c"] in ed:
            x["ed"] = list(ed[x["c"]])
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    log(f"  장기 칸: {len(state['pos'])}종목, 다시 고르는 날 {v['next']}" + (f", 산 것 {len(change['bought'])}, 판 것 {len(change['sold'])}" if v["new"] else "") + ("" if ready else " (점수를 만들지 못해 그대로 둠)"))
    return v


def message(v: dict, site: str = "") -> str:
    """그날 정한 매매를 텔레그램으로. 사기·팔기·덜어내기를 한눈에 보이게."""
    import html
    esc, num, d_ = html.escape, "①②③④⑤⑥⑦⑧⑨⑩", (lambda x: x[5:].replace("-", "/"))
    tag = lambda n: "#" + (q := re.sub(r"[^0-9A-Za-z가-힣_]", "", n)) + ("" if q == n else f" ({n})")      # 해시태그에는 &나 빈칸을 쓸 수 없음
    bar = "🏛️🏛️🏛️🏛️🏛️🏛️"
    out = [bar, "", f"✅ <b>KOSCAN 장기 추천</b>  {d_(v['day'])} 종가 기준", f"⏰ <b>{d_(v['buy'])} 아침 시가</b>에 사고팝니다"]
    buy = [x for x in v["pos"] if x["n"] in v["bought"]]
    if buy:
        out += ["", "➡️➡️ <b>매수</b> 👈👈", ""]
        for q, x in enumerate(buy):
            kind = f"이슈 칸 · {x.get('why') or ''} · {d_(x['out'])} 정리 예정" if x.get("ev") else ("대형 주도주" if x.get("g") == "big" else "테마 대표주") + (" · " + x["iss"] if x.get("iss") else "")
            out += [num[q % 10], f"🎯 종목명 : <b>{esc(tag(x['n']))}</b>", f"💵 매수가 : 아침 시가 ({d_(v['day'])} 종가 {x['px']:,}원)",
                    f"😨 정리선 : {x['ln'][0][1]:,}원 ({esc(x['ln'][0][0].replace(' 빠지면', ''))})" if x["ln"] else f"📆 다시 고르는 날 : {d_(v['next'])} (그때까지 값으로 팔지 않음)",
                    f"📊 비중 : {round(x['w'] * 200) / 2:g}%", f"💡 {esc(x['th'])} {esc(kind)}", ""]
    if v["out"]:
        out += ["", "⬅️⬅️ <b>매도</b> 👉👉", ""]
        for q, (n, why, *r) in enumerate(v["out"]):
            out += [num[q % 10], f"🎯 종목명 : <b>{esc(tag(n))}</b>", f"💵 매도 : {d_(v['buy'])} 아침 시가에 정리", f"📉 이유 : {esc(why)}"] + ([f"📊 결과 : 산 뒤 {r[0] * 100:+.1f}% ({d_(v['day'])} 종가)"] if r and r[0] is not None else []) + [""]
    if v.get("trim"):
        out += ["", "✂️ <b>덜어내기</b> (한 종목 최대 20%)", ""] + [f"🎯 <b>{esc(tag(n))}</b> : 지금 약 {s_ * 100:.0f}% → 20%로" for n, s_ in v["trim"]] + [""]
    out += ([f"🧺 빈 자리 : {esc(v['etf'][1])} {v['etf'][2] * 100:.0f}%", ""] if v["etf"][2] >= .005 else []) + [bar, "———————",
            f"※ 장기 칸은 {EVERY // 5}주마다 여섯 종목을 다시 고릅니다. 다음은 {d_(v['next'])} 장 마감 뒤입니다. 또 뽑힌 종목은 그대로 들고 갑니다."]
    if site:
        out += ["", f'📱 <a href="{esc(site)}">앱에서 이유와 비중 보기</a>']
    return "\n".join(out)


SLOTS = [("09:00", "장 시작"), ("10:30", "10시 반"), ("12:00", "12시"), ("13:30", "1시 반"), ("15:00", "3시")]


def slot(now) -> tuple[str, str] | None:
    """지금 보낼 시황 시각. 정한 시각부터 50분 안에만 보냅니다(GitHub 실행이 늦어지는 것을 감안)."""
    hm = now.hour * 60 + now.minute
    for t, n in reversed(SLOTS):
        m = int(t[:2]) * 60 + int(t[3:]) + (config.late(now.strftime("%Y-%m-%d")) if t == SLOTS[0][0] else 0)      # 늦게 여는 날은 '장 시작'만 늦춤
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
    esc, num, d_ = html.escape, "①②③④⑤⑥⑦⑧⑨⑩", (lambda x: x[5:].replace("-", "/"))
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
    if L.get("issues"):
        out += ["", "🗓️ <b>이슈 테마</b>", " / ".join(esc(x) for x in L["issues"][:4])]
    warn, best = [], None
    if L.get("pos"):
        out += ["", "🏛️ <b>장기 보유 종목</b>"]
        for x in L["pos"]:
            s = rows.get(x["c"])
            if not s:
                continue
            px, r1, ln = s[3], s[4] or 0, x.get("ln") or []
            bad = bool(ln) and px < ln[0][1]
            warn += [x["n"]] if bad else []
            best = max(best or (r1, x["n"]), (r1, x["n"]))
            out.append(f"{'⚠️' if bad else '▫️'} <b>{esc(x['n'])}</b> {px:,}원 ({r1 * 100:+.1f}%) · " + ("오늘 아침 시가에 사는 종목" if x.get("new") else f"산 뒤 {(px / x['e'] - 1) * 100:+.1f}%")
                       + (f" · 정리선({ln[0][1]:,}원) 아래" if bad else f" · {d_(x['out'])} 정리" if x.get("ev") else ""))
    if L.get("wait"):
        out += ["", "👀 <b>지금 다시 고른다면 들어올 종목</b>"]
        for x in L["wait"][:3]:
            s = rows.get(x["c"])
            out.append(f"▫️ {esc(x['n'])}" + (f" ({(s[4] or 0) * 100:+.1f}%)" if s else "") + f" — {esc(x['cond'])}")
    out += ["", "💡 <b>한 줄 판단</b>"]
    if warn:
        out.append(f"⚠️ {', '.join(map(esc, warn))}이(가) 정리선 아래에서 거래 중입니다. 오늘 종가가 이대로면 오늘 밤 정리 알림이 갑니다.")
    if L.get("next"):
        out.append(f"다시 고르는 날은 {d_(L['next'])} 장 마감 뒤입니다. 그때까지는 하루 등락에 흔들리지 말고 들고 가면 됩니다.")
    if best and best[0] >= .03:
        out.append(f"오늘은 {esc(best[1])}이(가) {best[0] * 100:+.1f}%로 가장 강합니다.")
    if when[0] == "15:00":
        out += ["", "🌙 <b>오늘 밤 예상</b>", f"종가가 지금과 같으면 정리: {', '.join(map(esc, warn))}. 빈 자리는 다음 날 아침에 채웁니다." if warn
                else "오늘 밤 여섯 종목을 다시 고릅니다." if L.get("next") == r.get("asof") else "지금 가격이면 바꿀 종목은 없습니다."]
    out += ["", "※ 사고파는 판단은 장 마감 뒤 종가로 하고, 매매는 다음 날 아침 시가에 합니다. 매수·매도 알림은 따로 보냅니다."]
    return "\n".join(out)


def breaks(r: dict) -> list[tuple[dict, int, int, str]]:
    """장중 시세가 정리선(가장 가까운 파는 가격) 아래인 장기 종목: (종목, 지금 값, 정리선, 이유)."""
    rows, out = {s[0]: s for s in r.get("stocks", [])}, []
    for x in (r.get("long") or {}).get("pos", []):
        s, ln = rows.get(x["c"]), x.get("ln") or []
        if s and ln and s[3]:
            name, line, _ = max(ln, key=lambda z: z[1])
            if s[3] < line:
                out.append((x, int(s[3]), int(line), name))
    return out


def break_alert(x: dict, px: int, line: int, why: str, r1: float | None) -> str:
    import html
    esc = html.escape
    return "\n".join(["🚨 <b>정리선 아래</b> · 장기 칸", "", f"🎯 종목명 : <b>#{esc(re.sub(r'[^0-9A-Za-z가-힣_]', '', x['n']))}</b>",
                      f"💵 지금 : {px:,}원" + (f" ({r1 * 100:+.1f}%)" if r1 is not None else ""), f"😨 정리선 : {line:,}원 ({esc(why.replace(' 빠지면', ''))})",
                      f"📊 비중 : {round(x.get('w', 0) * 200) / 2:g}% · 산 뒤 {(px / x['e'] - 1) * 100:+.1f}%", "",
                      "※ 매도 판단은 종가로 합니다. 종가가 이대로면 오늘 밤 매도 알림이 갑니다. 미리 줄이고 싶으면 지금 정리하셔도 됩니다."])


def earn_soon(v: dict, day: str) -> list[dict]:
    """다음 거래일에 실적 발표가 예상되는 보유 종목(잠정실적 기준 짐작만)."""
    from . import config
    d, nxt = date.fromisoformat(day), None
    for k in range(1, 8):
        z = d + timedelta(k)
        if z.weekday() < 5 and z.isoformat() not in config.HOLIDAYS:
            nxt = z.isoformat()
            break
    return [x for x in (v or {}).get("pos", []) if x.get("ed") and x["ed"][1] and day < x["ed"][0] <= nxt]


def earn_alert(xs: list[dict]) -> str:
    import html
    esc = html.escape
    out = ["📅 <b>내일 실적 발표 예상</b> · 장기 칸", ""]
    for x in xs:
        d = x["ed"][0]
        out += [f"🎯 <b>#{esc(re.sub(r'[^0-9A-Za-z가-힣_]', '', x['n']))}</b> · {int(d[5:7])}/{int(d[8:])}쯤 · 산 뒤 {x['r'] * 100:+.1f}%"]
    return "\n".join(out + ["", "※ 지난해 같은 분기 발표일로 짐작한 날짜라 하루이틀 다를 수 있습니다. 발표 뒤 크게 흔들릴 수 있으니 비중을 한 번 확인하세요."])
