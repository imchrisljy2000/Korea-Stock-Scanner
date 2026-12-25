"""장기 칸: 대형 주도주 30%(2종목)와 테마 대표주 70%(4종목). 삼성전자·SK하이닉스는 뺍니다. ETF는 빈 자리만.

고르는 방법(과거 자료로 2018~2023년, 2024~2026년을 따로 확인, 비용·배당 포함):
- 대형 주도주 30%: 보통주 시가총액 2~31위(삼성전자·SK하이닉스 제외, 영업흑자) 중 15%씩 2종목
- 테마 대표주 70%: 시가총액 32위 아래, 3천억 원 이상(영업흑자) 중 17.5%씩 4종목. 같은 테마·업종은 1종목만.
  2천억 원대도 최근 한 달 중 절반 넘게 강한 무리에 들었거나 이슈 테마에 속하면 후보에 넣고, 같은 점수(크기도 한 부분)로 겨룸
- 두 칸 모두: 시장 오름세(KODEX 200이 200일 평균 위)면 200일선 위·200일선 상승·1년 고점 25% 안쪽 종목 중 최근 60일 주도 테마 비율,
  6개월 상승률, 회사 크기, 이익 대비 싼 정도 순위가 높은 순서. 모자라거나 내림세면 지난 250일 주도 테마 비율, 12개월 상승률, 크기,
  최근 분기 이익 증가 순위가 높은 1년 주도주
- 테마 대표주는 이슈 테마(30일 안의 큰 행사, 최근 5일 뉴스에 몰린 낱말)에 속하면 점수를 더 줌(과거 뉴스가 없어 검증하지 못한 부분)
- 팔기(매일): 주도 대표는 200일선 아래·최고점에서 25%·산 값에서 20% 하락, 1년 주도주는 최고점에서 20%·산 값에서 15% 하락,
  영업적자 전환, 20일 넘는 거래정지. 빈 칸은 그날 밤 채움. 한 종목 최대 20%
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
VER = 6                                                     # 고르는 기준이 바뀌면 올림(바뀐 첫날 다시 고름). 6: 테마 칸 하나를 2~6주짜리 이슈 칸으로
# 투자 성향을 나중에 넣을 때: 성향마다 아래 값을 하나씩 더하고(검증한 값만), 성향마다 상태 파일과 알림 방을 따로 두면 됩니다.
PROFILES = {"기본": dict(core=dict(n=2, w=.15, top=31), act=dict(n=4, w=.175, min_cap=3e11, small_cap=2e11, small_st=.5), cap=.20, boost=.15,
                       dip=dict(trail=.2, loss=.15), rule=dict(trail=.25, loss=.2))}
EXCLUDE = {"005930", "000660"}                              # 삼성전자·SK하이닉스는 장기 칸에서 뺌
PROFILE = "기본"
_P = PROFILES[PROFILE]
CORE, ACT, CAP, DIP, RULE = _P["core"], _P["act"], _P["cap"], _P["dip"], _P["rule"]
# 이슈 칸: 테마 칸 4개 중 하나. 행사·뉴스로 기대가 몰리는 테마의 대표주를 2~6주만 들고 감
ISSUE = dict(w=ACT["w"], loss=.10, trail=.12, maxd=30, gone=5)
# 두 기간(2018~2023, 2024~2026) 모두 행사 15거래일 전부터 그 테마 큰 종목이 같은 해 다른 때보다 더 올랐던 행사만. 값: 파는 때
# CES 로봇·AI·자율주행 큰 종목 5개(3천억 이상): 행사 끝까지 시장보다 +5.3%(6년 중 5년), +6.4%(3년 중 2년)
# JP모건 헬스케어 바이오 큰 종목: 시작 전날까지 +0.8%(6년 중 4년), +10.0%(3년 모두). 해마다 한 번이라 표본이 적음
PLAYS = {"CES": "end", "JP모건 헬스케어": "before"}
PLAY_LEAD = 21                                              # 달력 21일 ≈ 15거래일 전부터
N, SLOT = CORE["n"] + ACT["n"], ACT["w"]
BIG, CAPMIN, ENTRY_GAP, COST = 150, 1e12, 10, .00215
ETFS = {"069500": "KODEX 200", "153130": "KODEX 단기채권"}
RESULT = dict(dev=dict(cagr=-8.8, mdd=-69, k200=3.8, k200mdd=-38, n=194, win=30, avg=-.9, hold=44),
              seal=dict(cagr=18.9, mdd=-54, k200=35.7, k200mdd=-51, n=102, win=34, avg=5.7, hold=40))  # 해마다 %, 최대 낙폭 %. 이 파일의 규칙 그대로 시작 날을 여덟 가지로 바꿔 돌린 평균(2026-12-25). 비용은 빼고 종목 배당은 넣지 않음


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


def strong(days: int = 560) -> tuple[pd.Series, pd.Series, pd.Series]:
    """최근 60·250·20거래일 중 강한 무리(주도 테마와 같은 기준)에 든 날의 비율. 1년 넘는 시세로 무리를 다시 계산합니다."""
    from . import data, model
    from .strategies import features, universe
    mx = data.load(days)
    f, tech = features(mx), model.features(mx)
    near, n, c = model.Peers(mx, tech, universe(mx, f)), len(mx.dates), model.CAL["lead"]
    s250, s60, s20 = (pd.Series(0.0, index=mx.info.index) for _ in range(3))
    for d in range(max(0, n - 250), n):
        g = near.at(d)[0]
        hit = s250.index.isin(g.index[(g.p_rank20 > c["rank20"]) & (g.p_rank5 > c["rank5"])])
        s250[hit] += 1
        if d >= n - 60:
            s60[hit] += 1
        if d >= n - 20:
            s20[hit] += 1
    return s60 / 60, s250 / 250, s20 / 20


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


class Board:
    """그날의 지표판: 수익 지수, 이동평균, 고점, 점수 재료."""

    def __init__(self, c: pd.DataFrame, info: pd.DataFrame, fin: dict, st60: pd.Series, day: str, st250: pd.Series | None = None,
                 st20: pd.Series | None = None, hot: dict | None = None):
        ap = index_of(c)
        self.ap, self.day, self.cf = ap, day, c.ffill()
        self.close = self.cf.iloc[-1]
        a = ap.iloc[-1]
        self.a = a
        self.ma50, self.ma200 = ap.iloc[-50:].mean(), ap.iloc[-200:].mean()
        self.ma200_ago = ap.iloc[-220:-20].mean()
        self.hi = ap.iloc[-252:].max()
        self.m6 = ap.iloc[-22] / ap.iloc[-127] - 1
        self.m12 = ap.iloc[-22] / ap.iloc[-min(253, len(ap))] - 1
        self.r20 = ap.iloc[-1] / ap.iloc[-21] - 1
        rows = {k: [x for x in v if x[0] <= day] for k, v in fin.items()}
        self.op = pd.Series({k: v[-1][1] for k, v in rows.items() if v and v[-1][1] is not None}, dtype=float)
        self.gop = pd.Series({k: v[-1][1] / v[-5][1] - 1 for k, v in rows.items() if len(v) >= 5 and v[-1][1] is not None and v[-5][1] and v[-5][1] > 0}, dtype=float)
        # 최근 분기 영업이익이 1년 전 같은 분기보다 늘어난 폭(매출 대비). 1년 합계의 차이가 곧 이 분기와 1년 전 분기의 차이
        self.gq = pd.Series({k: (v[-1][1] - v[-2][1]) / (v[-1][2] / 4) for k, v in rows.items()
                             if len(v) >= 2 and None not in (v[-1][1], v[-2][1]) and v[-1][2] and v[-1][2] > 0}, dtype=float)
        self.st60 = st60.reindex(c.columns).fillna(0)
        self.st250 = (st250 if st250 is not None else st60).reindex(c.columns).fillna(0)
        mc = info.Marcap.reindex(c.columns)
        self.ey = self.op.reindex(c.columns) * 1e8 / mc
        self.ind = info.Industry.reindex(c.columns).astype(str) if "Industry" in info else pd.Series("", c.columns)
        base = (mc >= CAPMIN) & (self.close >= 2000) & ~info.Halted.reindex(c.columns).fillna(True).astype(bool) & a.notna()
        base &= mc.where(base, -1).rank(ascending=False) <= BIG
        self.mc, self.base = mc, base.fillna(False)
        self.ok = self.base & (self.op.reindex(c.columns) > 0)
        common = pd.Series(c.columns.str[-1] == "0", c.columns)       # 우선주(끝자리 0이 아님)는 뺌
        live_ = (self.close >= 1000) & ~info.Halted.reindex(c.columns).fillna(True).astype(bool) & a.notna() & common
        self.core_rank = mc.where(live_).rank(ascending=False)
        prof = (self.op.reindex(c.columns) > 0) & ~pd.Series(c.columns.isin(list(EXCLUDE)), c.columns)
        self.big = (live_ & prof & (self.core_rank <= CORE["top"])).fillna(False)           # 대형 주도주 후보
        # 테마 대표주 후보: 3천억 원 이상. 2천억 원대는 최근 한 달 강한 무리에 자주 들었거나(검증) 이슈 테마에 속할 때만(검증 못함)
        st20 = (st20 if st20 is not None else self.st60).reindex(c.columns).fillna(0)
        small = (mc >= ACT["small_cap"]) & ((st20 >= ACT["small_st"]) | pd.Series(c.columns.isin(list(hot or {})), c.columns))
        self.mid = (live_ & prof & (self.core_rank > CORE["top"]) & ((mc >= ACT["min_cap"]) | small)).fillna(False)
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

    def score(self, ok: pd.Series, parts) -> pd.Series:
        s = pd.concat([self.rank(x, ok) for x in parts], axis=1).mean(axis=1)
        return s.where(ok).dropna().sort_values(ascending=False)

    def leaders(self, pool: pd.Series | None = None) -> pd.Series:
        """주도 대표: 추세 위에서 최근 주도 테마, 6개월 강도, 크기, 이익 대비 싼 정도."""
        pool = self.ok if pool is None else pool
        return self.score(pool & self.trend, (self.st60, self.m6, self.mc, self.ey))

    def dips(self, pool: pd.Series | None = None) -> pd.Series:
        """1년 주도주: 지난 1년 주도주, 12개월 강도, 크기, 최근 분기 이익 증가."""
        pool = self.ok if pool is None else pool
        return self.score(pool & (self.st250 > 0), (self.st250, self.m12, self.mc, self.gq))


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


def shares(b: Board, pos: dict) -> dict[str, float]:
    """지금 비중: 기준일(산 날 또는 마지막으로 비중을 맞춘 날) 비중에 그 뒤 가격 변화를 반영. 빈 자리(ETF)는 그대로로 봅니다."""
    cur = {c: p["w"] * float(b.a.get(c, np.nan) / b.at(c, p.get("bd", p["in"]))) for c, p in pos.items()}
    cur = {c: v if np.isfinite(v) else pos[c]["w"] for c, v in cur.items()}
    tot = sum(cur.values()) + max(0., 1 - sum(p["w"] for p in pos.values()))
    return {c: v / tot for c, v in cur.items()}


def book_shares(state: dict) -> dict[str, float] | None:
    bk = state.get("book")
    if not bk:
        return None
    nav = bk["cash"] + sum(bk["hold"].values())
    return {c: v / nav for c, v in bk["hold"].items()} if nav > 0 else None


def roll(state: dict, b: Board, prev: str | None, etfs: dict) -> None:
    """장부를 지난 판단일 종가에서 오늘 종가로 굴림(종목은 정리된 수익 지수, 빈 자리는 들고 있던 ETF)."""
    bk = state.get("book")
    if not bk or not prev or prev >= b.day:
        return
    for c in bk["hold"]:
        if c in b.ap.columns:
            g = b.a.get(c, np.nan) / b.at(c, prev)
            if np.isfinite(g):
                bk["hold"][c] *= g
    bk["cash"] *= 1 + etf_ret(etfs.get(bk.get("etf")), prev, b.day)


def settle(state: dict, change: dict, up: bool, day: str, k2: float | None) -> None:
    """그날 사고판 것을 장부에 반영하고 실전 기록(장기 칸 가치, KODEX 200 종가)을 남김."""
    bk = state.setdefault("book", dict(cash=1.0, hold={}, etf=None))
    nav = bk["cash"] + sum(bk["hold"].values())
    for c, _ in change["sold"]:
        bk["cash"] += bk["hold"].pop(c, 0.) * (1 - COST)
    for c, _ in change.get("trim", []):
        x = bk["hold"].get(c, 0.) - CAP * nav
        if x > 0:
            bk["hold"][c] -= x
            bk["cash"] += x * (1 - COST)
    for c in [c for c in state["pos"] if c not in bk["hold"]]:      # 새로 산 종목(기준이 바뀌어 장부를 새로 시작한 때는 들고 가는 종목도)
        amt = min(nav * state["pos"][c]["w"], bk["cash"])
        bk["hold"][c], bk["cash"] = amt * (1 - COST), bk["cash"] - amt
    bk["etf"] = "069500" if up else "153130"
    nav = bk["cash"] + sum(bk["hold"].values())
    state.setdefault("nav", []).append([day, round(nav, 6), k2])


def step(b: Board, state: dict, up: bool, check: bool, names: pd.Series, hot: dict | None = None, label: dict | None = None,
         ev: dict | None = None, mem: set | None = None) -> dict:
    """하루치 판단. state를 고치고 그날 바뀐 것(산 것, 판 것, 덜어낼 것)을 돌려줍니다. check는 쓰지 않음(빈 칸은 그날 채움).
    ev, mem: 지금 들어갈 수 있는 확인된 행사(play)와 그 테마 종목."""
    pos, day, bought, sold = state.setdefault("pos", {}), b.day, [], []
    hot = hot or {}
    for c, p in list(pos.items()):
        a = b.a.get(c, np.nan)
        if not np.isfinite(a):
            p["nan"] = p.get("nan", 0) + 1
            if p["nan"] > 20:
                sold.append((c, "20일 넘게 거래정지"))
            continue
        p["nan"] = 0
        k, why = p.get("k", "flead" if p.get("dip") else "lead"), None
        if k == "core" or c in EXCLUDE:                       # 예전 방식(바탕) 종목은 새 기준으로 바뀔 때 정리됨
            why = "새 기준으로 다시 고름"
        elif k == "issue":
            ea, pk = b.at(c, p["in"]), b.peak(c, p["pkd"])
            p["gone"] = 0 if (p.get("ev") or p.get("fill") or c in hot) else p.get("gone", 0) + 1
            if p.get("ev") and day >= p["out"]:
                why = f"{p['ev']} {'끝나' if PLAYS.get(p['ev']) == 'end' else '시작 전에'} 정리"
            elif a < ea * (1 - ISSUE["loss"]):
                why = f"산 값에서 {ISSUE['loss']:.0%} 넘게 빠짐"
            elif not p.get("ev") and a < pk * (1 - ISSUE["trail"]):
                why = f"최고점에서 {ISSUE['trail']:.0%} 넘게 빠짐"
            elif not p.get("ev") and day_gap(p["in"], day) >= ISSUE["maxd"]:
                why = f"{ISSUE['maxd']}거래일을 채움"
            elif p["gone"] >= ISSUE["gone"]:
                why = f"이슈가 {ISSUE['gone']}거래일 넘게 사라짐"
            elif b.op.get(c, 1) < 0:
                why = "영업적자로 돌아섬"
        else:
            ea, pk = b.at(c, p["in"]), b.peak(c, p["pkd"])
            rule = DIP if k == "flead" else RULE
            if k == "lead" and a < b.ma200.get(c, np.nan):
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
    now, trim = {c: v for c, v in (book_shares(state) or shares(b, pos)).items() if c in pos}, []      # 장부에는 오늘 판 종목이 아직 남아 있음
    if any(v > CAP for v in now.values()):                   # 한 종목이 20%를 넘으면 20%로 덜어내고 모두 오늘 비중으로 다시 맞춤
        for c, v in now.items():
            if v > CAP:
                trim.append((c, round(v, 4)))
            pos[c].update(w=round(min(v, CAP), 4), bd=day)
    recent = {c for c, d in state.get("left", {}).items() if day_gap(d, day) < ENTRY_GAP}
    def add(c, k, w, g):
        pos[c] = dict(**{"in": day}, pkd=day, e=float(b.close[c]), k=k, g=g, dip=k == "flead", dip0=k == "flead", w=w)
        bought.append(c)
    label = label or {}
    if not any(p.get("k") == "issue" for p in pos.values()):    # 이슈 칸: 확인된 행사 앞이면 그 테마의 가장 큰 종목, 아니면 이슈 테마의 대표
        free = (b.big | b.mid) & ~pd.Series(b.mc.index.isin(list(pos) + list(recent)), b.mc.index)
        pick, extra = None, {}
        if ev and mem:
            cand = b.mc[free & b.mc.index.isin(list(mem))].sort_values(ascending=False)
            if len(cand):
                pick, extra = cand.index[0], dict(ev=ev["name"], out=ev["out"], why=ev["why"])
        if pick is None and hot:
            hm = free & b.mc.index.isin(list(hot))
            cand = b.leaders(hm) if up else pd.Series(dtype=float)
            cand = cand if len(cand) else b.dips(hm)
            if len(cand):
                pick, extra = cand.index[0], dict(why=hot[cand.index[0]])
        if pick is None:                                        # 이슈가 없으면 주도주로 채우고 30거래일 뒤 다시 고름(ETF는 10%까지만)
            cand = b.leaders(free & b.mid) if up else pd.Series(dtype=float)
            cand = cand if len(cand) else b.dips(free & b.mid)
            if len(cand):
                pick, extra = cand.index[0], dict(why="이슈가 없어 주도주로 채움", fill=1)
        if pick is not None:
            add(pick, "issue", ISSUE["w"], "mid")
            pos[pick].update(extra)
    for g, conf, pool in (("big", CORE, b.big), ("mid", ACT, b.mid)):
        room = conf["n"] - sum(p.get("g", "mid") == g for p in pos.values()) - (g == "mid" and not any(p.get("k") == "issue" for p in pos.values()))     # 이슈 칸 자리는 비워 둠
        if room <= 0:
            continue
        lead, flead = b.leaders(pool), b.dips(pool)
        if g == "mid" and hot:                                  # 이슈 테마에 속한 종목은 점수를 더 줌
            bump = lambda sc: (sc + _P["boost"] * sc.index.isin(list(hot))).sort_values(ascending=False)
            lead, flead = bump(lead), bump(flead)
        used = {x for c, p in pos.items() if p.get("g") == g for x in (label.get(c), b.ind.get(c)) if x}
        for c, k in ([(c, "lead") for c in lead.index] if up else []) + [(c, "flead") for c in flead.index]:
            if room <= 0:
                break
            if c in pos or c in recent:
                continue
            if g == "mid" and ((label.get(c) and label.get(c) in used) or (b.ind.get(c) and b.ind.get(c) in used)):   # 같은 테마·업종은 1종목만
                continue
            add(c, k, conf["w"], g)
            room -= 1
            if g == "mid":
                used |= {x for x in (label.get(c), b.ind.get(c)) if x}
    state["left"] = {c: d for c, d in state.get("left", {}).items() if day_gap(d, day) < ENTRY_GAP}
    return dict(bought=bought, sold=sold, trim=trim)


def month_end(day: str) -> bool:
    """그달의 마지막 거래일인지."""
    d = date.fromisoformat(day) + timedelta(1)
    while d.weekday() > 4 or d.isoformat() in config.HOLIDAYS:
        d += timedelta(1)
    return d.month != date.fromisoformat(day).month


def day_gap(a: str, b: str) -> int:
    """a 다음 날부터 b까지 거래일 수."""
    d, n = date.fromisoformat(a), 0
    while d < date.fromisoformat(b) and n < 400:
        d += timedelta(1)
        n += d.weekday() < 5 and d.isoformat() not in config.HOLIDAYS
    return n


def lines(b: Board, c: str, p: dict) -> list:
    """파는 가격선(지금 종가 기준 원). [이름, 가격, 지금보다 몇 % 아래]."""
    if p.get("k") == "core":
        return []
    a, px, ea, pk = b.a[c], b.close[c], b.at(c, p["in"]), b.peak(c, p["pkd"])
    if p.get("k") == "issue":
        out = [[f"산 값에서 {ISSUE['loss']:.0%} 빠지면", ea * (1 - ISSUE["loss"]) / a * px]] + ([] if p.get("ev") else [[f"최고점에서 {ISSUE['trail']:.0%} 빠지면", pk * (1 - ISSUE["trail"]) / a * px]])
        return [[n, int(round(v)), round(float(v / px - 1), 4)] for n, v in out]
    rule = DIP if p["dip"] else RULE
    out = [] if p["dip"] else [["200일선 아래로 내려가면", b.ma200[c] / a * px]]
    out += [[f"최고점에서 {rule['trail']:.0%} 빠지면", pk * (1 - rule["trail"]) / a * px], [f"산 값에서 {rule['loss']:.0%} 빠지면", ea * (1 - rule["loss"]) / a * px]]
    return [[n, int(round(v)), round(float(v / px - 1), 4)] for n, v in out]


def view(b: Board, state: dict, up: bool, gap, info: pd.DataFrame, themes: list, change: dict, hot: dict | None = None, iss: dict | None = None) -> dict:
    """화면과 알림에 쓰는 내용."""
    pos = state["pos"]
    now = book_shares(state) or shares(b, pos)
    th = theme_of(list(b.mc.index), themes, b.r20, info.Industry if "Industry" in info else None)
    rk = lambda s: s.where(b.base).rank(pct=True)
    lead, m6, size, ey, l250, m12, gq = rk(b.st60), rk(b.m6), rk(b.mc), rk(b.ey), rk(b.st250), rk(b.m12), rk(b.gq)
    rows = []
    hot = hot or {}
    for c, p in sorted(pos.items(), key=lambda x: (x[1].get("g", "mid") != "big", x[1]["in"])):
        ln, k = lines(b, c, p), p.get("k", "flead" if p.get("dip") else "lead")
        room = min(-x[2] for x in ln) if ln else None
        r = float(b.a[c] / b.at(c, p["in"]) - 1)
        dd = float(b.a[c] / b.peak(c, p["pkd"]) - 1)
        ind = str(info.Industry.get(c, "")) if "Industry" in info else ""
        name, t = str(info.Name.get(c, c)), th.get(c, "지주사" if "기타 금융" in ind else ind[:8])
        status = 0 if room is None else 2 if room < .03 else 1 if room < .08 else 0
        if k == "issue":
            one = (f"{p.get('why', '')} · {p['out'][5:].replace('-', '/')} {'행사 끝나는 날' if PLAYS.get(p.get('ev')) == 'end' else '행사 시작 전'} 정리" if p.get("ev")
                   else f"{p.get('why') or hot.get(c, '')} · 2~6주, 이슈가 사라지면 정리")
        elif c in hot and p.get("g") == "mid":
            one = f"{hot[c]} 테마 대표"
        elif p["dip"]:
            one = f"지난 1년 {t} 주도주. 내림세 기준이라 고점에서 {DIP['trail']:.0%} 빠지면 정리"
        elif status:
            one = f"고점에서 {-dd:.0%} 내려옴. 정리선까지 {room:.0%}"
        else:
            one = f"{t} 대표, 6개월 {b.m6[c]:+.0%}" + (", 1년 고점 근처" if b.a[c] >= .95 * b.hi[c] else "")
        g = b.gop.get(c)
        rows.append(dict(c=c, n=name, th=t, w=round(now.get(c, p["w"]), 4), w0=p["w"], e=int(round(p["e"])), px=int(round(b.close[c])), d=p["in"], r=round(r, 4), dip=p["dip"], st=status, one=one, ln=ln, room=None if room is None else round(room, 4),
                         k=k, g=p.get("g", "mid"), iss=hot.get(c), ev=p.get("ev"), out=p.get("out"), why=p.get("why"), f=[["1년 주도 테마", pct(l250.get(c))], ["12개월 강도", pct(m12.get(c))], ["회사 크기", pct(size.get(c))], ["분기 이익 증가", pct(gq.get(c))]] if k != "lead"
                         else [["주도 테마", pct(lead.get(c))], ["6개월 강도", pct(m6.get(c))], ["회사 크기", pct(size.get(c))], ["이익 대비 싼 정도", pct(ey.get(c))]],
                         op=None if g is None or not np.isfinite(g) else round(float(g), 3),
                         note=note(b, c, p, room, t), sp=[int(round(v)) for v in b.cf[c].iloc[-63:].tolist() if np.isfinite(v)]))
        if room is None:
            rows[-1]["room"] = None
    used = sum(now.get(x["c"], x["w"]) for x in rows)
    etf = ["069500", ETFS["069500"], round(1 - used, 4), "시장 오름세: 빈 자리는 코스피200"] if up else ["153130", ETFS["153130"], round(1 - used, 4), "시장 내림세: 빈 자리는 단기채권"]
    held = set(pos)
    wait = []
    for c in b.dips(b.mid).index:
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
    nav = state.get("nav", [])
    live = None
    if nav:
        k0 = next((x[2] for x in nav if x[2]), None)
        pts = [[d, round(v / nav[0][1] - 1, 4), round(k / k0 - 1, 4) if k and k0 else None] for d, v, k in nav]
        live = dict(start=nav[0][0], pts=pts[-260:], ret=pts[-1][1], k2=pts[-1][2])
    return dict(v=2, day=b.day, up=up, gap=None if gap is None else round(gap, 4), next=next_check(b.day), pos=rows, etf=etf, wait=wait,
                tops=[[n, round(s, 4)] for n, s in tops], sold=state.get("trades", [])[-6:][::-1],
                bought=[names.get(c, c) for c in change["bought"]], out=[[names.get(c, c), w] for c, w in change["sold"]],
                trim=[[str(info.Name.get(c, c)), v] for c, v in change.get("trim", [])], res=RESULT, n=N, slot=SLOT, cap=CAP, core=CORE, act=ACT, issue=ISSUE,
                issues=sorted(set((iss or {}).values()))[:6],
                live=live, profile=PROFILE)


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
    if room is not None:
        out.append("정리선과 가깝습니다. 내일 종가를 꼭 확인하세요." if room < .05 else f"가장 가까운 정리선까지 {room:.0%} 여유가 있습니다.")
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


def update(m, fin: dict, st60: pd.Series, themes: list, hist: pd.DataFrame | None = None, log=print, st250: pd.Series | None = None, etfs: dict | None = None,
           st20: pd.Series | None = None) -> dict | None:
    """그날 종가로 한 번만 판단하고(같은 날 다시 돌면 화면만 다시 만듦) 화면 내용을 돌려줍니다."""
    state = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
    for p in state.get("pos", {}).values():                  # 칸 크기를 12.5%·6.25%에서 10%·5%로 바꾼 때의 기록
        p["w"] = {.125: SLOT, .0625: .05}.get(p["w"], p["w"])
    c = hist if hist is not None else history(m)
    if len(c) < 240:
        log(f"  장기 칸: 시세가 {len(c)}일뿐이라 건너뜁니다(240일 필요).")
        return state.get("view")
    day = m.dates[-1]
    news_f = CACHE.parent / "site" / "news.json"
    iss = issues(day, json.loads(news_f.read_text(encoding="utf-8")) if news_f.exists() else None)
    hot = issue_map(themes, iss)
    ev = play(day)
    mem = members(themes, ev["keys"]) if ev else set()
    b = Board(c, m.info, fin, st60, day, st250, st20, hot)
    label = theme_of(list(c.columns), themes, b.r20, m.info.Industry if "Industry" in m.info else None)
    etfs = etfs if etfs is not None else {k: etf_close(k) for k in ETFS}
    up, gap = market_up(m, c, state, etfs.get("069500"))
    if state.get("day") == day and state.get("ver") == VER:
        change = state.get("change", dict(bought=[], sold=[], trim=[]))
    else:
        reset, old = [], {}
        if state.get("ver") != VER and state.get("pos"):        # 고르는 기준이 바뀌면 예전 종목을 정리하고 새 기준으로 다시 고름
            reset = [[c_, "새 기준으로 다시 고름"] for c_ in state["pos"]]
            old = state["pos"]
            state = {k: state[k] for k in ("trades", "book", "nav", "day") if k in state}     # 실전 기록은 이어 감
        roll(state, b, state.get("day"), etfs)
        first = not state.get("pos") and (not state.get("day") or bool(reset))
        change = step(b, state, up, week_end(day) or first, m.info.Name, hot, label, ev, mem)
        again = {x[0] for x in reset} & set(change["bought"])       # 새 기준으로도 다시 뽑힌 종목은 그대로 들고 감(사고팔 일 없음)
        for c_ in again:                                            # 산 날과 산 값은 처음 그대로
            state["pos"][c_].update({k: old[c_][k] for k in ("in", "pkd", "e", "bd") if k in old[c_]})
        change["bought"] = [x for x in change["bought"] if x not in again]
        change["sold"] = [x for x in reset if x[0] not in again] + [list(x) for x in change["sold"]]
        change["trim"] = [list(x) for x in change["trim"]]
        k2 = etfs.get("069500")
        settle(state, change, up, day, float(k2.iloc[-1]) if k2 is not None and len(k2) else None)
        state.update(day=day, up=up, change=change, ver=VER)
    state["view"] = view(b, state, up, gap, m.info, themes, dict(bought=change["bought"], sold=[tuple(x) for x in change["sold"]], trim=[tuple(x) for x in change.get("trim", [])]), hot, iss)
    state["view"]["new"] = bool(change["bought"] or change["sold"] or change.get("trim"))
    ed = earn_next([x["c"] for x in state["view"]["pos"]], day)
    for x in state["view"]["pos"]:
        if x["c"] in ed:
            x["ed"] = list(ed[x["c"]])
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
            near = max(x["ln"], key=lambda z: z[1]) if x["ln"] else None
            kind = (f"이슈 칸 · {x.get('why') or ''} · " + (f"{x['out'][5:].replace('-', '/')} 정리 예정" if x.get("ev") else "2~6주") if x.get("k") == "issue" else
                    ("대형 주도주" if x.get("g") == "big" else "테마 대표주") + (" · " + x["iss"] if x.get("iss") else " · 지난 1년 주도주" if x.get("k") == "flead" else " · 추세 위 주도주"))
            out += [num[q % 10], f"🎯 종목명 : <b>{esc(tag(x['n']))}</b>", f"💵 매수가 : {x['px']:,}원 근처 (오늘 종가)",
                    f"😨 정리선 : {near[1]:,}원 ({esc(near[0].replace(' 빠지면', '').replace('아래로 내려가면', '아래'))})" if near else "😨 정리선 : 앱에서 확인",
                    f"📊 비중 : {round(x['w'] * 200) / 2:g}%", f"💡 {esc(x['th'])} {kind}", ""]
    if v["out"]:
        out += ["", "⬅️⬅️ <b>매도</b> 👉👉", ""]
        sold = {t[1]: t for t in v.get("sold", [])}
        for q, (n, why) in enumerate(v["out"]):
            t = sold.get(n)
            out += [num[q % 10], f"🎯 종목명 : <b>{esc(tag(n))}</b>", "💵 매도 : 다음 거래일에 정리", f"📉 이유 : {esc(why)}"] + ([f"📊 결과 : 산 뒤 {t[4] * 100:+.1f}%"] if t else []) + [""]
    if v.get("trim"):
        out += ["", "✂️ <b>덜어내기</b> (한 종목 최대 20%)", ""] + [f"🎯 <b>{esc(tag(n))}</b> : 지금 약 {s_ * 100:.0f}% → 20%로" for n, s_ in v["trim"]] + [""]
    out += ([f"🧺 빈 자리 : {esc(v['etf'][1])} {v['etf'][2] * 100:.0f}%", ""] if v["etf"][2] >= .005 else []) + [bar, "———————",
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
    if L.get("issues"):
        out += ["", "🗓️ <b>이슈 테마</b>", " / ".join(esc(x) for x in L["issues"][:4])]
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
        out.append("시장 오름세입니다. 활발 칸에 빈 자리가 생기면 그날 밤 주도 대표주로 채웁니다.")
    elif gap is not None and gap > -.03:
        out.append("시장이 200일선 바로 아래입니다. 다시 올라서면 활발 칸은 주도 대표주부터 담습니다.")
    else:
        out.append("시장 내림세입니다. 활발 칸 빈 자리는 지난 1년 주도주로 채우고, 들고 있는 종목은 정리선만 지키면 됩니다.")
    if when[0] == "15:00":
        out += ["", "🌙 <b>오늘 밤 예상</b>", (f"종가가 지금과 같으면 정리: {', '.join(map(esc, warn))}." if warn else "지금 가격이면 정리할 종목은 없습니다.")
                + (" 정리하면 빈 자리는 오늘 밤 바로 채웁니다." if warn else "")]
    out += ["", "※ 사고파는 판단은 장 마감 뒤 종가로 합니다. 매수·매도 알림은 따로 보냅니다."]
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
                      f"💵 지금 : {px:,}원" + (f" ({r1 * 100:+.1f}%)" if r1 is not None else ""), f"😨 정리선 : {line:,}원 ({esc(why.replace(' 빠지면', '').replace('아래로 내려가면', '아래'))})",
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
