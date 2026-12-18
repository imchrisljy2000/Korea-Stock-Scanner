"""PC·GitHub용 소식 수집: 언론사 RSS + 금융감독원 공시(DART, 키가 있을 때).

Claude에서 앱을 열면 이 파일 대신 화면이 직접 Claude 웹 검색으로 소식을 찾습니다.
여기서는 제목의 낱말로 호재·악재를 나누므로 틀릴 수 있고, 화면에도 그렇게 표시합니다.
"""
from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests

from . import filing

KST = timezone(timedelta(hours=9))
FEEDS = {"한국경제": "https://www.hankyung.com/feed/finance"}

RETRY_WAIT = 5

# 계획을 다시 세워야 하는 일 / 보통 악재 / 보통 호재
SEVERE = r"유상증자|횡령|배임|감사의견|의견거절|상장폐지|거래정지|매매거래정지|불성실공시|부도|회생절차|임상\s*\S*\s*(실패|중단)|계약\s*해지|전환사채|신주인수권부사채|감자결정|영업정지"
BAD = r"급락|하한가|적자|어닝쇼크|하향|리콜|압수수색|과징금|소송|오버행|블록딜|매각설|투자경고|투자위험|감소|부진|약세"
GOOD = r"급등|상한가|흑자|어닝서프라이즈|사상\s*최대|상향|수주|공급계약|승인|허가|자사주|무상증자|신고가|최대\s*실적|강세|호실적"
UNDO = r"철회|해소|무혐의|취하|해제|재개|무죄"
MARKET = r"코스피|코스닥|증시|뉴욕|나스닥|다우|S&P|연준|FOMC|금리|환율|관세|물가|PPI|CPI|반도체|필라델피아|국채|유가|외국인|공매도"


def judge(title: str) -> tuple[int, int]:
    """제목 → (방향 -1/0/1, 세기 1/2)."""
    severe = re.search(SEVERE, title)
    if severe and re.search(UNDO, title):
        return 0, 1
    if severe:
        return -1, 2
    b, g = len(re.findall(BAD, title)), len(re.findall(GOOD, title))
    return (0 if b == g else 1 if g > b else -1), 1


def _line(title: str) -> str:
    t = re.sub(r"^\s*(\[[^\]]{1,12}\]\s*)+|\s*\[[^\]]{1,14}\]\s*$", "", title).strip()
    return t if len(t) <= 60 else t[:59] + "…"


def _item(title, url, when, src):
    d, s = judge(title)
    return dict(t=_line(title), d=d, s=s, w=when.strftime("%Y-%m-%d %H:%M"), u=url, n=src, v=1)


def _feed(url: str) -> bytes:
    """잠깐 막히거나 느릴 수 있어 세 번까지 다시 시도."""
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=15, headers={"User-Agent": "stock-scanner (personal use)"})
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(RETRY_WAIT * (attempt + 1))


def rss(now: datetime, hours: int) -> list[dict]:
    out = []
    for src, url in FEEDS.items():
        try:
            rows = list(ET.fromstring(_feed(url)).iter("item"))
        except (requests.RequestException, ET.ParseError) as e:
            code = getattr(getattr(e, "response", None), "status_code", "")
            print(f"  {src} 뉴스를 받지 못했습니다: {type(e).__name__} {code or ''}")
            continue
        for x in rows:
            title, link, pub = ((x.findtext(k) or "").strip() for k in ("title", "link", "pubDate"))
            if not (title and link.startswith("http") and pub):
                continue
            try:
                when = parsedate_to_datetime(pub)
            except (TypeError, ValueError):
                continue
            when = when.astimezone(KST) if when.tzinfo else when.replace(tzinfo=KST)
            if timedelta(minutes=-10) <= now - when <= timedelta(hours=hours):
                out.append(_item(title, link, when, src))
    return out


# 공시 제목은 정해진 서식이라 기사와 따로 나눕니다. 위에서부터 먼저 맞는 것을 씁니다.
# (제목, 방향, 세기, 스윙 확률 가감 %p). 가감은 2018~2023년과 2024~2026년에 모두 확인된 것만 넣었습니다:
#   최대주주 변경·다른 회사 인수·투자판단 공시 뒤 3일은 같은 날 다른 종목보다 이익 확률이 5.5%p, 7.5%p 낮았고,
#   공급계약·자사주·소각·무상증자는 오히려 1.3%p, 0.8%p 낮아 가산점을 주지 않습니다.
SKIP = r"배당기준일|주주명부폐쇄|발행실적보고서|결과보고서|상황보고서|청약결과|발행결과|주주총회|정정신고|기업설명회|안내공시"
FILED = [
    (r"철회|해제|재개|무혐의|기각|취하", 0, 1, 0),
    (r"회생절차\s*종결", 0, 1, 0),                                        # 법원 관리를 끝내는 절차
    (r"유상증자.*(종속회사|자회사)", -1, 1, 0),                              # 자회사의 증자라 이 회사 주식 수는 그대로
    (r"만기전\s*(사채)?취득|신탁계약\s*해지", 0, 1, 0),                    # 빚을 미리 갚거나 자사주 신탁이 끝난 것
    (r"매매거래\s*정지.*(합병|분할|병합|변경상장|무상증자|공급계약)", 0, 1, 0),         # 절차상 정지
    (r"상장폐지|상장적격성|매매거래\s*정지|횡령|배임|의견거절|감사의견|부도|회생절차|파산신청|불성실공시|영업정지|감자결정", -1, 2, 0),
    (r"유상증자결정|유무상증자결정|전환사채권?발행결정|신주인수권부사채권?발행결정|교환사채권?발행결정|전환사채매도결정", -1, 2, 0),
    (r"최대주주\s*변경|주식양수도|타법인\s*주식.*(취득|양수)\s*결정|투자판단", -1, 1, -5),
    (r"공급계약\s*해지|계약해지|소송|투자경고|투자위험|과징금|벌금|생산중단|관리종목", -1, 1, 0),
    (r"무상증자결정|자기주식\s*취득\s*결정|자기주식취득신탁계약\s*체결|주식\s*소각\s*결정|공급계약\s*체결|품목\s*허가", 1, 1, 0),
]


def filed(name: str) -> tuple[int, int, int] | None:
    """공시 제목 → (방향, 세기, 확률 가감). 주가와 거의 관계없는 절차 공시는 None."""
    for pat, d, s, a in FILED:
        if re.search(pat, name):
            if d and "정정]" in name[:12]:                  # 예전 공시의 정정은 두 기간 모두 영향이 없었음
                return 0, 1, 0
            return None if d and re.search(SKIP, name) else (d, s, a)
    if re.search(SKIP, name):
        return None
    return (0, 1, 0) if re.search(r"주요사항|영업.*실적|손익구조|현금.*배당결정|조회공시|풍문", name) else None


def dart(now: datetime, days: int = 3) -> dict[str, list[dict]]:
    """최근 공시 {종목코드: [소식]}. 종목마다 중요한 것부터. 무료 키: https://opendart.fss.or.kr"""
    key, out = os.getenv("DART_API_KEY"), {}
    if not key:
        return out
    total, seen = 0, set()
    for cls in "YK":
        for kind in "BI":                                   # 주요사항보고, 거래소공시
            page, last = 1, 1
            while page <= min(last, 40):
                try:
                    r = requests.get("https://opendart.fss.or.kr/api/list.json", timeout=15, params=dict(
                        crtfc_key=key, bgn_de=(now - timedelta(days)).strftime("%Y%m%d"), end_de=now.strftime("%Y%m%d"),
                        corp_cls=cls, pblntf_ty=kind, page_no=page, page_count=100)).json()
                except (requests.RequestException, ValueError) as e:
                    print(f"  공시 일부를 받지 못했습니다: {type(e).__name__}")       # 주소에 키가 있어 내용은 적지 않음
                    break
                if r.get("status") != "000":
                    if r.get("status") != "013":                # 013 = 조회된 자료 없음
                        print(f"  공시를 받지 못했습니다: {r.get('status')} {r.get('message', '')}")
                    break
                last, total = int(r.get("total_page", 1)), total + len(r["list"])
                for x in r["list"]:
                    name = re.sub(r"\s+", " ", x["report_nm"]).strip()
                    got = filed(name)
                    if not got or (x["stock_code"], name) in seen:
                        continue
                    seen.add((x["stock_code"], name))
                    day = datetime.strptime(x["rcept_dt"], "%Y%m%d")
                    out.setdefault(x["stock_code"], []).append(dict(
                        t=_line("공시: " + name), d=got[0], s=got[1], a=got[2], w=day.strftime("%Y-%m-%d"), n="DART 공시", v=1,
                        u="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=" + x["rcept_no"]))
                page += 1
    for rows in out.values():
        rows.sort(key=lambda x: (x["d"] < 0 and x["s"] == 2, x["d"] != 0, x["w"]), reverse=True)
    print(f"  공시 {total}건 확인, 주가와 관계있는 종목 {len(out)}개")
    return out


EARN = re.compile(r"영업\(?잠정\)?실적|잠정.*실적")


def earnings(now: datetime, days: int = 9) -> dict[str, str]:
    """최근 잠정실적(공정공시)을 낸 종목 {코드: 날짜}. 정정 공시는 뺍니다. 스윙 순서를 정할 때 씁니다."""
    key, out = os.getenv("DART_API_KEY"), {}
    if not key:
        return out
    for cls in "YK":
        page, last = 1, 1
        while page <= min(last, 20):
            try:
                r = requests.get("https://opendart.fss.or.kr/api/list.json", timeout=15, params=dict(
                    crtfc_key=key, bgn_de=(now - timedelta(days)).strftime("%Y%m%d"), end_de=now.strftime("%Y%m%d"),
                    corp_cls=cls, pblntf_detail_ty="I002", page_no=page, page_count=100)).json()
            except (requests.RequestException, ValueError) as e:
                print(f"  잠정실적 공시를 받지 못했습니다: {type(e).__name__}")       # 주소에 키가 있어 내용은 적지 않음
                break
            if r.get("status") != "000":
                break
            last = int(r.get("total_page", 1))
            for x in r["list"]:
                name = x.get("report_nm", "")
                if x.get("stock_code") and EARN.search(name) and "정정" not in name:
                    d = f"{x['rcept_dt'][:4]}-{x['rcept_dt'][4:6]}-{x['rcept_dt'][6:]}"
                    out[x["stock_code"]] = max(out.get(x["stock_code"], ""), d)
            page += 1
    return out


def _mentions(name: str, title: str) -> bool:
    """제목에 종목명이 온전한 낱말로 나오는지. 'LG'가 'LG전자'에 걸리지 않게 합니다."""
    josa = r"(?:은|는|이|가|을|를|의|와|과|도|에|로|까지|부터|만)?"
    return re.search(rf"(?<![가-힣A-Za-z0-9]){re.escape(name)}{josa}(?![가-힣A-Za-z0-9])", title) is not None


def gather(names: dict[str, str], now: datetime | None = None, limit: float | None = None) -> dict:
    """names: {종목코드: 종목명} 전 종목. 화면이 읽는 모양으로 돌려줍니다."""
    now = now or datetime.now(KST)
    items = rss(now, 72)
    stocks = []
    usable = [(c, n) for c, n in names.items() if len(n) >= 2]
    for x in items:
        stocks += [dict(x, c=c) for c, n in usable if n in x["t"] and _mentions(n, x["t"])]
    for code, rows in dart(now).items():
        if code in names:
            stocks += [dict(x, c=code) for x in rows[:3]]
    read_filings(stocks, names, limit)
    recent = (now - timedelta(hours=30)).strftime("%Y-%m-%d %H:%M")
    market = [x for x in items if re.search(MARKET, x["t"]) and x["w"] >= recent]
    newest = lambda a: sorted(a, key=lambda x: x["w"], reverse=True)
    # 호재·악재는 모두 남기고, 방향이 없는 소식만 개수를 제한
    told, rest = [x for x in stocks if x["d"]], [x for x in stocks if not x["d"]]
    stocks = newest(told + newest(rest)[:100])
    return dict(at=now.strftime("%Y-%m-%d %H:%M"), by="rss", ok=bool(items or stocks), market=newest(market)[:10], stocks=stocks)


def read_filings(stocks: list[dict], names: dict[str, str], limit: float | None = None) -> None:
    """공시 원문을 읽어 쉬운 요약(f)을 붙이고, 제목에 안 드러난 상장폐지 결정 같은 일은 큰 악재로 올립니다."""
    no = lambda x: x["u"].rsplit("=", 1)[-1]
    mine = sorted((x for x in stocks if x.get("a") is not None), key=lambda x: (not x["d"], x["w"]))
    try:
        got = filing.load(list(dict.fromkeys(map(no, mine))), {no(x): x["t"].removeprefix("공시: ") for x in mine}, names, limit)
    except Exception as e:                                  # 요약이 없어도 공시 목록은 그대로 나가야 함
        print(f"  공시 원문을 읽지 못했습니다: {type(e).__name__}")
        return
    for x in mine:
        g = got.get(no(x))
        if g:
            if g.get("z"):                                  # 1 = 중대한 일, -1 = 너무 작은 일
                x.update(d=-1, s=2, a=0) if g["z"] > 0 else x.update(d=0, s=1, a=0)
            m = g["m"]
            if not x["a"]:                                  # 설명과 실제 반영이 어긋나지 않게
                m = m.replace(filing.LOW, "예전 공시를 고친 것이라 확률에는 반영하지 않았습니다." if "정정]" in x["t"] else "")
            if not (x["d"] < 0 and x["s"] == 2):
                m = m.replace(filing.OUT, "")
            x["f"] = {k: v for k, v in dict(e=g["e"], m=m.strip(), r=g["r"]).items() if v}


def alerts(old: dict, new: dict, codes) -> list[dict]:
    """감시 종목에 새로 나온 호재·악재."""
    seen = {(x["c"], x["u"]) for x in old.get("stocks", [])}
    return [x for x in new["stocks"] if x["c"] in codes and x["d"] and (x["c"], x["u"]) not in seen]
