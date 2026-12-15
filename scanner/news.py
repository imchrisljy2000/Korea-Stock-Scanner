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

KST = timezone(timedelta(hours=9))
FEEDS = {"한국경제": "https://www.hankyung.com/feed/finance", "세계파이낸스": "https://www.segyefn.com/views/rss/stock.xml"}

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


def dart(now: datetime, days: int = 3) -> dict[str, list[dict]]:
    """최근 공시 {종목코드: [소식]}. 무료 키: https://opendart.fss.or.kr"""
    key, out = os.getenv("DART_API_KEY"), {}
    if not key:
        return out
    for cls in "YK":
        for page in range(1, 11):
            try:
                r = requests.get("https://opendart.fss.or.kr/api/list.json", timeout=15, params=dict(
                    crtfc_key=key, bgn_de=(now - timedelta(days)).strftime("%Y%m%d"), end_de=now.strftime("%Y%m%d"),
                    corp_cls=cls, page_no=page, page_count=100)).json()
            except (requests.RequestException, ValueError):
                return out
            if r.get("status") != "000":
                break
            for x in r["list"]:
                name = re.sub(r"\s+", " ", x["report_nm"]).strip()
                d, s = judge(name)
                if d == 0 and not re.search(r"주요사항|실적|계약|배당|자기주식|투자판단", name):
                    continue                                   # 정기보고서 등은 생략
                day = datetime.strptime(x["rcept_dt"], "%Y%m%d")
                out.setdefault(x["stock_code"], []).append(dict(
                    t=_line("공시: " + name), d=d, s=s, w=day.strftime("%Y-%m-%d"), n="DART 공시", v=1,
                    u="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=" + x["rcept_no"]))
            if page >= int(r.get("total_page", 1)):
                break
    return out


def _mentions(name: str, title: str) -> bool:
    """제목에 종목명이 온전한 낱말로 나오는지. 'LG'가 'LG전자'에 걸리지 않게 합니다."""
    josa = r"(?:은|는|이|가|을|를|의|와|과|도|에|로|까지|부터|만)?"
    return re.search(rf"(?<![가-힣A-Za-z0-9]){re.escape(name)}{josa}(?![가-힣A-Za-z0-9])", title) is not None


def gather(names: dict[str, str], now: datetime | None = None) -> dict:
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
    recent = (now - timedelta(hours=30)).strftime("%Y-%m-%d %H:%M")
    market = [x for x in items if re.search(MARKET, x["t"]) and x["w"] >= recent]
    newest = lambda a: sorted(a, key=lambda x: x["w"], reverse=True)
    return dict(at=now.strftime("%Y-%m-%d %H:%M"), by="rss", ok=bool(items or stocks), market=newest(market)[:10], stocks=newest(stocks)[:200])


def alerts(old: dict, new: dict, codes) -> list[dict]:
    """감시 종목에 새로 나온 호재·악재."""
    seen = {(x["c"], x["u"]) for x in old.get("stocks", [])}
    return [x for x in new["stocks"] if x["c"] in codes and x["d"] and (x["c"], x["u"]) not in seen]
