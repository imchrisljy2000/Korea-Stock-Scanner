"""예정된 큰 일정(미국 기업 실적, 금리 결정 등)과 거기에 흔들릴 종목.

결과가 좋을지 나쁠지는 미리 알 수 없으므로 방향을 예측하지 않습니다. 사고 나서 팔기 전에 일정이 끼어 있는지만 알립니다.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from . import config
from .data import CACHE

HERE = Path(__file__).resolve().parent
FILE, NY, KR = CACHE / "events2.json", ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
_g = lambda theme, work=None: (re.compile(theme), re.compile(work, re.I) if work else None)
GROUPS = {"semi": _g(r"반도체|HBM|CXL|3D낸드|SSD", r"반도체|메모리|프로브|웨이퍼|Probe"),                      # 테마 이름, 하는 일
          "ev": _g(r"2차전지|전기차|자율주행|테슬라"), "apple": _g(r"아이폰|애플"),
          "ai": _g(r"데이터센터|전력기기|인공지능|온디바이스AI|클라우드|HBM"), "power": _g(r"전력기기|원자력|원전|가스터빈"),
          "diet": _g(r"비만|당뇨"), "arms": _g(r"방위산업|방산|전쟁"), "video": _g(r"드라마|영상콘텐츠|OTT|넷플릭스")}
# 실적이 국내 관련주를 흔드는 미국 상장사: 이름, 묶음, 무게(2 크게 흔들림)
FIRMS = {"MU": ("마이크론", "semi", 2), "NVDA": ("엔비디아", "semi", 2), "AVGO": ("브로드컴", "semi", 2), "AMD": ("AMD", "semi", 2), "TSM": ("TSMC", "semi", 2),
         "ASML": ("ASML", "semi", 2), "INTC": ("인텔", "semi", 1), "QCOM": ("퀄컴", "semi", 1), "AMAT": ("어플라이드 머티어리얼즈", "semi", 1), "LRCX": ("램리서치", "semi", 1),
         "SNDK": ("샌디스크", "semi", 1), "WDC": ("웨스턴디지털", "semi", 1), "TSLA": ("테슬라", "ev", 2), "AAPL": ("애플", "apple", 2), "MSFT": ("마이크로소프트", "ai", 1),
         "GOOGL": ("알파벳(구글)", "ai", 1), "META": ("메타", "ai", 1), "AMZN": ("아마존", "ai", 1), "ORCL": ("오라클", "ai", 1), "GEV": ("GE버노바", "power", 1),
         "LLY": ("일라이릴리", "diet", 1), "LMT": ("록히드마틴", "arms", 1), "NFLX": ("넷플릭스", "video", 1)}
MONTHS = {m: i for i, m in enumerate("January February March April May June July August September October November December".split(), 1)}


def kst(day: str, hm: str) -> str:
    """미국 동부 시각을 한국 시각으로(서머타임 포함)."""
    return datetime.strptime(day + hm, "%Y-%m-%d%H:%M").replace(tzinfo=NY).astimezone(KR).strftime("%Y-%m-%d %H:%M")


def earnings(rows: list[dict], day: str) -> list[dict]:
    """나스닥 실적 달력의 하루치. 시각이 없으면 장 마감 뒤로 봅니다(대부분 그렇고, 하루 일찍 알리는 쪽이 안전함)."""
    out = []
    for x in rows or []:
        if f := FIRMS.get(x.get("symbol")):
            pre = x.get("time") == "time-pre-market"
            out.append(dict(at=kst(day, "07:00" if pre else "16:00"), n=f"{f[0]} 실적 발표", g=f[1], w=f[2], s=x["symbol"]))
    return out


def fomc(page: str) -> list[dict]:
    """연준 회의 일정. 결정은 둘째 날 오후 2시(동부)에 나옵니다."""
    t, out = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page)), []
    parts = re.split(r"(20\d\d) FOMC Meetings", t)
    for y, body in zip(parts[1::2], parts[2::2]):
        for m, m2, d in re.findall(r"\b(" + "|".join(MONTHS) + r")(?:/([A-Z][a-z]+))? \d{1,2} ?- ?(\d{1,2})(?!\d)\*?(?! ?,? ?\d{4})", body):      # 뒤에 해가 적힌 것(다음 해 첫 회의 안내 등)은 이 해의 회의가 아님
            k = next((v for n, v in MONTHS.items() if m2 and n.startswith(m2[:3])), MONTHS[m])
            if date(int(y), k, int(d)).weekday() > 4:          # 결정은 늘 평일에 나옴. 주말이면 잘못 읽은 것
                continue
            out.append(dict(at=kst(f"{y}-{k:02d}-{int(d):02d}", "14:00"), n="미국 연준 금리 결정", g="all", w=1))
    return out


def refresh(today: date | None = None, hours: float = 10, log=print) -> None:
    """앞으로 8일의 실적과 연준 일정을 받아 보관. 받지 못하면 지난번 것을 그대로 씁니다."""
    if FILE.exists() and time.time() - FILE.stat().st_mtime < hours * 3600:
        return
    today, H, got, bad = today or datetime.now(NY).date(), {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, [], 0
    for n in range(9):
        d = today + timedelta(n)
        if d.weekday() > 4:
            continue
        try:
            r = requests.get("https://api.nasdaq.com/api/calendar/earnings", params=dict(date=str(d)), headers=H, timeout=12)
            got += earnings(((r.json() or {}).get("data") or {}).get("rows"), str(d))
        except (requests.RequestException, ValueError, AttributeError):
            bad += 1
            if bad > 2:
                break
    try:
        got += fomc(requests.get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", timeout=15).text)
    except requests.RequestException:
        bad += 1
    if bad > 2:
        log("  일정을 받지 못해 지난번 것을 씁니다.")
        return
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    log(f"  일정 {len(got)}건")


def known(path: Path | None = None) -> list[dict]:
    """손으로 확인해 적은 일정 + 자동으로 받은 일정(같은 회사 실적은 하나만)."""
    L = json.loads((path or HERE / "events.json").read_text(encoding="utf-8"))["events"]
    if path is None and FILE.exists():
        seen = {(e.get("s"), e["at"][:10]) for e in L if e.get("s")}
        L += [e for e in json.loads(FILE.read_text(encoding="utf-8")) if (e.get("s"), e["at"][:10]) not in seen or not e.get("s")]
    return L


def next_open(now: datetime) -> datetime:
    d, late = now.replace(hour=9, minute=0, second=0, microsecond=0), lambda x: x + timedelta(minutes=config.late(x.strftime("%Y-%m-%d")))
    while late(d) <= now or d.weekday() > 4 or d.strftime("%Y-%m-%d") in config.HOLIDAYS:
        d += timedelta(1)
    return late(d)


def _works() -> dict:
    """회사마다 하는 일(앱의 회사 소개 자료)."""
    out = {}
    for f in (HERE.parent / "site" / "firm").glob("*.json"):
        out.update(json.loads(f.read_text(encoding="utf-8")))
    return out


def upcoming(r: dict, now: datetime, path: Path | None = None, days: int = 0) -> list[dict]:
    """예정된 일정 [{at, n, g, w, c: 영향받을 후보 종목}]. now는 한국 시간.
    days=0이면 다음 장이 열리기 전까지, 5면 그 뒤 5거래일 동안(다음 날 아침에 사서 들고 있는 기간)의 큰 일정만."""
    try:
        L = known(path)
    except (OSError, ValueError, KeyError):
        return []
    now = now.replace(tzinfo=None)
    start, end = now, next_open(now)
    if days:
        start = end
        for _ in range(days):
            end = next_open(end)
    a_, b_ = start.strftime("%Y-%m-%d %H:%M"), end.strftime("%Y-%m-%d %H:%M")
    out, work = [], None
    codes = list(dict.fromkeys(c for d in (r["gate"], r.get("picks") or {}) for k in d for c in d[k]))
    for e in sorted(L, key=lambda e: e["at"]):
        if not a_ <= e["at"] <= b_ or (days and e["w"] < 2):
            continue
        hit = []
        if e["g"] in GROUPS:
            a, b = GROUPS[e["g"]]
            named = {c for n, x in r.get("themes") or [] if a.search(n) for c in x}
            if b and work is None:
                work = _works()
            hit = [c for c in codes if c in named or b and b.search(json.dumps(work.get(c, ""), ensure_ascii=False))]
        out.append(dict(e, c=hit))
    return out
