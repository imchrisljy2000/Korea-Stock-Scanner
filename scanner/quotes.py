"""장중 실시간 가격: 증권사 현재가를 2분쯤마다 받아 앱에 quotes.json으로 올립니다.

장중 스캔(확률 계산)은 7분쯤 걸리고 GitHub 예약이 자주 밀려 가격이 40~50분씩 늦었습니다.
그래서 가격만 따로, 짧게 끝나는 실행을 장 마감까지 이어서 돌립니다(한 번 끝나면 다음 실행을 스스로 켬).

    python -m scanner.quotes build <사이트 폴더> <data 브랜치 폴더> <공개용 폴더>
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

KST = timezone(timedelta(hours=9))
DATA = ("data.json", "charts.json", "news.json", "version.json", "bot.json", "keys.json", "us.json", "digest.json", "ustheme.json")
OPEN, CLOSE = "09:00", "15:36"                     # 15:30 종가가 나올 때까지


def market_open(now: datetime | None = None) -> bool:
    from . import config
    now = now or datetime.now(KST)
    return now.weekday() < 5 and now.strftime("%Y-%m-%d") not in config.HOLIDAYS and config.clock(OPEN, now.strftime("%Y-%m-%d")) <= now.strftime("%H:%M") < CLOSE


def codes_of(data: Path) -> list[str]:
    try:
        return [a[0] for a in json.loads((Path(data) / "data.json").read_text(encoding="utf-8"))["stocks"]]
    except (OSError, ValueError, KeyError):
        return []


def table(q, now: datetime) -> dict:
    """현재가 표 → 앱이 읽는 모양. q: 종목코드 → Close(현재가), base(전날 종가)."""
    out = {}
    for c, r in q.iterrows():
        p, b = float(r.get("Close") or 0), float(r.get("base") or 0)
        if p > 0:
            out[str(c)] = [int(p) if p == int(p) else p, round(p / b - 1, 5) if b > 0 else None]
    return dict(t=now.strftime("%Y-%m-%d %H:%M:%S"), q=out)


def build(site: Path, data: Path, pub: Path, quotes: dict | None) -> str:
    """저장소 화면(site) + 지금 올라가 있는 자료(data 브랜치) + 새 가격 → 공개용 폴더. 화면 지문(APPV)도 스캔 때와 같게 적습니다."""
    from . import usmarket, uspick
    from .access import stamp
    site, data, pub = Path(site), Path(data), Path(pub)
    shutil.rmtree(pub, ignore_errors=True)
    shutil.copytree(site, pub, ignore=shutil.ignore_patterns(*DATA, "x", "quotes.json"))
    for n in DATA:
        if (data / n).exists():
            shutil.copy(data / n, pub / n)
    if (data / "x").is_dir():
        shutil.copytree(data / "x", pub / "x")
    usmarket.attach(pub)
    uspick.attach(pub)
    if quotes:
        (pub / "quotes.json").write_text(json.dumps(quotes, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    h = stamp(pub)
    if h and (pub / "version.json").exists():
        v = json.loads((pub / "version.json").read_text(encoding="utf-8"))
        v["a"] = h
        (pub / "version.json").write_text(json.dumps(v), encoding="utf-8")
    return h


def keep_newer(site: Path, live: Path) -> bool:
    """지금 올라가 있는 자료가 방금 계산한 것보다 새 날짜면 그것을 그대로 씁니다.
    공식 시세가 올라오기 전(대개 19시 전)에 밤 스캔을 돌리면 어제 기준으로 계산되어, 장 마감 확정 추천을 되돌리게 됩니다(2026-12-23에 한 번 있었음)."""
    site, live = Path(site), Path(live)
    try:
        a, b = (json.loads((d / "data.json").read_text(encoding="utf-8")) for d in (site, live))
    except (OSError, ValueError):
        return False
    if b["asof"] <= a["asof"]:
        return False
    v = json.loads((site / "version.json").read_text(encoding="utf-8"))
    for n in DATA:
        if (live / n).exists():
            shutil.copy(live / n, site / n)
    w = json.loads((site / "version.json").read_text(encoding="utf-8")) | dict(a=v.get("a", ""))
    new, hit = {tuple(x[:3]): x for x in (a.get("record") or {}).get("deals") or []}, 0
    for x in (b.get("record") or {}).get("deals") or []:      # 매매 기록에 산 이유·판 이유가 빠져 있으면 방금 계산한 기록에서 채움(값은 새 시세 것 그대로)
        y = new.get(tuple(x[:3]), x)
        hit += len(y) > len(x)
        x += y[len(x):]
    if hit:
        (site / "data.json").write_text(json.dumps(b, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    w["v"] = w["v"].rstrip("+")                              # 12/24에 잠깐 붙였던 표시를 지움. 사본 동기화가 자료 시각과 같은지 확인함
    (site / "version.json").write_text(json.dumps(w), encoding="utf-8")
    print(f"올라가 있는 {b['asof']} 자료가 방금 계산한 {a['asof']}보다 새것이라 그대로 둡니다.")
    return True


def output(**kw):
    f = os.getenv("GITHUB_OUTPUT")
    if f:
        with open(f, "a", encoding="utf-8") as o:
            for k, v in kw.items():
                o.write(f"{k}={v}\n")


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[0] != "build":
        print(__doc__)
        return 2
    site, data, pub = map(Path, argv[1:])
    now = datetime.now(KST)
    if not market_open(now):
        print("장중이 아니라 가격을 받지 않습니다.")
        output(ok=0, more=0)
        return 0
    codes = codes_of(data)
    if not codes:
        print("종목 목록이 없어 멈춥니다.")
        output(ok=0, more=1)
        return 0
    import signal
    from .kis import Kis, KisError

    def late(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, late)
    signal.alarm(int(os.getenv("QUOTE_LIMIT", "150")))      # 장중 계산과 겹쳐 증권사가 느릴 때는 이번 차례를 넘기고 다음에 다시
    try:
        q = Kis().quotes(codes, print)
    except (KisError, TimeoutError) as e:
        print("가격을 제때 받지 못해 이번에는 넘어갑니다:", type(e).__name__)
        output(ok=0, more=1)
        return 0
    finally:
        signal.alarm(0)
    if len(q) < 0.8 * len(codes):
        print(f"가격을 {len(q)}종목밖에 받지 못해 이번에는 올리지 않습니다.")
        output(ok=0, more=1)
        return 0
    t = datetime.now(KST)
    build(site, data, pub, table(q, t))
    print(f"{len(q):,}종목 가격을 {t:%H:%M:%S} 기준으로 만들었습니다.")
    output(ok=1, more=int(market_open(t + timedelta(minutes=1))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
