"""예정된 큰 일정(미국 기업 실적, 금리 결정 등)과 거기에 흔들릴 종목.

결과가 좋을지 나쁠지는 미리 알 수 없으므로 방향을 예측하지 않습니다. 사고 나서 팔기 전에 일정이 끼어 있는지만 알립니다.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from . import config

HERE = Path(__file__).resolve().parent
GROUPS = {"semi": (re.compile(r"반도체|HBM|CXL|3D낸드|SSD"), re.compile(r"반도체|메모리|프로브|웨이퍼|Probe", re.I))}      # 테마 이름, 하는 일


def next_open(now: datetime) -> datetime:
    d = now.replace(hour=9, minute=0, second=0, microsecond=0)
    while d <= now or d.weekday() > 4 or d.strftime("%Y-%m-%d") in config.HOLIDAYS:
        d += timedelta(1)
    return d


def _work(code: str) -> str:
    """회사가 하는 일(앱의 회사 소개 자료)."""
    for f in (HERE.parent / "site" / "firm").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        if code in d:
            return json.dumps(d[code], ensure_ascii=False)
    return ""


def upcoming(r: dict, now: datetime, path: Path | None = None) -> list[dict]:
    """다음 장이 열리기 전에 나오는 일정 [{at, n, g, w, c: 영향받을 후보 종목}]. now는 한국 시간."""
    try:
        L = json.loads((path or HERE / "events.json").read_text(encoding="utf-8"))["events"]
    except (OSError, ValueError, KeyError):
        return []
    now = now.replace(tzinfo=None)
    end, out, work = next_open(now).strftime("%Y-%m-%d %H:%M"), [], {}
    codes = list(dict.fromkeys(c for k in r["gate"] for c in r["gate"][k]))
    for e in sorted(L, key=lambda e: e["at"]):
        if not now.strftime("%Y-%m-%d %H:%M") <= e["at"] <= end:
            continue
        hit = []
        if e["g"] in GROUPS:
            a, b = GROUPS[e["g"]]
            named = {c for n, x in r.get("themes") or [] if a.search(n) for c in x}
            for c in codes:
                if c not in named and c not in work:
                    work[c] = _work(c)
                if c in named or b.search(work.get(c, "")):
                    hit.append(c)
        out.append(dict(e, c=hit))
    return out
