"""이슈 자리를 뺀 장기(이름은 scanner/names.py의 pine): 장기 칸에서 이슈 자리를 빼고 점수만으로 고르면 나은지 보는 숨은 장부. 화면과 알림에는 쓰지 않습니다.

장기 칸은 테마 네 자리 가운데 하나를 행사나 뉴스로 고릅니다. 그 자리에는 지난 기록이 없어 검증 성적에도 빠져 있습니다.
그래서 두 가지를 나란히 적습니다.
- 자리 견주기: 날마다 '지금 고른다면' 이슈 자리에 들 종목과, 나머지 다섯은 그대로 두고 그 자리에 들어왔을 점수 1위. 20거래일 뒤의 수익을 견줌.
- 장부 견주기: 첫날 장기 칸의 장부를 그대로 물려받아 이슈 자리의 종목만 점수 1위로 바꾸고, 그 뒤로는 이슈 없이 같은 규칙으로 사고팜.
장기 칸의 상태와 계산은 읽기만 하고 고치지 않습니다.
"""
from __future__ import annotations

import json

import numpy as np

from . import config, longterm
from .data import CACHE

FILE = CACHE / "marks" / "pine.json"


def spare(b: longterm.Board, held: dict[str, str], skip=()) -> str | None:
    """들고 있는(또는 고른) 종목을 그대로 두고 테마 한 자리를 더 채울 때의 점수 1위. held: 종목 → 대형·테마(big·mid)."""
    used = {b.ind.get(c, "") for c, g in held.items() if g != "big"} - {""}
    return next((c for c in b.best(b.mid) if c not in held and c not in skip and not (b.ind[c] and b.ind[c] in used)), None)


def pair(b: longterm.Board, got: list[dict]) -> dict | None:
    """오늘 고른다면 이슈 자리에 들 종목(c)과 그 자리의 점수 1위(alt). 이슈가 없는 날은 None."""
    slot = next((x for x in got if x["g"] == "mid" and (x["k"] == "issue" or x.get("why"))), None)
    if not slot:
        return None
    rest = {x["c"]: x["g"] for x in got if x is not slot}
    return dict(c=slot["c"], k="행사" if slot["k"] == "issue" else "뉴스", why=slot["why"], alt=spare(b, rest))


def seed(main: dict, b: longterm.Board) -> dict:
    """장기 칸의 장부를 물려받아 이슈 자리의 종목만 점수 1위로 바꿔 든 것에서 시작(바꾸는 비용은 치지 않음)."""
    s = json.loads(json.dumps({k: main[k] for k in ("pos", "book", "left", "picked", "ver", "up", "plan") if k in main}))
    bk, pos = s["book"], s["pos"]
    old = next((c for c, p in pos.items() if p.get("ev") or p.get("why")), None)
    new = old and spare(b, {c: p.get("g", "mid") for c, p in pos.items() if c != old}, {old})
    if new and old in bk["hold"]:
        bk["hold"][new] = bk["hold"].pop(old)
        pos[new] = {"in": b.day, "e": float(b.close[new]), "of": 1.0, "w": pos.pop(old)["w"], "g": "mid", "k": "pick", "nan": 0}
    worth = lambda x: x["cash"] + sum(x["hold"].values())
    return s | dict(since=b.day, base=[worth(bk), worth(main["book"])], swap=[old, new], trades=[], nav=[], rows=[])


def update(m, log=print) -> dict | None:
    """장기 칸의 그날 계산이 끝난 뒤에 부름. 같은 날 다시 불러도 한 번만 굴립니다."""
    x = longterm.LAST
    if not x or x["day"] < config.PINE_FROM or not x["ready"]:
        return None
    b, day, main = x["b"], x["day"], x["state"]
    s = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else None
    if s is None:
        p = main.get("plan") or {}
        if p.get("sell") or p.get("buy") or p.get("trim") or main.get("day") != day:      # 사고파는 중인 날에는 시작하지 않음
            log("  이슈 자리를 뺀 장부: 장기 칸이 사고파는 날이라 다음 날 시작합니다.")
            return None
        s = seed(main, b)
    elif day < s["day"]:
        return s
    elif day > s["day"]:
        for c, p in s["pos"].items():
            s.setdefault("left", {})[c] = {k: p[k] for k in ("in", "of") if k in p}
        longterm.roll(s, b, m.px, x["etfs"], m.info.Name)
        longterm.step(b, s, m.info.Name)
        s["ver"], s["up"] = longterm.VER, x["up"]
        s["book"]["etf"] = "069500" if x["up"] else "153130"
        keep = {*s["pos"], *(c for c, _ in s["plan"]["sell"])}
        s["left"] = {c: v for c, v in s["left"].items() if c in keep}
    s["day"] = day
    nav = [s["book"]["cash"] + sum(s["book"]["hold"].values()), main["book"]["cash"] + sum(main["book"]["hold"].values())]
    s["nav"] = [r for r in s["nav"] if r[0] < day] + [[day, *(round(float(v / z), 6) for v, z in zip(nav, s["base"]))]]      # [날, 이슈 없이, 장기 칸] 시작한 날 = 1
    now = pair(b, longterm.choose(b, x["hot"], x["ev"], x["mem"]))      # 오늘 처음 고른다면(장기 칸이 그 행사를 이미 끝냈는지는 따지지 않음)
    s["rows"] = [r for r in s["rows"] if r[0] < day] + ([[day, now["c"], now["alt"], now["k"], now["why"]]] if now and now["alt"] else [])
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(s, ensure_ascii=False, default=lambda v: float(v) if isinstance(v, np.floating) else str(v)), encoding="utf-8")
    a, t = s["nav"][-1][1:]
    log(f"  이슈 자리를 뺀 장부: {len(s['nav'])}일째, 시작한 뒤 이슈 자리 없이 {a - 1:+.2%} / 지금 방식 {t - 1:+.2%}, 오늘 고른다면 이슈 자리 {'있음' if now else '없음'}")
    return s
