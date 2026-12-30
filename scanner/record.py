"""실전 채점: 추천을 장이 열리기 전에 적어 두고, 나중에 실제 시세로 이겼는지 채점합니다.

- 한 번 적은 추천은 고치지 않습니다. GitHub의 record 브랜치에 날마다 쌓여 바뀐 흔적이 남습니다.
- 다음 거래일 아침 8시 30분이 지나서 나온 목록은 적지 않습니다. 결과를 보고 고른 것처럼 되기 때문입니다.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np

from . import backtest, config, surge
from .data import CACHE, Market
from .model import SCORED

FILE = CACHE / "record.json"
KINDS = ("lead", "swing", "overnight")
SHOWN = ("surge", *KINDS)                                   # 앱의 성적에 넣는 매매
JUMP = ("surge", *surge.SIDE)                               # 다음 거래일 시가에 사서 목표나 손절에 먼저 닿는 쪽에 파는 것(surge0~3은 견주려고 채점만. 무엇인지는 surge.py)
NIGHT = ("overnight", "night0")                             # 종가에 사서 다음 날 시가에 파는 것
DONE = ("목표", "손절", "기간", "시가")


def load() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else dict(days=[], rows=[])


def save(rec: dict) -> None:
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(rec, ensure_ascii=False, indent=0, allow_nan=False), encoding="utf-8")


def deadline(asof: str) -> datetime:
    """다음 거래일 아침 8시 30분(동시호가 시작)."""
    d = datetime.strptime(asof, "%Y-%m-%d") + timedelta(days=1)
    while d.weekday() >= 5 or d.strftime("%Y-%m-%d") in config.HOLIDAYS:
        d += timedelta(days=1)
    return d.replace(hour=8, minute=30)


def chance(r: dict, row: list, k: str) -> float | None:
    """그 종목에 보여 준 이익 확률(%)."""
    return r["detail"][row[0]]["lead"]["pr"] if k == "lead" else row[12][SCORED.index(k)]


def adjust(rec: dict, r: dict) -> dict:
    """실전 승률이 보여 준 확률보다 낮으면 그만큼 확률을 내립니다. 높아도 올리지 않습니다.

    매매가 적을 때는 우연이 크므로 LIVE_MIN번부터, 차이의 n/(n+LIVE_PRIOR)만 반영합니다."""
    out = {}
    for k in KINDS:
        a = [x for x in rec["rows"] if x["k"] == k and x["st"] in DONE and x.get("pr") is not None]
        n, cut = len(a), 0.
        if n >= config.LIVE_MIN:
            gap = 100 * np.mean([x["ret"] > 0 for x in a]) - np.mean([x["pr"] for x in a])
            cut = min(0., gap * n / (n + config.LIVE_PRIOR))
        out[k] = round(float(cut), 1)
    if any(out.values()):
        for row in r["stocks"]:
            for k in ("swing", "overnight"):
                q = SCORED.index(k)
                if row[12] and row[12][q] is not None:
                    row[12][q] = round(max(0., row[12][q] + out[k]), 1)
        for d in r["detail"].values():
            if "lead" in d:
                d["lead"]["pr"] = round(max(0., d["lead"]["pr"] + out["lead"]), 1)
    return out


def add(rec: dict, r: dict, now: datetime, late: dict | None = None) -> bool:
    """오늘 목록을 적습니다. now: 한국 시간. 다음 거래일 8시 30분 전까지는 다시 계산한 목록으로 바꾸고, 그 뒤에는 고치지 않습니다.

    late: 오후 3시 전에 실제로 알림을 보낸 오버나잇 목록. 사람들이 보고 산 것은 이 목록이므로, 있으면 종가로 다시 고른 것 대신 이것을 채점합니다."""
    now = now.replace(tzinfo=None)
    if r["mode"] != "close" or now >= deadline(r["asof"]):
        return False
    names, step = {s[0]: s for s in r["stocks"]}, dict(w=list(config.SWING_STEPS))      # 추천할 때의 팔 가격 일정도 함께 적어, 규칙이 바뀌어도 그때 규칙으로 채점
    if r["asof"] in rec["days"]:                              # 급등 후보는 저녁에 한 번 정한 것을 그대로 둠
        rec["rows"] = [x for x in rec["rows"] if x["d"] != r["asof"] or (x["k"] in JUMP and not r.get("surge"))]
    else:
        rec["days"].append(r["asof"])
    sent = [x for x in (late or {}).get("rows", []) if x[0] in names] if late and late["day"] == r["asof"] else []
    told = bool(late) and late["day"] == r["asof"] and "rows" in late      # 쉬라고 알린 날(빈 목록)도 알린 것
    if told:
        rec.setdefault("late", {})[r["asof"]] = dict(sent=[x[0] for x in sent], close=r["gate"]["overnight"][:r["cfg"]["pick"]], pre=late.get("pre", {}))
        for rank, (c, pr, s, t) in enumerate(sent, 1):
            px = names[c][3]
            rec["rows"].append(dict(d=r["asof"], at=late["at"], k="overnight", r=rank, c=c, n=names[c][1], px=px, e=px, s=s, t=t, pr=pr, st="대기", **(dict(by=2) if late.get("by") == 2 else {})))
    for k in KINDS:
        if k == "overnight" and told:
            continue
        for rank, c in enumerate(r["gate"][k][:r["cfg"]["lead"] if k == "lead" else r["cfg"]["pick"]], 1):
            e, s, t = r["detail"][c][k]["p"]
            rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k=k, r=rank, c=c, n=names[c][1], px=names[c][3], e=e, s=s, t=t, pr=chance(r, names[c], k), st="대기", **(dict(cm=int(c in r["calm"])) if k == "lead" and "calm" in r else {}), **(dict(by=2) if (k == "lead" and r.get("by") == 2) or (k == "overnight" and r.get("nby") == 2) else {}), **({} if k == "overnight" else step)))
    # 스윙 예비 후보: 추천 성적과 섞지 않고 따로 적습니다
    for rank, c in enumerate(r.get("spare", {}).get("swing", []), 3):
        e, s, t = r["detail"][c]["swing"]["p"]
        rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k="spare", r=rank, c=c, n=names[c][1], px=names[c][3], e=e, s=s, t=t, pr=chance(r, names[c], "swing"), st="대기", **step))
    # 주도 테마를 예전 순서로 골랐을 3종목(2026-12-28부터): 새 순서와 나중에 견주려고 채점만 합니다
    for rank, c in enumerate(r.get("lead0", []) if r.get("by") == 2 else [], 1):
        if "swing" in r["detail"].get(c, {}):
            e, s, t = r["detail"][c]["swing"]["p"]
            rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k="lead0", r=rank, c=c, n=names[c][1], px=names[c][3], e=e, s=s, t=t, st="대기", **step))
    # 스윙을 쉰 날: 쉬지 않았다면 골랐을 종목을 적어 두고, 정말 쉬는 편이 나았는지 나중에 확인합니다. 유리함 값도 남겨 앞으로의 비교에 씁니다
    if r.get("luck") and r["luck"].get("e") is not None:
        rec.setdefault("odds", {})[r["asof"]] = r["luck"]["e"]
    for rank, c in enumerate(r.get("swing0", []) if (r.get("luck") or {}).get("low") else [], 1):
        if "swing" in r["detail"].get(c, {}):
            e, s, t = r["detail"][c]["swing"]["p"]
            rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k="swing0", r=rank, c=c, n=names[c][1], px=names[c][3], e=e, s=s, t=t, st="대기", **step))
    # 급등 후보 3종목(저녁 계산에서만). 파는 법(ru)도 함께 적어, 규칙이 바뀌어도 추천할 때의 규칙으로 채점. 나란히 견주는 방식들의 3종목도 적음(ru가 없으면 +20% / -10% / 10거래일)
    for rank, x in enumerate(r.get("surge") or [], 1):
        c, y = x["c"], {k: x[k] for k in ("mix", "nw") if x.get(k)} | dict(w=[[t, v] for t, v in x.get("w") or [] if v > 0][:4])
        rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k="surge", r=rank, c=c, n=names[c][1], px=names[c][3], st="대기", ru=list(surge.RULE), y=y))
    for k in JUMP[1:]:
        for rank, c in enumerate(r.get(k) or [], 1):
            rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k=k, r=rank, c=c, n=names[c][1], px=names[c][3], st="대기"))
    # 오버나잇도 예전 순서로 골랐을 종목(2026-12-28부터). 알림을 보낸 날은 보낸 때의 것으로
    src = late if told else r
    for rank, c in enumerate(src.get("night0", []) if src.get("by" if told else "nby") == 2 else [], 1):
        if "overnight" in r["detail"].get(c, {}):
            e, s, t = r["detail"][c]["overnight"]["p"]
            rec["rows"].append(dict(d=r["asof"], at=now.strftime("%Y-%m-%d %H:%M"), k="night0", r=rank, c=c, n=names[c][1], px=names[c][3], e=e, s=s, t=t, st="대기"))
    return True


def score(rec: dict, m: Market) -> None:
    """끝나지 않은 추천을 실제 시세로 채점. 결과 칸만 채우고 추천 내용은 건드리지 않습니다."""
    O, H, L, C = (m.px[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    col, day, last = {c: j for j, c in enumerate(m.px["Close"].columns)}, {d: i for i, d in enumerate(m.dates)}, len(m.dates) - 1
    for x in rec["rows"]:
        zone = x["st"] == "미체결" and x["k"] not in (*NIGHT, *JUMP) and (x.get("z") is None or (x["z"] and x["z"]["st"] == "보유"))
        if x["st"] in DONE or (x["st"] == "미체결" and not zone) or x["c"] not in col or x["d"] not in day:
            continue
        i, j, n = day[x["d"]], col[x["c"]], day[x["d"]] + 1
        if n > last:
            continue
        f = C[i, j] / x["px"] if np.isfinite(C[i, j]) else 1.
        f = f if abs(f - 1) > .15 else 1.                   # 액면분할 등으로 과거 시세가 크게 조정된 경우만 맞춤
        if x["k"] in JUMP:
            if not np.isfinite(O[n, j]):
                x["st"] = "미체결"
                continue
            done, buy = surge.result(O, H, L, C, j, n, last, surge.rule(x)), O[n, j]
            c = C[n:last + 1, j]
            c = c[np.isfinite(c)]
            x["b"] = round(float(buy / f))
            if done:
                x.update(st=done[1], x=round(float(buy * (1 + done[0]) / f)), xd=m.dates[done[2]], ret=round(float(done[0] - config.ROUND_TRIP), 4))
            else:
                x.update(st="보유", ret=round(float(c[-1] / buy - 1 - config.ROUND_TRIP), 4) if len(c) else 0.)
            continue
        o = O[n, j] / f
        buy = x["px"] if x["k"] in NIGHT else o
        y = x                                               # 결과를 적을 곳
        if not np.isfinite(o) or (x["k"] not in NIGHT and o > x["e"]):
            x["st"] = "미체결"
            if not np.isfinite(o) or o > x["e"] * (1 + config.SWING_ZONE):
                x["z"] = 0                                  # 변동 구간보다도 높게 시작
                continue
            y = x["z"] = {}                                 # 살 가격 위 1% 안에서 시작: 샀다면 어땠는지 따로 채점
        if x["k"] in NIGHT:
            done = (O[n, j], "시가", n)
        else:
            done = backtest.swing_exit(O, H, L, j, n, last, buy * f * x["s"] / x["e"], buy * f * x["t"] / x["e"], buy * f, x.get("w"))
        y["b"] = round(float(buy))
        if done:
            y.update(st=done[1], x=round(float(done[0] / f)), xd=m.dates[done[2]], ret=round(float(done[0] / f / buy - 1 - config.ROUND_TRIP), 4))
        else:
            c = C[n:last + 1, j]
            c = c[np.isfinite(c)]
            y.update(st="보유", ret=round(float(c[-1] / f / buy - 1 - config.ROUND_TRIP), 4) if len(c) else 0.)


def explain(rec: dict, r: dict, why) -> int:
    """추천마다 고른 이유를 적어 둡니다. 한 번 적으면 고치지 않습니다.

    w 모델이 본 점, g 무리 강도, op 최근 1년 영업이익(억). why(날짜, 코드, 방식): 그날 자료로 다시 계산."""
    n = 0
    for x in rec["rows"]:
        if x.get("y") or x["k"] not in KINDS:
            continue
        d, y = r["detail"].get(x["c"], {}), None
        if x["d"] == r["asof"] and (d.get(x["k"]) or {}).get("why"):
            y = dict(w=d[x["k"]]["why"], g=(d.get("mates") or {}).get("r20"))
        y = y or why(x["d"], x["c"], x["k"])
        if not y:
            continue
        y["w"] = [[t, v] for t, v in y["w"] if v > 0][:4]
        if d.get("fin") and d["fin"][0] <= x["d"]:
            y["op"] = d["fin"][1]
        x["y"] = y
        n += 1
    return n


def noted(rec: dict, r: dict) -> None:
    """오늘 적은 추천에 그 무렵(5일 안)의 호재를 덧붙임. 순위에는 쓰지 않은 참고용입니다."""
    news, since = (r.get("news") or {}).get("stocks") or [], str(datetime.strptime(r["asof"], "%Y-%m-%d") - timedelta(days=5))[:10]
    for x in rec["rows"]:
        if x["d"] == r["asof"] and x.get("y") and x["k"] in KINDS:
            good = [z["t"] for z in news if z["c"] == x["c"] and z["d"] > 0 and since <= z["w"][:10] <= x["d"]]
            if good:
                x["y"]["nw"] = good[:2]
        elif x["d"] == r["asof"] and x["k"] in JUMP and news:      # 사흘 안 호재 기사(공시 말고) 수. 고르는 데 쓰지 않고, 기사로 이미 알려진 호재가 더 나은지 나중에 견주려고 적어 둠
            x.setdefault("y", {})["nm"] = len({z["t"] for z in news if z["c"] == x["c"] and z["d"] > 0 and z.get("a") is None})


def last(rec: dict, k: str = "surge") -> list[dict]:
    """가장 최근 날에 적은 k 추천(순위 순서)."""
    a = [x for x in rec["rows"] if x["k"] == k]
    day = max((x["d"] for x in a), default="")
    return sorted((x for x in a if x["d"] == day), key=lambda x: x["r"])


def again(rec: dict, k: str = "surge") -> dict[str, dict]:
    """가장 최근 목록의 종목 가운데 전에도 골랐고 아직 팔 때가 안 된 것: {코드: d 처음 고른 날, n 이번이 몇 번째, s 하루도 빠지지 않고 이어졌으면 1}.
    며칠째인지는 성적과 상관없었습니다(2020~2026년 첫날 +0.8%, 둘째 날 뒤도 +0.5~+1.5%). 이미 산 종목을 모르고 또 사지 않게 하려는 표시입니다."""
    now, days = last(rec, k), sorted({x["d"] for x in rec["rows"] if x["k"] == k})
    out = {}
    for x in now:
        old = sorted(y["d"] for y in rec["rows"] if y["k"] == k and y["c"] == x["c"] and y["d"] < x["d"] and y["st"] not in DONE)
        if old:
            out[x["c"]] = dict(d=old[0], n=len(old) + 1, s=int(len(old) + 1 == sum(old[0] <= d <= x["d"] for d in days)))
    return out


def view(rec: dict, recent: int = 60) -> dict:
    """앱이 보여 줄 요약."""
    out = dict(since=rec["days"][0] if rec["days"] else None, days=len(rec["days"]), sum={}, rows=[{k: v for k, v in x.items() if k not in ("y", "z", "w")} for x in rec["rows"] if x["k"] in SHOWN][-recent:][::-1])
    for k in (*SHOWN, "spare"):
        a = [x for x in rec["rows"] if x["k"] == k]
        v = np.array([x["ret"] for x in a if x["st"] in DONE])
        out["sum"][k] = dict(picks=len(a), wait=sum(x["st"] == "대기" for x in a), hold=sum(x["st"] == "보유" for x in a), miss=sum(x["st"] == "미체결" for x in a), n=len(v),
                             win=round(float((v > 0).mean()), 4) if len(v) else None, avg=round(float(v.mean()), 4) if len(v) else None,
                             rest=sum(d >= min((x["d"] for x in a), default="9") for d in rec["days"]) - len({x["d"] for x in a}) if k == "surge" else len(rec["days"]) - len({x["d"] for x in a}))
    # 변동 구간(살 가격 위 1% 안)에서 산 셈 치고 채점한 것. 추천 성적에는 넣지 않음
    z = [(x, x["z"]) for x in rec["rows"] if x["k"] in KINDS and x.get("z")]
    v = np.array([y["ret"] for _, y in z if y["st"] in DONE])
    out["zone"] = dict(n=len(v), hold=sum(y["st"] == "보유" for _, y in z), win=round(float((v > 0).mean()), 4) if len(v) else None, avg=round(float(v.mean()), 4) if len(v) else None,
                       rows=[[x["d"], x["k"], x["c"], x["n"], y["b"], y.get("x"), y["ret"], y["st"]] for x, y in z][::-1])
    # 실제로 산 추천 전부(성적 맨 위 합계와 매매 목록용): 추천일, 방식, 코드, 이름, 매수가, 매도가(보유 중이면 없음), 손익, 판 날, 상태, 자세한 것
    more = lambda x: {k: x[k] for k in ("r", "pr", "e", "s", "t", "w", "y", "by", "ru") if x.get(k) is not None}
    out["deals"] = [[x["d"], x["k"], x["c"], x["n"], x["b"], x.get("x"), x["ret"], x.get("xd"), x["st"], more(x)] for x in rec["rows"] if x["k"] in SHOWN and x.get("b") and x.get("ret") is not None][::-1]
    return out
