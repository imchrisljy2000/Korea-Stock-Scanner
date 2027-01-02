"""텔레그램으로 후보 목록 보내기."""
from __future__ import annotations

import html
import os
import re
import time
from datetime import date, datetime, timedelta

import requests

from . import config, dawn, risk, shield, surge
from .model import KINDS


LIMIT = ("lead", "swing")                                  # 다음 날 아침 지정가로 사는 방식


ICON = {"lead": "🔥", "swing": "🌊", "overnight": "🌙", "day": "⚡"}
SELL = "🎯 팔 가격은 날마다 낮아집니다. 매일 아침 주문을 새로 넣으세요\n🛑 손절가에 닿으면 꼭 팔기"
NUM = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣"]


def _sell(p: list, k: str) -> list[str]:
    """팔 가격 줄. 스윙·주도 테마는 1일째와 5일째를 함께 적음."""
    line = f"🎯 {'팔 가격' if k in LIMIT else '목표'}  <b>{p[2]:,}</b>원 ({p[2] / p[0] - 1:+.0%})"
    if k not in LIMIT:
        return [line]
    e = risk.steps(p)[-1]
    return [line, f"      날마다 낮춰 5일째 <b>{e:,}</b>원 ({e / p[0] - 1:+.1%})"]


def _open(day: str) -> str:
    """그날 장이 열리는 시각: 9시, 늦게 여는 날은 10시."""
    return f"{int(config.clock('09:00', day)[:2])}시"


def _auction(day: str) -> str:
    """그날 아침 동시호가: 8:30~9:00, 늦게 여는 날은 9:30~10:00."""
    return "~".join(config.clock(t, day).lstrip("0") for t in ("08:30", "09:00"))


def _slow(day: str) -> list[str]:
    """늦게 여는 날이면 알림에 붙일 한 줄."""
    return [f"🕙 {_day(day)}은 장이 평소보다 늦은 <b>{_open(day)}</b>에 열립니다"] if config.late(day) else []


def _day(d: str, week=True) -> str:
    """2026-12-28 → 12/28(월)"""
    return f"{int(d[5:7])}/{int(d[8:10])}" + (f"({'월화수목금토일'[date.fromisoformat(d).weekday()]})" if week else "")


def leaving(r: dict, day: str) -> tuple[list[str], list[str]]:
    """day 아침 시가에 (팔 급등 종목, 팔지 않고 이어 들 급등 종목). 전에 산 것 가운데 종가가 손절가 이하로 끝났거나 거래일을 채운 것을 기록의 go에서 읽음.
    그날 저녁에 또 고른 종목은 팔지 않고 이어 듭니다(config.ROLL_FROM). 같은 아침에 팔고 되사는 비용만 들기 때문입니다."""
    if surge.next_open(r["asof"]) != day:
        return [], []
    out, on, g, N, S = [], [], r.get("surge") or {}, (r.get("news") or {}).get("stocks", []), {s[0]: s for s in r.get("stocks") or []}
    again = {x["c"]: x for x in g.get("rows") or [] if g.get("buy") == day and g.get("day", "") >= config.ROLL_FROM and not bad(N, x["c"], "surge")}
    for x in (r.get("record") or {}).get("deals") or []:
        more = x[9] if len(x) > 9 else {}
        if x[1] == "surge" and x[8] == "보유" and more.get("go"):
            head = f"🔹 <b>{html.escape(x[3])}</b> ({_day(surge.next_open(x[0]), False)}에 산 것): " + ("종가가 손절가 이하로 끝남" if more["go"] == "손절" else f"{surge.rule(more)[2]}거래일을 채움")
            if x[2] in again:
                up, down = surge.rule(g)[:2]
                px = again[x[2]].get("px") or (S.get(x[2]) or [0] * 4)[3]
                on.append(head + f"\n    🎯 약 {risk.to_tick(px * (1 + up)):,}원 · 🛑 약 {risk.to_tick(px * (1 - down)):,}원" if px else head)
            else:
                out.append(head)
    return out, on


def shielded(r: dict) -> list[str]:
    """하락장 방패(선택)를 켜거나 끌 때가 된 날 저녁에만 붙는 줄."""
    v = r.get("shield") or {}
    if v.get("d") != r["asof"] or v.get("since") != r["asof"]:
        return []
    day = _day(surge.next_open(r["asof"]))
    return ["", "➖➖➖➖➖➖➖➖➖", "🛡 <b>하락장 방패(쓰는 분만)</b>"] + (
        ["시장이 20일선 아래로 내려왔습니다.", f"{day} 아침 시가에 들고 있는 금액의 {shield.PART:.0%}만큼 " + "와 ".join(f"<b>{n}</b>" for _, n in shield.BUY) + "를 반씩 삽니다."] if v["on"] else
        ["시장이 20일선 위로 올라왔습니다.", f"{day} 아침 시가에 인버스 ETF를 모두 팝니다."])


def joined(r: dict, site: str = "") -> str:
    """지수 편입 발표가 나온 저녁에 한 번 보내는 글."""
    j, name = r["joins"], dict(K="코스피200", Q="코스닥150")
    out = ["📥 <b>KOSCAN 지수 편입 알림</b> 📥", f"📅 {_day(j['told'])} 발표, {_day(j['on'])}부터 반영", "", f"🟢 <b>{_day(j['buy'])} 아침 시가</b>에 사기", f"🔵 <b>{_day(j['sell'])} 종가</b>에 모두 팔기", "💰 아래 종목 전부를 <b>같은 금액</b>으로 나눠서, 모두 더해 투자금의 30%까지"]
    for k, n in name.items():
        L = [html.escape(x["n"]) for x in j["rows"] if x["k"] == k]
        if L:
            out += ["", f"<b>{n}에 새로 들어가는 {len(L)}종목</b>", "<blockquote>" + ", ".join(L) + "</blockquote>"]
    out += ["", "지수를 따르는 펀드가 반영 전날 한꺼번에 사기 때문에 그 전에 오르는 일이 많았습니다.", "2019년부터 15번, 263종목을 이렇게 샀다면 평균 +6.7%, 승률 61%였습니다. 15번 가운데 5번은 손실이었습니다.", "", "⚠️ 몇 종목만 골라 사면 결과가 크게 달라집니다. 수익을 보장하지 않습니다."]
    return "\n".join(out + (["", f'📱 <a href="{html.escape(site)}">앱에서 보기</a>'] if site else []))


def _theme(r: dict, code: str, S: dict) -> str:
    """종목의 테마 중 최근 20일에 가장 강한 것."""
    best = ("", .05)
    for name, codes in r.get("themes") or []:
        if code in codes:
            v = sorted(S[c][6] for c in codes if c in S and S[c][6] is not None)
            if len(v) >= 3 and v[len(v) // 2] > best[1]:
                best = (name, v[len(v) // 2])
    return best[0]


def bad(news: list, c: str, k: str) -> dict | None:
    """추천에서 빼야 할 악재(앱과 같은 기준). 없으면 None. 급등 후보는 앱에서 '사지 마세요'로 보이는 큰 악재만."""
    return next((x for x in news if x["c"] == c and x["d"] < 0 and (x["s"] == 2 or (k != "surge" and (x["a"] < 0 and k in LIMIT if x.get("a") is not None else True)))), None)


def barred(news: list) -> dict:
    """지금 소식으로 사지 말라고 해야 할 종목 전부: {lim: 주도 테마·스윙의 기준으로 {코드: 까닭}, big: 급등의 기준(큰 악재만)으로}. 실전 채점에서 '취소'로 적는 데 씁니다."""
    codes = dict.fromkeys(x["c"] for x in news if x["d"] < 0)
    return {f: {c: x["t"][:60] for c in codes if (x := bad(news, c, k))} for f, k in (("lim", "swing"), ("big", "surge"))}


def _soft(news: list, c: str) -> list[dict]:
    """급등 후보에 붙일 주의 소식(앱의 '주의 소식'과 같은 기준): 크지 않은 악재 기사. 가벼운 공시(최대주주 변경 등)는 과거에 급등 후보의 성적을 낮추지 않아 뺌."""
    return [x for x in news if x["c"] == c and x["d"] < 0 and x["s"] < 2 and x.get("a") is None][:1]


def late_news(r: dict, pins: dict) -> tuple[str, list]:
    """먼저 보낸 추천(오후 4시쯤의 주도 테마·스윙, 저녁의 급등 후보)에 그 뒤 나온 악재. (보낼 글, 새로 빠진 종목)"""
    S, out, gone, kinds = {s[0]: s for s in r["stocks"]}, [], [], [k for k in (*LIMIT, "surge") if pins.get(k)]
    for c in dict.fromkeys(c for k in kinds for c in pins[k]):
        x = next((y for k in kinds if c in pins[k] and (y := bad((r.get("news") or {}).get("stocks", []), c, k))), None)
        if x and c in S and c not in pins.get("cut", []):
            gone.append(c)
            out += ["", f"🚫 <b>【 {html.escape(S[c][1])} 】</b>", f"<blockquote>{html.escape((x.get('f') or {}).get('e', [x['t']])[0])}</blockquote>"]
    return "\n".join(["⚠️ <b>오늘 추천에서 뺀 종목</b>", "추천을 보낸 뒤에 악재가 나왔습니다. 내일 아침에 사지 마세요.", *out]) if gone else "", gone


def message(r: dict, site: str = "", kinds=KINDS) -> str:
    esc, S, m = html.escape, {s[0]: s for s in r["stocks"]}, r["market"]
    live, b = r["mode"] == "live", m["breadth"][-1] or 0
    d = datetime.strptime(r["asof"], "%Y-%m-%d")
    day = f"{d.month}/{d.day}({'월화수목금토일'[d.weekday()]})"
    mood = "⛈ 크게 빠진 날, 조심하세요" if m.get("drop") else "🌧 약한 시장, 수량을 줄이세요" if b < .4 else "⛅ 보통 시장, 특별히 조심할 신호 없음"
    out = [f"✨ <b>KOSCAN {'오버나잇 추천' if list(kinds) == ['overnight'] else '장 마감 전 추천' if live else '오늘의 추천'}</b> ✨", f"📅 {day} {'장중 ' + r['generated'][-5:] if live else '종가'} 기준", "",
           mood, f"🔺 오른 종목 {m['up']:,}  🔻 내린 종목 {m['down']:,}"]
    buy = surge.next_open(r["asof"])
    out += _slow(buy)
    soon = r.get("events") or []
    if soon:
        out += ["", "📌 <b>다음 장이 열리기 전에 나오는 일정</b>", *[f"{'⚡' if e['w'] > 1 else '▫️'} {int(e['at'][5:7])}/{int(e['at'][8:10])} {e['at'][11:]} {esc(e['n'])}" for e in soon]]
        if any(e["w"] > 1 for e in soon):
            out.append("결과에 따라 내일 시가가 크게 흔들릴 수 있습니다. ⚡ 붙은 종목은 수량을 줄이거나 결과를 보고 사세요.")
    news = (r.get("news") or {}).get("stocks", [])
    worst = {}
    for x in news:
        if x["d"] and (x["c"] not in worst or (x["d"] < 0 and x["s"] > worst[x["c"]]["s"])):      # 종목마다 가장 무거운 소식 하나
            worst[x["c"]] = x
    told = lambda x: esc((x.get("f") or {}).get("e", [x["t"]])[0])
    cut = lambda c, k: bad(news, c, k)
    for k in kinds:
        if k == "day":                                      # 추천하지 않는 방식은 싣지 않음
            continue
        rest = k == "swing" and bool((r.get("luck") or {}).get("low"))      # 스윙이 잘 안 통하는 날은 쉼
        good = [c for c in r["gate"][k] if not cut(c, k)] or ([] if k == "overnight" or rest else [c for c in r["picks"][k] if not cut(c, k)][:2])     # 추천이 모두 악재로 빠지면 다음 순위로 채움(오버나잇은 쉼)
        out += ["", "➖➖➖➖➖➖➖➖➖", f"{ICON[k]} <b>{KINDS[k]}</b>"]
        if (k == "overnight" or rest) and not good:
            pass
        elif k in LIMIT:
            out.append("🛒 오늘 장 마감 때(15:20~15:30) 사려면 아래 가격" if live else f"⏰ 다음 거래일 아침 {_auction(buy)} 주문")
        else:
            out += [f"🛒 {'지금' if r['generated'][-5:] > dawn.BUY else '오늘 3시 5분쯤'} 사서 다음 거래일 {_open(buy)}에 팔기", "⏱ 못 샀으면 마감 동시호가(15:20~15:30)에 사기",
                    *(["📈 다음 거래일 8시 30분에 1% 넘게 올라 있는 종목은 그때 팔라고 알려 드립니다"] if dawn.early(buy) else [])] if live else ["👀 이미 살 시간이 지난 참고용 목록"]
        if good and k in config.SHARE:
            out.append(f"💰 한 종목에 투자금의 {config.SHARE[k]:.0%}" + (", ⚡ 붙은 종목은 그 절반" if k == "overnight" and any(e["w"] > 1 and c in e["c"] for e in soon for c in good) else ""))
        for q, code in enumerate(good[:r["cfg"]["pick"]]):
            s, x = S[code], r["detail"][code]
            p = x[k]["p"]
            if live and k in LIMIT:                          # 오늘 종가에 살 때: 지금 가격에서 같은 비율로 손절과 팔 가격을 다시 잡음
                p = [s[3], risk.to_tick(s[3] * p[1] / p[0]), risk.to_tick(s[3] * p[2] / p[0])]
            tags = [f"🏷 {esc(t)}" for t in [_theme(r, code, S)] if t]
            if x.get("fin") and x["fin"][1]:
                tags.append("💪 영업흑자" if x["fin"][1] > 0 else "⚠️ 영업적자")
            if abs(s[4] or 0) >= .07:
                tags.append(f"{'🚀' if s[4] > 0 else '💧'} {day.split('(')[0]} {s[4]:+.1%}")
            box = [*(["  ".join(tags)] if tags else []),
                    f"🟢 {'지금 가격' if live else '살 가격'}  <b>{p[0]:,}</b>원", *_sell(p, k), f"🛑 손절  <b>{p[1]:,}</b>원 ({p[1] / p[0] - 1:+.0%})"]
            box += [f"⚡ {esc(e['n'])}에 흔들릴 수 있음" for e in soon if e["w"] > 1 and code in e["c"]]
            if code in worst:
                box.append(f"{'📣' if worst[code]['d'] > 0 else '⚠️'} {told(worst[code])}")
            # 텔레그램은 글자 크기를 바꿀 수 없어, 이름만 상자 밖에 두어 도드라지게 함
            out += ["", f"{NUM[q]} <b>【 {esc(s[1])} 】</b>", "<blockquote>" + "\n".join(box) + "</blockquote>"]
        for code in [c for c in r["gate"][k] if cut(c, k)]:
            out += ["", f"🚫 <b>{esc(S[code][1])}</b> 제외", told(worst[code])]
        if not good:
            out += ["", "😴 <b>오늘은 쉬기</b>", f"모델이 충분히 확신하는 종목이 없습니다. 이런 날 고른 종목은 과거 승률이 {'49~54' if r.get('nby') == 2 else '51~53'}%로 동전 던지기에 가까웠습니다."] if k == "overnight" else \
                ["", "😴 <b>오늘은 스윙 쉬기</b>", "눌린 종목이 다시 오르는 힘이 약한 날입니다. 이런 날 고른 스윙은 과거에 비용을 빼면 거의 남지 않았습니다."] if rest else ["", "지금 조건에 맞는 종목이 없습니다."]
    if live and (r.get("joins") or {}).get("sell") == r["asof"]:
        out += ["", "➖➖➖➖➖➖➖➖➖", "📥 <b>지수 편입 종목을 들고 있다면</b>", "오늘 마감 동시호가(15:20~15:30)에 시장가로 모두 파세요. 내일부터 지수에 반영됩니다."]
    lines = (r.get("news") or {}).get("market") or []
    if lines:
        out += ["", "➖➖➖➖➖➖➖➖➖", "📰 <b>시장 소식</b>", *[f"▫️ {esc(x['t'])}" for x in lines[:3]]]
    out += ["", "➖➖➖➖➖➖➖➖➖"]
    if live and any(k in LIMIT for k in kinds):
        out += ["💡 <b>스윙은 두 번 기회가 있습니다</b>", "① 오늘 15:20~15:30에 종가로 사기", "② 4시쯤 보내는 확정 목록(주도 테마 포함)을 보고 내일 아침 지정가로 사기", "과거 성적은 ②가 더 좋았지만, 값이 안 맞아 못 사는 날이 많습니다.", SELL]
    elif any(k in LIMIT for k in kinds):
        out += ["💡 <b>주문 방법</b>", f"살 가격으로 지정가 주문 → {_open(buy)}에 체결 안 되면 취소", SELL]
    out.append("⚠️ 수익을 보장하지 않습니다. 사기 전에 공시를 확인하세요.")
    if site:
        out += ["", f'📱 <a href="{esc(site)}">앱에서 자세히 보기</a>']
    return "\n".join(out)


def dawn_note(rows: list[dict], day: str) -> str:
    """아침 8시 30분, 프리마켓에서 1% 넘게 오른 오버나잇을 지금 팔라는 알림. rows: dawn.look의 결과."""
    esc, go, rest = html.escape, [x for x in rows if x["go"]], [x for x in rows if not x["go"]]
    out = ["🌙 <b>오버나잇, 지금 팔 종목</b>", f"📅 {_day(day)} 8시 30분 프리마켓(넥스트레이드) 기준"]
    for q, x in enumerate(go):
        out += ["", f"{NUM[q]} <b>【 {esc(x['n'])} 】</b>", f"<blockquote>📈 <b>{x['p']:,}</b>원, 어제 종가보다 {x['up']:+.1%}\n💰 지금 값에 지정가로 팔기\n⏰ 8시 50분까지 안 팔리면 9시 시가에 시장가로</blockquote>"]
    if rest:
        out += ["", "🔹 " + ", ".join(f"<b>{esc(x['n'])}</b>" for x in rest) + ": 그대로 9시 시가에 팔기"]
    return "\n".join(out + ["", "9시 매도 주문을 미리 넣었다면 먼저 취소하세요. 프리마켓 주문이 안 되는 증권사면 9시 시가에 팔면 됩니다."])


def morning(r: dict, us: dict, moved: list, sold: list, now: datetime, site: str = "", th: list | None = None) -> str:
    """아침 8시 알림. us: {나스닥: (날짜, %)}, th: 미국 테마 줄(usmarket.line), moved: 밤사이 실적을 낸 회사 [{n, v, c}], sold: 어제 오버나잇 [[코드, 이름]]."""
    esc, S, N = html.escape, {s[0]: s for s in r["stocks"]}, (r.get("news") or {}).get("stocks", [])
    day = now.strftime("%Y-%m-%d")
    out = ["☀️ <b>KOSCAN 아침 확인</b> ☀️", f"📅 {now.month}/{now.day}({'월화수목금토일'[now.weekday()]}) {now:%H:%M}", *_slow(day), "", "🌎 <b>간밤 미국 시장</b>"]
    fresh = {k: v for k, v in us.items() if v and v[0] >= r["asof"]}
    out.append("  ".join(f"{'🔺' if v > 0 else '🔻' if v < 0 else '▫️'} {k} <b>{v:+.1f}%</b>" for k, (_, v) in fresh.items()) if fresh else "휴장이었거나 값을 받지 못했습니다." )
    out += th or []
    for e in moved:
        out.append(f"⚡ {esc(e['n'])}: " + (f"시간외 <b>{e['v']:+.1f}%</b>" if e["v"] is not None else "시간외 시세를 받지 못했습니다. 뉴스를 확인하세요."))
    if sold:
        out += ["", "➖➖➖➖➖➖➖➖➖", "🌙 <b>어제 오버나잇을 샀다면</b>", f"⏰ 오늘 아침 동시호가({_auction(day)})에 시장가로 팔기", "🔹 " + ", ".join(f"<b>{esc(n)}</b>" for _, n in sold),
                *(["📈 8시 30분에 1% 넘게 올라 있는 종목은 그때 팔라고 따로 알려 드립니다"] if dawn.early(day) and r["asof"] >= config.TIMING_FROM else [])]
    gone, stay = leaving(r, day)
    if gone:
        out += ["", "➖➖➖➖➖➖➖➖➖", "🚀 <b>급등을 들고 있다면</b>", f"⏰ 오늘 아침 동시호가({_auction(day)})에 시장가로 팔기", *gone]
    if stay:
        out += ["", "➖➖➖➖➖➖➖➖➖", "🔁 <b>급등: 팔지 말고 이어 들 종목</b>", *stay, "오늘 아침 시가를 새로 산 값으로 보고 손절·목표·날짜를 다시 셉니다."]
    g = r.get("surge") or {}
    jump = g["rows"] if g.get("buy") == now.strftime("%Y-%m-%d") else []           # 오늘 아침 시가에 살 급등 후보. 밤사이 큰 악재가 나온 종목은 뺌
    if jump:
        told = lambda x: esc((x.get("f") or {}).get("e", [x["t"]])[0])
        ru, (end, when) = surge.rule(g), surge.last_day(g["buy"], surge.rule(g))
        stop, good, box = {x["c"]: bad(N, x["c"], "surge") for x in jump}, [], ["🟢 <b>장 시작 동시호가에 시장가</b>로 사기"] + (
            [f"🎯 산 값 +{ru[0]:.0%}에 닿으면 팔기", f"🛑 종가가 산 값 -{ru[1]:.0%} 이하면 다음 날 아침에, 장중 -{ru[3]:.0%}면 바로", f"🗓 둘 다 아니면 {_day(end)} {when}에 팔기"] if len(ru) > 3 else
            [f"🎯 산 값 +{ru[0]:.0%}  🛑 산 값 -{ru[1]:.0%}", f"🗓 둘 다 안 닿으면 {_day(end)} {when}에 팔기"])
        for x in jump:
            if stop[x["c"]]:
                continue
            low = [told(y) for y in _soft(N, x["c"])] + [f"{esc(e['n'])} 뒤 시간외 {e['v']:+.1f}%" for e in moved if x["c"] in e["c"] and e["v"] is not None and e["v"] <= -3]
            good.append(f"{'⚠️' if low else '✅'} <b>【 {esc(x['n'])} 】</b>")
            box += [f"⚠️ {esc(x['n'])}: {t}" for t in low]
        out += ["", "➖➖➖➖➖➖➖➖➖", "🚀 <b>급등</b> 아침 주문"] + (["", *good, "<blockquote>" + "\n".join(box) + "</blockquote>"] if good else [])
        for x in jump:
            if stop[x["c"]]:
                out += ["", f"🚫 <b>【 {esc(x['n'])} 】</b> 사지 마세요", f"<blockquote>{told(stop[x['c']])}</blockquote>"]
    count, v = 0, (fresh.get("나스닥") or (0, None))[1]
    drop = v is not None and v <= config.US_DROP
    for k in ("lead", "swing"):
        L = r["gate"][k][:r["cfg"]["pick"]]
        if not L:
            continue
        out += ["", "➖➖➖➖➖➖➖➖➖", f"{ICON[k]} <b>{KINDS[k]}</b> 아침 주문"]
        for c in L:
            p, x, hit = r["detail"][c][k]["p"], bad(N, c, k), [e for e in moved if c in e["c"] and e["v"] is not None and e["v"] <= -3]
            if x:
                out += ["", f"🚫 <b>【 {esc(S[c][1])} 】</b> 사지 마세요", f"<blockquote>{esc((x.get('f') or {}).get('e', [x['t']])[0])}</blockquote>"]
                continue
            count += 1
            box = ([f"🟢 <b>장 시작 동시호가에 시장가</b>로 사기", f"🎯 산 값 +{(p[2] / p[0] - 1) * 100:.1f}% → 5일째 +{(risk.steps(p)[-1] / p[0] - 1) * 100:.1f}%  🛑 산 값 {(p[1] / p[0] - 1) * 100:.0f}%"] if drop and k == "swing" else
                   [f"🟢 살 가격 <b>{p[0]:,}</b>원 이하", f"🎯 <b>{p[2]:,}</b>원 → 5일째 {risk.steps(p)[-1]:,}원  🛑 <b>{p[1]:,}</b>원"]) + [f"⚠️ {esc(e['n'])} 뒤 시간외 {e['v']:+.1f}%. 수량을 줄이거나 쉬세요" for e in hit]
            out += ["", f"{'⚠️' if hit else '✅'} <b>【 {esc(S[c][1])} 】</b>", "<blockquote>" + "\n".join(box) + "</blockquote>"]
    if count:
        out += ["", "➖➖➖➖➖➖➖➖➖", "💡 <b>오늘 아침 참고</b>"]
        if drop:
            out.append("미국이 크게 빠져 함께 싸게 시작하는 아침입니다. 과거 이런 날 스윙 추천을 장 시작 시장가로 산 종목은 승률 78~83%로 평소보다 좋았습니다. 오늘 스윙은 지정가 대신 시장가로 사세요.")
        elif v is not None and v > -.3:
            out.append("미국은 버텼습니다. 이런 날 혼자 싸게 시작하는 종목은 과거 성적이 좋지 않았습니다. 소식을 확인하고 수량을 줄이세요.")
        out.append(("주도 테마: " if drop else "주도 테마·스윙: " if jump else "") + f"{_auction(day)}에 살 가격으로 지정가 주문 → {_open(day)}에 체결 안 되면 취소")
    lines = (r.get("news") or {}).get("market") or []
    if lines:
        out += ["", "📰 <b>밤사이 시장 소식</b>", *[f"▫️ {esc(x['t'])}" for x in lines[:4]]]
    out += ["", "⚠️ 수익을 보장하지 않습니다. 사기 전에 공시를 확인하세요."]
    if site:
        out += ["", f'📱 <a href="{esc(site)}">앱에서 자세히 보기</a>']
    return "\n".join(out)


def _again(x: dict) -> str:
    """급등 후보가 새로 고른 것인지, 언제부터 이어서 고른 것인지."""
    z = x.get("rep")
    return f"🔁 {_day(z['d'], False)}부터 {z['n']}{'일째' if z['s'] else '번째'}" if z else "🆕 새로 고름"


def evening(r: dict, site: str = "") -> str:
    """저녁에 새로 고른 급등 후보. 다음 거래일 시가에 사는 방식이라, 팔 값은 그날 종가로 어림해 적고 실제로 산 값에 맞추라고 알립니다."""
    esc, g, S, N = html.escape, r["surge"], {s[0]: s for s in r["stocks"]}, (r.get("news") or {}).get("stocks", [])
    told = lambda x: esc((x.get("f") or {}).get("e", [x["t"]])[0])
    ru = surge.rule(g)
    out, count, (up, down, hold), (end, when) = [], 0, ru[:3], surge.last_day(g["buy"], ru)
    for q, x in enumerate(g["rows"]):
        c, name, b = x["c"], f"<b>【 {esc(x['n'])} 】</b>", bad(N, x["c"], "surge")
        if b:
            out += ["", f"🚫 {name} 사지 마세요", f"<blockquote>{told(b)}</blockquote>"]
            continue
        count += 1
        fin, theme = (r["detail"].get(c) or {}).get("fin"), _theme(r, c, S)
        tags = ([f"🏷 {esc(theme)}"] if theme else []) + (["💪 영업흑자" if fin[1] > 0 else "⚠️ 영업적자"] if fin and fin[1] else [])
        box = [_again(x), *(["  ".join(tags)] if tags else []), *[f"📣 {esc(w[0])} ({_day(w[1], False)} 공시)" for w in x["nw"][:1]], f"🟢 살 때  <b>아침 시가</b> (종가 {x['px']:,}원)",
               f"🎯 팔 가격  약 <b>{risk.to_tick(x['px'] * (1 + up)):,}</b>원 (+{up:.0%})", f"🛑 손절  약 <b>{risk.to_tick(x['px'] * (1 - down)):,}</b>원 ({'종가 ' if len(ru) > 3 else ''}-{down:.0%})"]
        out += ["", f"{NUM[q]} {name}", "<blockquote>" + "\n".join(box + [f"⚠️ {told(y)}" for y in _soft(N, c)]) + "</blockquote>"]
    head, (gone, stay) = ["🚀 <b>KOSCAN 급등 후보</b> 🚀", f"📅 {_day(g['day'])} 저녁에 고른 종목", ""], leaving(r, g["buy"])
    late = ["", "➖➖➖➖➖➖➖➖➖", f"🔔 <b>들고 있다면 {_day(g['buy'])} 아침 시가에 팔 종목</b>", *gone] if gone else []
    late += ["", "➖➖➖➖➖➖➖➖➖", "🔁 <b>팔지 말고 이어 들 종목</b>", *stay, f"오늘 또 골랐습니다. {_day(g['buy'])} 아침 시가를 새로 산 값으로 보고 손절·목표·날짜를 다시 셉니다."] if stay else []
    if not count:
        return "\n".join(head + ["😴 고른 종목에 모두 큰 악재가 나와 이번에는 쉽니다.", *out, *late])
    out = head + [f"⏰ <b>{_day(g['buy'])} 아침 시가</b>에 사기", f"{_auction(g['buy'])}에 시장가로 주문을 넣으세요", f"💰 한 종목에 투자금의 {config.SHARE['surge']:.0%}", *_slow(g["buy"]), "", "➖➖➖➖➖➖➖➖➖", *out, "", "➖➖➖➖➖➖➖➖➖",
                  "💡 <b>파는 방법</b>", *(["① 🎯에 닿으면 바로 팔기", "② 종가가 🛑 이하로 끝나면 <b>다음 날 아침 시가</b>에 팔기", f"③ 장중에 산 값 -{ru[3]:.0%}까지 밀리면 바로 팔기", f"④ 모두 아니면 <b>{_day(end)} {when}</b>에 팔기({hold}거래일을 채운 다음 날)"] if len(ru) > 3 else
                                        ["① 🎯와 🛑 가운데 먼저 닿는 쪽에서 팔기", f"② 둘 다 안 닿으면 <b>{_day(end)} {when}</b>에 팔기({hold}거래일째)"]), "두 값은 실제로 산 가격에 맞춰 다시 계산하세요.",
                  *(["", "🔁는 이어서 고른 종목입니다. 이미 샀다면 더 사지 않아도 됩니다."] if any(x.get("rep") and not bad(N, x["c"], "surge") for x in g["rows"]) else []), *late,
                  *shielded(r), "", "⚠️ 크게 빠지는 일도 잦으니 정한 돈보다 많이 넣지 마세요. 수익을 보장하지 않습니다."]
    if site:
        out += ["", f'📱 <a href="{esc(site)}">앱에서 고른 이유 보기</a>']
    return "\n".join(out)


def clip(text: str, n: int = 4000) -> str:
    """텔레그램은 4096자까지. 태그가 안 닫히면 전송이 거절되므로 빈 줄에서 자릅니다."""
    if len(text) <= n:
        return text
    t = text[:n - 20]
    return t.rsplit("\n\n" if "\n\n" in t else "\n", 1)[0] + "\n(뒷부분 생략)"


def due_day(now: datetime) -> str:
    """지금 보낼 만한 가장 최근 거래일. 오후 4시 전이면 그 전 거래일."""
    d = now.date() - timedelta(now.hour < 16)
    while d.weekday() > 4 or d.isoformat() in config.HOLIDAYS:
        d -= timedelta(1)
    return d.isoformat()


def welcome() -> bool:
    """토큰만 있고 채팅 ID가 없으면, 봇에게 말을 건 사람에게 그 사람의 채팅 ID를 알려 줍니다. 공개된 실행 기록에는 ID를 남기지 않습니다."""
    if not os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_CHAT_ID"):
        return False
    try:
        people = find_chat(wait=float(os.getenv("TELEGRAM_WAIT") or 0))
    except (requests.RequestException, ValueError):
        raise RuntimeError("텔레그램 서버에 연결하지 못했습니다.") from None
    for who, _ in people:
        send(f"연결됐습니다. 채팅 ID는 <code>{html.escape(who)}</code> 입니다.\nGitHub의 Settings → Secrets and variables → Actions에 <b>TELEGRAM_CHAT_ID</b> 이름으로 이 숫자를 넣으면 추천 목록을 보내 드립니다.", chat=who)
    print("채팅 ID를 텔레그램으로 보냈습니다." if people else "봇에게 온 메시지가 없습니다. 텔레그램에서 만든 봇에게 아무 말이나 보낸 뒤 다시 실행해 주세요.")
    return True


def channel_id(v: str | None) -> str:
    """손으로 옮겨 적다 생기는 실수를 바로잡습니다: 빈칸, 다른 모양의 빼기표, 빠진 - 나 -100."""
    v = re.sub(r"\s", "", v or "")
    if v.startswith("@") or not re.search(r"\d", v):
        return v
    n = re.sub(r"\D", "", v)
    return "-" + n if n.startswith("100") and len(n) >= 13 else "-100" + n if len(n) == 10 else v


def send(text: str, token=None, chat=None, quiet=False) -> bool:
    """chat을 정하지 않으면 내 톡방과 채널(있으면) 모두에 보냅니다. quiet: 소리 없이."""
    token = token or os.getenv("TELEGRAM_TOKEN")
    to = [chat] if chat else [x for x in ((os.getenv("TELEGRAM_CHAT_ID") or "").strip(), channel_id(os.getenv("TELEGRAM_CHANNEL_ID"))) if x]
    if not (token and to):
        return False
    failed = []
    for n, who in enumerate(to):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=15,
                              json=dict(chat_id=who, text=clip(text), parse_mode="HTML", disable_web_page_preview=True, disable_notification=quiet))
            if not r.ok:
                failed.append(f"{'채널' if n else '톡방'} {r.status_code} {r.json().get('description', '')}")
        except requests.RequestException:                   # 오류 문구에 토큰이 섞이지 않게
            failed.append(f"{'채널' if n else '톡방'} 연결 안 됨")
    if failed:                                              # 한 곳이 안 돼도 나머지에는 보낸 뒤에 알림
        print("텔레그램 일부 전송 실패:", ", ".join(failed))
    if len(failed) == len(to):
        raise RuntimeError("텔레그램 전송 실패: 토큰과 채팅 ID, 채널 ID와 봇의 관리자 권한을 확인해 주세요.")
    return True


def _updates(api: str, hold: int, kinds: str) -> dict:
    """새 소식을 hold초까지 기다려 받습니다. 기다리는 동안 연결이 끊기는 일이 있어 다시 시도합니다."""
    for attempt in range(4):
        try:
            return requests.get(api + "getUpdates", timeout=hold + 20, params=dict(timeout=hold, allowed_updates=kinds)).json()
        except (requests.RequestException, ValueError):
            time.sleep(2 * attempt)
    raise RuntimeError("텔레그램 서버에 연결하지 못했습니다.") from None


def forward(to, frm, mid) -> bool:
    """받은 메시지를 그대로 다른 방으로 넘깁니다(의견함)."""
    try:
        return requests.post(f"https://api.telegram.org/bot{os.getenv('TELEGRAM_TOKEN')}/forwardMessage", timeout=15,
                             json=dict(chat_id=to, from_chat_id=frm, message_id=mid)).ok
    except requests.RequestException:
        return False


def updates(offset: int) -> list[dict]:
    """봇에게 온 새 말. offset을 넘기면 그 앞의 것은 텔레그램에서 지워집니다."""
    for attempt in range(3):
        try:
            r = requests.get(f"https://api.telegram.org/bot{os.getenv('TELEGRAM_TOKEN')}/getUpdates", timeout=20, params=dict(offset=offset, allowed_updates='["message"]')).json()
            return r.get("result", []) if r.get("ok") else []
        except (requests.RequestException, ValueError):
            time.sleep(2)
    return []


def find_channel(wait: float = 0) -> bool:
    """봇이 관리자인 채널에 글이 올라오면 그 채널의 ID를 내 톡방으로만 알려 줍니다. 공개된 실행 기록에는 ID와 이름을 남기지 않습니다."""
    api, end, seen = f"https://api.telegram.org/bot{os.getenv('TELEGRAM_TOKEN')}/", time.time() + wait, {}
    if not os.getenv("TELEGRAM_CHAT_ID"):
        raise RuntimeError("TELEGRAM_CHAT_ID를 먼저 넣어 주세요.")
    print("채널에 글이 올라오기를 기다립니다.", flush=True)
    while not seen:
        hold = int(max(0, min(40, end - time.time())))
        r = _updates(api, hold, '["message","channel_post","my_chat_member"]')
        if not r.get("ok"):
            raise RuntimeError(f"텔레그램에서 소식을 받지 못했습니다({r.get('error_code')}).")
        for u in r["result"]:
            c = (u.get("channel_post") or u.get("my_chat_member") or u.get("message") or {}).get("chat", {})
            if c.get("type") in ("channel", "group", "supergroup"):
                seen[str(c["id"])] = c.get("title", "")
        if not seen and time.time() >= end:
            print("채널에 올라온 글이 없습니다. 봇이 채널 관리자인지 확인하고, 채널에 아무 글이나 올린 뒤 다시 실행해 주세요.")
            return False
    known = {channel_id(os.getenv(k)): n for k, n in (("TELEGRAM_CHANNEL_ID", "스윙·오버나잇 채널"), ("TELEGRAM_LONG_ID", "장기 추천방"))}
    for who, name in seen.items():
        if who in known:
            send(f"📢 <b>{html.escape(name)}</b>은(는) 이미 {known[who]}으로 연결되어 있습니다.", chat=os.getenv("TELEGRAM_CHAT_ID"))
            continue
        send(f"📢 <b>{html.escape(name)}</b> 방을 찾았습니다.\nID: <code>{html.escape(who)}</code>\n\nGitHub의 Settings → Secrets and variables → Actions에 넣어 주세요. 맨 앞의 - 도 함께 넣어야 합니다.\n• 장기 추천방이면 이름: <b>TELEGRAM_LONG_ID</b>\n• 스윙·오버나잇 채널이면 이름: <b>TELEGRAM_CHANNEL_ID</b>", chat=os.getenv("TELEGRAM_CHAT_ID"))
    print("채널 ID를 내 톡방으로 보냈습니다.")
    return True


def find_chat(token=None, wait: float = 0) -> list[tuple[str, str]]:
    """봇에게 말을 건 사람들. wait초 동안은 새 메시지가 올 때까지 기다립니다."""
    token, end, seen = token or os.getenv("TELEGRAM_TOKEN"), time.time() + wait, {}
    api = f"https://api.telegram.org/bot{token}/"
    info = requests.get(api + "getWebhookInfo", timeout=15).json()
    if not info.get("ok"):                                  # 토큰이 틀리면 401이나 404
        raise RuntimeError(f"텔레그램이 토큰을 받아들이지 않았습니다({info.get('error_code')}). BotFather가 준 토큰을 다시 복사해 TELEGRAM_TOKEN에 넣어 주세요.")
    hook = info["result"]
    if hook.get("url"):                                     # 다른 서비스로 보내게 되어 있으면 여기서는 메시지를 받을 수 없음
        requests.get(api + "deleteWebhook", timeout=15)
    print(f"토큰이 맞습니다. 다른 곳으로 보내는 설정 {'있어서 껐음' if hook.get('url') else '없음'}, 기다리는 메시지 {hook.get('pending_update_count', 0)}건", flush=True)
    while True:
        left = end - time.time()
        hold = int(max(0, min(40, left)))
        r = _updates(api, hold, '["message","channel_post","my_chat_member"]')
        if not r.get("ok"):
            raise RuntimeError(f"텔레그램에서 메시지를 받지 못했습니다({r.get('error_code')}).")
        for u in r["result"]:
            chat = u.get("message", {}).get("chat", {})
            if chat.get("type") == "private":
                seen[str(chat["id"])] = chat.get("first_name", "")
        if seen or left <= 0:
            return list(seen.items())
