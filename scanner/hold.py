"""보유 종목 알림. 앱의 매매일지에서 '텔레그램 알림 받기'를 누르면 봇에게 종목과 가격이 전해지고, 손절가나 팔 가격에 닿으면 내 톡방으로만 알립니다.

저장소와 실행 기록이 공개라서 보유 종목은 텔레그램 토큰으로 잠근 파일에만 두고, 기록에는 개수도 남기지 않습니다.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import re
from datetime import datetime, timedelta

from . import config, risk, surge, telegram
from .data import CACHE
from .export import KST

FILE = CACHE / "hold" / "hold.bin"
USADD = re.compile(r"/start u_([0-9A-Z-]{1,8})_(\d+)_(\d{6})")                 # 미국: 기호, 산 가격(센트), 산 날
ADD = re.compile(r"/start h_([0-9A-Z]{6})_(\d+)_(\d+)_(\d+)_(\d{6})(?:_(\d{6}))?(?:_c(\d+))?")      # 코드, 산 값, 손절, 팔 값, 정리하는 날, (산 날), (c 장중에 바로 파는 값: 급등처럼 손절을 종가로 확인하는 것)
HELP = "일지에서 종목을 열고 <b>텔레그램 알림 받기</b>를 누르면 등록됩니다(한국·미국).\n<b>목록</b> : 지켜보는 종목 보기\n<b>끄기 종목명</b> : 그 종목 알림 끄기"
ADMIN_HELP = "👥 무료 사용자 관리: <b>/사용자</b> 를 보내면 명령이 나옵니다."
won = lambda x: f"{int(x):,}원"
usd = lambda x: f"${x:,.2f}"
uskey = lambda s: re.sub(r"[./]", "-", s)                                # 텔레그램 링크에는 점을 쓸 수 없음(BRK.B → BRK-B)


def _box():
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(("koscan-hold|" + os.environ["TELEGRAM_TOKEN"]).encode()).digest()))


def load() -> dict:
    try:
        return json.loads(_box().decrypt(FILE.read_bytes()))
    except Exception:                                       # 파일이 없거나 봇 토큰이 바뀐 경우
        return dict(off=0, items={})


def save(b: dict) -> None:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(_box().encrypt(json.dumps(b, ensure_ascii=False).encode()))


def listen(b: dict, say, admin=None, guest=None) -> None:
    """내 톡방에서 온 말만 처리합니다. 다른 사람이 봇에게 보낸 말은 읽지 않고 넘깁니다.
    admin(text)은 무료 사용자 관리 명령을 처리하고, 관리 명령이 아니면 None을 돌려줍니다.
    guest(message)는 다른 사람이 봇에게 보낸 말(앱의 의견 보내기)을 처리합니다."""
    me = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    r = telegram.updates(b["off"])
    today = datetime.now(KST).strftime("%Y-%m-%d")
    for u in r:
        b["off"] = max(b["off"], u["update_id"] + 1)
        m = u.get("message") or {}
        text = (m.get("text") or "").strip()
        if str(m.get("chat", {}).get("id")) != me:
            if guest is not None and m.get("chat", {}).get("type") == "private":
                guest(m)                                    # 다른 사람이 보낸 말은 의견함으로만
            continue
        if not text:
            continue
        if g := ADD.fullmatch(text):
            code, buy, stop, target = g[1], *map(int, g.groups()[1:4])
            if not (0 < stop < target and buy > 0):
                say("가격이 맞지 않아 등록하지 못했습니다. 일지의 손절가와 목표가를 확인해 주세요.")
                continue
            day = lambda x: f"20{x[:2]}-{x[2:4]}-{x[4:]}"
            b["items"][code] = dict(n="", e=buy, s=stop, t=target, out=day(g[5]), on=today, new=1, **(dict(f=day(g[6]), w=list(config.SWING_STEPS)) if g[6] else {}), **(dict(c=min(int(g[7]), stop)) if g[7] and int(g[7]) else {}))
        elif g := USADD.fullmatch(text):
            if not int(g[2]):
                say("산 가격이 없어 등록하지 못했습니다. 일지의 산 가격을 확인해 주세요.")
                continue
            b.setdefault("us", {})[g[1]] = dict(n="", e=int(g[2]) / 100, on=f"20{g[3][:2]}-{g[3][2:4]}-{g[3][4:]}", new=1)
        elif text.startswith("/start x_") or text.startswith(("끄기", "/끄기")):
            k = text.split("_")[-1] if text.startswith("/start") else re.sub(r"^/?끄기", "", text).strip()
            hit = [(L, c) for L in (b["items"], b.get("us", {})) for c, x in L.items() if k and k.upper() in (c, x["n"].upper())]
            for L, c in hit:
                n = L.pop(c)["n"] or c
                say(f"🔕 {html.escape(n)} 알림을 껐습니다.")
            if not hit:
                say("지켜보는 종목 가운데 그 이름이 없습니다. <b>목록</b>이라고 보내면 볼 수 있습니다.")
        elif text.lstrip("/") == "목록":
            say("👀 <b>지켜보는 종목</b>\n" + "\n".join(f"▫️ <b>{html.escape(x['n'] or c)}</b> 손절 {won(x['s'])}, 팔 가격 {won(goal(x, today)[0])}" for c, x in b["items"].items())
                + ("\n" if b["items"] and b.get("us") else "") + "\n".join(f"🇺🇸 <b>{html.escape(x['n'] or c)}</b> 산 가격 {usd(x['e'])}, 손절 {usd(x['e'] * .85)}" for c, x in b.get("us", {}).items())
                if b["items"] or b.get("us") else "지켜보는 종목이 없습니다.\n" + HELP)
        elif admin is not None and admin(text) is not None:
            continue
        else:
            say(HELP + ("\n\n" + ADMIN_HELP if admin is not None else ""))


def us_check(b: dict, j: dict | None, px: dict | None, now: datetime, say) -> None:
    """미국 스윙 규칙으로 팔 때가 된 내 종목을 그날 밤 장이 열리기 전에 알립니다. j: uspick.json, px: uspick_px.json(전 종목 종가와 순위)
    새 순위는 저녁에 한 번 나오므로 저녁마다 한 번만 봅니다. 앱의 규칙과 같습니다: 종가가 산 값보다 15% 이상 낮거나, 순위가 100위 밖."""
    from . import uspick
    if not b.get("us") or not uspick.good(j) or not (px or {}).get("q"):
        return
    find, now = {uskey(s): s for s in px["q"]}, now.astimezone(KST)
    t, nx = now.strftime("%Y-%m-%d %H:%M"), j["nx"]
    ready = j.get("fresh") and px["d"] == j["d"] and nx["t"][:10] == t[:10] and now.hour >= 18 and t < nx["t"] and (j["at"][:10] == t[:10] or now.hour >= 21)      # 휴일 앞에 계산해 둔 것은 저녁에 다시 계산되기를 기다림
    for k in list(b["us"]):
        x, s = b["us"][k], find.get(k)
        if s is None:
            if x.get("new"):
                say(f"<b>{html.escape(k)}</b>은(는) 앱이 보는 미국 종목에 없어 등록하지 못했습니다. 상장지수펀드(ETF), 거래가 적은 종목, 상장한 지 1년이 안 된 종목은 알릴 수 없습니다.")
                del b["us"][k]
            elif ready and x.get("miss_d") != nx["d"]:
                x["miss_d"], x["miss"] = nx["d"], x.get("miss", 0) + 1
                if x["miss"] == 3:
                    say(f"⚠️ <b>【 {html.escape(x['n'] or k)} 】</b> 시세가 사흘째 들어오지 않습니다. 거래가 멈췄거나 이름이 바뀌었는지 증권사 앱에서 확인해 주세요.")
            continue
        x.pop("miss", None), x.pop("miss_d", None)
        c, _, r = px["q"][s]
        x["n"] = px["n"].get(s) or s
        n, e = html.escape(x["n"]), x["e"]
        for d, f in px.get("sp", {}).get(s, []):                                # 산 뒤에 주식이 나뉘었으면 산 값도 그만큼 나눔
            if d > x["on"]:
                e /= f
        rank = f"{r}위" if r else "순위 밖"
        why = ["종가가 손절선 아래로 내려갔습니다"] * (c <= e * .85) + ([f"순위가 {r}위로, 100위 밖입니다" if r else "거래대금이 줄어 순위에서 빠졌습니다"] if not 0 < r <= 100 else [])
        if x.pop("new", 0):
            say(f"🔔 <b>【 {n} 】</b> 알림을 켰습니다. 🇺🇸\n<blockquote>산 가격 {usd(e)} · {int(px['d'][5:7])}/{int(px['d'][8:])} 종가 {usd(c)}\n🛑 손절 {usd(e * .85)}\n📊 지금 {rank}</blockquote>\n저녁 7시 반쯤 새 순위가 나온 뒤 하루 한 번 확인합니다. 종가가 손절선 아래이거나 순위가 100위 밖이면 그날 밤 장이 열리기 전에 알려 드립니다."
                + ("\n\n⚠️ 앱의 규칙으로는 이미 팔 때입니다. " + ", ".join(why) + "." if why and px["d"] >= x["on"] else ""))
        if not ready or px["d"] < x["on"] or x.get("told") == nx["d"] or not why:
            continue
        x["told"] = nx["d"]
        say(f"🔵 <b>오늘 밤 팔 종목입니다</b> 🇺🇸\n\n<b>【 {n} 】</b> {html.escape(s)}\n<blockquote>{int(px['d'][5:7])}/{int(px['d'][8:])} 종가 {usd(c)} (산 가격 대비 {c / e - 1:+.1%})\n" + "\n".join(why) + f"</blockquote>\n⏰ {uspick.when(nx['t'])} 시작 가격에 파세요. 팔았으면 <b>끄기 {n}</b>이라고 보내 주세요. 팔지 않으면 다음 장이 열리는 날 저녁에 다시 알립니다.")


def goal(x: dict, today: str) -> tuple[int, int]:
    """오늘 팔 가격과 며칠째인지. 산 날(f)과 일정(w)이 있으면 날마다 낮아집니다. 없으면 고정 가격과 0."""
    if not x.get("w"):
        return x["t"], 0
    d, end, n = datetime.strptime(x["f"], "%Y-%m-%d"), datetime.strptime(today, "%Y-%m-%d"), 1
    while d < end and n < len(x["w"]):
        d += timedelta(days=1)
        n += d.weekday() < 5 and d.strftime("%Y-%m-%d") not in config.HOLIDAYS
    return (x["t"] if n == 1 else risk.to_tick(x["e"] + (x["t"] - x["e"]) * x["w"][n - 1] / x["w"][0])), n


def check(b: dict, quotes, today: str, say, live: bool = True, shut: bool = False) -> None:
    """quotes(codes) → Name, High, Low, Close 표. 등록한 날에는 등록 전에 찍힌 고가·저가에 속지 않게 그 뒤에 새로 찍힌 것만 봅니다.

    shut: 오늘 정규장이 끝난 뒤인지. 손절을 종가로 확인하는 종목(c)은 이때 하루 한 번 보고, 다음 거래일 아침 시가에 정리할 종목도 전날 저녁에 미리 알립니다."""
    q = quotes(list(b["items"]))
    for c in list(b["items"]):
        if c not in q.index or not q.Close[c] > 0:
            continue
        x, p, hi, lo = b["items"][c], q.Close[c], q.High[c], q.Low[c]
        x["n"] = str(q.Name[c] or x["n"] or c) if "Name" in q else x["n"] or c
        n = html.escape(x["n"])
        t, k = goal(x, today)                               # 오늘 팔 가격, 며칠째
        if x.pop("new", 0):
            x.update(hi=float(hi), lo=float(lo), step=today)
            say(f"🔔 <b>【 {n} 】</b> 알림을 켰습니다.\n<blockquote>지금 {won(p)}\n🛑 손절 {won(x['s'])}{'(종가로 확인), 장중 ' + won(x['c']) + '이면 바로' if x.get('c') else ''}\n🎯 {'오늘 ' if k else ''}팔 가격 {won(t)}</blockquote>\n{'팔 가격은 날마다 낮아지고, 바뀌는 날 알려 드립니다. ' if k else ''}장중에 10~40분마다 확인합니다. 늦을 수 있으니 증권사 앱의 자동 주문도 함께 걸어 두세요.")
        if shut and not live and _shut(x, c, n, p, today, say):
            del b["items"][c]
            continue
        if not live:                                        # 장이 열리지 않은 때에는 등록됐다는 답장만
            continue
        first, now = x["on"] == today, x.get("c") or x["s"]      # now: 장중에 닿으면 바로 파는 값
        low = p if first and not lo < x.get("lo", 0) else lo
        high = p if first and not hi > x.get("hi", 9e15) else hi
        if low <= now or high >= t:
            cut = low <= now
            both = cut and high >= t
            at = f"오늘 {'저가 ' + won(low) if cut else '고가 ' + won(high)}, 지금 {won(p)} (산 가격 대비 {p / x['e'] - 1:+.1%})"
            say(f"{'🛑 <b>' + ('바로 파는 값까지 밀렸습니다' if x.get('c') else '손절가에 닿았습니다') + '</b>' if cut else '🎯 <b>팔 가격에 닿았습니다</b>'}\n\n<b>【 {n} 】</b>\n<blockquote>{at}\n{('장중 손절선 ' if x.get('c') else '손절가 ') + won(now) if cut else ('오늘 ' if k else '') + '팔 가격 ' + won(t)}</blockquote>"
                + ("\n팔 가격에도 닿았습니다. 어느 쪽이 먼저였는지는 차트에서 확인하세요." if both else "") + "\n이 종목 알림은 여기서 끝납니다.")
            del b["items"][c]
        elif shut and _shut(x, c, n, p, today, say):
            del b["items"][c]
        elif x["out"] <= today and x.get("told") != today:
            x["told"] = today
            say(f"📅 <b>정리하는 날입니다</b>\n\n<b>【 {n} 】</b>\n<blockquote>지금 {won(p)} (산 가격 대비 {p / x['e'] - 1:+.1%})</blockquote>\n손절가와 팔 가격에 닿지 않은 채 보유 기간이 끝났습니다.{' 어제저녁 급등 후보에 또 나온 종목이면 팔지 말고 이어 드세요.' if x.get('c') else ''} 팔았으면 <b>끄기 {n}</b>이라고 보내 주세요.")
        elif k > 1 and x.get("step") != today and x["out"] > today:
            x["step"] = today
            say(f"🎯 <b>팔 가격이 바뀌는 날입니다</b>\n\n<b>【 {n} 】</b> {k}일째\n<blockquote>오늘 팔 가격 <b>{won(t)}</b> (산 가격 대비 {t / x['e'] - 1:+.1%})\n지금 {won(p)}</blockquote>\n걸어 둔 팔기 주문을 이 가격으로 바꾸세요. 손절가 {won(x['s'])}은 그대로입니다.")


def _shut(x: dict, c: str, n: str, p: float, today: str, say) -> bool:
    """장이 끝난 뒤 하루 한 번: 종가가 손절가 이하면 다음 거래일 아침에 팔라고 알리고 True(지켜보기를 끝냄). 다음 거래일 아침이 정리하는 때면 미리 알림."""
    if x.get("shut") == today or not (x.get("c") or x.get("w")):
        return False
    x["shut"], nx = today, surge.next_open(today)
    at = f"<blockquote>종가 {won(p)} (산 가격 대비 {p / x['e'] - 1:+.1%})</blockquote>"
    more = "\n\n🔁 오늘 저녁 7시 반쯤 나오는 급등 후보에 이 종목이 또 있으면 팔지 말고 이어 드세요. 그때는 일지에서 알림을 다시 켜 주세요." if x.get("c") else ""
    if x.get("c") and p <= x["s"]:
        say(f"🛑 <b>종가가 손절가 이하로 끝났습니다</b>\n\n<b>【 {n} 】</b>\n{at}\n손절가 {won(x['s'])}. <b>{telegram._day(nx)} 아침 시가</b>에 파세요. {telegram._auction(nx)}에 시장가로 주문을 넣으면 됩니다.{more}\n이 종목 알림은 여기서 끝납니다.")
        return True
    if x["out"] == nx:
        say(f"📅 <b>다음 거래일 아침에 정리하는 종목입니다</b>\n\n<b>【 {n} 】</b>\n{at}\n손절가와 팔 가격에 닿지 않은 채 보유 기간을 채웠습니다. <b>{telegram._day(nx)} 아침 시가</b>에 파세요. {telegram._auction(nx)}에 시장가로 주문을 넣으면 됩니다.{more}")
    return False


def feedback(m: dict, me: str, say) -> None:
    """앱의 '의견 보내기'로 들어온 말을 내 톡방으로 넘기고 보낸 사람에게 고맙다고 답합니다. 실행 기록에는 이름·내용을 남기지 않습니다."""
    who, cid = m.get("from") or {}, m["chat"]["id"]
    name = html.escape(" ".join(x for x in (who.get("first_name"), who.get("last_name")) if x) or "이름 없음")
    user = f" (@{html.escape(who['username'])})" if who.get("username") else ""
    text = (m.get("text") or "").strip()
    if re.match(r"/start [hux]_", text):                    # 보유 종목 알림은 내 톡방에서만. 의견이 아니므로 넘기지 않음
        telegram.send("이 알림은 앱을 만든 사람의 톡방에서만 됩니다.", chat=cid)
        return
    if text.startswith("/start"):
        v = re.search(r"fb_v([0-9_]+)", text)
        telegram.send("💬 <b>KOSCAN 의견함</b>\n불편한 점, 바라는 기능, 틀린 내용 무엇이든 편하게 적어 보내 주세요. 만든 사람에게 그대로 전해집니다.", chat=cid)
        say(f"💬 <b>{name}</b>{user} 님이 의견함을 열었습니다" + (f" · v{v[1].replace('_', '.')}" if v else ""))
        return
    say(f"💬 <b>{name}</b>{user} 님의 의견")
    if not telegram.forward(me, cid, m["message_id"]):
        say(html.escape(text) or "(글이 아닌 메시지)")
    telegram.send("고맙습니다! 의견을 전달했습니다 🙏", chat=cid)
