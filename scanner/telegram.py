"""텔레그램으로 후보 목록 보내기."""
from __future__ import annotations

import html
import os
import time
from datetime import datetime, timedelta

import requests

from . import config
from .model import KINDS


LIMIT = ("lead", "swing")                                  # 다음 날 아침 지정가로 사는 방식


ICON = {"lead": "🔥", "swing": "🌊", "overnight": "🌙", "day": "⚡"}
NUM = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣"]


def _theme(r: dict, code: str, S: dict) -> str:
    """종목의 테마 중 최근 20일에 가장 강한 것."""
    best = ("", .05)
    for name, codes in r.get("themes") or []:
        if code in codes:
            v = sorted(S[c][6] for c in codes if c in S and S[c][6] is not None)
            if len(v) >= 3 and v[len(v) // 2] > best[1]:
                best = (name, v[len(v) // 2])
    return best[0]


def message(r: dict, site: str = "", kinds=KINDS) -> str:
    esc, S, m = html.escape, {s[0]: s for s in r["stocks"]}, r["market"]
    live, b = r["mode"] == "live", m["breadth"][-1] or 0
    d = datetime.strptime(r["asof"], "%Y-%m-%d")
    day = f"{d.month}/{d.day}({'월화수목금토일'[d.weekday()]})"
    mood = "⛈ 크게 빠진 날, 조심하세요" if m.get("drop") else "🌧 약한 시장, 수량을 줄이세요" if b < .4 else "⛅ 보통 시장, 특별히 조심할 신호 없음"
    out = [f"✨ <b>KOSCAN 오늘의 추천</b> ✨", f"📅 {day} {'장중 ' + r['generated'][-5:] if live else '종가'} 기준", "",
           mood, f"🔺 오른 종목 {m['up']:,}  🔻 내린 종목 {m['down']:,}"]
    news = (r.get("news") or {}).get("stocks", [])
    worst = {}
    for x in news:
        if x["d"] and (x["c"] not in worst or (x["d"] < 0 and x["s"] > worst[x["c"]]["s"])):      # 종목마다 가장 무거운 소식 하나
            worst[x["c"]] = x
    told = lambda x: esc((x.get("f") or {}).get("e", [x["t"]])[0])
    cut = lambda c, k: any(x["c"] == c and x["d"] < 0 and (x["s"] == 2 or (x["a"] < 0 and k in LIMIT if x.get("a") is not None else True)) for x in news)    # 앱과 같은 기준
    for k in kinds:
        if k == "day":                                      # 추천하지 않는 방식은 싣지 않음
            continue
        good = [c for c in r["gate"][k] if not cut(c, k)] or [c for c in r["picks"][k] if not cut(c, k)][:2]     # 추천이 모두 악재로 빠지면 다음 순위로 채움
        out += ["", "➖➖➖➖➖➖➖➖➖", f"{ICON[k]} <b>{KINDS[k]}</b>"]
        if k in LIMIT:
            out.append("⏰ 다음 거래일 아침 8:30~9:00 주문")
        else:
            out.append("🛒 지금 종가에 사서 다음 날 시가에 팔기" if live else "👀 이미 살 시간이 지난 참고용 목록")
        for q, code in enumerate(good[:r["cfg"]["pick"]]):
            s, x = S[code], r["detail"][code]
            p = x[k]["p"]
            tags = [f"🏷 {esc(t)}" for t in [_theme(r, code, S)] if t]
            if x.get("fin") and x["fin"][1]:
                tags.append("💪 영업흑자" if x["fin"][1] > 0 else "⚠️ 영업적자")
            if abs(s[4] or 0) >= .07:
                tags.append(f"{'🚀' if s[4] > 0 else '💧'} {day.split('(')[0]} {s[4]:+.1%}")
            box = [*(["  ".join(tags)] if tags else []),
                    f"🟢 살 가격  <b>{p[0]:,}</b>원", f"🎯 {'팔 가격' if k in LIMIT else '목표'}  <b>{p[2]:,}</b>원 ({p[2] / p[0] - 1:+.0%})", f"🛑 손절  <b>{p[1]:,}</b>원 ({p[1] / p[0] - 1:+.0%})"]
            if code in worst:
                box.append(f"{'📣' if worst[code]['d'] > 0 else '⚠️'} {told(worst[code])}")
            # 텔레그램은 글자 크기를 바꿀 수 없어, 이름만 상자 밖에 두어 도드라지게 함
            out += ["", f"{NUM[q]} <b>【 {esc(s[1])} 】</b>", "<blockquote>" + "\n".join(box) + "</blockquote>"]
        for code in [c for c in r["gate"][k] if cut(c, k)]:
            out += ["", f"🚫 <b>{esc(S[code][1])}</b> 제외", told(worst[code])]
        if not good:
            out += ["", "지금 조건에 맞는 종목이 없습니다."]
    lines = (r.get("news") or {}).get("market") or []
    if lines:
        out += ["", "➖➖➖➖➖➖➖➖➖", "📰 <b>시장 소식</b>", *[f"▫️ {esc(x['t'])}" for x in lines[:3]]]
    out += ["", "➖➖➖➖➖➖➖➖➖"]
    if any(k in LIMIT for k in kinds):
        out += ["💡 <b>주문 방법</b>", "살 가격으로 지정가 주문 → 9시에 체결 안 되면 취소", "손절가에 닿으면 꼭 팔기"]
    out.append("⚠️ 수익을 보장하지 않습니다. 사기 전에 공시를 확인하세요.")
    if site:
        out += ["", f'📱 <a href="{esc(site)}">앱에서 자세히 보기</a>']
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


def send(text: str, token=None, chat=None) -> bool:
    token, chat = token or os.getenv("TELEGRAM_TOKEN"), chat or os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=15,
                          json=dict(chat_id=chat, text=clip(text), parse_mode="HTML", disable_web_page_preview=True))
    except requests.RequestException:
        raise RuntimeError("텔레그램 서버에 연결하지 못했습니다.") from None      # 오류 문구에 토큰이 섞이지 않게
    if not r.ok:
        raise RuntimeError(f"텔레그램 전송 실패({r.status_code}): 토큰과 채팅 ID를 확인해 주세요.")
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
        r = requests.get(api + "getUpdates", timeout=hold + 20, params=dict(timeout=hold, allowed_updates='["message"]')).json()
        if not r.get("ok"):
            raise RuntimeError(f"텔레그램에서 메시지를 받지 못했습니다({r.get('error_code')}).")
        for u in r["result"]:
            chat = u.get("message", {}).get("chat", {})
            if chat.get("type") == "private":
                seen[str(chat["id"])] = chat.get("first_name", "")
        if seen or left <= 0:
            return list(seen.items())
