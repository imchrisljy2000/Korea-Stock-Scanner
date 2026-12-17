"""텔레그램으로 후보 목록 보내기."""
from __future__ import annotations

import html
import os
import time
from datetime import datetime, timedelta

import requests

from . import config
from .model import KINDS, SCORED


LIMIT = ("lead", "swing")                                  # 다음 날 아침 지정가로 사는 방식


def message(r: dict, site: str = "", kinds=KINDS) -> str:
    names = {s[0]: s for s in r["stocks"]}
    b = r["market"]["breadth"][-1] or 0
    when = r["asof"] + (" 장중 " + r["generated"][-5:] if r["mode"] == "live" else " 종가 기준")
    out = [f"<b>KOSCAN</b> · {when}", f"{len(r['stocks']):,}개 종목 확인 · 상승 {r['market']['up']:,} / 하락 {r['market']['down']:,}",
           f"20일선 위 종목 {b:.0%}" + (" · 시장이 약합니다" if b < .4 else "")]
    news = r.get("news") or {}
    by = {}
    for x in news.get("stocks", []):
        if x["d"] and (x["c"] not in by or (x["d"] < 0 and x["s"] > by[x["c"]]["s"])):      # 종목마다 가장 무거운 소식 하나
            by[x["c"]] = x
    cut = lambda c, k: any(x["c"] == c and x["d"] < 0 and (x["s"] == 2 or (x["a"] < 0 and k in LIMIT if x.get("a") is not None else True)) for x in news.get("stocks", []))    # 앱과 같은 기준
    if news.get("market"):
        out.append("\n<b>시장 소식</b>")
        out += ["• " + html.escape(x["t"]) for x in news["market"][:3]]
    for k in kinds:
        out.append(f"\n<b>{KINDS[k]}</b>")
        good = [c for c in r["gate"][k] if not cut(c, k)]
        if not good and k != "day":                            # 추천이 모두 악재로 빠지면 다음 순위로 채움
            good = [c for c in r["picks"][k] if not cut(c, k)][:2]
        if k in LIMIT and r["market"].get("drop"):
            out.append(f"시장이 {-r['market']['ret']:.1%} 빠진 날입니다. 종가에 사지 말고 다음 거래일 아침 지정가만 쓰세요.")
        if k in LIMIT and good:
            out.append("다음 거래일 8:30~9:00 동시호가에 살 가격으로 지정가 주문을 넣고, 9시에 체결되지 않으면 취소하세요.")
        for code in good[:r["cfg"]["pick"]]:
            s, p = names[code], r["detail"][code][k]["p"]
            out.append(f"• <b>{html.escape(s[1])}</b>{' [종가형]' if r['detail'][code][k].get('close') else ' [아침형]' if k in LIMIT else ''} 승률 추정 {r['detail'][code]['lead']['pr'] if k == 'lead' else s[12][SCORED.index(k)]:.0f}%\n   살 가격 {p[0]:,} / 손절 {p[1]:,} / {'팔 가격' if k in LIMIT else '목표'} {p[2]:,}")
            if code in by:
                x = by[code]
                out.append(f"   {'호재' if x['d'] > 0 else '주의'}: {html.escape((x.get('f') or {}).get('e', [x['t']])[0])}")
        for code in [c for c in r["gate"][k] if cut(c, k)]:
            out.append(f"✕ {html.escape(names[code][1])} 제외: {html.escape(by[code]['t'])}")
        if not good:
            out.append("단타는 검증에서 손실이라 추천하지 않습니다." if k == "day" else "지금 조건에 맞는 종목이 없습니다.")
    out.append("\n승률은 과거 같은 순위대 종목이 비용을 빼고 이익이었던 비율입니다. 공시와 투자경고를 확인하세요.")
    if site:
        out.append(html.escape(site))
    return "\n".join(out)


def clip(text: str, n: int = 4000) -> str:
    """텔레그램은 4096자까지. 줄 중간에서 자르면 <b>가 안 닫혀 전송이 거절되므로 줄 단위로 자릅니다."""
    if len(text) <= n:
        return text
    return text[:n - 20].rsplit("\n", 1)[0] + "\n(뒷부분 생략)"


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
