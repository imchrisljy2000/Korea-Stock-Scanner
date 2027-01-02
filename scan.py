"""KOSCAN 실행 파일.

  python scan.py                    전 종목 스캔 → site/ 폴더에 저장
  python scan.py --serve            스캔 후 같은 와이파이의 휴대폰에서 열기(10초마다 갱신)
  python scan.py --live             증권사 현재가로 장중 스캔 (오버나잇은 15:00~15:15 권장)
  python scan.py --check            한국투자증권 연결과 키 확인
  python scan.py --intraday         GitHub 장중 자동 실행용
  python scan.py --watch            추천 종목에 새 호재·악재가 나오거나(5분마다) 스윙 손절·목표가에 닿으면(증권사 연결 필요) 알림
  python scan.py --telegram         결과를 텔레그램으로도 보내기
  python scan.py --send             마지막 스캔 결과를 텔레그램으로 보내기(자동 실행용)
  python scan.py --telegram-setup   내 텔레그램 채팅 ID 찾기
"""
from __future__ import annotations

import argparse
import functools
import html
import http.server
import json
import os
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from scanner import access, cells, config, data, dawn, digest, events, export, finance, hold, joins, lead, longterm, model, mood, news, night, odds, pace, pine, record, risk, shield, surge, telegram, themes, trust, us, usmarket, versus, years
from scanner.kis import Kis, KisError, KisSilent
from scanner.kiwoom import Kiwoom, KiwoomError

ROOT = Path(__file__).resolve().parent


class Closed(Exception):
    """휴장일"""


def load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def add_flows(result, kw, day):
    codes = sorted({c for k in result["picks"] for c in result["picks"][k]})

    def one(c):
        try:
            return kw.flow(c, day)
        except (KiwoomError, KisError) as e:
            print("  수급 조회 건너뜀:", c, e)
    got = kw.each(one, codes) if isinstance(kw, Kis) else map(one, codes)
    result["flows"].update({c: f for c, f in zip(codes, got) if f})


def broker():
    """시세를 가져올 증권사. 한국투자증권 키가 있으면 먼저 사용."""
    if os.getenv("KIS_APP_KEY"):
        return Kis()
    if os.getenv("KIWOOM_APP_KEY"):
        return Kiwoom()
    return None


def mark(name, value=None):
    """하루에 한 번만 할 일의 표시. GitHub에서는 cache/marks 폴더만 따로 보관합니다."""
    f = data.CACHE / "marks" / f"{name}.json"
    if value is None:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def pin(result, pins):
    """오후 4시쯤 이미 보낸 추천은 밤에 다시 계산해도 그대로 둡니다. 종목이 바뀌면 어느 쪽을 사야 할지 알 수 없기 때문입니다."""
    if pins.get("day") != result["asof"]:
        return
    top = 100 * model.CAL["lead2" if pins.get("by") == 2 else "lead"]["win"][0]
    for c in pins["lead"][:3]:                               # 무리 순위가 조금 바뀌어 밤 계산에서 빠져도, 보낸 추천은 앱과 기록에 남김(투자경고가 붙은 종목은 swing도 없어 빠짐)
        d = result["detail"].get(c, {})
        if "swing" in d and "lead" not in d:
            d["lead"] = dict(d["swing"], pr=round(top, 1))
    for k in ("lead", "swing"):
        want = [c for c in pins[k] if k in result["detail"].get(c, {})][:config.SHOW_N if k == "swing" else None]     # 스윙은 하루 최대 2종목
        if want:
            result["picks"][k] = (want + [c for c in result["picks"][k] if c not in want])[:config.RESERVE_N]
            result["gate"][k] = want
    if pins.get("luck"):                                     # 스윙을 쉬라고 보낸 날은 밤에 다시 계산해도 쉼(쉬지 않는다고 보낸 날도 그대로)
        result["luck"] = pins["luck"]
        if pins["luck"]["low"]:
            result["swing0"] = pins.get("swing0") or result.get("swing0") or result["gate"]["swing"]
            result["gate"]["swing"], pins = [], pins | {"spare": []}
            result.setdefault("spare", {})["swing"] = []
        else:
            result["swing0"] = []
    if pins.get("lead") and "by" in pins:                    # 보낸 목록이 어느 순서였는지와, 견줄 예전 순서도 보낸 때의 것으로
        result["by"], result["lead0"] = pins["by"], [c for c in pins.get("lead0", []) if "swing" in result["detail"].get(c, {})]
    s = result.get("spare", {})
    if "swing" in s:                                         # 예비 후보도 보낸 것을 지키고, 추천과 겹치면 뺍니다
        s["swing"] = [c for c in dict.fromkeys([c for c in pins.get("spare", []) if "swing" in result["detail"].get(c, {})] + s["swing"]) if c not in result["gate"]["swing"]][:config.SPARE_N]


def run(live=False, final=False):
    """live=True면 장중 현재가로 계산. 15분마다 도니 하루에 한 번이면 되는 자료(재무, 임원 보유)는 밤에 받아 둔 것을 씁니다.
    final=True면 장이 끝난 뒤 증권사의 종가로 확정 추천을 만듭니다."""
    live = live or final
    t0, step = time.time(), lambda s: print(f"[{time.time() - t0:.0f}초] {s}", flush=True)
    data.update()
    m = data.load()
    pace.learn(m.px)
    kw, warn, mode, live_q = None, {}, "close", None
    try:
        kw = broker()
        if isinstance(kw, Kiwoom):
            print("키움: 투자경고 종목 확인 중...")
            warn = kw.warnings()
    except (KiwoomError, KisError, OSError) as e:
        kw = None
        print("증권사 연결 안 됨 →", e)
    day = "" if live else data.session()
    if isinstance(kw, Kis) and day > m.dates[-1]:            # 확정 종가 파일이 늦거나 멈춘 날은 증권사 종가로 채움
        try:
            q = kw.quotes(m.info.index, print)
            if len(q) >= 0.8 * len(m.info) and (q.Volume == m.px["Volume"].iloc[-1].reindex(q.index)).mean() < 0.6:
                data.keep_broker(m, q, day)
                m = data.load()
                print(f"{day} 종가를 증권사에서 받아 채웠습니다({len(q):,}종목).")
        except KisError as e:
            print("증권사 종가로 채우지 못했습니다:", e)
    if live:
        if not kw:
            raise KisError("장중 스캔에는 증권사 연결이 필요합니다.")
        print(f"전 종목 {len(m.info):,}개 현재가 조회 중...")
        today, q = datetime.now(export.KST).strftime("%Y-%m-%d"), kw.quotes(m.info.index, print)
        if len(q) < 0.8 * len(m.info):
            raise KisError(f"현재가를 {len(q)}종목밖에 받지 못해 중단합니다.")
        last = m.px["Volume"].iloc[-1].reindex(q.index)
        if today not in m.dates and (q.Volume == last).mean() > 0.6:
            raise Closed("오늘은 휴장일입니다.")
        hm = datetime.now(export.KST).strftime("%H:%M")
        part = pace.share(hm, today)
        print(f"하루 거래량의 {part:.0%}가 거래된 것으로 보고 늘려 계산합니다.")
        pace.keep(today, hm, q.Amount)
        if final:
            data.keep_broker(m, q, today)
        m, mode, live_q = data.overlay_live(m, q, today, part), "close" if final else "live", (q, today, part)
    print(f"{m.dates[-1]} 기준 {len(m.info):,}개 종목 확률 계산 중...")
    fin = finance.load(m.info.index, **(dict(fresh_hours=24 * 30, limit=5) if live else {}))
    step("재무 자료")
    earn = news.earnings(datetime.now(export.KST)) if os.getenv("DART_API_KEY") else {}
    rec = record.load()
    seen = more = nite = odd = up20 = far = flow = W = None
    if mode == "close" or lead.due(m.dates[-1]):
        try:                                                  # 공시·재무까지 넣은 그날의 변수('급락 위험 낮음'과 주도 테마 순서가 함께 씀)
            from scanner import shadow
            wide = data.load(620)
            wide = data.overlay_live(wide, *live_q) if live_q else wide
            seen = shadow.known(wide, fin)
            flow = lead.flows(wide)
            if lead.due(m.dates[-1]):
                more = lead.prepare(seen, wide, flow)
        except Exception as e:                                # 실패하면 주도 테마는 예전 순서로 고르고 표시는 빠짐. 주소에 키가 있을 수 있어 종류만 적음
            print("  공시·수급 변수를 만들지 못했습니다:", type(e).__name__, str(e)[:60] if isinstance(e, (KeyError, RuntimeError)) else "")
        step("공시와 수급 변수")
    if flow and (mode == "close" or (more and (night.due(m.dates[-1]) or odds.due(m.dates[-1])))):
        try:
            W = cells.base(wide, seen, flow)
            if more:
                nite = night.prepare(W) if night.due(m.dates[-1]) else None
                odd = odds.prepare(W, rec) if odds.due(m.dates[-1]) else None
        except Exception as e:                                # 실패하면 오버나잇은 예전 순서로 고르고 스윙은 쉬지 않음
            nite = odd = None
            print("  오버나잇 새 순서와 유리함을 준비하지 못했습니다:", type(e).__name__, str(e)[:60])
        step("오버나잇과 유리함 변수")
    if W is not None and mode == "close":
        done = any(x["d"] == m.dates[-1] for x in record.last(rec))
        if not final and surge.ready(m.dates[-1], now_()) and (not done or os.getenv("SURGE_NOW")):      # 급등 후보는 그날 공시가 다 나온 저녁에 한 번만 고르고 바꾸지 않음
            try:
                up20 = surge.prepare(W, seen["filed"], wide)
            except Exception as e:
                print("  급등 후보를 준비하지 못했습니다:", type(e).__name__, str(e)[:60])
        try:
            far = longterm.prepare(W)
        except Exception as e:
            print("  장기 점수를 준비하지 못했습니다:", type(e).__name__, str(e)[:60])
        step("급등과 장기 변수")
    both = dict(more=more, nite=nite, odd=odd, up20=up20, past=lead.past(rec) if more else None, npast=night.past(rec) if nite else None)
    result = export.scan(m, mode, warn, fin=fin, earn=earn, **both)
    step("확률 계산")
    if isinstance(kw, Kis):                                   # 후보만 투자경고를 확인하고, 해당되면 빼고 다시 채움
        try:
            ask = sorted(top_codes(result))
            found = {c: w for c, w in zip(ask, kw.each(kw.warning, ask)) if w}
        except KisError as e:
            found = {}
            print("  투자경고 확인 건너뜀:", e)
        if found:
            print(f"  투자경고 등 {len(found)}개 제외")
            result = export.scan(m, mode, found, fin=fin, earn=earn, **both)
    pin(result, mark("close"))
    if mode == "live":
        record.told(result, mark("overnight"))
    if not result["surge"]:                                   # 새로 고르지 않은 때에는 가장 최근에 고른 급등 후보를 그대로 보여 줌
        result["picks"]["surge"] = result["gate"]["surge"] = [x["c"] for x in record.last(rec)]
    if kw:
        add_flows(result, kw, m.dates[-1])
    step("투자경고와 수급")
    result["themes"] = themes.grouped([s[0] for s in result["stocks"]])
    if mode == "close":
        try:                                                  # 주도 테마 카드의 '급락 위험 낮음'. 실패하면 표시만 빠짐
            if not seen:
                raise RuntimeError("변수 없음")
            result["calm"] = shadow.calm(result, seen)
            print("급락 위험 낮음:", ", ".join(s[1] for s in result["stocks"] if s[0] in result["calm"]) or "없음")
        except Exception as e:
            print("  급락 위험을 계산하지 못했습니다:", type(e).__name__, str(e)[:60] if isinstance(e, (KeyError, RuntimeError)) else "")
        step("급락 위험")
    if result["surge"]:
        try:                                                  # 호재 공시의 금액과 쉬운 설명. 실패하면 종류와 날짜만
            surge.news(result["surge"], {s[0]: s[1] for s in result["stocks"]})
        except Exception as e:
            print("  급등 후보의 공시를 읽지 못했습니다:", type(e).__name__)
        step("급등 후보의 호재 공시")
    closes = None
    if mode == "close":                                       # 장중 시세로는 채점하지 않음
        new = record.add(rec, result, datetime.now(export.KST), mark("overnight"))
        closes, f = us.load(), export.SITE / "us.json"
        record.nasdaq(rec, closes, json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)
        if (gone := mark("nobuy")).get("day"):                # 아침 8시 알림에서 사지 말라고 한 종목
            record.cancel(rec, gone["day"], gone)
        dawn.fill(rec, kw if isinstance(kw, Kis) else None, m.dates[-1])      # 오버나잇을 3시 5분에 산 값과 아침에 어떻게 팔았는지
        record.score(rec, m)
        rec["acct"] = record.account(rec, m)
        record.alerted(rec, result)
        record.save(rec)
        print(f"실전 채점: {len(rec['days'])}일째" + ("" if new else " (오늘 목록은 이미 적었거나 장 시작 뒤라 적지 않음)"))
    result["record"] = record.view(rec) | dict(cut=record.adjust(rec, result))      # 적어 둔 뒤에 조정(기록에는 조정 전 확률이 남음)
    result["surge"] = surge.view(record.last(rec), m, record.again(rec), mode == "close")
    for k in record.JUMP[1:]:                                 # 견주려고 적어만 두는 것은 화면 자료에서 뺌
        result.pop(k, None)
    for x in (result["surge"] or {}).get("rows", []):         # 종목 창의 매매 계획. 산 뒤에는 실제 시가 기준
        if x["c"] in result["detail"]:
            b = x.get("b") or x["px"]
            up, down, hold = surge.rule(result["surge"])[:3]
            result["detail"][x["c"]]["surge"] = dict(p=[b, risk.to_tick(b * (1 - down)), risk.to_tick(b * (1 + up))], hd=hold, why=x["w"])
    result["us"] = us.load() if closes is None else closes
    result["mood"], result["cau"] = side_notes(result, m, seen, kw, mode == "close")
    day_ = str(m.dates[-1])[:10]
    for k, f in (("shield", lambda: shield.today(day_) if mode == "close" else shield.read(day_)), ("joins", lambda: joins.view(day_, m, {s[0]: s[1] for s in result["stocks"]}))):
        try:                                                  # 하락장 방패(선택)와 지수 편입 안내. 실패해도 나머지는 그대로
            result[k] = f()
        except Exception as e:
            result[k] = None
            print(f"  {k} 안내를 만들지 못했습니다:", type(e).__name__, str(e)[:60])
    if mode == "close":
        step("투심과 공시 기록")
        print("  방패:", result["shield"], "| 지수 편입:", len((result["joins"] or {}).get("rows", [])), "종목")
    for c, v in finance.insiders(sorted(top_codes(result)), **(dict(limit=0) if live else {})).items():
        if c in result["detail"]:
            result["detail"][c]["ins"] = v
    if mode == "live":
        result["long"] = longterm.read()
    else:
        rank = None
        if far:
            try:                                                # 장기 점수. 만들지 못한 날은 다시 고르지 않고 들고만 감
                _, tech, near, can = export.SEEN
                rank = longterm.order(far, tech, can, near.at(-1)[0])
            except Exception as e:
                print("  장기 점수를 만들지 못했습니다:", type(e).__name__, str(e)[:60])
        try:
            result["long"] = longterm.update(m, fin, result["themes"], rank=rank)
        except (KeyError, ValueError, IndexError) as e:                 # 장기 칸이 실패해도 나머지 추천은 그대로 게시
            print("  장기 칸을 계산하지 못했습니다:", type(e).__name__, e)
            result["long"] = longterm.read()
        try:                                                  # 이슈 자리를 뺀 숨은 장부(기록만). 실패해도 장기 칸은 그대로
            pine.update(m)
        except Exception as e:
            print("  이슈 자리를 뺀 장부를 계산하지 못했습니다:", type(e).__name__, str(e)[:80])
        if os.getenv("TELEGRAM_TOKEN"):                       # 장 마감 뒤 확정 스캔은 바로 알림. 밤 스캔은 --send 단계에서
            send_long(result)
    result["read"] = reads(result)
    result["duel"] = versus.view(result["asof"])
    events.refresh()
    result["events"], result["ahead"] = events.upcoming(result, now_()), events.upcoming(result, now_(), days=5)
    codes = list(result["detail"])
    result["grp"] = {k: [v, longterm.ISSUE_WORDS.get(k, "")] for k, v in longterm.GROUPS.items()}     # 소식 탭 테마 고르기용
    if mode == "close":
        try:                                                  # 성적 화면의 '왜 샀나'. 실패해도 추천과 채점은 그대로
            if record.explain(rec, result, export.why_at):
                record.save(rec)
                result["record"]["deals"] = record.view(rec)["deals"]
            for x in rec["rows"]:                             # 알린 오버나잇이 종가로 다시 고른 목록에 없으면 이유가 비어 있어 기록의 것을 넣음
                d = result["detail"].get(x["c"], {}).get("overnight") if x["d"] == result["asof"] and x["k"] == "overnight" else None
                if d and not d.get("why") and x.get("y"):
                    d["why"] = x["y"].get("w") or []
        except (KeyError, ValueError, IndexError) as e:
            print("  추천 이유를 적지 못했습니다:", type(e).__name__, e)
    export.save(result, export.charts(m, codes, year_bars(m, codes), minute_bars(kw, result, m.dates, live=live or bool(os.getenv("GITHUB_ACTIONS")))))
    step("차트와 5분봉")
    print("소식 모으는 중...")
    result["news"] = save_news(result, 45 if live else None)
    if mode == "close":
        if now_().replace(tzinfo=None) < record.deadline(result["asof"]):      # 추천한 날 밤까지 나온 악재
            record.cancel(rec, result["asof"], telegram.barred(result["news"].get("stocks") or []))
        record.noted(rec, result)
        record.save(rec)
    step("소식")
    n = {s[0]: s[1] for s in result["stocks"]}
    print("  주도 테마:", "새 순서, 예전 순서라면 " + ", ".join(n[c] for c in result["lead0"]) if result["by"] == 2 else "예전 순서")
    print("  오버나잇:", "새 순서, 예전 순서라면 " + (", ".join(n[c] for c in result["night0"]) or "쉬기") if result["nby"] == 2 else "예전 순서")
    if result["luck"]:
        print(f"  스윙 유리함: 최근 1년에서 아래로부터 {(result['luck']['p'] or 0) * 100:.0f}%", "→ 쉬는 날, 쉬지 않았다면 " + ", ".join(n[c] for c in result["swing0"]) if result["luck"]["low"] else "")
    if result["surge"]:
        print("  급등 후보:", result["surge"]["day"], ", ".join(f"{x['n']}({x['nw'][0][0] if x['nw'] else '호재'}, {x['mix']})" for x in result["surge"]["rows"]))
    for k, name in export.KINDS.items():
        print(f"  {name}: " + (", ".join(n[c] for c in result["gate"][k]) or "추천 안 함"))
    return result


def side_notes(result, m, seen, kw, close):
    """추천에는 쓰지 않는 두 가지: 홈의 투심과 작은 회사의 '공시 기록 주의'. 장중에는 저녁에 만들어 둔 것을 그대로 쓰고, 만들지 못해도 나머지는 그대로 나갑니다."""
    feel = notes = None
    if close:
        try:
            try:
                k200 = kw.kospi200(str(m.dates[-1])[:10]) if isinstance(kw, Kis) else None
            except KisError as e:
                k200 = None
                print("  코스피200 지수를 받지 못했습니다:", e)
            feel = mood.today(m.dates, k200)
        except Exception as e:
            print("  투심을 만들지 못했습니다:", type(e).__name__, str(e)[:60] if isinstance(e, (KeyError, ValueError)) else "")
        try:
            if not seen:
                raise RuntimeError("공시 목록 없음")
            v = m.px["Volume"].iloc[-1]
            notes = trust.today(result, seen["filed"], set(v.index[v > 0]))
            print(f"  공시 기록 주의: {len(notes['rows'])}곳, 추천에 든 곳 {len(set(notes['rows']) & top_codes(result))}곳")
        except Exception as e:
            print("  공시 기록을 세지 못했습니다:", type(e).__name__, str(e)[:60] if isinstance(e, (KeyError, RuntimeError)) else "")
    return feel or mood.read(), notes or trust.read(result["asof"])


def year_bars(m, codes):
    """연봉. 실패해도 일봉은 그대로 나갑니다."""
    try:
        return years.bars(data.yearly_raw(), codes, {k: m.px[k] for k in ("Open", "High", "Low", "Close", "Volume")})
    except (OSError, KeyError, ValueError) as e:
        print("  연봉을 만들지 못했습니다:", type(e).__name__)
        return {}


def minute_bars(kw, result, dates, days=3, live=False):
    """추천·예비 후보의 최근 3거래일 5분봉 {코드: {날짜: 봉}}. 한국투자증권을 연결했을 때만 새로 받습니다. 장중에는 방식마다 위 3종목만."""
    path = data.CACHE / "minute.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    keep = list(dates[-days:])
    old = {c: {d: b for d, b in v.items() if d in keep} for c, v in old.items()}
    if isinstance(kw, Kis):
        try:
            want = sorted({c for k in result["picks"] for c in result["gate"][k] + result["picks"][k][:3]} if live else top_codes(result))
            todo = [(c, d) for c in want for d in keep if not old.get(c, {}).get(d) or (d == keep[-1] and old[c][d][-1][0] < "1520")]
            for (c, d), b in zip(todo, kw.each(lambda x: kw.minutes(x[0], x[1].replace("-", "")), todo)):
                old.setdefault(c, {})[d] = b
        except KisError as e:
            print("  5분봉 일부를 받지 못했습니다:", e)
        path.write_text(json.dumps(old, separators=(",", ":")))
    return {c: v for c, v in old.items() if c in result["detail"] and any(v.values())}


def check():
    """키가 없으면 서버에 닿는지만, 있으면 앱이 쓰는 조회 네 가지를 모두 확인. 키와 로그인 정보는 출력하지 않습니다."""
    has = os.getenv("KIS_APP_KEY") and os.getenv("KIS_APP_SECRET")
    k = Kis(None if has else "connection-test", None if has else "connection-test")
    if has:
        print(f"앱키 {len(k.key)}자, 앱시크릿 {len(k.secret)}자", "(앞뒤 빈칸 있음)" if k.key != k.key.strip() or k.secret != k.secret.strip() else "")
    try:
        k._login()
    except KisError as e:
        print("서버 접속은 됩니다. 앱키만 넣으면 됩니다." if "로그인 실패" in str(e) and not has else f"연결 확인 실패: {e}")
        if has:
            try:
                Kis(mock=True)._ask().get("access_token") and print("모의투자용 키입니다. 실전 계좌로 다시 신청해 주세요.")
            except KisError:
                pass
            raise SystemExit(1)
        return
    print("로그인 됨")
    day, bad = datetime.now(export.KST).strftime("%Y%m%d"), 0
    def price():
        q = k.quotes(["005930", "000660"]); return f"삼성전자 {int(q.Close['005930']):,}원, SK하이닉스 {int(q.Close['000660']):,}원, 거래량 {int(q.Volume['005930']):,}주"
    for name, f in (("현재가", price), ("종목 상태", lambda: k.warning("005930") or "정상"), ("외국인·기관", lambda: k.flow("005930")), ("미국 지수", lambda: {c: k.us_index(c) for c in ("COMP", "SOX", "SPX")}), ("마이크론 시간외", lambda: k.us_after_hours("MU")),
                    ("5분봉", lambda: (lambda m: f"{len(m)}개, 처음 {m[:1]}, 마지막 {m[-1:]}")(k.minutes("005930", day)))):
        try:
            print(f"{name}: {f()}")
        except Exception as e:
            bad += 1
            print(f"{name}: 실패 {type(e).__name__} {e if isinstance(e, KisError) else ''}")
    if bad:
        raise SystemExit(1)


def reads(result) -> dict:
    """호재 공시가 이미 값에 반영된 편인지(밤마다 scanner/shadow.py가 만듦). 받지 못하거나 오래됐으면 빈 값: 화면에 표시하지 않습니다."""
    from scanner import shadow
    f = data.CACHE / "reads" / "read.json"
    try:
        if not shadow.pull("shadow/read.json", f):
            return {}
        d, have = json.loads(f.read_text(encoding="utf-8")), {s[0] for s in result["stocks"]}
        if (datetime.fromisoformat(result["asof"]) - datetime.fromisoformat(d["asof"])).days > 7:
            return {}
        return {c: x for c, x in d["rows"].items() if c in have}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:         # requests의 오류도 OSError
        print("  소식 반영 정도를 받지 못했습니다:", type(e).__name__)
        return {}


def intraday():
    """GitHub에서 장중에 15분마다 실행해 앱의 시세를 새로 만듭니다. 알림은 overnight()이 따로 보냅니다."""
    now = datetime.now(export.KST)
    if not (os.getenv("KIS_APP_KEY") and os.getenv("KIS_APP_SECRET")):
        print("한국투자증권 키가 없어 장중 스캔을 건너뜁니다.")
        return False
    today = now.strftime("%Y-%m-%d")
    if not (now.weekday() < 5 and today not in config.HOLIDAYS and config.clock("09:10", today) <= now.strftime("%H:%M") <= "15:25"):
        print("장중이 아니라 건너뜁니다.")
        return False
    try:
        r = run(live=True)
    except Closed as e:
        print(e)
        return False
    return True


def overnight():
    """장 마감 전 추천(오버나잇, 스윙). 주도 테마는 장중에 자꾸 바뀌어 종가로 확정한 뒤에만 보냅니다. GitHub 예약은 몇십 분씩 늦기도 해서, 일찍 켜 두고 14:47까지 기다렸다가 계산해 15시 전에 보냅니다."""
    now = datetime.now(export.KST)
    today = now.strftime("%Y-%m-%d")
    if not (os.getenv("KIS_APP_KEY") and os.getenv("KIS_APP_SECRET")) or now.weekday() > 4 or today in config.HOLIDAYS or now.strftime("%H:%M") > "15:12":
        print("오늘은 오버나잇 알림을 보낼 때가 아닙니다.")
        return False
    if mark("overnight").get("day") == today:
        print("오늘 장 마감 전 추천은 이미 보냈습니다.")
        return False
    wait = (now.replace(hour=14, minute=47, second=0) - now).total_seconds()
    if wait > 0:
        Kis().hello()                          # 닿지 않는 컴퓨터면 여기서 끝내고 새 컴퓨터에서 다시(워크플로가 다시 켬)
        print(f"14:47까지 {wait / 60:.0f}분 기다립니다.", flush=True)
        time.sleep(wait)
    try:
        try:
            r = run(live=True)
        except KisSilent:
            raise                              # 새 컴퓨터에서 다시
        except KisError as e:                  # 하루 한 번뿐이라 잠깐 끊긴 것이면 한 번 더
            print(f"조회가 끊겨 다시 합니다: {e}", flush=True)
            time.sleep(20)
            r = run(live=True)
    except Closed as e:
        print(e)
        return False
    if telegram.send(telegram.message(r, os.getenv("SITE_URL", ""), ["overnight", "swing"])):
        S, N = {s[0]: s for s in r["stocks"]}, (r.get("news") or {}).get("stocks", [])
        told = [c for c in r["gate"]["overnight"][:r["cfg"]["pick"]] if not telegram.bad(N, c, "overnight")]
        mark("overnight", dict(day=today, at=now_().strftime("%Y-%m-%d %H:%M"), by=r.get("nby", 1), night0=r.get("night0", []), rows=[[c, record.chance(r, S[c], "overnight"), *r["detail"][c]["overnight"]["p"][1:]] for c in told],
                               pre={k: [[c, S[c][3]] for c in r["gate"][k][:r["cfg"]["pick"]] if not telegram.bad(N, c, k)] for k in ("lead", "swing")}))
        print("장 마감 전 추천을 보냈습니다.")
    return True


def now_():
    return datetime.now(export.KST)


def closing():
    """장이 끝나면 증권사의 종가로 주도 테마와 스윙 추천을 확정해 보냅니다. 예약이 늦을 수 있어 일찍 켜 두고 15:42까지 기다립니다."""
    now = now_()
    today = now.strftime("%Y-%m-%d")
    if not (os.getenv("KIS_APP_KEY") and os.getenv("KIS_APP_SECRET")) or now.weekday() > 4 or today in config.HOLIDAYS or not "14:30" <= now.strftime("%H:%M") <= "19:00":
        print("오늘은 확정 추천을 보낼 때가 아닙니다.")
        return False
    if mark("daily").get("day") == today:
        print("오늘 확정 추천은 이미 보냈습니다.")
        return False
    wait = (now.replace(hour=15, minute=42, second=0) - now).total_seconds()
    if wait > 0:
        Kis().hello()                          # 닿지 않는 컴퓨터면 미리 바꿈
        print(f"15:42까지 {wait / 60:.0f}분 기다립니다.", flush=True)
        time.sleep(wait)
    try:
        try:
            r = run(final=True)
        except KisSilent:
            raise                              # 새 컴퓨터에서 다시
        except KisError as e:
            print(f"조회가 끊겨 다시 합니다: {e}", flush=True)
            time.sleep(60)
            r = run(final=True)
    except Closed as e:
        print(e)
        return False
    if telegram.send(telegram.message(r, os.getenv("SITE_URL", ""), ["lead", "swing"])):
        pins = {k: r["gate"][k][:r["cfg"]["pick"]] for k in ("lead", "swing")} | {"spare": r.get("spare", {}).get("swing", []), "lead0": r.get("lead0", []), "by": r.get("by", 1), "luck": r.get("luck"), "swing0": r.get("swing0", [])}
        N = (r.get("news") or {}).get("stocks", [])
        mark("close", dict(day=today, **pins, cut=[c for k in ("lead", "swing") for c in pins[k] if telegram.bad(N, c, k)]))
        mark("daily", dict(day=today))
        print("확정 추천을 보냈습니다.")
    return True


def morning():
    """아침 8시 알림. 밤사이 미국 시장과 실적 결과, 새 악재를 보고 어제 확정 추천을 다시 확인합니다."""
    now = now_()
    today = now.strftime("%Y-%m-%d")
    if now.weekday() > 4 or today in config.HOLIDAYS or not "05:00" <= now.strftime("%H:%M") <= "08:55":
        return print("오늘은 아침 알림을 보낼 때가 아닙니다.")
    if mark("morning").get("day") == today:
        return print("오늘 아침 알림은 이미 보냈습니다.")
    wait = (now.replace(hour=7, minute=56, second=0) - now).total_seconds()
    if wait > 0:
        print(f"7:56까지 {wait / 60:.0f}분 기다립니다.", flush=True)
        time.sleep(wait)
    r = json.loads((export.SITE / "data.json").read_text(encoding="utf-8"))
    if r["mode"] != "close" or r["asof"] != telegram.due_day(now.replace(hour=0)):
        return print(f"어제 확정 추천이 없어 보내지 않습니다({r['asof']} {r['mode']}).")
    kw, us_ = Kis() if os.getenv("KIS_APP_KEY") else None, {}
    for code, name in (("COMP", "나스닥"), ("SOX", "반도체지수"), ("SPX", "S&P500")):
        try:
            us_[name] = kw and kw.us_index(code)
        except KisError as e:
            print("  미국 지수를 받지 못했습니다:", e)
    moved = [dict(n=e["n"], c=e["c"], v=us.after_hours(e["s"], kw)) for e in events.upcoming(r, datetime.strptime(r["asof"] + " 15:30", "%Y-%m-%d %H:%M"))
             if e["w"] > 1 and e.get("s") and e["at"] <= now_().strftime("%Y-%m-%d %H:%M")]
    print("  미국:", us_, "실적 뒤:", [(e["n"], e["v"]) for e in moved], flush=True)
    nq = us_.get("나스닥")
    if nq and nq[0] >= r["asof"]:                      # 앱이 아침 주문 방식을 정하도록(나스닥이 크게 빠진 아침엔 스윙을 시가에)
        (export.SITE / "us.json").write_text(json.dumps(dict(d=r["asof"], us=nq[0], v=nq[1], at=now_().strftime("%Y-%m-%d %H:%M"))), encoding="utf-8")
    r["news"] = news.gather({s[0]: s[1] for s in r["stocks"]}, limit=60)
    S, late = {s[0]: s[1] for s in r["stocks"]}, mark("overnight")
    sold = [[x[0], S.get(x[0], x[0])] for x in late.get("rows", [])] if late.get("day") == r["asof"] else []
    if telegram.send(telegram.morning(r, us_, moved, sold, now_(), os.getenv("SITE_URL", ""), usmarket.line(usmarket.latest(), r["asof"]))):
        mark("morning", dict(day=today))
        mark("nobuy", dict(day=r["asof"], at=now_().strftime("%Y-%m-%d %H:%M"), **telegram.barred(r["news"].get("stocks") or [])))
        print("아침 알림을 보냈습니다.")


def holdings():
    """보유 종목 알림과 무료 사용자 관리 명령. 등록한 종목이 없으면 증권사에 묻지 않고 바로 끝납니다."""
    if not (os.getenv("TELEGRAM_TOKEN") and os.getenv("TELEGRAM_CHAT_ID")):
        return print("텔레그램 값이 없어 건너뜁니다.")
    me, b = os.environ["TELEGRAM_CHAT_ID"].strip(), hold.load()
    say = lambda t: telegram.send(t, chat=me)
    changed = []
    if access.ENABLED and access.load() is None:                                   # 처음 한 번: 관리자 링크를 보내고 자료 잠금을 켬
        say(access.welcome(access.start()))
        changed.append(1)

    def admin(text):
        r = access.command(text, say)
        if r:
            changed.append(1)
        return r
    hold.listen(b, say, admin if access.ENABLED else None,       # 잠금을 끈 동안에는 관리 명령도 쉼
                lambda m: hold.feedback(m, me, say))
    hold.save(b)
    if changed:
        access._out("members", "changed")
        print("사람 목록이 바뀌었습니다.")                       # 이름·코드는 기록에 남기지 않음
    if b.get("us"):
        from scanner import uspick
        hold.us_check(b, uspick.latest(uspick.FILES[0]), uspick.latest(uspick.FILES[2]), datetime.now(export.KST), say)
        hold.save(b)
    if not os.getenv("KIS_APP_KEY"):
        return print("한국투자증권 값이 없어 보유 종목 확인은 건너뜁니다.")
    now = now_()
    today = now.strftime("%Y-%m-%d")
    new = any(x.get("new") for x in b["items"].values())
    day = now.weekday() < 5 and today not in config.HOLIDAYS
    live = day and config.clock("09:01", today) <= now.strftime("%H:%M") <= "15:50"
    shut = day and now.strftime("%H:%M") >= "15:32" and any((x.get("c") or x.get("w")) and x.get("shut") != today for x in b["items"].values())      # 장이 끝난 뒤 하루 한 번: 종가로 확인하는 손절과, 다음 날 아침에 정리할 종목
    if b["items"] and (new or live or shut):
        hold.check(b, Kis().quotes, today, say, live, shut)
        hold.save(b)
    print("확인했습니다.")


def save_news(result, limit=None):
    n = news.gather({s[0]: s[1] for s in result["stocks"]}, limit=limit)
    (export.SITE / "news.json").write_text(json.dumps(n, ensure_ascii=False), encoding="utf-8")
    try:                                                  # 기사 요약·수혜주(API 키가 있을 때). 실패해도 소식과 추천에는 영향 없음
        dg = digest.run(n, result["stocks"], list(longterm.GROUPS))
        (export.SITE / "digest.json").write_text(json.dumps(dg, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    except Exception as e:
        print("  기사 요약을 건너뜁니다:", type(e).__name__)
    print(f"  시장 {len(n['market'])}건, 종목 {len(n['stocks'])}건" if n["ok"] else "  소식을 가져오지 못했습니다(후보 계산에는 영향 없음).")
    return n


def market_open(now=None) -> bool:
    now = now or datetime.now(export.KST)
    day = now.strftime("%Y-%m-%d")
    return now.weekday() < 5 and day not in config.HOLIDAYS and config.clock("09:00", day) <= now.strftime("%H:%M") <= "15:30"


def top_codes(r, reserve=True):
    n = len(r["detail"]) if reserve else r["cfg"]["pick"]
    return {c for k in r["picks"] for c in r["picks"][k][:n]}


class Live:
    """PC에서 앱을 열어 둔 동안의 실시간 갱신.

    키움 연결 시(정규장): 추천·예비 후보 현재가는 10초마다, 전 종목 재계산은 5분마다.
    소식: 화면이 물어볼 때 2분이 지났으면 새로 수집.
    """
    QUOTE_EVERY, RESCAN_EVERY, NEWS_EVERY = 10, 300, 120

    def __init__(self, result):
        self.r, self.quotes, self.quoted = result, {}, ""
        self.names = {x[0]: x[1] for x in result["stocks"]}
        self.news, self.news_at, self.lock = result.get("news"), time.time() if result.get("news") else 0.0, threading.Lock()
        self.error = ""
        if os.getenv("KIS_APP_KEY") or os.getenv("KIWOOM_APP_KEY"):
            threading.Thread(target=self._loop, args=(self._quote, self.QUOTE_EVERY), daemon=True).start()
            threading.Thread(target=self._loop, args=(self._rescan, self.RESCAN_EVERY), daemon=True).start()

    def _loop(self, job, every):
        while True:
            t = time.time()
            if market_open():
                try:
                    job()
                    self.error = ""
                except Exception as e:                      # 한 번 실패해도 계속 돌아야 함
                    self.error = "증권사 시세를 받지 못하고 있습니다."
                    print("실시간 갱신 오류:", type(e).__name__)
                    time.sleep(20)
            time.sleep(max(1, every - (time.time() - t)))

    def _quote(self):
        self.kw = getattr(self, "kw", None) or broker()
        q = self.kw.quotes(sorted(top_codes(self.r)))
        self.quotes = {c: [int(x.Close), round(x.Close / x.base - 1, 4)] for c, x in q.iterrows() if x.Close > 0 and x.base > 0}
        self.quoted = datetime.now(export.KST).strftime("%H:%M:%S")

    def _rescan(self):
        if (now := now_()).strftime("%H:%M") >= config.clock("09:10", now.strftime("%Y-%m-%d")):
            self.r = run(live=True)

    def snapshot(self) -> dict:
        with self.lock:
            if time.time() - self.news_at > self.NEWS_EVERY:
                new = news.gather(self.names)
                self.news_at = time.time()
                if new["ok"] or not self.news:
                    self.news = new
        v = json.loads((export.SITE / "version.json").read_text(encoding="utf-8"))["v"]
        return dict(v=v, quotes=self.quotes, quoted=self.quoted, news=self.news, error=self.error, live=bool(self.quotes) and market_open())


def watch(seconds=30):
    f = export.SITE / "data.json"
    if not f.exists():
        sys.exit("먼저 python scan.py 를 실행해 후보를 만들어 주세요.")
    r = json.loads(f.read_text(encoding="utf-8"))
    names, mine = {s[0]: s[1] for s in r["stocks"]}, top_codes(r, reserve=False)
    plan = {c: r["detail"][c]["swing"]["p"] for c in r["picks"]["swing"][:r["cfg"]["pick"]]}
    kw = broker()
    last, checked = news.gather(names), time.time()

    def say(text):
        print(text)
        telegram.send(html.escape(text))
    print(f"추천 {len(mine)}개의 소식을 5분마다 확인합니다." + (f" 스윙 {len(plan)}개는 손절·목표가도 봅니다." if kw else " 가격 알림은 증권사 연결이 필요합니다.") + " 멈추려면 Ctrl+C")
    while True:
        if kw and plan and market_open():
            q = kw.quotes(plan)
            for c, (_, stop, target) in list(plan.items()):
                if c not in q.index:
                    continue
                if q.Low[c] <= stop or q.High[c] >= target:
                    what = "손절가 도달" if q.Low[c] <= stop else "목표가 도달"
                    say(f"[{what}] {names[c]} 현재 {int(q.Close[c]):,}\n손절 {stop:,} / 목표 {target:,}")
                    del plan[c]
        if time.time() - checked >= 300:
            new, checked = news.gather(names), time.time()
            if new["ok"]:
                for x in news.alerts(last, new, mine):
                    label = "호재" if x["d"] > 0 else "큰 악재, 매수 보류" if x["s"] == 2 else "악재"
                    say(f"[{label}] {names[x['c']]}\n{x['t']}\n{x['u']}")
                last = new
        time.sleep(seconds)


def send_long(r):
    """장기 칸에서 그날 사고판 것이 있으면 한 번만 알립니다. 장기 추천방(TELEGRAM_LONG_ID)이 있으면 그곳으로만."""
    p, room = r.get("long"), telegram.channel_id(os.getenv("TELEGRAM_LONG_ID")) or None
    key = p and f"{p['day']} {sorted(p.get('bought', []))} {sorted(x[0] for x in p.get('out', []))} {sorted(n for n, _ in p.get('trim', []))}"
    if p and p.get("v") == 2 and p.get("new") and mark("long3_sent").get("key") != key and telegram.send(longterm.message(p, os.getenv("SITE_URL", "")), chat=room):
        mark("long3_sent", dict(day=p["day"], key=key))          # 같은 날이라도 사고팔 내용이 바뀌면 다시 알림
        print("장기 칸 알림 전송")
    soon = longterm.earn_soon(p, p["day"]) if p else []
    if soon and mark("long_earn").get("day") != p["day"] and telegram.send(longterm.earn_alert(soon), chat=room):
        mark("long_earn", dict(day=p["day"]))                    # 실적 발표 전날 밤 한 번
        print("장기 칸 실적 알림 전송")


SURGE_FROM = "2026-12-28"                             # 이날 저녁에 고른 급등 후보부터 알림


def send_surge(r, now=None):
    """저녁에 새로 고른 급등 후보를 한 번 알립니다. 그 뒤에 큰 악재가 나오면 그 종목만 다시 알리고, 살 시간(다음 거래일 9시)이 지나면 보내지 않습니다."""
    g, now = r.get("surge") or {}, now or now_()
    if not g.get("rows") or g["day"] != r["asof"] or g["day"] < SURGE_FROM or now.strftime("%Y-%m-%d %H:%M") >= g["buy"] + " " + config.clock("09:00", g["buy"]):
        return
    old, quiet = mark("surge_sent"), not 7 <= now.hour < 23                      # 계산이 늦어져 한밤중이면 소리 없이
    if old.get("day") == g["day"]:
        text, gone = telegram.late_news(r, old)
        if text and telegram.send(text, quiet=quiet):
            mark("surge_sent", old | dict(cut=old["cut"] + gone))
            print("급등 후보에 새로 나온 악재를 알렸습니다.")
    elif telegram.send(telegram.evening(r, os.getenv("SITE_URL", "")), quiet=quiet):
        codes, N = [x["c"] for x in g["rows"]], (r.get("news") or {}).get("stocks", [])
        mark("surge_sent", dict(day=g["day"], surge=codes, cut=[c for c in codes if telegram.bad(N, c, "surge")]))
        print("급등 후보 알림 전송")


def send_joins(r, now=None):
    """지수 편입 발표가 나온 저녁에 한 번. 살 시간(다음 거래일 9시)이 지나면 보내지 않습니다."""
    j, now = r.get("joins") or {}, now or now_()
    if not j.get("rows") or mark("joins_sent").get("told") == j["told"] or now.strftime("%Y-%m-%d %H:%M") >= j["buy"] + " " + config.clock("09:00", j["buy"]):
        return
    if telegram.send(telegram.joined(r, os.getenv("SITE_URL", "")), quiet=not 7 <= now.hour < 23):
        mark("joins_sent", dict(told=j["told"]))
        print("지수 편입 알림 전송")


BRIEF = data.CACHE / "brief" / "sent.json"            # 다른 표시와 따로 보관(장중 실행끼리만 주고받음)


def long_brief(now=None) -> bool:
    """장기 칸 종목이 정리선 아래로 내려가면 그날 한 번 바로 알리고, 장기 추천방에 장중 시황을 장 시작·10시 반·12시·1시 반·3시에 한 번씩 보냅니다."""
    room = telegram.channel_id(os.getenv("TELEGRAM_LONG_ID")) or None     # 장기 추천방이 없으면 정리선 알림만 내 톡방으로, 시황은 건너뜀
    if not os.getenv("TELEGRAM_TOKEN"):
        print("텔레그램 토큰이 없어 건너뜁니다.")
        return False
    now = now or now_()
    day = now.strftime("%Y-%m-%d")
    if now.weekday() > 4 or day in config.HOLIDAYS:
        print("장이 열리지 않는 날입니다.")
        return False
    r = json.loads((export.SITE / "data.json").read_text(encoding="utf-8"))
    if r.get("mode") != "live" or r["asof"] != day:
        print("오늘 장중 시세가 아니라 건너뜁니다.")
        return False
    sent = json.loads(BRIEF.read_text(encoding="utf-8")) if BRIEF.exists() else {}
    done = set(sent.get("alert", {}).get(day, []))
    r1 = {s_[0]: s_[4] for s_ in r.get("stocks", [])}
    for x, px, line, why in longterm.breaks(r):                       # 정리선 아래로 내려간 종목은 그날 한 번 바로 알림
        if x["c"] not in done and telegram.send(longterm.break_alert(x, px, line, why, r1.get(x["c"])), chat=room):
            done.add(x["c"])
            print("장기 칸 정리선 알림:", x["c"])
    sent["alert"] = {day: sorted(done)}
    ok = False
    when = longterm.slot(now)
    key = f"{day} {when[0]}" if when else ""
    if not room:
        print("장기 추천방이 없어 시황은 건너뜁니다.")
    elif not when:
        print("시황 보낼 때가 아닙니다.")
    elif sent.get("last") == key:
        print("이 시각 시황은 이미 보냈습니다.")
    elif telegram.send(longterm.brief(r, when, now), chat=room):
        sent["last"], ok = key, True
        print(f"장기 시황({when[1]}) 전송")
    BRIEF.parent.mkdir(parents=True, exist_ok=True)
    BRIEF.write_text(json.dumps(sent), encoding="utf-8")
    return ok


def send_daily():
    """가장 최근 거래일의 목록을 한 번만 보냅니다. 시세가 자정 무렵 올라와도 빠지지 않게 다음 날 오후 4시 전까지는 전날 목록을 보냅니다."""
    if telegram.welcome():
        return
    r = json.loads((export.SITE / "data.json").read_text(encoding="utf-8"))
    due = telegram.due_day(datetime.now(export.KST))
    if (export.SITE / "news.json").exists():
        r["news"] = json.loads((export.SITE / "news.json").read_text(encoding="utf-8"))
    if r["asof"] < due:
        print(f"최신 데이터가 {r['asof']} 이라 보내지 않습니다(휴장일이거나 아직 올라오지 않음).")
    elif mark("daily").get("day") == r["asof"]:
        pins = mark("close")
        text, gone = telegram.late_news(r, pins) if pins.get("day") == r["asof"] else ("", [])
        if text and telegram.send(text):
            mark("close", pins | dict(cut=pins.get("cut", []) + gone))
        print("이 목록은 이미 보냈습니다." + (" 새 악재만 알렸습니다." if text else ""))
    elif telegram.send(telegram.message(r, os.getenv("SITE_URL", ""))):
        mark("daily", dict(day=r["asof"]))
        print("텔레그램 전송 완료")
    else:
        print("텔레그램 설정이 없어 전송을 건너뜁니다.")
    send_surge(r)
    send_joins(r)
    send_long(r)


def serve(result, port=8080):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1)); ip = s.getsockname()[0]
        except OSError:
            ip = "127.0.0.1"
    live = Live(json.loads((export.SITE / "data.json").read_text(encoding="utf-8")) | {"news": result.get("news")})

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] != "/api/live":
                return super().do_GET()
            body = json.dumps(live.snapshot(), ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a): pass

    h = functools.partial(Handler, directory=str(export.SITE))
    print(f"\n휴대폰에서 열기(같은 와이파이): http://{ip}:{port}\n이 PC에서 열기: http://localhost:{port}\n끄려면 Ctrl+C")
    http.server.ThreadingHTTPServer(("0.0.0.0", port), h).serve_forever()


def main():
    load_env()
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("serve", "live", "watch", "telegram", "send", "check", "intraday", "overnight", "closing", "morning", "holdings", "telegram-setup", "telegram-channel", "long-brief"):
        a.add_argument("--" + x, action="store_true")
    a = a.parse_args()
    try:
        if a.long_brief:
            long_brief()
            return
        if a.telegram_channel:
            telegram.find_channel(float(os.getenv("TELEGRAM_WAIT") or 0))
            return
        if a.telegram_setup:
            found = telegram.find_chat()
            print("\n".join(f"TELEGRAM_CHAT_ID={i}   ({n})" for i, n in found) or "봇에게 아무 메시지나 보낸 뒤 다시 실행해 주세요.")
            return
        if a.watch:
            return watch()
        if a.check:
            return check()
        if a.morning:
            return morning()
        if a.holdings:
            return holdings()
        if a.intraday or a.overnight or a.closing:
            ok = intraday() if a.intraday else overnight() if a.overnight else closing()
            if os.getenv("GITHUB_OUTPUT"):
                with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                    f.write(f"updated={'true' if ok else 'false'}\n")
            return
        if a.send:
            return send_daily()
        r = run(a.live)
        if a.telegram:
            kinds = ["overnight", "lead", "swing"] if a.live else list(export.KINDS)
            ok = telegram.send(telegram.message(r, os.getenv("SITE_URL", ""), kinds))
            print("텔레그램 전송 완료" if ok else "텔레그램 설정이 없어 전송을 건너뜁니다.")
        if a.serve:
            serve(r)
    except KeyboardInterrupt:
        print("\n종료했습니다.")
    except Closed as e:
        print(e)
    except (data.DataError, RuntimeError) as e:
        sys.exit(f"오류: {e}")


if __name__ == "__main__":
    main()
