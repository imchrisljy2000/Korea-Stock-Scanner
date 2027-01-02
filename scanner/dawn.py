"""오버나잇을 사고파는 때(config.TIMING_FROM 추천부터). 고르는 법은 그대로입니다(scanner/night.py).

사는 때: 오후 3시 5분쯤(BUY). 2026년 1~11월 추천 298건에서 마감 동시호가보다 회당 0.10%p 쌌습니다(호가 반 칸을 손해 본 값, 90% 범위 +0.03~+0.18).
파는 때: 다음 거래일 시가. 다만 아침 8시 30분에 넥스트레이드 프리마켓에서 전날 종가보다 UP 넘게 오른 값에 거래되는 종목만 그때 팔라고 알립니다.
  그런 70건은 시가에 파는 것보다 평균 0.33%p 나았지만, 크게 덕 본 3건을 빼면 0.09%p였습니다. 그래서 날마다 적어 2027-06-30에 계속 쓸지 정합니다.
  확신이 높은 순으로 가르는 것은 효과가 없었고(상위 20%에서 0.00%p), 오르지 않은 종목은 시가에 파는 것과 차이가 없었습니다.

날마다 적는 곳: flows 브랜치의 shadow/dawn.json {파는 날: {at, rows: [{c, n, px 산 날 종가, p 8시 30분 값, up 오른 비율, go 팔라고 알렸는지, s 그 뒤 첫 거래 값, st 그 시각}]}}
예전 방식(종가에 사서 시가에 팔기)도 기록의 o에 함께 채점해 둡니다(record.score). 화면에는 나가지 않습니다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config, surge
from .data import CACHE
from .kis import QUOTE, Kis, KisError, KisSilent, num

BUY, CHECK, AFTER, LAST = "15:05", "08:30", "08:40", "08:36"      # 사는 때, 8시 30분 확인, 그 뒤의 첫 거래를 적는 때, 늦게 켜졌을 때 확인해도 되는 마지막 때
UP = .01                                                            # 전날 종가보다 이만큼 넘게 오른 값에 거래되면 알림
FILE = "shadow/dawn.json"
WAIT = 3                                                            # 3시 5분 값이나 아침 기록을 받지 못한 날, 채점을 미루고 다시 받아 보는 거래일 수


def early(day: str) -> bool:
    """그날 아침 8시 30분에 확인하는지. 늦게 여는 날은 넥스트레이드 아침장이 없음."""
    return not config.late(day)


def bars(kis: Kis, code: str, day: str, at: str, market: str = "J") -> list[tuple]:
    """at(HHMMSS)까지의 1분봉 [(시각 "1505", 시, 종, 거래량)], 오래된 것부터, 거래가 있던 1분만. market: J 한국거래소, NX 넥스트레이드."""
    d = day.replace("-", "")
    r = kis.get(QUOTE + "inquire-time-dailychartprice", dict(
        FID_COND_MRKT_DIV_CODE=market, FID_INPUT_ISCD=code, FID_INPUT_HOUR_1=at, FID_INPUT_DATE_1=d, FID_PW_DATA_INCU_YN="N", FID_FAKE_TICK_INCU_YN="")).get("output2") or []
    return sorted((x["stck_cntg_hour"][:4], num(x["stck_oprc"]), num(x["stck_prpr"]), num(x["cntg_vol"])) for x in r
                  if x.get("stck_bsop_date") == d and x.get("stck_cntg_hour", "9") <= at and num(x.get("cntg_vol")) > 0 and num(x.get("stck_prpr")) > 0)


def picks(D: dict, today: str) -> list[dict]:
    """오늘 아침에 팔 오버나잇: 앱 자료(data.json)의 실전 기록에서."""
    return [dict(c=x["c"], n=x["n"], px=x["px"]) for x in (D.get("record") or {}).get("rows", []) if x["k"] == "overnight" and x.get("nt") and x["st"] == "대기" and surge.next_open(x["d"]) == today]


def look(kis: Kis, rows: list[dict], day: str) -> list[dict]:
    """8시 30분의 프리마켓 값. 앞 10분 안에 거래가 있던 종목만 봄. go: 지금 팔라고 알릴 종목."""
    q, out = kis.quotes([x["c"] for x in rows], market="NX"), []
    for x in rows:
        z = q.loc[x["c"]] if x["c"] in q.index else None
        base = float(z.base) if z is not None and z.base > 0 else float(x["px"])      # 권리락 등으로 기준 값이 바뀐 날은 바뀐 값에 견줌
        try:
            b = bars(kis, x["c"], day, CHECK.replace(":", "") + "00", "NX")
        except KisSilent:
            raise
        except KisError:
            b = []
        near = [y for y in b if "0821" <= y[0] <= "0830"]
        p = near[-1][2] if near else float(z.Close) if not b and z is not None and z.Volume > 0 and z.Close > 0 else 0      # 분봉을 못 받으면 현재가로
        up = p / base - 1 if p else None
        out.append(x | dict(p=int(p) or None, up=None if up is None else round(up, 4), go=int(up is not None and up >= UP - 1e-9), f=round(base / x["px"], 6)) | ({} if b or not p else dict(v=int(z.Volume))))      # v: 분봉 대신 현재가를 쓴 종목의 그때까지 거래량
    return out


def later(kis: Kis, rows: list[dict], day: str) -> None:
    """알린 뒤(8시 31분부터) 처음 거래된 값. 이 값에 판 것으로 채점합니다. 거래가 없었으면 시가에 판 것.
    그날 분봉을 아직 주지 않으면 8시 40분의 현재가로(그사이 거래량이 늘었을 때만)."""
    bare, q = [x["c"] for x in rows if "v" in x], None
    for x in rows:
        if not x.get("p"):
            continue
        try:
            b = bars(kis, x["c"], day, AFTER.replace(":", "") + "00", "NX")
            if not b and x["c"] in bare:
                q = kis.quotes(bare, market="NX") if q is None else q
        except KisError:
            b = []
        if y := next((y for y in b if y[0] > "0830"), None):
            x.update(s=int(y[1]), st=f"{y[0][:2]}:{y[0][2:]}")
        elif not b and q is not None and x["c"] in q.index and q.Volume[x["c"]] > x.get("v", np.inf) and q.Close[x["c"]] > 0:
            x.update(s=int(q.Close[x["c"]]), st=AFTER)


def read(f: Path) -> dict:
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save(fb: Path, day: str, at: str, rows: list[dict]) -> bool:
    from .flows import push
    f = fb / FILE
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(read(f) | {day: dict(at=at, rows=rows)}, ensure_ascii=False), encoding="utf-8")
    return push(fb, f"오버나잇 8시 30분 값 {day}")


def fill(rec: dict, kis: Kis | None, today: str, pull=None) -> int:
    """기록에 3시 5분 값(b5)과 아침에 어떻게 팔았는지(d8 1이면 8시 30분에 알린 것, e8 [판 값, 시각])를 채움. 받지 못한 것은 비워 두고 다음 계산에서 다시."""
    from .shadow import pull as get
    new, n = [x for x in rec["rows"] if x["k"] == "overnight" and x.get("nt") and x["st"] in ("대기", "보유")], 0
    for x in new:
        if kis and not x.get("b5"):
            try:
                b = bars(kis, x["c"], x["d"], BUY.replace(":", "") + "00")
            except KisError as e:
                print("  3시 5분 값을 받지 못했습니다:", e)
                continue
            if b and abs(b[-1][2] / x["px"] - 1) < .31:
                x["b5"], n = int(b[-1][2]), n + 1
    left = [x for x in new if x.get("d8") is None and (not early(surge.next_open(x["d"])) or surge.next_open(x["d"]) <= today)]
    if left:
        f = CACHE / "dawn.json"
        ok = any(early(surge.next_open(x["d"])) for x in left) and (pull or get)(FILE, f)      # 파일이 아직 없으면 False
        got = read(f) if ok else {}
        for x in left:
            d = surge.next_open(x["d"])
            y = next((y for y in got.get(d, {}).get("rows", []) if y["c"] == x["c"]), None)
            if y is None and early(d) and not ok:
                continue                                    # 아침 기록을 받지 못함: 다음 계산에서 다시
            x["d8"] = int(bool(y and y["go"] and y.get("s")))
            if x["d8"]:
                x["e8"] = [int(round(y["s"] / y.get("f", 1))), y["st"]]
    return n
