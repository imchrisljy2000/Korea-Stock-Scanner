"""장 시작 전 예상 체결가 기록(연구용, 화면과 알림에는 쓰지 않음). 8시 30분에는 어제 오버나잇 가운데 프리마켓에서 오른 종목을 알립니다(scanner/dawn.py).

과거 자료에서 '시장보다 하루 평균 움직임의 0.2배 넘게 낮게 시작한' 스윙 후보는 승률 78~80%였습니다. 하지만 9시에 시가를 보고 사면 이미 올라 있어
이득이 사라집니다. 동시호가(8:30~9:00)의 예상 체결가로 미리 고르면 시가에 살 수 있으므로, 예상이 실제 시가와 얼마나 맞는지부터 모읍니다.
flows 브랜치의 pre/ 에 날마다 두 파일: 전 종목 예상 등락률(csv.gz)과 후보의 계산(json).

장 마감 직전 기록(2026-12-28부터): 사려는 잔량과 팔려는 잔량이 한쪽으로 쏠린 종목이 다음 날 아침 어떻게 시작하는지 보려고, 오버나잇을 고르기 직전(14:44)부터
마감 동시호가(15:20~15:30)까지 여섯 번 전 종목의 값과 잔량을 적습니다. 지난 기록은 증권사가 주지 않아 쌓아야만 쓸 수 있습니다. 잠근 채로 post/ 에.

  python -m scanner.preopen <flows 폴더> <data 폴더>           장 시작 전
  python -m scanner.preopen close <flows 폴더> <data 폴더>     장 마감 직전
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, dawn, telegram
from .flows import push
from .kis import Kis, KisError, KisSilent
from .shadow import KST

TIMES = ("08:50", "08:55", "08:58")
CLOSE = ("14:44", "15:06", "15:19", "15:23", "15:27", "15:29")
LINE = -.2                                                  # 시장보다 이만큼(하루 평균 움직임의 배수) 넘게 낮으면 고름


def judge(D: dict, snaps: dict[str, pd.Series]) -> dict:
    """스윙·주도 후보가 시장보다 얼마나 낮게 시작할 것 같은지. snaps: {시각: 종목별 예상 등락률(비율)}"""
    S = {s[0]: s for s in D["stocks"]}
    mid = {t: float(s.median()) for t, s in snaps.items() if s.notna().sum() > 300}
    rows, pick = [], {}
    for k in ("swing", "lead"):
        for rank, c in enumerate(D["picks"].get(k) or [], 1):
            if c in S and S[c][7]:
                a = min(max(S[c][7], .015), .12)
                rows.append(dict(k=k, r=rank, c=c, px=S[c][3], atr=round(a, 4), rel={t: round((float(snaps[t].get(c, np.nan)) - m) / a, 3) for t, m in mid.items() if np.isfinite(snaps[t].get(c, np.nan))}))
    for t in mid:
        pick[t] = [x["c"] for x in sorted((x for x in rows if x["k"] == "swing" and x["rel"].get(t, 9) <= LINE), key=lambda x: x["rel"][t])[:2]]
    return dict(asof=D["asof"], mid={t: round(m, 5) for t, m in mid.items()}, n={t: int(s.notna().sum()) for t, s in snaps.items()}, rows=rows, pick=pick)


def run(fb: Path, site: Path, times=TIMES) -> bool:
    now = datetime.now(KST)
    today = now.strftime("%Y-%m-%d")
    slow = config.late(today)                               # 늦게 여는 날은 그만큼 늦춰 받음
    times = [config.clock(t, today) for t in times]
    if now.weekday() > 4 or today in config.HOLIDAYS or now.strftime("%H:%M") > times[-1]:
        print("오늘은 받을 때가 아닙니다.")
        return False
    out = fb / "pre" / f"{today.replace('-', '')}.json"
    if out.exists():
        print("오늘 것은 이미 받았습니다.")
        return False
    D, kw = json.loads((site / "data.json").read_text(encoding="utf-8")), Kis()
    kw.hello()                                              # 닿지 않는 컴퓨터면 바로 끝내고 새 컴퓨터에서 다시
    codes, snaps, book = [s[0] for s in D["stocks"]], {}, {}
    mine = [] if slow else dawn.picks(D, today)             # 오늘 아침에 팔 오버나잇
    told = dawn.read(fb / dawn.FILE).get(today)             # 새 컴퓨터에서 다시 하는 것이면 이미 알린 것을 또 보내지 않음
    for t in (*(() if slow else ((dawn.CHECK, dawn.AFTER) if mine else ()) + ("08:49",)), *times):    # 늦게 여는 날은 넥스트레이드 아침장이 없음
        wait = (datetime.now(KST).replace(hour=int(t[:2]), minute=int(t[3:]), second=0) - datetime.now(KST)).total_seconds()
        if wait < -60 and t != dawn.AFTER and not (t == dawn.CHECK and datetime.now(KST).strftime("%H:%M") <= dawn.LAST):
            continue
        if wait > 0:
            print(f"{t}까지 {wait / 60:.0f}분 기다립니다.", flush=True)
            time.sleep(wait + (12 if t in (dawn.CHECK, dawn.AFTER) else 0))
        if t == dawn.CHECK:
            if not told:
                try:
                    told = dict(at=datetime.now(KST).strftime("%H:%M"), rows=dawn.look(kw, mine, today))
                except KisSilent:
                    raise                                   # 새 컴퓨터에서 다시
                except KisError as e:
                    print("프리마켓 값을 받지 못해 오늘은 확인하지 않음(모두 시가에 팔기):", type(e).__name__, flush=True)
                    continue
                go = [x for x in told["rows"] if x["go"]]
                if go and not telegram.send(telegram.dawn_note(told["rows"], today)):
                    for x in go:                            # 알리지 못했으면 시가에 판 것으로 채점
                        x.update(go=0, no="알림 안 됨")
                print("프리마켓에서 오른 오버나잇", len(go), "/", len(mine), "적음", "됨" if dawn.save(fb, today, told["at"], told["rows"]) else "실패", flush=True)
            continue
        if t == dawn.AFTER:
            if told and not any(x.get("s") for x in told["rows"]):
                dawn.later(kw, told["rows"], today)
                dawn.save(fb, today, told["at"], told["rows"])
            continue
        if t == "08:49":                                    # 넥스트레이드 아침장(8:00~8:50)이 끝나기 직전의 가격과 거래량
            try:
                n = kw.quotes(codes, market="NX")
                n = n[n.Volume > 0]
                book |= {"nx": n.Close / n.base - 1, "nxv": n.Volume}
                print(f"{t} 넥스트레이드 {len(n)}종목", flush=True)
            except Exception as e:
                print("넥스트레이드 가격을 받지 못함:", type(e).__name__, flush=True)
            continue
        q = kw.expected(codes)
        snaps[t] = q.chg
        book |= {f"{k}{t[3:]}": q[k] for k in ("vol", "ask", "bid") if k in q}      # 예상 수량과 총 매도·매수 잔량
        print(f"{t} 예상 체결가 {int(q.chg.notna().sum())}종목, 가운데 {q.chg.median():+.2%}, 끝난 때 {datetime.now(KST):%H:%M:%S}", flush=True)
    r = judge(D, snaps)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(snaps).round(5).rename_axis("c").to_csv(out.with_suffix(".csv.gz"))
    if book:
        import gzip
        from .extra import seal
        out.with_name(out.stem + "_book.box").write_bytes(seal(gzip.compress(pd.DataFrame(book).rename_axis("c").to_csv(float_format="%.6g").encode())))
    ok = push(fb, f"예상 체결가 {today}")
    print("고를 뻔한 종목 수", {t: len(x) for t, x in r["pick"].items()}, "올림", "됨" if ok else "실패")
    return ok


def closing(fb: Path, site: Path, times=CLOSE) -> bool:
    """장 마감 직전 여러 시각의 전 종목 값과 잔량. 늦게 켜졌으면 남은 시각만 받습니다."""
    import gzip
    from .extra import seal
    now = datetime.now(KST)
    today = now.strftime("%Y-%m-%d")
    if now.weekday() > 4 or today in config.HOLIDAYS or now.strftime("%H:%M") > times[-1]:
        print("오늘은 받을 때가 아닙니다.")
        return False
    out = fb / "post" / f"{today.replace('-', '')}.box"
    if out.exists():
        print("오늘 것은 이미 받았습니다.")
        return False
    codes, kw, got = [s[0] for s in json.loads((site / "data.json").read_text(encoding="utf-8"))["stocks"]], Kis(), {}
    kw.hello()                                              # 닿지 않는 컴퓨터면 바로 끝내고 새 컴퓨터에서 다시
    for t in times:
        now = datetime.now(KST)
        wait = (now.replace(hour=int(t[:2]), minute=int(t[3:]), second=0, microsecond=0) - now).total_seconds()
        if wait < -45:
            continue
        if wait > 0:
            print(f"{t}까지 {wait / 60:.0f}분 기다립니다.", flush=True)
            time.sleep(wait)
        try:
            q = kw.book(codes)
        except Exception as e:
            print(f"{t} 받지 못함:", type(e).__name__, flush=True)
            continue
        got |= {f"{k}_{t.replace(':', '')}": q[k] for k in q}
        print(f"{t} {int((q['at'] + q['bt'] > 0).sum())}종목 잔량, 예상 체결 {int(q.xr.notna().sum())}종목, 끝난 때 {datetime.now(KST):%H:%M:%S}", flush=True)
    if not got:
        raise RuntimeError("하나도 받지 못했습니다")
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(seal(gzip.compress(pd.DataFrame(got).rename_axis("c").to_csv(float_format="%.6g").encode())))
    ok = push(fb, f"마감 직전 잔량 {today}")
    print("올림", "됨" if ok else "실패")
    return ok


def probe() -> None:
    """예상 체결가 항목이 오는지만 확인."""
    from .kis import QUOTE
    x = Kis().get(QUOTE + "intstock-multprice", dict(FID_COND_MRKT_DIV_CODE_1="J", FID_INPUT_ISCD_1="005930")).get("output")
    x = x[0] if isinstance(x, list) else x
    print({k: v for k, v in x.items() if "antc" in k or "rsqn" in k or k in ("inter_shrn_iscd", "inter2_prpr", "inter2_askp", "inter2_bidp", "inter2_sdpr", "acml_vol", "hour_cls_code")})


if __name__ == "__main__":
    try:
        probe() if len(sys.argv) < 3 else closing(Path(sys.argv[2]), Path(sys.argv[3])) if sys.argv[1] == "close" else run(Path(sys.argv[1]), Path(sys.argv[2]))
    except RuntimeError as e:
        sys.exit(f"오류: {e}")
