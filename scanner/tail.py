"""마감 무렵 1분봉 모으기(연구용, 화면과 알림에는 쓰지 않음).

오버나잇은 14:47의 값으로 고르는데, 지난 성적은 종가로 고른 것으로 쟀습니다. 그래서 두 가지를 확인하려고 모읍니다.
- 14:47에 골랐을 종목과 종가로 골랐을 종목이 얼마나 다르고, 성적이 얼마나 다른지.
- 14:37, 14:42, 14:47 세 번 모두 상위였던 종목이 갑자기 올라온 종목보다 나은지(숨은 방식 '북극성').
종가로 장중 순위를 되살리지 않고, 그 시각까지의 값과 거래대금만 씁니다. 증권사는 지난 1년 치만 주므로 오래된 날부터 받고, 그 뒤로는 저녁마다 그날 것을 더합니다.

살 수 있는 종목(거래대금 기준은 60%까지 넓힘)마다 13:31~15:30의 1분봉을 받습니다. 그날 고가나 저가가 14:36 뒤에 나온 종목은 그 전의 고가·저가를 알아야 하므로 아침 것까지 봅니다.
tail 브랜치에 날마다 한 파일(잠근 채로): c·h·l·v [종목 × 120분], am 정해 둔 시각까지의 거래대금, mh·ml 13:30까지의 고가·저가(보지 않았으면 0).

  python -m scanner.tail <tail 폴더>          모으기
  python -m scanner.tail probe                얼마나 옛날까지 주는지와 모양만 확인
"""
from __future__ import annotations

import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config, data
from .extra import I, seal, unseal
from .flows import KST, push, quiet
from .kis import QUOTE, Kis, KisError

BRANCH = "tail"
FIRST, LAST = 13 * 60 + 31, 15 * 60 + 30                    # 담는 1분봉(시각은 그 1분이 시작한 때)
MARK = [14 * 60 + x for x in (35, 36, 37, 40, 41, 42, 45, 46, 47)] + [15 * 60 + 19, 15 * 60 + 20, LAST]      # 거래대금을 남기는 시각
ODD = {"2025-11-13", "2026-11-19"}                          # 수능일: 여닫는 시각이 달라 뺌
NAMES = ("c", "h", "l", "v")
minute = lambda s: int(s[:2]) * 60 + int(s[2:4])
clock = lambda t: f"{t // 60:02d}{t % 60:02d}00"


def page(kis: Kis, code: str, day: str, at: str) -> list[dict]:
    """at부터 거꾸로 1분봉 최대 120개(그날 것만)."""
    r = kis.get(QUOTE + "inquire-time-dailychartprice", dict(
        FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=code, FID_INPUT_HOUR_1=at, FID_INPUT_DATE_1=day,
        FID_PW_DATA_INCU_YN="N", FID_FAKE_TICK_INCU_YN="")).get("output2") or []
    return [x for x in r if x.get("stck_bsop_date") == day and "090000" <= x.get("stck_cntg_hour", "") <= "153000" and I(x.get("stck_prpr")) > 0]


def one(kis: Kis, code: str, day: str, high: float, low: float, close: float) -> dict | None:
    """한 종목 하루. high·low·close: 그날 일봉(수정주가일 수 있어 종가끼리 맞춰 봄). 없는 1분은 0."""
    got = {minute(x["stck_cntg_hour"]): x for x in page(kis, code, day, "153000")}
    if not got:
        return None
    out = {k: np.zeros(LAST - FIRST + 1, np.int32) for k in NAMES}
    for t, x in got.items():
        if t >= FIRST:
            for k, f in zip(NAMES, ("stck_prpr", "stck_hgpr", "stck_lwpr", "cntg_vol")):
                out[k][t - FIRST] = I(x[f])
    seen = sorted(got)
    am = lambda t: max((I(got[s].get("acml_tr_pbmn")) for s in seen if s <= t), default=0)
    out["am"] = np.array([am(t) for t in MARK], np.int64)
    out["mh"] = out["ml"] = 0
    k, edge = close / I(got[seen[-1]]["stck_prpr"]), MARK[0]
    late, early = [x for t, x in got.items() if t > edge], [x for t, x in got.items() if t <= edge]
    top, low_ = (lambda L: max((I(x["stck_hgpr"]) for x in L), default=0)), (lambda L: min((I(x["stck_lwpr"]) for x in L), default=10 ** 9))
    need = top(late) > top(early) and top(late) * k >= high * .9995 or low_(late) < low_(early) and low_(late) * k <= low * 1.0005
    am_lost = out["am"][0] == 0                             # 14:35까지 한 번도 거래가 없었거나 1분봉이 120개를 넘어 잘린 종목
    if need or am_lost:
        at, more = seen[0] - 1, []
        for _ in range(4):
            r = page(kis, code, day, clock(at)) if at >= 540 else []
            if not r:
                break
            more += r
            at = min(minute(x["stck_cntg_hour"]) for x in r) - 1
        if more:
            out["mh"], out["ml"] = top(more), low_(more)
            if am_lost:
                out["am"] = np.maximum(out["am"], max(I(x.get("acml_tr_pbmn")) for x in more))
    return out


def pack(day: str, codes: list[str], rows: list[dict]) -> bytes:
    """값은 앞 1분과의 차이로 바꿔 작게 담습니다."""
    c = np.stack([r["c"] for r in rows])
    f = c.copy()
    for t in range(1, f.shape[1]):                          # 거래가 없던 1분은 앞 값
        f[:, t] = np.where(f[:, t] > 0, f[:, t], f[:, t - 1])
    z = dict(codes=np.array(codes, "S6"), c0=f[:, 0], dc=np.diff(f, axis=1), v=np.stack([r["v"] for r in rows]),
             up=np.where(c > 0, np.stack([r["h"] for r in rows]) - c, 0), dn=np.where(c > 0, c - np.stack([r["l"] for r in rows]), 0),
             am=np.stack([r["am"] for r in rows]), mh=np.array([r["mh"] for r in rows], np.int32), ml=np.array([r["ml"] for r in rows], np.int32))
    b = io.BytesIO()
    np.savez_compressed(b, **z)
    return b.getvalue()


def unpack(blob: bytes) -> dict:
    """pack의 반대. c·h·l [종목 × 120분](거래가 없던 1분은 앞 값), v, am, mh, ml, codes"""
    z = np.load(io.BytesIO(blob))
    c = np.cumsum(np.concatenate([z["c0"][:, None], z["dc"]], axis=1), axis=1)
    return dict(codes=[x.decode() for x in z["codes"]], c=c, h=c + z["up"], l=c - z["dn"], v=z["v"], am=z["am"], mh=z["mh"], ml=z["ml"])


def who(m: data.Market):
    """날마다 받을 종목: 살 수 있는 종목의 조건에서 거래대금만 60%로 넓힘."""
    from .strategies import exclusions, features
    f = features(m)
    ex = exclusions(m, f)
    ex["거래대금 부족"] = f["amt20"] < config.MIN_AMOUNT20 * .6
    return ~sum(v.fillna(True).astype(int) for v in ex.values()).astype(bool)


def run(fb: Path, budget: float = 5.2 * 3600, since: str = "2025-12-01") -> bool:
    """받지 못한 날을 채웁니다. 다 받았으면 True."""
    t0 = time.time()
    if quiet(datetime.now(KST)):
        print("장중에는 받지 않습니다.")
        return True
    m = data.load(1000)
    ok, H, L, C = who(m), m.px["High"], m.px["Low"], m.px["Close"]
    have = {p.stem for p in (fb / "tail").glob("*.box")}
    skip = set((fb / "none.txt").read_text().split()) if (fb / "none.txt").exists() else set()      # 증권사가 주지 않는 옛날
    days = [str(d)[:10] for d in m.dates if since <= str(d)[:10] and str(d)[:10] not in ODD]
    todo = [d for d in days if d.replace("-", "") not in have | skip]
    todo = todo[-1:] + todo[:-1]                            # 가장 새로운 날 먼저, 그다음은 오래된 날부터(오래된 날은 하루씩 사라짐)
    print(f"받을 날 {len(todo)}일, 가지고 있는 날 {len(have)}일", flush=True)
    if not todo:
        return True
    kis = Kis()
    kis.hello()                                             # 닿지 않는 컴퓨터면 바로 끝내고 새 컴퓨터에서 다시
    kis.delay = kis.base = .08
    (fb / "tail").mkdir(parents=True, exist_ok=True)
    for n, d in enumerate(todo):
        if quiet(datetime.now(KST)) or time.time() - t0 > budget:
            return False
        codes, day, errs = list(ok.columns[ok.loc[d]]), d.replace("-", ""), {}

        def job(c):
            try:
                return one(kis, c, day, H.at[d, c], L.at[d, c], C.at[d, c])
            except KisError as e:
                q = str(e)[:60]
                errs[q] = errs.get(q, 0) + 1
                return False
        with ThreadPoolExecutor(32) as ex:
            got = list(ex.map(job, codes))
        full = [(c, x) for c, x in zip(codes, got) if x]
        bad = sum(x is False for x in got)
        if bad > .03 * len(codes):                          # 많이 실패한 날은 저장하지 않고 다음에
            print(f"{d}: {bad}/{len(codes)} 실패", list(errs.items())[:2], flush=True)
            if kis.dead:
                raise KisError("증권사에 닿지 않습니다.")
            continue
        if len(full) < .3 * len(codes):                     # 옛날이라 주지 않음
            skip.add(day)
            (fb / "none.txt").write_text("\n".join(sorted(skip)) + "\n")
            print(f"{d}: 자료 없음({len(full)}/{len(codes)})", flush=True)
            continue
        blob = seal(pack(day, [c for c, _ in full], [x for _, x in full]))
        (fb / "tail" / f"{day}.box").write_bytes(blob)
        up = push(fb, f"마감 무렵 1분봉 {d}", BRANCH) if n % 4 == 0 or n == len(todo) - 1 else "-"
        print(f"{d}: {len(full)}/{len(codes)}종목, 아침까지 본 것 {sum(x['mh'] > 0 for _, x in full)}, {len(blob) / 1e3:.0f}KB, 간격 {kis.delay:.2f}초, {int(time.time() - t0)}초, 올림 {up}", flush=True)
    push(fb, "마감 무렵 1분봉", BRANCH)
    return True


def probe() -> None:
    """값은 적지 않고 모양만."""
    kis = Kis()
    kis.hello()
    for d in ("20261230", "20261119", "20260105", "20260102", "20251230", "20251222", "20251216", "20251201", "20251103", "20250901", "20250602", "20250102"):
        for c in ("005930", "042510"):
            r = page(kis, c, d, "153000")
            t = sorted(x["stck_cntg_hour"] for x in r)
            print(d, c, len(r), t[:2], t[-3:], sorted(r[0]) if d == "20261230" and c == "005930" and r else "", flush=True)
    t = time.time()
    with ThreadPoolExecutor(32) as ex:
        kis.delay = .08
        n = sum(len(x) > 0 for x in ex.map(lambda c: page(kis, c, "20261230", "133000"), ["005930", "000660", "042510", "035420"] * 50))
    print(f"200번 {time.time() - t:.0f}초, 받은 것 {n}, 간격 {kis.delay:.2f}초")


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe()
    elif not run(Path(sys.argv[1])) and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as o:
            o.write("more=1\n")
