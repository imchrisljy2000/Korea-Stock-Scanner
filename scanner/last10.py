"""마지막 10분 순위(이름은 scanner/names.py의 last10): 오버나잇을 고르기 직전 10분 동안 순위를 지킨 종목이 갑자기 올라온 종목보다 나은지 보는 숨은 기록. 추천은 바꾸지 않습니다.

저녁에 그날의 1분봉(scanner/tail.py)으로 14:37, 14:42, 14:47에 보였을 값을 되살려, 추천과 같은 모델로 세 번 순위를 냅니다.
그 시각까지의 값·고가·저가·거래대금만 쓰고 종가로 되살리지 않습니다. 1분봉이 없는 종목(살 수 없는 작은 종목)만 하루치 값으로 두는데, 시장 전체의 비율을 셀 때에만 쓰입니다.

자리를 바꾸는 규칙(결과를 보기 전에 정함): 14:47의 1·2·3위가 모두 확신 기준을 넘고, 2위가 14:37이나 14:42에 한 번이라도 5위 밖이었고,
3위는 세 번 모두 3위 안이면 2위 대신 3위를 고릅니다. 그 밖의 날은 지금 방식과 같습니다.

  python -m scanner.last10 <tail 폴더> <flows 폴더>
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import cells, config, data, finance, lead, model, night, pace, shadow, tail
from .strategies import allowed, features, universe

TIMES = ("14:37", "14:42", "14:47")
TOP = 10                                                    # 시각마다 남기는 순위


def quotes(m: data.Market, z: dict, day: str, hm: str, part: float) -> pd.DataFrame:
    """그 시각(hm)에 증권사가 주었을 값. m: 그날까지의 확정 시세, z: tail.unpack()의 결과."""
    px = {k: m.px[k].loc[day] for k in ("Open", "High", "Low", "Close", "Volume", "Amount")}
    q = pd.DataFrame(px).astype(float)
    q["base"] = m.px["Close"].ffill().iloc[list(m.dates).index(day) - 1]
    q[["Volume", "Amount"]] *= part                         # 1분봉이 없는 종목: 나중에 part로 나누면 하루치 값이 됨
    e = tail.minute(hm.replace(":", "")) - 1 - tail.FIRST   # hm 정각에 보이는 값은 그 앞 1분의 끝 값
    codes = [c for c in z["codes"] if c in q.index]
    at = [z["codes"].index(c) for c in codes]
    c, h, l = (z[k][at].astype(float) for k in ("c", "h", "l"))
    d, k = q.loc[codes], (px["Close"].reindex(codes).to_numpy(float) / c[:, -1])      # 수정주가와 그날 실제 값의 비율
    k = np.where(np.abs(k - 1) < .002, 1, k)
    some = lambda v, other: np.where(v > 0, v, other)
    H, L, O = d.High.to_numpy(), d.Low.to_numpy(), d.Open.to_numpy()
    early = np.fmax(np.fmax(h[:, :e + 1].max(1), z["mh"][at]) * k, O)
    low = np.fmin(np.fmin(np.where(l[:, :e + 1] > 0, l[:, :e + 1], np.inf).min(1), some(z["ml"][at].astype(float), np.inf)) * k, O)
    q.loc[codes, "High"] = np.where(h[:, e + 1:].max(1) * k < H * .9995, H, np.fmin(early, H))      # 그 뒤에 고가를 새로 쓰지 않았으면 하루 고가가 이미 나온 것
    q.loc[codes, "Low"] = np.where(np.where(l[:, e + 1:] > 0, l[:, e + 1:], np.inf).min(1) * k > L * 1.0005, L, np.fmax(low, L))
    q.loc[codes, "Close"] = some(c[:, e], np.nan) * k
    am = z["am"][at][:, tail.MARK.index(e + tail.FIRST)].astype(float)
    q.loc[codes, "Amount"] = am
    q.loc[codes, "Volume"] = am * (px["Volume"] / px["Amount"]).reindex(codes).to_numpy(float)
    lost = np.isnan(q.Close)
    q.loc[lost, ["Volume", "Amount"]] = 0
    return q


def order(m: data.Market, wide: data.Market, fin: dict, flow: tuple, out=()) -> pd.DataFrame:
    """추천(export.scan)과 같은 차례로 낸 오버나잇 순위표. m·wide: 그 시각의 값을 얹은 시세."""
    f = features(m)
    tech, ok = model.features(m), allowed(m, f)["overnight"].iloc[-1]
    group = model.Peers(m, tech, universe(m, f)).at(-1)[0]
    W = cells.base(wide, shadow.known(wide, fin), flow)
    return night.order(night.prepare(W), tech, ok, group, out)[0]


def steady(t: dict[str, list], gate: float) -> tuple[list[str], int]:
    """(고른 종목, 지금 방식에서 바뀌었는지). t: 시각 → 순위 순서의 [종목, 확신]."""
    now = t[TIMES[-1]]
    pick = [c for c, v in now[:config.SHOW_N] if v >= gate]
    if len(pick) < 2 or len(now) < 3 or now[2][1] < gate:
        return pick, 0
    place = lambda c, hm: next((k for k, x in enumerate(t[hm], 1) if x[0] == c), 99)
    second, third = now[1][0], now[2][0]
    swap = max(place(second, h) for h in TIMES[:2]) > 5 and max(place(third, h) for h in TIMES) <= 3
    return ([pick[0], third] if swap else pick), int(swap)


def day_of(m: data.Market, wide: data.Market, z: dict, day: str, fin: dict, flow: tuple, out=(), share=None) -> dict:
    """하루치 기록. share: 시각 → 그때까지 거래된 몫(없으면 앱이 쓰는 값)."""
    t, top = {}, lambda x: [[c, round(float(v), 4)] for c, v in x.conf.head(TOP).items()]
    for hm in TIMES:
        part = share(hm) if share else pace.share(hm, day)
        q = quotes(m, z, day, hm, part)
        t[hm] = top(order(data.overlay_live(m, q, day, part), data.overlay_live(wide, q, day, part), fin, flow, out))
    i, j = (list(x.dates).index(day) + 1 for x in (m, wide))
    t["15:30"] = top(order(m.upto(i), wide.upto(j), fin, flow, out))      # 종가로 골랐다면(지난 성적을 잰 방법)
    pick, swap = steady(t, cells.load("night")["gate"])
    return dict(d=day, t=t, gate=cells.load("night")["gate"], pick=pick, swap=swap)


def run(tb: Path, fb: Path) -> bool:
    from .extra import unseal
    from .flows import push
    f = fb / "shadow" / "last10.json"
    rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    m, wide = data.load(), data.load(620)
    day = str(m.dates[-1])[:10]
    box = tb / "tail" / f"{day.replace('-', '')}.box"
    if day < config.LAST10_FROM or day in rec or not box.exists() or str(wide.dates[-1])[:10] != day:
        print(f"{day}: " + ("이미 적었습니다." if day in rec else "아직 적을 것이 없습니다."))
        return True
    z = tail.unpack(unseal(box.read_bytes()))
    fin = json.loads(finance.FILE.read_text(encoding="utf-8"))["rows"] if finance.FILE.exists() else {}
    flow, x = lead.flows(wide), None
    x = day_of(m, wide, z, day, fin, flow)
    if os.getenv("KIS_APP_KEY"):                            # 투자경고 등은 추천에서 빠지므로 여기서도 빼고 다시
        from .kis import Kis, KisError
        ask = sorted({c for v in x["t"].values() for c, _ in v})
        try:
            kis = Kis()
            bad = [c for c, w in zip(ask, kis.each(kis.warning, ask)) if w]
        except KisError as e:
            bad = []
            print("투자경고를 확인하지 못함:", str(e)[:60])
        if bad:
            x = day_of(m, wide, z, day, fin, flow, bad)
            x["out"] = bad
    rec[day] = x
    f.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    same = len({c for c, _ in x["t"]["14:47"][:2]} & {c for c, _ in x["t"]["15:30"][:2]})
    print(f"{day}: 고른 종목 {len(x['pick'])}, 자리 바꿈 {x['swap']}, 14:47의 상위 둘 가운데 종가로 골라도 같은 것 {same}, 올림", "됨" if push(fb, f"마지막 10분 순위 {day}") else "실패")
    return True


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
