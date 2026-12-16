"""연봉(한 해에 캔들 하나). 지난해까지는 미리 계산한 파일을, 그 뒤는 받아 둔 시세를 씁니다.

표의 값은 그해 마지막 날 기준으로 액면분할 등을 맞춘 가격입니다. link는 그 앞 해들의 가격에 곱할 값입니다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ASSET = Path(__file__).resolve().parent / "assets" / "years.npz"
COLS = ["o", "h", "l", "c", "v"]


def yearly(raw: pd.DataFrame, before: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """한 해치 원본 → (종목별 o,h,l,c,v,link / 종목별 마지막 실제 종가). before: 앞 해의 마지막 실제 종가."""
    raw = raw.drop_duplicates(["Date", "Code"], keep="last").sort_values(["Code", "Date"], kind="stable")
    code, close = raw.Code, raw.Close.astype(float)
    prev = close.groupby(code).shift()
    if before is not None:
        prev = prev.fillna(code.map(before).astype(float))
    f = ((close - raw.Changes) / prev).where(prev > 0)
    moved = ((f - 1).abs() > .002) & ((f - 1).abs() < 20)
    share = moved.groupby(raw.Date).transform("mean")               # 빠진 날 때문에 한꺼번에 어긋난 날은 무시
    f = f.where(moved & ((share < .3) | (f < .65) | (f > 1.4)), 1.).fillna(1.)
    whole = f[::-1].groupby(code[::-1]).cumprod()[::-1]             # 그날부터 연말까지의 보정 전체
    adj = whole / f                                                 # 그날 가격에는 다음 날부터의 보정만 곱함
    ok = (raw.Volume > 0) & (raw.Open > 0)
    t = pd.DataFrame(dict(code=code, o=raw.Open * adj, h=raw.High * adj, l=raw.Low * adj, c=close * adj, v=raw.Volume / adj))[ok]
    g = t.groupby("code")
    out = pd.DataFrame(dict(o=g.o.first(), h=g.h.max(), l=g.l.min(), c=g.c.last(), v=g.v.sum()))
    out["link"] = whole.groupby(code).first()
    return out, close.groupby(code).last()


def bars(raws: dict[int, pd.DataFrame], codes, recent: dict[str, pd.DataFrame] | None = None) -> dict[str, list]:
    """{종목코드: [[해, 시, 고, 저, 종, 거래량(주)], ...]}. raws: 미리 계산한 해 다음부터의 원본.
    recent: 화면용 일봉(수정주가). raws의 마지막 날 뒤에 온 날들을 이어 붙입니다."""
    z = np.load(ASSET)
    table = {int(y): pd.DataFrame(z[f"t{y}"], index=z[f"c{y}"], columns=[*COLS, "link"]) for y in z["years"]}
    last = pd.Series(z["last"], index=z["last_code"])
    for y in sorted(raws):
        table[y], now = yearly(raws[y], last)
        last = now.combine_first(last)
    out, years = {}, sorted(table, reverse=True)
    for code in codes:
        k, rows = 1., []
        for y in years:
            if code not in table[y].index:
                if rows:
                    break                                           # 상장 전이거나 자료가 끊긴 해에서 멈춤
                continue
            o, h, l, c, v, link = table[y].loc[code]
            rows.append([y, *(int(round(x * k)) for x in (o, h, l, c)), int(round(v / k))])
            k *= link
        if rows:
            out[code] = rows[::-1]
    if recent is not None:
        end = max((str(r.Date.max())[:10] for r in raws.values()), default="")
        new = {k: v[v.index > end] for k, v in recent.items()}
        ref = recent["Close"][recent["Close"].index <= end].ffill()
        for code in codes:
            d = pd.DataFrame({k: v[code] for k, v in new.items()}).dropna()
            if not len(d):
                continue
            rows = out.setdefault(code, [])
            if rows and len(ref) and ref[code].iloc[-1] > 0:        # 그 사이 액면분할이 있었으면 앞 가격을 맞춤
                k = ref[code].iloc[-1] / rows[-1][4]
                if abs(k - 1) > .01:
                    rows[:] = [[r[0], *(int(round(x * k)) for x in r[1:5]), int(round(r[5] / k))] for r in rows]
            for y, g in d.groupby(d.index.str[:4].astype(int)):
                o, h, l, c, v = g.Open.iloc[0], g.High.max(), g.Low.min(), g.Close.iloc[-1], g.Volume.sum()
                if rows and rows[-1][0] == y:
                    r = rows[-1]
                    r[2], r[3], r[4], r[5] = max(r[2], int(round(h))), min(r[3], int(round(l))), int(round(c)), r[5] + int(round(v))
                else:
                    rows.append([y, *(int(round(x)) for x in (o, h, l, c, v))])
    return out


def make(files: list[str], path: Path = ASSET) -> None:
    """연도별 원본 파일(오래된 순) → 미리 계산한 파일. 개발용."""
    save, last, years = {}, pd.Series(dtype=float), []
    for f in files:
        raw = pd.read_parquet(f, columns=["Date", "Code", "Market", "Open", "High", "Low", "Close", "Volume", "Changes"])
        raw = raw[raw.Market.isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])]
        y = int(str(raw.Date.iloc[0])[:4])
        t, now = yearly(raw, last)
        last = now.combine_first(last)
        years.append(y)
        save[f"c{y}"], save[f"t{y}"] = t.index.to_numpy(str), t[[*COLS, "link"]].to_numpy("float64")
    np.savez_compressed(path, years=years, last=last.to_numpy(float), last_code=last.index.to_numpy(str), **save)
