"""전 종목 일별 시세.

출처: FinanceDataReader가 쓰는 공개 저장소(FinanceData/fdr_krx_data_cache).
거래일마다 저녁에 그날의 전 종목 시세 파일이 하나씩 올라옵니다. 로그인·키가 필요 없습니다.
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

BASE = "https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
FIELDS = ["Open", "High", "Low", "Close", "Volume", "Amount"]
MARKETS = ["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"]


class DataError(RuntimeError):
    pass


def _download(day: date) -> str:
    """하루치 파일을 받아 저장. 반환값: ok / none(파일 없음) / fail."""
    path = CACHE / f"{day}.csv.gz"
    if path.exists():
        return "ok"
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE}/krx/{day}.csv", timeout=30)
            if r.status_code == 404:
                return "none"
            r.raise_for_status()
            df = pd.read_csv(io.BytesIO(r.content), dtype={"Code": str}, na_values=["-"])
            df = df.rename(columns={"ChangesRatio": "ChagesRatio"})
            keep = ["Code", "Name", "Market", "Dept", "Changes", "Marcap", "Stocks", *FIELDS]
            df[keep].to_csv(path, index=False)
            return "ok"
        except (requests.RequestException, KeyError, ValueError):
            time.sleep(1 + attempt)
    return "fail"


def update(today: date | None = None, log=print) -> None:
    CACHE.mkdir(exist_ok=True)
    today = today or date.today()
    days = [today - timedelta(d) for d in range(config.HISTORY_DAYS)]
    days = [d for d in days if d.weekday() < 5]
    todo = [d for d in days if not (CACHE / f"{d}.csv.gz").exists()]
    if todo:
        log(f"시세 파일 {len(todo)}일치 확인 중... (처음 한 번만 1~3분 걸립니다)")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(_download, todo))
    if res.count("fail") > max(3, len(todo) * 0.1) or (todo and "ok" not in res and not any(CACHE.glob("*.csv.gz"))):
        raise DataError("시세를 내려받지 못했습니다. 인터넷 연결을 확인한 뒤 다시 실행해 주세요.")
    for p in CACHE.glob("*.csv.gz"):            # 오래된 파일 정리
        if date.fromisoformat(p.name[:10]) < today - timedelta(config.HISTORY_DAYS + 30):
            p.unlink()


def industries() -> pd.Series:
    """종목별 업종명. 실패해도 스캔은 계속됩니다."""
    path = CACHE / "industry.csv"
    if not path.exists() or time.time() - path.stat().st_mtime > 7 * 86400:
        for back in range(10):
            d = date.today() - timedelta(back)
            try:
                r = requests.get(f"{BASE}/desc/{d}.csv", timeout=30)
                if r.ok:
                    df = pd.read_csv(io.BytesIO(r.content), dtype={"Code": str})
                    df[["Code", "Industry"]].dropna().to_csv(path, index=False)
                    break
            except (requests.RequestException, KeyError, ValueError):
                continue
    if not path.exists():
        return pd.Series(dtype=str)
    return pd.read_csv(path, dtype=str).drop_duplicates("Code").set_index("Code")["Industry"]


class Market:
    """날짜 × 종목 표 묶음. px['Close'] 처럼 사용합니다(수정주가)."""

    def __init__(self, px: dict[str, pd.DataFrame], info: pd.DataFrame):
        self.px, self.info = px, info

    @property
    def dates(self):
        return self.px["Close"].index

    def upto(self, n: int) -> "Market":
        return Market({k: v.iloc[:n] for k, v in self.px.items()}, self.info)


def build(raw: pd.DataFrame, industry: pd.Series | None = None) -> Market:
    """원본(하루 × 종목 행)을 정리해 Market으로 변환."""
    raw = raw[raw.Market.isin(MARKETS)].drop_duplicates(["Date", "Code"], keep="last")
    p = {f: raw.pivot(index="Date", columns="Code", values=f).sort_index() for f in [*FIELDS, "Changes", "Stocks", "Marcap"]}

    # 휴장일·잘못 올라온 파일 제거: 가격이 비었거나, 가까운 다른 날과 거래량이 똑같은 파일
    close, vol = p["Close"], p["Volume"]
    alive = close.notna().sum(axis=1) > 0.5 * close.shape[1]
    vv = vol[alive]
    chain = ((close - p["Changes"]).loc[vv.index] == close.loc[vv.index].ffill().shift()).mean(axis=1)
    drop = set()
    for lag in range(1, 6):
        prev_v = vv.shift(lag)
        same = ((vv == prev_v) & (vv > 0)).sum(axis=1) / (vv > 0).sum(axis=1)
        for i in np.flatnonzero(same.to_numpy() > 0.9):
            a, b = vv.index[i - lag], vv.index[i]
            # 바로 다음 날이면 휴장일 복사본(뒤), 떨어져 있으면 전날과 이어지지 않는 쪽이 잘못된 파일
            drop.add(b if lag == 1 or chain[b] < chain[a] else a)
    good = [d for d in vv.index if d not in drop]
    p = {k: v.loc[good] for k, v in p.items()}

    # 거래정지일은 시가·고가·저가가 0으로 옵니다 → 빈 값 처리
    halted = (p["Volume"].fillna(0) <= 0) | (p["Open"].fillna(0) <= 0)
    raw_close = p["Close"].copy()

    # 액면분할·무상증자 등 가격 보정: 거래소 기준가(종가-전일대비) ÷ 실제 전일 종가
    base = raw_close - p["Changes"]
    prev = raw_close.ffill().shift()
    factor = (base / prev).where(prev > 0)
    moved = (factor - 1).abs() > 0.002
    gap_day = moved.sum(axis=1) > 0.3 * factor.notna().sum(axis=1)      # 중간에 빠진 거래일
    factor = factor.where(moved & ((factor - 1).abs() < 20), 1.0).fillna(1.0)
    for d in factor.index[gap_day]:
        row = factor.loc[d]
        factor.loc[d] = row.where((row < 0.65) | (row > 1.4), 1.0)
    adj = factor.shift(-1).fillna(1.0)[::-1].cumprod()[::-1]             # 미래 보정을 과거에 적용

    px = {f: (p[f] * adj).mask(halted) for f in ["Open", "High", "Low", "Close"]}
    px["Volume"] = (p["Volume"] / adj).mask(halted)
    px["Amount"] = p["Amount"].mask(halted)

    last = raw[raw.Date == good[-1]].set_index("Code")
    info = last[["Name", "Market", "Dept", "Marcap", "Close"]].copy()
    info["Market"] = info.Market.replace("KOSDAQ GLOBAL", "KOSDAQ")
    info["Dept"] = info.Dept.fillna("")
    info["Industry"] = (industry.reindex(info.index) if industry is not None and len(industry) else pd.Series("", info.index)).fillna("")
    info["Halted"] = halted.loc[good[-1]].reindex(info.index).fillna(True)
    cols = info.index
    return Market({k: v.reindex(columns=cols) for k, v in px.items()}, info)


def load() -> Market:
    files = sorted(CACHE.glob("*.csv.gz"))
    if len(files) < 80:
        raise DataError("시세 파일이 부족합니다. 먼저 데이터를 받아야 합니다.")
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype={"Code": str, "Dept": str})
        df["Date"] = f.name[:10]
        frames.append(df)
    return build(pd.concat(frames, ignore_index=True), industries())


def overlay_live(m: Market, live: pd.DataFrame, day: str) -> Market:
    """장중 현재가(키움)를 오늘 일봉으로 얹습니다. live 컬럼: FIELDS + base(기준가)."""
    live = live.reindex(m.info.index)
    last = m.px["Close"].ffill().iloc[-1]
    # 오늘 권리락이 있으면 과거 가격도 맞춰 줌
    f = (live["base"] / last).where(lambda s: (s - 1).abs() > 0.002, 1.0).fillna(1.0)
    if day in m.dates:
        m = m.upto(list(m.dates).index(day))
        f = f * 0 + 1
    px = {}
    for k, v in m.px.items():
        v = v * f if k in ("Open", "High", "Low", "Close") else v / f if k == "Volume" else v
        row = live[k].where((live["Volume"] > 0) & (live["Open"] > 0)).astype(float)
        px[k] = pd.concat([v, pd.DataFrame([row], index=[day])])
    info = m.info.copy()
    info["Halted"] = px["Close"].iloc[-1].isna()
    return Market(px, info)
