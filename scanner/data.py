"""전 종목 일별 시세. 로그인·키가 필요 없는 공개 자료 두 가지를 함께 씁니다.

1. 연도별 파일: 공식 종가와 맞는지 확인한 자료. 보통 며칠에서 몇 주 늦게 올라옵니다.
2. 하루치 파일(FinanceData/fdr_krx_data_cache): 매일 밤 올라오지만, 장중에 저장된 덜 끝난 시세가 섞여 있습니다.
   다음 날 기준가로 확인해 틀린 종가를 바로잡습니다(repair).
"""
from __future__ import annotations

import io
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

BASE = "https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing"
OFFICIAL = "https://raw.githubusercontent.com/Horororong/quant-marcap-runner/main/data/krx_equities/yearly/marcap-{}.parquet"
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
FIELDS = ["Open", "High", "Low", "Close", "Volume", "Amount"]
MARKETS = ["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"]
RECENT = 10                 # 올린 시각을 확인할 최근 날 수


class DataError(RuntimeError):
    pass


KST = timezone(timedelta(hours=9))


def _final(path: Path, day: date) -> bool:
    """저장해 둔 하루치 파일을 그대로 써도 되는지. 그날 안에 받은 파일은 덜 끝난 것일 수 있어 다음 날 아침 뒤에 한 번 더 받습니다."""
    return path.exists() and datetime.fromtimestamp(path.stat().st_mtime, KST) >= datetime(day.year, day.month, day.day, 8, 30, tzinfo=KST) + timedelta(1)


def _closed(day: date, now: datetime | None = None) -> bool:
    """오늘 파일이 확정 종가인지. 새벽 파일은 비어 있고, 오후 3~5시대 파일은 종목의 절반 넘게 확정 종가와 달라 올라온 시각을 확인합니다."""
    now = now or datetime.now(KST)
    end = datetime(day.year, day.month, day.day, 18, 0, tzinfo=KST)
    if now < end:
        return False
    try:
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
            subprocess.run(["git", "clone", "-q", "--bare", "--filter=blob:none", "--depth", "40", "https://github.com/FinanceData/fdr_krx_data_cache", d], check=True, timeout=90, env=env, capture_output=True)
            t = subprocess.run(["git", "-C", d, "log", "-1", "--format=%ct", "--", f"data/listing/krx/{day}.csv"], check=True, timeout=60, env=env, capture_output=True, text=True).stdout.strip()
        return bool(t) and datetime.fromtimestamp(int(t), KST) >= end
    except (OSError, ValueError, subprocess.SubprocessError):
        return now >= end.replace(hour=22)                                  # 시각을 확인할 수 없으면 밤늦게만 믿음


def _download(day: date) -> str:
    """하루치 파일을 받아 저장. 반환값: ok / none(파일이 없거나 비어 있음) / fail."""
    path = CACHE / f"{day}.csv.gz"
    if _final(path, day):
        return "ok"
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE}/krx/{day}.csv", timeout=30)
            if r.status_code == 404:
                return "none"
            r.raise_for_status()
            df = pd.read_csv(io.BytesIO(r.content), dtype={"Code": str}, na_values=["-"])
            df = df.rename(columns={"ChangesRatio": "ChagesRatio"})
            if pd.to_numeric(df.Close, errors="coerce").notna().mean() < .5:      # 장 시작 전에 만들어진 빈 파일
                path.unlink(missing_ok=True)
                return "none"
            keep = ["Code", "Name", "Market", "Dept", "Changes", "Marcap", "Stocks", *FIELDS]
            df[keep].to_csv(path, index=False)
            return "ok"
        except (requests.RequestException, KeyError, ValueError):
            time.sleep(1 + attempt)
    return "ok" if path.exists() else "fail"


def update(today: date | None = None, log=print) -> None:
    CACHE.mkdir(exist_ok=True)
    today = today or date.today()
    days = [today - timedelta(d) for d in range(config.HISTORY_DAYS)]
    days = [d for d in days if d.weekday() < 5]
    _official(today, log)
    known = _official_last()
    days = [d for d in days if str(d) > known]                # 공식 자료가 있는 날은 하루치 파일이 필요 없음
    todo = [d for d in days if not _final(CACHE / f"{d}.csv.gz", d)]
    now = datetime.now(KST)
    for d in [d for d in todo if (now.date() - d).days <= RECENT or _broker(d).exists()]:      # 올리는 곳이 며칠 멈출 수도 있어 최근 날은 모두 확인
        if (now.date() - d).days > RECENT or not _closed(d, now):
            todo.remove(d)
            (CACHE / f"{d}.csv.gz").unlink(missing_ok=True)
            if str(d) not in config.HOLIDAYS:
                log(f"{d} 확정 종가 파일은 아직 올라오지 않았습니다." + (" 증권사 종가로 대신합니다." if _broker(d).exists() else ""))
    if todo:
        log(f"시세 파일 {len(todo)}일치 확인 중... (처음 한 번만 1~3분 걸립니다)")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(_download, todo))
    if res.count("fail") > max(3, len(todo) * 0.1) or (todo and "ok" not in res and not any(CACHE.glob("*.csv.gz"))):
        raise DataError("시세를 내려받지 못했습니다. 인터넷 연결을 확인한 뒤 다시 실행해 주세요.")
    for p in CACHE.glob("*.csv.gz"):            # 오래된 파일 정리
        if date.fromisoformat(p.name[:10]) < today - timedelta(config.HISTORY_DAYS + 30):
            p.unlink()


def _broker(d) -> Path:
    return CACHE / f"{d}.broker.csv.gz"


def session(now: datetime | None = None) -> str:
    """지금 증권사가 보여 주는 값이 확정 종가인 거래일. 장중이거나 다음 장이 열리기 직전이면 빈칸."""
    now = now or datetime.now(KST)
    trade = lambda d: d.weekday() < 5 and str(d) not in config.HOLIDAYS
    hm = now.strftime("%H:%M")
    if trade(now.date()) and "07:30" <= hm < "15:42":
        return ""
    d = now.date() if hm >= "15:42" else now.date() - timedelta(1)
    while not trade(d):
        d -= timedelta(1)
    return str(d)


def keep_broker(m: "Market", q: pd.DataFrame, day: str) -> None:
    """증권사 종가를 하루치 파일로 남김. 공개 자료가 늦거나 멈춰도 그날이 비지 않게 합니다. 공개 자료가 올라오면 그쪽을 씁니다."""
    q = q[(q.Close > 0) & q.index.isin(m.info.index)]
    df = q[FIELDS].copy()
    df["Changes"] = q.Close - q.base
    for k in ("Name", "Market", "Dept"):
        df[k] = m.info[k].reindex(df.index)
    df["Marcap"] = m.info.Marcap.reindex(df.index) * (q.Close / q.base.where(q.base > 0)).fillna(1)      # 전날 시가총액에 그날 등락을 곱함(권리락·분할도 기준가에 들어 있음)
    df["Stocks"] = (df.Marcap / q.Close).round()
    df.rename_axis("Code").reset_index().to_csv(_broker(day), index=False)


def _official(today: date, log) -> None:
    # 연봉을 그리려면 미리 계산해 둔 해(config.YEARS_TO) 다음부터 모두 필요합니다
    for y in sorted({today.year, (today - timedelta(config.HISTORY_DAYS)).year, (today - timedelta(620)).year, *range(config.YEARS_TO + 1, today.year + 1)}):     # 장기 칸은 1년 넘는 일봉이 필요
        path = CACHE / f"official-{y}.parquet"
        if path.exists() and time.time() - path.stat().st_mtime < (2 if y == today.year else 60) * 86400:
            continue
        try:
            r = requests.get(OFFICIAL.format(y), timeout=120)
            r.raise_for_status()
            df = pd.read_parquet(io.BytesIO(r.content), columns=["Date", "Code", "Name", "Market", "Dept", "Changes", "Marcap", "Stocks", *FIELDS])
            df["Date"] = pd.to_datetime(df.Date).dt.strftime("%Y-%m-%d")
            df.to_parquet(path, index=False)
            log(f"공식 종가 자료 {y}년: {df.Date.max()}까지")
        except (requests.RequestException, ValueError, KeyError, OSError) as e:
            log(f"공식 종가 자료 {y}년을 받지 못해 하루치 파일로 대신합니다({type(e).__name__}).")


def _official_last() -> str:
    last = [pd.read_parquet(p, columns=["Date"]).Date.max() for p in CACHE.glob("official-*.parquet")]
    return max(last, default="")


def repair(raw: pd.DataFrame, holes=frozenset(), log=print) -> pd.DataFrame:
    """다음 날 기준가(종가-전일대비)와 어긋난 날의 종가를 바로잡음. 절반 이상 종목이 어긋나면 덜 끝난 파일로 봅니다.
    바로 다음 거래일 파일이 통째로 없으면(holes) 기준가가 다른 날 것이라 고치지 않습니다."""
    c, ch = (raw.pivot_table(index="Date", columns="Code", values=k) for k in ("Close", "Changes"))
    base = (c - ch).shift(-1)
    ratio = base / c
    off = ((ratio - 1).abs() > 1e-6) & (ratio > .69) & (ratio < 1.31)
    bad = [d for d, nxt in zip(c.index[:-1], c.index[1:]) if off.loc[d].sum() > .5 * ratio.loc[d].notna().sum() and not any(d < h < nxt for h in holes)]
    if not bad:
        return raw
    log(f"덜 끝난 시세가 저장된 {len(bad)}일의 종가를 바로잡았습니다.")
    fix = base.loc[bad].where(off.loc[bad]).stack().dropna().rename("fix")
    raw = raw.merge(fix, how="left", left_on=["Date", "Code"], right_index=True)
    m = raw.fix.notna() & (raw.Volume > 0)
    raw.loc[m, "Changes"] += raw.fix[m] - raw.Close[m]
    raw.loc[m, "Close"] = raw.fix[m]
    raw.loc[m, "High"], raw.loc[m, "Low"] = raw.loc[m, ["High", "Close"]].max(axis=1), raw.loc[m, ["Low", "Close"]].min(axis=1)
    return raw.drop(columns="fix")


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

    def __init__(self, px: dict[str, pd.DataFrame], info: pd.DataFrame, part: float = 1.):
        self.px, self.info, self.part = px, info, part        # part: 마지막 날 거래량을 하루치로 늘려 잡았을 때, 실제로 거래된 비율

    @property
    def dates(self):
        return self.px["Close"].index

    def upto(self, n: int) -> "Market":
        return Market({k: v.iloc[:n] for k, v in self.px.items()}, self.info)


def drop_copies(raw: pd.DataFrame, holes: set | None = None) -> pd.DataFrame:
    """휴장일에 올라온 복사본과 다른 날 자료가 잘못 들어간 파일을 뺍니다."""
    close, vol, chg = (raw.drop_duplicates(["Date", "Code"], keep="last").pivot(index="Date", columns="Code", values=k).sort_index() for k in ("Close", "Volume", "Changes"))
    alive = close.notna().sum(axis=1) > 0.5 * close.shape[1]
    vv = vol[alive]
    chain = ((close - chg).loc[vv.index] == close.loc[vv.index].ffill().shift()).mean(axis=1)
    drop, holes = set(), holes if holes is not None else set()
    for lag in range(1, 6):
        prev_v = vv.shift(lag)
        same = ((vv == prev_v) & (vv > 0)).sum(axis=1) / (vv > 0).sum(axis=1)
        for i in np.flatnonzero(same.to_numpy() > 0.9):
            a, b = vv.index[i - lag], vv.index[i]
            # 바로 다음 날이면 휴장일 복사본(뒤), 떨어져 있으면 전날과 이어지지 않는 쪽이 잘못된 파일
            wrong = b if lag == 1 or chain[b] < chain[a] else a
            drop.add(wrong)
            if lag > 1:
                holes.add(wrong)
    good = [d for d in vv.index if d not in drop]
    return raw[raw.Date.isin(good)]


def build(raw: pd.DataFrame, industry: pd.Series | None = None) -> Market:
    """원본(하루 × 종목 행)을 정리해 Market으로 변환."""
    raw = raw[raw.Market.isin(MARKETS)].drop_duplicates(["Date", "Code"], keep="last")
    p = {f: raw.pivot(index="Date", columns="Code", values=f).sort_index() for f in [*FIELDS, "Changes", "Stocks", "Marcap"]}

    good = list(p["Close"].index)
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
    px["Marcap"] = p["Marcap"]

    last = raw[raw.Date == good[-1]].set_index("Code")
    info = last[["Name", "Market", "Dept", "Marcap", "Close"]].copy()
    info["Market"] = info.Market.replace("KOSDAQ GLOBAL", "KOSDAQ")
    info["Dept"] = info.Dept.fillna("")
    info["Industry"] = (industry.reindex(info.index) if industry is not None and len(industry) else pd.Series("", info.index)).fillna("")
    info["Halted"] = halted.loc[good[-1]].reindex(info.index).fillna(True)
    cols = info.index
    return Market({k: v.reindex(columns=cols) for k, v in px.items()}, info)


def _raw(start: str) -> tuple[pd.DataFrame, str]:
    """받아 둔 파일을 이어 붙인 원본, 공식 자료의 마지막 날."""
    frames = [pd.read_parquet(p) for p in sorted(CACHE.glob("official-*.parquet"))]
    frames = [f[f.Date >= start] for f in frames]
    known = max((f.Date.max() for f in frames if len(f)), default="")
    for f in sorted(CACHE.glob("*.csv.gz")):
        if f.name[:10] > known and not (f.name.endswith(".broker.csv.gz") and (CACHE / f"{f.name[:10]}.csv.gz").exists()):
            df = pd.read_csv(f, dtype={"Code": str, "Dept": str})
            df["Date"] = f.name[:10]
            frames.append(df)
    return (pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame(columns=["Date"])), known


def load(days: int | None = None) -> Market:
    """days: 달력 기준 며칠 전부터. 장기 칸은 1년 반 넘게 필요해 더 길게 읽습니다."""
    raw, known = _raw(str(date.today() - timedelta(days or config.HISTORY_DAYS)))
    if raw.Date.nunique() < config.MIN_HISTORY:
        raise DataError("시세 파일이 부족합니다. 먼저 데이터를 받아야 합니다.")
    have = set(raw.Date.unique())
    holes = {d for d in pd.bdate_range(known or min(have), max(have)).strftime("%Y-%m-%d") if d > known and d not in have}
    raw = repair(drop_copies(raw, holes), holes)
    m = build(raw, industries())
    m.known = known
    return m


def yearly_raw() -> dict[int, pd.DataFrame]:
    """연봉용: 미리 계산해 둔 해 다음부터의 공식 원본. 공식 자료가 아직 없는 최근 며칠은 화면용 일봉으로 채웁니다."""
    out = {}
    for p in sorted(CACHE.glob("official-*.parquet")):
        y = int(p.stem[-4:])
        if y > config.YEARS_TO:
            df = pd.read_parquet(p, columns=["Date", "Code", "Market", "Open", "High", "Low", "Close", "Volume", "Changes"])
            out[y] = df[df.Market.isin(MARKETS)]
    return out


def overlay_live(m: Market, live: pd.DataFrame, day: str, part: float = 1.) -> Market:
    """장중 현재가를 오늘 일봉으로 얹습니다. live 컬럼: FIELDS + base(기준가). 거래량과 거래대금은 part로 나눠 하루치로 늘려 잡습니다."""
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
        if k == "Marcap":                                   # 시가총액은 어제 값에 오늘 등락을 곱함
            row = v.ffill().iloc[-1] * (live["Close"] / live["base"]).fillna(1)
            px[k] = pd.concat([v, pd.DataFrame([row], index=[day])])
            continue
        row = live[k].where((live["Volume"] > 0) & (live["Open"] > 0)).astype(float) / (part if k in ("Volume", "Amount") else 1)
        px[k] = pd.concat([v, pd.DataFrame([row], index=[day])])
    info = m.info.copy()
    info["Halted"] = px["Close"].iloc[-1].isna()
    return Market(px, info, part)
