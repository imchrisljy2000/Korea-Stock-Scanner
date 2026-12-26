"""미국 종목 계산에 쓰는 자료 받기: 야후 일봉, FINRA 장외 공매도, 공개된 SEC 공시·재무 묶음(ZipLime, Apache-2.0), 세부 업종(defeatbeta, ODC-By).

모두 조회만 합니다. 날마다 바뀌지 않는 것은 폴더(cache/us)에 두고 다시 씁니다.
"""
from __future__ import annotations

import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .usfeat import ETFS, FL, IN, Live, norm

UA = {"User-Agent": "Mozilla/5.0"}
CACHE = Path("cache/us")
HF = "https://huggingface.co/datasets/"
KA, KV = .915, .916                      # 배울 때 쓴 분봉 기준 거래대금·거래량과 야후 값의 비율(가운데 값)
YEARS = 5.6


def yahoo(s: str, t0: int, t1: int | None = None, tries: int = 6):
    """한 종목 일봉. (표, 정보) 또는 (None, 까닭)"""
    y, why = re.sub(r"[./]", "-", s), ""
    for k in range(tries):
        try:
            r = requests.get(f"https://query{1 + k % 2}.finance.yahoo.com/v8/finance/chart/{y}", timeout=40, headers=UA, params=dict(period1=t0, period2=t1 or int(time.time()), interval="1d", events="div,split"))
            j = r.json()["chart"]
            if j.get("error"):
                why = str(j["error"].get("code"))
                if r.status_code == 404 or "Not Found" in why:
                    return None, why
                raise ValueError(why)
            return parse(j["result"][0], time.time())
        except Exception as e:  # noqa: BLE001
            why = why or type(e).__name__
            time.sleep(3 * (k + 1))
    return None, why


def parse(x: dict, now: float):
    if "timestamp" not in x:
        return None, "빈 자료"
    q, m = x["indicators"]["quote"][0], x["meta"]
    off = m.get("gmtoffset", 0)
    ymd = lambda t: pd.to_datetime(np.array(t, float) + off, unit="s").strftime("%Y%m%d").astype(int)
    d = pd.DataFrame(dict(d=ymd(x["timestamp"]), o=q["open"], h=q["high"], l=q["low"], c=q["close"], v=q["volume"]), dtype=float)
    adj = (x["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    d["a"] = np.array(adj if adj else q["close"], float)
    d = d.dropna(subset=["c"]).drop_duplicates("d", keep="last")
    d["d"] = d.d.astype(int)
    reg = ((m.get("currentTradingPeriod") or {}).get("regular")) or {}
    if reg.get("start", 0) <= now < reg.get("end", 0) + 900:                # 장중이면 오늘 줄은 아직 끝난 값이 아님
        d = d[d.d != int(ymd([reg["start"]])[0])]
    e = x.get("events", {})
    return d, dict(kind=m.get("instrumentType"), nm=m.get("longName") or m.get("shortName") or "", split=[[int(ymd([v["date"]])[0]), v["numerator"], v["denominator"]] for v in (e.get("splits") or {}).values()],
                   div=[[int(ymd([v["date"]])[0]), float(v["amount"])] for v in (e.get("dividends") or {}).values()])


def many(syms, t0, n=6, log=print):
    with ThreadPoolExecutor(n) as ex:
        got = dict(zip(syms, ex.map(lambda s: yahoo(s, t0), syms)))
    bad = {s: v[1] for s, v in got.items() if v[0] is None or not len(v[0])}
    log(f"  야후 {len(got) - len(bad)} / {len(got)}" + (f", 못 받음 {list(bad.items())[:8]}" if bad else ""))
    return {s: v for s, v in got.items() if s not in bad}


# ── 공매도 ──
def finra_day(d: str):
    f = CACHE / "finra" / f"{d}.npz"
    if f.exists():
        z = np.load(f)
        return z["s"], z["v"]
    for k in range(3):
        try:
            r = requests.get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d}.txt", headers=UA, timeout=40)
            if not r.ok:
                return None
            x = pd.read_csv(io.StringIO(r.text), sep="|", dtype=str, on_bad_lines="skip", keep_default_na=False)      # 기호 NA를 빈칸으로 읽지 않게
            v = np.stack([pd.to_numeric(x[c], errors="coerce").to_numpy(float) for c in ("ShortVolume", "TotalVolume", "ShortExemptVolume")], 1)
            g = np.isfinite(v[:, 1]) & (v[:, 1] >= 20000)
            if g.sum() < 3000:
                return None
            f.parent.mkdir(parents=True, exist_ok=True)
            s = x.Symbol.to_numpy().astype("U10")[g]
            np.savez_compressed(f, s=s, v=v[g].astype(np.float32))
            return s, v[g]
        except (requests.RequestException, ValueError, KeyError):
            time.sleep(3 * (k + 1))
    return None


def finra(cal, tick, log=print):
    days = [str(d) for d in cal[-262:]]
    with ThreadPoolExecutor(6) as ex:
        got = dict(zip(days, ex.map(finra_day, days)))
    at = {}
    for j, s in enumerate(tick):
        at.setdefault(norm(s), j)
    o = [np.full((len(cal), len(tick)), np.nan, np.float32) for _ in range(3)]
    for d, x in got.items():
        if x is None:
            continue
        j = np.array([at.get(norm(s), -1) for s in x[0]])
        t, g = int(np.searchsorted(cal, int(d))), j >= 0
        for q, a in zip((0, 1, 2), o):
            a[t, j[g]] = np.nan_to_num(x[1][g, q]) if q == 2 else x[1][g, q]
    miss = [d for d, x in got.items() if x is None]
    log(f"  공매도 {len(got) - len(miss)} / {len(got)}일" + (f", 빠진 날 {miss[-5:]}" if miss else ""))
    return o, miss


def symbols(old: dict, t0: int, full: bool, log=print) -> dict:
    """계산할 종목 고르기: 요즘 거래되는 기호(FINRA 파일) 가운데 주식이고 하루 거래대금 5백만 달러가 넘는 것. {기호: 하루 거래대금}"""
    seen = {}
    for d in pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=9).strftime("%Y%m%d"):
        x = finra_day(d)
        if x is not None:
            for s, v in zip(x[0], x[1][:, 1]):
                seen[str(s)] = max(seen.get(str(s), 0), float(v))
    want = sorted(s for s, v in seen.items() if v >= 60000 and re.fullmatch(r"[A-Z]{1,5}([./][A-Z])?", s))
    if not full:
        return old
    got = many(want, int(time.time()) - 86400 * 60, log=log)
    out = {}
    for s, (d, m) in got.items():
        a = float((d.v * d.c).tail(20).mean())
        if m["kind"] == "EQUITY" and a >= 5e6 and d.c.iloc[-1] >= 4 and not re.fullmatch(r"[A-Z]{4}[WRUPONM]", s):
            out[s.replace("/", ".")] = round(a / 1e6, 1)
    log(f"  기호 {len(want)} → 주식 {len(out)}")
    return out if len(out) > 1500 else old


# ── 표 만들기 ──
def table(syms, log=print, years=YEARS):
    """일봉을 모아 신호 계산용 표로. (Live, 받은 정보 {기호: {nm, div}})"""
    t0 = int(time.time() - years * 365.25 * 86400)
    E0 = many(ETFS, t0, log=log)
    lack = [e for e in ETFS if e not in E0]
    if lack:
        raise RuntimeError(f"ETF 시세가 없습니다: {lack}")
    cal = E0["SPY"][0].d.to_numpy()
    T = len(cal)
    E = {}
    for e, (d, _) in E0.items():
        d = d.set_index("d").reindex(cal)
        E[e] = np.c_[d[["o", "h", "l", "c"]].to_numpy() * (d.a / d.c).to_numpy()[:, None], d.v].astype(np.float32)      # 배당까지 반영한 값(배울 때와 같게)
    got = many(list(syms), t0, log=log)
    ks = [s for s, (d, m) in got.items() if len(d) >= 250 and m["kind"] == "EQUITY"]
    N = len(ks)
    A = {k: np.full((T, N), np.nan, np.float32) for k in "OHLCVAK"}
    for j, s in enumerate(ks):
        d, m = got[s]
        d = d[(d.v > 0)]
        t = np.searchsorted(cal, d.d.to_numpy())
        g = t < T
        g[g] &= cal[t[g]] == d.d.to_numpy()[g]
        d, t = d[g], t[g]
        k = np.ones(T)
        for day, a, b in m["split"]:
            if a and b:
                k[:np.searchsorted(cal, day)] *= a / b
        o, h, l, c, v = (d[x].to_numpy(float) for x in "ohlcv")
        o = np.where(np.isfinite(o) & (o > 0), o, c)
        hi, lo = np.fmax(np.where(np.isfinite(h), h, c), np.fmax(o, c)), np.fmin(np.where(np.isfinite(l) & (l > 0), l, c), np.fmin(o, c))
        for x, y in zip("OHLCVA", (o, hi, lo, c, v * KV, v * (hi + lo + c) / 3 * KA)):
            A[x][t, j] = y
        A["K"][:, j] = k
    D = Live(cal, ks, A["O"], A["H"], A["L"], A["C"], A["V"], A["A"], A["K"], E)
    D.adj = E0["SPY"][0].set_index("d").a.reindex(cal).to_numpy()            # 배당까지 넣은 SPY
    D.got = {s: got[s] for s in got}
    return D, {s: got[s][1] for s in ks}


def drop_funds(D, ind, log=print):
    """업종을 모르는 것 가운데 ETF와 거의 똑같이 움직이거나 거의 움직이지 않는 것(펀드·현금 인수 대기)은 뺌"""
    R = np.stack([np.r_[np.nan, D.E[e][1:, 3] / D.E[e][:-1, 3] - 1] for e in ETFS if e != "KRW=X"], 1)[-750:]
    r, bad = np.clip(D.r1[-750:], -.4, .4), []
    for j in np.flatnonzero(ind == ""):
        g = np.isfinite(r[:, j]) & np.isfinite(R).all(1)
        if g.sum() < 60:
            continue
        c = np.abs(np.corrcoef(np.c_[r[g, j], R[g]].T)[0, 1:]).max()
        if c >= .9 or np.median(np.abs(r[g, j])) < .0035:
            bad.append(j)
    D.ok[:, bad] = False
    log(f"  펀드로 보여 뺀 것 {len(bad)}: {' '.join(D.tick[bad][:20])}")


# ── 공시·재무·업종 ──
def _hf(ds: str, pat: str, tag: str) -> list[Path]:
    """허깅페이스 묶음의 파일들. tag(날짜 등)가 같으면 다시 받지 않음"""
    d = CACHE / f"{ds.split('/')[1]}_{__import__('zlib').crc32(pat.encode()):08x}" / tag
    if not (d / "ok").exists():
        u, got = f"https://huggingface.co/api/datasets/{ds}/tree/main?recursive=true&limit=1000", []
        while u and len(got) < 9000:
            r = requests.get(u, headers=UA, timeout=60)
            r.raise_for_status()
            got += [x["path"] for x in r.json() if x["type"] == "file"]
            u = r.links.get("next", {}).get("url")
        want = [p for p in got if re.fullmatch(pat, p)]
        if not want:
            raise RuntimeError(f"{ds}: {pat} 에 맞는 파일이 없습니다")
        d.mkdir(parents=True, exist_ok=True)

        def one(p):
            f = d / p.replace("/", "~")
            for k in range(4):
                try:
                    with requests.get(f"{HF}{ds}/resolve/main/{p}", headers=UA, timeout=300, stream=True) as r:
                        r.raise_for_status()
                        with open(f, "wb") as o:
                            for c in r.iter_content(1 << 20):
                                o.write(c)
                    return f
                except requests.RequestException:
                    time.sleep(5 * (k + 1))
            raise RuntimeError(f"{ds}/{p} 를 받지 못했습니다")
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(one, want))
        (d / "ok").write_text("1")
        for old in d.parent.iterdir():                                       # 지난 것은 지움
            if old != d:
                __import__("shutil").rmtree(old, ignore_errors=True)
    return sorted(p for p in d.iterdir() if p.name != "ok")


def filings(day: str, month: str, since: str):
    """(회사 번호-기호 짝, CUSIP 짝, 8-K 항목, 재무)"""
    cols = lambda f, c, flt=None: pd.concat([pd.read_parquet(x, columns=c, filters=flt) for x in f], ignore_index=True)
    a = cols(_hf("ZipLime/security-master", r"data/identifiers/.*\.parquet", month), None)
    a = a[a.kind == "ticker"].rename(columns=dict(value="ticker", valid_from="a", valid_to="b", observations="n"))
    b = cols(_hf("ZipLime/security-master", r"data/cusip_map/.*\.parquet", month), None).rename(columns=dict(first_seen="a", last_seen="b"))
    x = cols(_hf("ZipLime/sec-8k-events", r"data/items/.*\.parquet", day), ["cik", "item_code", "knowledge_date", "is_amendment"])
    k = pd.to_datetime(x.knowledge_date, utc=True)
    g = (k >= pd.Timestamp(since, tz="UTC")) & ~x.is_amendment.astype(bool) & (x.item_code.astype(str) != "9.01")
    x = pd.DataFrame(dict(cik=x.cik[g].astype(str), item=x.item_code[g].astype(str), k=k[g])).reset_index(drop=True)
    y = int(month[:4])
    f = cols(_hf("ZipLime/company-fundamentals", rf"data/fundamentals_wide/period_year=({'|'.join(str(y - n) for n in range(6))})/.*\.parquet", month), ["cik", "accession_number", "period_end", "quarters", "form", "accepted_at", "currency", *FL, *IN])
    return a, b, x, f[f.currency == "USD"]


def industries(month: str) -> dict:
    """{기호: 세부 업종}(야후 분류)"""
    f = _hf("defeatbeta/yahoo-finance-data", r"data/US/stock_profile\.parquet", month)
    d = pd.read_parquet(f[0], columns=["symbol", "industry", "sector"]).drop_duplicates("symbol")
    return {str(s): str(i) for s, i, q in zip(d.symbol, d.industry, d.sector) if isinstance(i, str) and i and isinstance(q, str) and q}


def everything(syms, log=print):
    """신호 계산에 필요한 것을 모두 모음"""
    D, info = table(syms, log)
    day = str(D.cal[-1])
    ind_ = industries(day[:6])
    ind = np.array([ind_.get(s.replace(".", "-"), "") for s in D.tick])
    drop_funds(D, ind, log)
    short, miss = finra(D.cal, D.tick, log)
    now = pd.Timestamp.now(tz="UTC")
    a, b, items, fund = filings(now.strftime("%Y%m%d%H"), now.strftime("%Y%m"), str(D.cal[-760])[:4] + "-01-01")
    log(f"  8-K {len(items)}건, 마지막 접수 {items.k.max()}, 재무 {len(fund)}줄")
    return D, info, ind, short, a, b, items, fund, dict(finra=not miss or miss[-1] != day, k8=str(items.k.max())[:16])
