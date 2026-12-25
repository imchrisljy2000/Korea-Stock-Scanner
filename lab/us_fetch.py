"""미장 알고리즘 연구용 과거 자료(앱에는 쓰지 않음). 조회만 합니다.

px : S&P 500·나스닥 100에 2005년 뒤 한 번이라도 있었던 종목, 앱의 미장 테마 종목, 지수·ETF의 일봉(야후 차트)
sec: 미국 증권거래위원회(SEC) 공시 목록 — 실적 발표(8-K 2.02)를 비롯한 8-K와 10-Q·10-K의 접수 시각, 업종 번호
명단은 lab/us_syms.json(github.com/fja05680/sp500, github.com/jmccarrell/n100tickers의 날짜별 편입 기록에서 만듦).
결과는 연구하는 곳에서만 열 수 있게 공개 열쇠(lab/us_pub.pem)로 잠가 uslab 브랜치에 둡니다.

    python lab/us_fetch.py <종류> <나갈 폴더>
"""
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
J = json.loads((HERE / "us_syms.json").read_text())
T0 = 946684800                                                              # 2000-01-01
UA = {"User-Agent": "Mozilla/5.0"}
SEC = {"User-Agent": "KOSCAN research imchrisljy2000@users.noreply.github.com"}


def lock(out: Path, name: str, data: bytes) -> None:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    pub = serialization.load_pem_public_key((HERE / "us_pub.pem").read_bytes())
    k, iv = AESGCM.generate_key(256), os.urandom(12)
    head = pub.encrypt(k, padding.OAEP(padding.MGF1(hashes.SHA256()), hashes.SHA256(), None))
    blob = len(head).to_bytes(2, "big") + head + iv + AESGCM(k).encrypt(iv, data, None)
    n = 45_000_000                                                          # GitHub 파일 크기 한도에 맞춰 나눔
    for i in range(0, len(blob), n):
        (out / f"{name}.{i // n:02d}").write_bytes(blob[i:i + n])
    print(name, f"{len(blob) / 1e6:.1f}MB", flush=True)


def table(df: pd.DataFrame) -> bytes:
    b = io.BytesIO()
    df.to_parquet(b, index=False, compression="zstd")
    return b.getvalue()


def bars(s: str):
    y, why = s.replace(".", "-"), ""
    for k in range(6):
        try:
            r = requests.get(f"https://query{1 + k % 2}.finance.yahoo.com/v8/finance/chart/{y}", timeout=40, headers=UA,
                             params=dict(period1=T0, period2=int(time.time()), interval="1d", events="div,split"))
            j = r.json()["chart"]
            if j.get("error"):
                why = str(j["error"].get("code"))
                if r.status_code == 404 or "Not Found" in why:
                    return s, None, why
                raise ValueError(why)
            x = j["result"][0]
            if "timestamp" not in x:
                return s, None, "빈 자료"
            q, off, m = x["indicators"]["quote"][0], x["meta"].get("gmtoffset", 0), x["meta"]
            adj = (x["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
            d = pd.DataFrame(dict(d=pd.to_datetime(np.array(x["timestamp"]) + off, unit="s").strftime("%Y%m%d").astype(int),
                                  o=q["open"], h=q["high"], l=q["low"], c=q["close"], a=adj, v=q["volume"]))
            d = d.dropna(subset=["c"]).drop_duplicates("d", keep="last").astype({k: "float32" for k in "ohlca"} | {"v": "float64"})
            d.insert(0, "s", s)
            return s, d, [m.get("longName") or m.get("shortName") or "", m.get("exchangeName"), m.get("instrumentType"), m.get("firstTradeDate"),
                          [[int(v["date"]), v["numerator"], v["denominator"]] for v in (x.get("events", {}).get("splits") or {}).values()]]
        except Exception as e:
            why = why or type(e).__name__
            time.sleep(4 * (k + 1))
    return s, None, why


def px(out: Path) -> None:
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(bars, J["etf"] + J["syms"]))
    miss = {s: w for s, d, w in got if d is None}
    print("받음", len(got) - len(miss), "못 받음", len(miss), flush=True)
    df = pd.concat([d for _, d, _ in got if d is not None], ignore_index=True)
    df["s"] = df.s.astype("category")
    print(len(df), "줄", df.d.min(), df.d.max(), flush=True)
    lock(out, "px", table(df))
    lock(out, "pxinfo", json.dumps(dict(miss=miss, info={s: w for s, d, w in got if d is not None})).encode())


def sget(u: str, tries: int = 5):
    for k in range(tries):
        try:
            r = requests.get(u, headers=SEC, timeout=60)
            if r.ok:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return None


def ciks() -> dict[str, int]:
    c = dict(J["cik"])
    r = sget("https://www.sec.gov/files/company_tickers.json")
    for v in (r.json().values() if r else ()):
        c.setdefault(v["ticker"].replace("-", "."), v["cik_str"])
    return {s: int(c[s]) for s in J["syms"] if s in c}


def sec(out: Path) -> None:
    def one(t):
        s, c = t
        r = sget(f"https://data.sec.gov/submissions/CIK{c:010d}.json")
        if not r:
            return [], None
        j = r.json()
        parts = [j["filings"]["recent"]]
        for f in j["filings"].get("files", []):
            if f["filingTo"] >= "2004":
                q = sget("https://data.sec.gov/submissions/" + f["name"])
                parts += [q.json()] if q else []
        rows = [(s, form, at, items) for p in parts for form, at, items in zip(p.get("form", []), p.get("acceptanceDateTime", []), p.get("items", []))
                if form in ("8-K", "8-K/A", "10-Q", "10-K", "10-Q/A", "10-K/A", "SC 13D", "SC 13G", "424B5", "S-4", "25-NSE", "15-12B", "NT 10-Q", "NT 10-K")]
        time.sleep(.2)
        return rows, [s, c, j.get("name"), j.get("sic"), j.get("sicDescription"), j.get("fiscalYearEnd"), j.get("category")]
    todo = list(ciks().items())
    with ThreadPoolExecutor(3) as ex:
        got = list(ex.map(one, todo))
    df = pd.DataFrame([r for g, _ in got for r in g], columns=["s", "form", "at", "items"])
    print("SEC", len(todo), "개 회사", len(df), "건", flush=True)
    lock(out, "sec", table(df))
    lock(out, "secinfo", json.dumps([i for _, i in got if i]).encode())


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    for kind in sys.argv[1].split(","):
        t = time.time()
        {"px": px, "sec": sec}[kind](o)
        print(kind, f"{time.time() - t:.0f}초", flush=True)
