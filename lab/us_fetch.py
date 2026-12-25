"""미장 알고리즘 연구용 과거 자료(앱에는 쓰지 않음). 조회만 합니다.

px : S&P 500·나스닥 100에 2005년 뒤 한 번이라도 있었던 종목, 앱의 미장 테마 종목, 지수·ETF의 일봉(야후 차트)
sec: 미국 증권거래위원회(SEC) 공시 목록 — 실적 발표(8-K 2.02)를 비롯한 8-K와 10-Q·10-K의 접수 시각, 업종 번호
facts: SEC 재무제표 숫자(처음 제출된 값과 제출일)
insider: SEC 내부자 매매 신고(폼 4) 중 시장에서 사고판 것
nasdaq: 나스닥 실적 달력의 지난 날짜들 — 실제 이익과 예상치
finra: 미국 금융산업규제국(FINRA)의 날마다 공매도 거래량
macro: 연준 FRED 지표, 시카고옵션거래소 변동성 지수, 켄 프렌치 교수의 요인 수익률
finsaber: 야후에 없는(상장폐지) 종목을 메울 공개 연구용 일봉(허깅페이스 finsaber-team)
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


def px2(out: Path) -> None:
    """지수에서 빠진 뒤 이름이 바뀌어 명단의 기호로는 못 찾던 종목"""
    got = [bars(s) for s in "VIAV LDOS DXC GAP TNL EXE ATGE CCEP BTU NE DNB".split()]
    print({s: (len(d) if d is not None else w) for s, d, w in got}, flush=True)
    lock(out, "px2", table(pd.concat([d for _, d, _ in got if d is not None], ignore_index=True)))
    lock(out, "px2info", json.dumps({s: w for s, d, w in got if d is not None}).encode())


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


TAGS = """EarningsPerShareDiluted EarningsPerShareBasic Revenues RevenueFromContractWithCustomerExcludingAssessedTax RevenueFromContractWithCustomerIncludingAssessedTax
SalesRevenueNet SalesRevenueGoodsNet NetIncomeLoss GrossProfit OperatingIncomeLoss CostOfRevenue CostOfGoodsAndServicesSold NetCashProvidedByUsedInOperatingActivities
PaymentsToAcquirePropertyPlantAndEquipment Assets Liabilities StockholdersEquity AssetsCurrent LiabilitiesCurrent LongTermDebtNoncurrent LongTermDebt PaymentsForRepurchaseOfCommonStock
PaymentsOfDividendsCommonStock PaymentsOfDividends EntityCommonStockSharesOutstanding WeightedAverageNumberOfDilutedSharesOutstanding ResearchAndDevelopmentExpense ShareBasedCompensation
InventoryNet AccountsReceivableNetCurrent CashAndCashEquivalentsAtCarryingValue InterestExpense IncomeTaxExpenseBenefit DeferredRevenueCurrent ContractWithCustomerLiabilityCurrent
RevenueRemainingPerformanceObligation""".split()


def facts(out: Path) -> None:
    def one(t):
        s, c = t
        r = sget(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json")
        if not r:
            return []
        got = {}
        for g in r.json().get("facts", {}).values():
            for tag in TAGS:
                for u, L in (g.get(tag, {}).get("units") or {}).items():
                    for x in L:
                        k = (tag, u, x.get("start") or "", x["end"])
                        v = (x["filed"], x["val"], x.get("form"), x.get("fy"), x.get("fp"))
                        if k not in got or v[0] < got[k][0]:
                            got[k] = v
        time.sleep(.2)
        return [(s, *k, *v) for k, v in got.items()]
    with ThreadPoolExecutor(3) as ex:
        rows = [r for x in ex.map(one, ciks().items()) for r in x]
    df = pd.DataFrame(rows, columns=["s", "tag", "unit", "start", "end", "filed", "val", "form", "fy", "fp"])
    df["val"], df["fy"] = pd.to_numeric(df.val, errors="coerce").astype("float64"), pd.to_numeric(df.fy, errors="coerce")
    print("재무", df.s.nunique(), "개 회사", len(df), "줄", flush=True)
    lock(out, "facts", table(df.astype({k: "category" for k in ("s", "tag", "unit", "form", "fp")})))


def insider(out: Path) -> None:
    import zipfile
    want, got = {str(c): s for s, c in ciks().items()}, []
    for y in range(2006, 2027):
        for q in range(1, 5):
            z = None
            for d in ("structureddata", "datastandardsinnovation"):
                r = sget(f"https://www.sec.gov/files/{d}/data/insider-transactions-data-sets/{y}q{q}_form345.zip", 3)
                if r:
                    z = zipfile.ZipFile(io.BytesIO(r.content))
                    break
            if not z:
                print("없음", y, q, flush=True)
                continue
            n = {Path(k).stem.upper(): k for k in z.namelist()}
            rd = lambda k, c: pd.read_csv(z.open(n[k]), sep="\t", dtype=str, usecols=lambda x: x in c, on_bad_lines="skip")
            a = rd("SUBMISSION", ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "DOCUMENT_TYPE"])
            a["s"] = a.ISSUERCIK.str.lstrip("0").map(want)
            a = a[a.s.notna()]
            t = rd("NONDERIV_TRANS", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD", "SHRS_OWND_FOLWNG_TRANS"])
            t = t[t.TRANS_CODE.isin(["P", "S"])]
            o = rd("REPORTINGOWNER", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]).drop_duplicates("ACCESSION_NUMBER")
            got.append(a.merge(t, on="ACCESSION_NUMBER").merge(o, on="ACCESSION_NUMBER", how="left").drop(columns=["ISSUERCIK"]))
            print(y, q, len(got[-1]), flush=True)
    lock(out, "insider", table(pd.concat(got, ignore_index=True)))


def nasdaq(out: Path) -> None:
    H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

    def one(d):
        for k in range(4):
            try:
                r = requests.get("https://api.nasdaq.com/api/calendar/earnings", params=dict(date=d), headers=H, timeout=30)
                rows = ((r.json() or {}).get("data") or {}).get("rows") or []
                time.sleep(.25)
                return [dict(x, d=d) for x in rows]
            except (requests.RequestException, ValueError, AttributeError):
                time.sleep(5 * (k + 1))
        return None
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2007-01-01", pd.Timestamp.now())]
    with ThreadPoolExecutor(2) as ex:
        got = list(ex.map(one, days))
    print("못 받은 날", sum(g is None for g in got), "빈 날", sum(g == [] for g in got), flush=True)
    df = pd.DataFrame([r for g in got if g for r in g]).drop(columns=["name"], errors="ignore").astype(str)
    print(len(df), list(df.columns), df.groupby(df.d.str[:4]).size().to_dict(), flush=True)
    lock(out, "nasdaq", table(df))


def finra(out: Path) -> None:
    want = set(J["syms"]) | set(J["etf"]) | {s.replace(".", "/") for s in J["syms"]}

    def one(d):
        fr = []
        for f in (["CNMS"] if d >= "20180801" else ["FNSQ", "FNYX", "FNQC"]):
            for k in range(3):
                try:
                    r = requests.get(f"https://cdn.finra.org/equity/regsho/daily/{f}shvol{d}.txt", headers=UA, timeout=40)
                    if r.ok:
                        x = pd.read_csv(io.StringIO(r.text), sep="|", dtype=str, on_bad_lines="skip")
                        x = x[x.Symbol.isin(want)]
                        fr.append(pd.DataFrame(dict(s=x.Symbol, sv=pd.to_numeric(x.ShortVolume, errors="coerce"), tv=pd.to_numeric(x.TotalVolume, errors="coerce"))))
                    break
                except (requests.RequestException, ValueError, AttributeError, KeyError):
                    time.sleep(3 * (k + 1))
        if not fr:
            return None
        g = pd.concat(fr).groupby("s", as_index=False).sum()
        g.insert(0, "d", int(d))
        return g
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2009-08-03", pd.Timestamp.now())]
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(one, days))
    df = pd.concat([g for g in got if g is not None], ignore_index=True)
    print("날", df.d.nunique(), len(df), df.groupby(df.d // 10000).d.nunique().to_dict(), flush=True)
    df["s"] = df.s.astype("category")
    lock(out, "finra", table(df))


def nyse(out: Path) -> None:
    """뉴욕증권거래소 그룹이 무료로 공개하는 거래소 안 공매도 거래량(ftp.nyse.com/ShortData)"""
    want = set(J["syms"]) | set(J["etf"]) | {s.replace(".", "/") for s in J["syms"]} | {s.replace(".", " ") for s in J["syms"]}
    seen = {}

    def one(a):
        m, d = a
        for k in range(3):
            try:
                r = requests.get(f"https://ftp.nyse.com/ShortData/{m}shvol/{m}shvol{d[:4]}/{m}shvol{d[:6]}/{m}shvol{d}.txt", headers=UA, timeout=60)
                if r.status_code in (403, 404):
                    return None
                r.raise_for_status()
                t = r.text
                sep = "|" if "|" in t[:400] else "\t" if "\t" in t[:400] else ","
                x = pd.read_csv(io.StringIO(t), sep=sep, dtype=str, on_bad_lines="skip")
                x.columns = [c.strip().lower().replace(" ", "").replace("_", "") for c in x.columns]
                if m not in seen:
                    seen[m] = (d, t[:300])
                    print(m, d, repr(t[:300]), flush=True)
                sy = next(c for c in x.columns if c.startswith("symbol"))
                sv = next(c for c in x.columns if c.startswith("shortvol"))
                tv = next(c for c in x.columns if c.startswith("total"))
                x = x[x[sy].str.strip().isin(want)]
                g = pd.DataFrame(dict(s=x[sy].str.strip().str.replace("[/ ]", ".", regex=True), sv=pd.to_numeric(x[sv], errors="coerce"), tv=pd.to_numeric(x[tv], errors="coerce")))
                g.insert(0, "d", int(d))
                g.insert(0, "m", m)
                return g
            except (requests.RequestException, ValueError, StopIteration, KeyError, AttributeError) as e:
                err = type(e).__name__
                time.sleep(3 * (k + 1))
        print(m, d, err, flush=True)
        return None
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2009-08-03", pd.Timestamp.now())]
    fr = []
    for m in ("NYSE", "ARCA", "Amex", "National"):
        with ThreadPoolExecutor(6) as ex:
            got = [g for g in ex.map(one, [(m, d) for d in days]) if g is not None]
        if got:
            x = pd.concat(got, ignore_index=True)
            fr.append(x)
            print(m, x.groupby(x.d // 10000).d.nunique().to_dict(), len(x), flush=True)
        else:
            print(m, "없음", flush=True)
    d = pd.concat(fr, ignore_index=True)
    lock(out, "nyse", table(d.astype({"m": "category", "s": "category"})))


def macro(out: Path) -> None:
    import zipfile
    got = {}

    def grab(name, u):
        for k in range(3):
            try:
                r = requests.get(u, headers={} if "fred" in name else UA, timeout=60)
                if r.ok:
                    got[name] = zipfile.ZipFile(io.BytesIO(r.content)) if u.endswith(".zip") else r.text
                    if u.endswith(".zip"):
                        got[name] = got[name].read(got[name].namelist()[0]).decode("latin1")
                    print(name, len(got[name]), flush=True)
                    return
                print(name, r.status_code, flush=True)
                return
            except (requests.RequestException, ValueError) as e:
                print(name, type(e).__name__, flush=True)
                time.sleep(4)
    for i in "DGS10 DGS2 DGS3MO T10Y2Y DFF BAMLH0A0HYM2 BAMLC0A0CM DBAA DAAA NFCI STLFSI4 ICSA DTWEXBGS DCOILWTICO T5YIE T10YIE USEPUINDXD WEI".split():
        grab("fred_" + i, f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}&cosd=2000-01-01")
    for i in "VIX VIX9D VIX3M VIX6M VVIX SKEW".split():
        grab("cboe_" + i, f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{i}_History.csv")
    for i in "equitypc totalpc indexpc".split():
        grab("pc_" + i, f"https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{i}.csv")
    ff = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    for n, f in dict(ff5="F-F_Research_Data_5_Factors_2x3_daily_CSV", mom="F-F_Momentum_Factor_daily_CSV", strev="F-F_ST_Reversal_Factor_daily_CSV", ind49="49_Industry_Portfolios_daily_CSV").items():
        grab("ff_" + n, ff + f + ".zip")
    lock(out, "macro", json.dumps(got).encode())


HF = "https://huggingface.co/datasets/finsaber-team/FINSABER-V2-Data/resolve/main"


def hf(part: str, y: int, columns=None) -> pd.DataFrame:
    for k in range(4):
        try:
            r = requests.get(f"{HF}/{part}/year={y}/part-000.parquet", headers=UA, timeout=600)
            r.raise_for_status()
            return pd.read_parquet(io.BytesIO(r.content), columns=columns)
        except Exception as e:
            print(part, y, type(e).__name__, flush=True)
            time.sleep(8 * (k + 1))
    raise SystemExit(f"{part} {y}년을 받지 못했습니다")


def fsample(out: Path) -> None:
    """뉴스·공시 자료의 모양을 보려고 조금만 받음 + 공시 접수일 전체 + 야후 실적 표시 시험"""
    got = {}
    for y in (2012, 2017, 2021, 2024):
        n = hf("news_items", y)
        got[f"news{y}"] = n.sample(1500, random_state=1).astype(str).to_dict("list")
        got[f"newsn{y}"] = [int(len(n)), int(n.symbol.nunique()), n.date.astype(str).str[:10].value_counts().describe().to_dict(), n.date.astype(str).str[10:].value_counts().head(20).to_dict()]
        q = hf("filingq", y)
        got[f"q{y}"] = q.sample(6, random_state=2).astype(str).to_dict("list")
        print(y, len(n), len(q), flush=True)
    fr = [hf(p_, y, ["date", "symbol", "cik", "text_len", "accession"]).assign(kind=p_[-1]) for p_ in ("filingk", "filingq") for y in range(2000, 2026)]
    d = pd.concat(fr, ignore_index=True)
    lock(out, "fdates", table(d.astype({"date": str, "symbol": str, "cik": str, "accession": str})))
    for s in ("AAPL", "F"):
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{s}", headers=UA, timeout=30, params=dict(period1=T0, period2=int(time.time()), interval="1d", events="div|split|earn"))
        got["ev" + s] = r.json()["chart"]["result"][0].get("events")
    lock(out, "fsample", json.dumps(got).encode())


def finsaber(out: Path) -> None:
    fr = []
    for y in range(2004, 2026):
        for k in range(3):
            try:
                r = requests.get(f"https://huggingface.co/datasets/finsaber-team/FINSABER-V2-Data/resolve/main/price_daily/year={y}/part-000.parquet", headers=UA, timeout=180)
                r.raise_for_status()
                d = pd.read_parquet(io.BytesIO(r.content))
                fr.append(d)
                print(y, len(d), d.symbol.nunique(), flush=True)
                break
            except Exception as e:
                print(y, type(e).__name__, flush=True)
                time.sleep(5)
    d = pd.concat(fr, ignore_index=True)
    print(list(d.columns), len(d), d.symbol.nunique(), flush=True)
    d["d"] = pd.to_datetime(d.date).dt.strftime("%Y%m%d").astype(int)
    d = d.drop(columns=["date"]).astype({k: "float32" for k in ("open", "high", "low", "close", "adjusted_close")} | {"symbol": "category"})
    lock(out, "finsaber", table(d))


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    for kind in [k for k in sys.argv[1].split(",") if k in ("px", "px2", "nyse", "sec", "facts", "insider", "nasdaq", "finra", "macro", "finsaber", "fsample")]:
        t = time.time()
        globals()[kind](o)
        print(kind, f"{time.time() - t:.0f}초", flush=True)
