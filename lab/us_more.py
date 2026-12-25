"""미장 연구: 더 쓸 만한 공개 자료 찾아보기와 모으기.

    python lab/us_more.py <종류> <나갈 폴더>
xpeek, xpeek2: 허깅페이스의 1분봉·과거 시세 묶음, 하버드 데이터버스의 내부자 매매 자료가 어떻게 생겼는지(크기·종목·기간)만 확인
"""
import json
import sys
from pathlib import Path

import requests

from us_fetch import UA, lock

HF = "https://huggingface.co"
GONE = "TWTR YHOO EMC SIVB BBBY FRC LNKD MON TWX CELG AGN RHT XLNX ATVI ANSS VMW PXD SPLK HZNP SGEN ABMD CTXS MXIM ALXN TIF WCG STI BBT DNKN GRUB SBNY SAVE WE NKLA HTZ CHK PCG AMR".split()


def tree(ds: str, path: str = "") -> list:
    u, got = f"{HF}/api/datasets/{ds}/tree/main{'/' + path if path else ''}?recursive=true&limit=1000", []
    while u and len(got) < 5000:
        r = requests.get(u, headers=UA, timeout=60)
        if not r.ok:
            return got + [dict(path=f"오류 {r.status_code} {r.text[:200]}", size=0)]
        got += [dict(path=x["path"], size=x.get("size", 0)) for x in r.json() if x["type"] == "file"]
        u = r.links.get("next", {}).get("url")
    return got


def xpeek(out: Path) -> None:
    import duckdb
    got = {}
    con = duckdb.connect()
    con.sql("install httpfs; load httpfs;")

    def q(name, s):
        try:
            got[name] = con.sql(s).df().astype(str).to_dict("list")
        except Exception as e:
            got[name] = repr(e)[:400]
        print(name, str(got[name])[:600], flush=True)
    t = tree("mito0o852/OHLCV-1m")
    got["m1_tree"] = [(x["path"], round(x["size"] / 1e6)) for x in t]
    print(got["m1_tree"][:5], got["m1_tree"][-5:], flush=True)
    m1 = f"{HF}/datasets/mito0o852/OHLCV-1m/resolve/main/data/ohlcv_"
    for m in ("2010-06", "2015-06", "2019-06", "2022-06", "2025-06"):
        u = next((x["path"] for x in t if m in x["path"]), None)
        if not u:
            continue
        f = f"'{HF}/datasets/mito0o852/OHLCV-1m/resolve/main/{u}'"
        q(f"m1_{m}", f"select count(*) n, count(distinct ticker) s, min(timestamp) a, max(timestamp) b from {f}")
        q(f"m1_{m}_gone", f"select ticker, count(*) n, min(close) lo, max(close) hi, sum(volume) v from {f} where ticker in ({','.join(repr(x) for x in GONE)}) group by 1 order by 1")
        q(f"m1_{m}_aapl", f"select substr(cast(timestamp as varchar),1,10) d, count(*) n, min(timestamp) a, max(timestamp) b, first(open order by timestamp) o, last(close order by timestamp) c, sum(volume) v from {f} where ticker='AAPL' group by 1 order by 1 limit 6")
    got["fnspid"] = [(x["path"], round(x["size"] / 1e6, 1)) for x in tree("Zihan1004/FNSPID")][:60]
    print(got["fnspid"], flush=True)
    for w in ("delisted stocks", "survivorship", "us stocks daily", "stock prices daily", "insider trading", "form 4", "short interest", "analyst estimates", "earnings surprise", "options implied volatility"):
        try:
            r = requests.get(f"{HF}/api/datasets", params=dict(search=w, limit=40, sort="downloads", direction=-1), headers=UA, timeout=60).json()
            got["hf_" + w] = [(x["id"], x.get("downloads"), x.get("gated"), str(x.get("lastModified"))[:10]) for x in r]
        except Exception as e:
            got["hf_" + w] = repr(e)[:200]
        print(w, got["hf_" + w], flush=True)
    for doi in ("doi:10.7910/DVN/VH6GVH",):
        try:
            r = requests.get("https://dataverse.harvard.edu/api/datasets/:persistentId/", params=dict(persistentId=doi), headers=UA, timeout=90)
            j = r.json()["data"]["latestVersion"]
            got["dv"] = dict(v=str(j.get("versionNumber")), date=j.get("releaseTime"), lic=str(j.get("license")), files=[(f["dataFile"]["id"], f["dataFile"]["filename"], round(f["dataFile"]["filesize"] / 1e6, 1)) for f in j["files"]])
        except Exception as e:
            got["dv"] = repr(e)[:400]
        print(str(got["dv"])[:3000], flush=True)
    lock(out, "xpeek", json.dumps(got).encode())


def xpeek2(out: Path) -> None:
    """내부자 매매·공매도 잔고·실적 깜짝·일봉 묶음의 모양"""
    import duckdb
    con, got = duckdb.connect(), {}
    con.sql("install httpfs; load httpfs;")
    for ds in ("ZipLime/insider-trading", "mikhailmakeev/sec-form4-insider-trading", "CyberMax-tools/sec-form4-insider-transactions", "JohnVeds15/sec-form4-insider-clusters", "THULab/sec_form4_insider_transactions",
               "clearfeedlabs/sec-form4-insider-open-market-purchases", "bitemporal/sec-form4-insider-buying-clusters", "sovai/earnings_surprise", "FinzData/finra-short-interest", "ZipLime/us-short-interest", "younginpiniti/us-stocks-daily-all", "vessel888/us-stocks-daily-all"):
        g = got[ds] = {}
        t = tree(ds)
        g["tree"] = [(x["path"], round(x["size"] / 1e6, 1)) for x in t][:80]
        r = requests.get(f"{HF}/datasets/{ds}/resolve/main/README.md", headers=UA, timeout=60)
        g["readme"] = r.text[:3500] if r.ok else str(r.status_code)
        fs = sorted((x for x in t if x["path"].endswith((".parquet", ".csv", ".csv.gz"))), key=lambda x: -x["size"])[:3]
        for x in fs:
            u = f"{HF}/datasets/{ds}/resolve/main/{x['path']}"
            rd = f"read_parquet('{u}')" if u.endswith(".parquet") else f"read_csv_auto('{u}', sample_size=2000, ignore_errors=true)"
            try:
                g[x["path"]] = dict(cols=con.sql(f"describe select * from {rd}").df()[["column_name", "column_type"]].astype(str).values.tolist(), n=int(con.sql(f"select count(*) from {rd}").fetchone()[0]) if x["size"] < 9e8 else None, head=con.sql(f"select * from {rd} limit 3").df().astype(str).to_dict("list"))
            except Exception as e:
                g[x["path"]] = repr(e)[:300]
        print(ds, json.dumps(g)[:1500], flush=True)
    lock(out, "xpeek2", json.dumps(got).encode())


def xfinra(out: Path) -> None:
    """날마다 장외 공매도 거래량, 지금은 없는 종목까지 모두(장외 거래 2만 주 이상)"""
    import io
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    from us_fetch import table

    def one(d):
        fr = []
        for f in (["CNMS"] if d >= "20180801" else ["FNSQ", "FNYX", "FNQC"]):
            for k in range(3):
                try:
                    r = requests.get(f"https://cdn.finra.org/equity/regsho/daily/{f}shvol{d}.txt", headers=UA, timeout=40)
                    if r.ok:
                        x = pd.read_csv(io.StringIO(r.text), sep="|", dtype=str, on_bad_lines="skip")
                        fr.append(pd.DataFrame(dict(s=x.Symbol, sv=pd.to_numeric(x.ShortVolume, errors="coerce"), se=pd.to_numeric(x.get("ShortExemptVolume"), errors="coerce"), tv=pd.to_numeric(x.TotalVolume, errors="coerce"))))
                    break
                except (requests.RequestException, ValueError, AttributeError, KeyError, TypeError):
                    time.sleep(3 * (k + 1))
        if not fr:
            return None
        g = pd.concat(fr).groupby("s", as_index=False).sum()
        g = g[(g.tv >= 20000)]
        g.insert(0, "d", int(d))
        return g.astype({"sv": "float32", "se": "float32", "tv": "float32", "d": "int32"})
    for a, b in (("2009-08-03", "2013-12-31"), ("2014-01-01", "2018-07-31"), ("2018-08-01", "2021-12-31"), ("2022-01-01", "2023-12-31"), ("2024-01-01", str(pd.Timestamp.now().date()))):
        days = [d.strftime("%Y%m%d") for d in pd.bdate_range(a, b)]
        with ThreadPoolExecutor(6) as ex:
            got = [g for g in ex.map(one, days) if g is not None]
        d = pd.concat(got, ignore_index=True)
        d["s"] = d.s.astype("category")
        print(a, len(got), len(d), d.s.nunique(), flush=True)
        lock(out, f"xfin_{a[:4]}", table(d))


def xins(out: Path) -> None:
    """내부자 매매 신고(폼 4) 가운데 시장에서 사고판 것. ZipLime/insider-trading(Apache-2.0, 원자료는 SEC EDGAR), 접수 시각 기준"""
    import duckdb
    from huggingface_hub import snapshot_download

    from us_fetch import table
    p = snapshot_download("ZipLime/insider-trading", repo_type="dataset", allow_patterns=["data/transactions/*", "data/transactions/**"], local_dir="/tmp/zl", max_workers=8)
    con = duckdb.connect()
    src = f"read_parquet('{p}/data/transactions/*/*/*.parquet', union_by_name=true, hive_partitioning=true)"
    c = con.sql(f"describe select * from {src}").df()
    print(c[["column_name", "column_type"]].astype(str).values.tolist(), flush=True)
    print(con.sql(f"select transaction_code, table_number, count(*) n from {src} group by 1,2 order by 3 desc limit 12").df(), flush=True)
    have = set(c.column_name)
    want = [k for k in "ticker issuer_cik insider_cik transaction_code transaction_date knowledge_date shares price shares_owned_after primary_role is_10b5_1 price_quality amendment_status form_type is_director is_officer is_ten_percent_owner".split() if k in have]
    d = con.sql(f"select {','.join(want)} from {src} where transaction_code in ('P','S') and cast(table_number as varchar) in ('I','1')").df()
    print(len(d), d.head(3).astype(str).to_dict("list"), flush=True)
    for k in d.columns:
        if d[k].dtype == object or str(d[k].dtype).startswith("str"):
            d[k] = d[k].astype(str).astype("category")
    for k in ("shares", "price", "shares_owned_after"):
        d[k] = d[k].astype("float64").astype("float32")
    lock(out, "xins", table(d))


def xpeek3(out: Path) -> None:
    """ZipLime의 시점별 자료(8-K 항목, 재무, 13F, 종목 대조표)가 어떻게 생겼는지"""
    import collections

    import duckdb
    con, got = duckdb.connect(), {}
    con.sql("install httpfs; load httpfs;")
    for ds in ("ZipLime/security-master", "ZipLime/sec-8k-events", "ZipLime/company-fundamentals", "ZipLime/institutional-portfolio-13f", "ZipLime/sec-fundamentals-pit"):
        g = got[ds] = {}
        t = tree(ds)
        by = collections.defaultdict(list)
        for x in t:
            if x["path"].endswith(".parquet"):
                by["/".join(x["path"].split("/")[:2])].append(x)
        g["dirs"] = {k: (len(v), round(sum(x["size"] for x in v) / 1e6, 1), v[0]["path"], v[-1]["path"]) for k, v in by.items()}
        print(ds, g["dirs"], flush=True)
        for k, v in by.items():
            u = f"{HF}/datasets/{ds}/resolve/main/{v[len(v) // 2]['path']}"
            try:
                g[k] = dict(cols=con.sql(f"describe select * from read_parquet('{u}')").df()[["column_name", "column_type"]].astype(str).values.tolist(), n=int(con.sql(f"select count(*) n from read_parquet('{u}')").df().n[0]), head=con.sql(f"select * from read_parquet('{u}') limit 3").df().astype(str).to_dict("list"))
            except Exception as e:
                g[k] = repr(e)[:300]
        r = requests.get(f"{HF}/datasets/{ds}/resolve/main/README.md", headers=UA, timeout=60)
        g["readme"] = r.text[:60000] if r.ok else str(r.status_code)
    lock(out, "xpeek3", json.dumps(got).encode())


def xzip(out: Path) -> None:
    """ZipLime(Apache-2.0, 원자료는 SEC EDGAR)의 시점별 자료: 회사 번호와 기호의 짝, 8-K 항목별 접수 시각, 보고된 그대로의 재무, 기관 보유(13F) 요약"""
    import duckdb
    from huggingface_hub import snapshot_download

    from us_fetch import table
    con = duckdb.connect()

    def get(ds, pat):
        return snapshot_download(f"ZipLime/{ds}", repo_type="dataset", allow_patterns=[pat], local_dir=f"/tmp/{ds}", max_workers=8)

    def cat(d):
        for k in d.columns:
            if d[k].dtype == object or str(d[k].dtype).startswith("str"):
                d[k] = d[k].astype(str).astype("category")
            elif str(d[k].dtype) == "float64":
                d[k] = d[k].astype("float32")
        return d
    p = get("security-master", "data/*/*.parquet")
    lock(out, "zid", table(cat(con.sql(f"select cik, value ticker, valid_from a, valid_to b, observations n, sources from '{p}/data/identifiers/*.parquet' where kind='ticker'").df())))
    lock(out, "zcus", table(cat(con.sql(f"select cusip, ticker, cik, first_seen a, last_seen b, looks_like_fund fund, issuer_name nm from '{p}/data/cusip_map/*.parquet'").df())))
    p = get("sec-8k-events", "data/items/*.parquet")
    d = con.sql(f"select cik, item_code item, knowledge_date k, knowledge_estimated est from '{p}/data/items/*.parquet' where not is_amendment and item_code<>'9.01'").df()
    print("8-K 항목", len(d), flush=True)
    lock(out, "z8k", table(cat(d)))
    p = get("company-fundamentals", "data/fundamentals_wide/**")
    c = [x for x in con.sql(f"describe select * from read_parquet('{p}/data/fundamentals_wide/*/*.parquet', hive_partitioning=true)").df().column_name if x not in ("period_kind", "currency", "period_year", "shares_outstanding_quality", "filed_date", "comprehensive_income", "temporary_equity", "noncontrolling_interest", "net_income_to_noncontrolling")]
    d = con.sql(f"select {','.join(c)} from read_parquet('{p}/data/fundamentals_wide/*/*.parquet', hive_partitioning=true) where currency='USD'").df()
    print("재무", d.shape, flush=True)
    lock(out, "zfun", table(cat(d)))
    p = get("institutional-portfolio-13f", "data/features/**")
    d = con.sql(f"select knowledge_date k, ticker, issuer_cik cik, period_of_report q, n_managers nm, n_new nn, n_exits nx, n_increased ni, n_decreased nd, pct_reported pr, shares_total sh, shares_change_qoq dq from read_parquet('{p}/data/features/*/*.parquet', hive_partitioning=true) where pct_reported>=0.6").df()
    print("13F", d.shape, flush=True)
    lock(out, "z13f", table(cat(d)))


def xnow(out: Path) -> None:
    """공개 분봉이 끝나는 2026년 3월 뒤를 이을 일봉: 요즘 거래되는 모든 기호(FINRA 파일에 나온 것)의 2025년 6월부터 지금까지(야후 차트, 분할만 반영된 값)"""
    import io
    import re
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import pandas as pd

    from us_fetch import table

    seen = {}
    for d in pd.bdate_range("2026-03-02", pd.Timestamp.now().normalize(), freq="BMS").strftime("%Y%m%d").tolist() + pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=6).strftime("%Y%m%d").tolist():
        for add in range(3):
            q = (pd.Timestamp(d) + pd.offsets.BDay(add)).strftime("%Y%m%d")
            r = requests.get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{q}.txt", headers=UA, timeout=40)
            if r.ok:
                x = pd.read_csv(io.StringIO(r.text), sep="|", dtype=str, on_bad_lines="skip", keep_default_na=False)      # 기호 NA를 빈칸으로 읽지 않게
                v = pd.to_numeric(x.TotalVolume, errors="coerce")
                for a, b in zip(x.Symbol, v):
                    if isinstance(a, str):
                        seen[a] = max(seen.get(a, 0), b if b == b else 0)
                break
    syms = sorted(a for a, b in seen.items() if b >= 60000 and re.fullmatch(r"[A-Z]{1,5}([./][A-Z])?", a))
    print("기호", len(syms), flush=True)
    t0 = int(pd.Timestamp("2025-06-01").timestamp())

    def one(s):
        y, why = re.sub(r"[./]", "-", s), ""
        for k in range(6):
            try:
                r = requests.get(f"https://query{1 + k % 2}.finance.yahoo.com/v8/finance/chart/{y}", timeout=40, headers=UA, params=dict(period1=t0, period2=int(time.time()), interval="1d", events="div,split"))
                j = r.json()["chart"]
                if j.get("error"):
                    why = str(j["error"].get("code"))
                    if r.status_code == 404 or "Not Found" in why:
                        return s, None, why
                    raise ValueError(why)
                x = j["result"][0]
                if "timestamp" not in x:
                    return s, None, "빈 자료"
                q, m = x["indicators"]["quote"][0], x["meta"]
                d = pd.DataFrame(dict(d=pd.to_datetime(np.array(x["timestamp"]) + m.get("gmtoffset", 0), unit="s").strftime("%Y%m%d").astype(int), o=q["open"], h=q["high"], l=q["low"], c=q["close"], v=q["volume"]))
                d = d.dropna(subset=["c"]).drop_duplicates("d", keep="last").astype({k: "float32" for k in "ohlc"} | {"v": "float64"})
                d.insert(0, "s", s)
                e = x.get("events", {})
                return s, d, dict(kind=m.get("instrumentType"), ex=m.get("exchangeName"), first=m.get("firstTradeDate"), split=[[int(v["date"]), v["numerator"], v["denominator"]] for v in (e.get("splits") or {}).values()], div=[[int(v["date"]), v["amount"]] for v in (e.get("dividends") or {}).values()])
            except Exception as e:  # noqa: BLE001
                why = why or type(e).__name__
                time.sleep(4 * (k + 1))
        return s, None, why
    with ThreadPoolExecutor(5) as ex:
        got = list(ex.map(one, syms))
    ok = [(s, d, w) for s, d, w in got if d is not None]
    print("받음", len(ok), "못 받음", len(got) - len(ok), flush=True)
    df = pd.concat([d for _, d, _ in ok], ignore_index=True)
    df["s"] = df.s.astype("category")
    lock(out, "xnow", table(df))
    lock(out, "xnowinfo", json.dumps(dict(miss={s: w for s, d, w in got if d is None}, info={s: w for s, _, w in ok})).encode())


def xlong(out: Path) -> None:
    """장기 연구용: 1926년부터의 켄 프렌치 포트폴리오(달), 공개 요인 자료(Open Source Asset Pricing, JKP), 실러 자료, 지수·ETF 긴 시세(배당 포함), 연준 지표. 안 되는 곳은 건너뜀"""
    import base64
    import io
    import subprocess
    import time
    import zipfile

    import pandas as pd

    from us_fetch import table

    got = {}

    def grab(name, u, zipped=False):
        for k in range(2):
            try:
                r = requests.get(u, headers={} if name.startswith("fred") else UA, timeout=(10, 60))
                if not r.ok:
                    print(name, r.status_code, flush=True)
                    return
                if zipped:
                    z = zipfile.ZipFile(io.BytesIO(r.content))
                    got[name] = z.read(z.namelist()[0]).decode("latin1")
                else:
                    got[name] = r.text if not u.endswith((".xls", ".xlsx")) else base64.b64encode(r.content).decode()
                print(name, len(got[name]), flush=True)
                return
            except (requests.RequestException, ValueError, zipfile.BadZipFile) as e:
                print(name, type(e).__name__, flush=True)
                time.sleep(4)
    ff = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    for f in ("F-F_Research_Data_Factors", "F-F_Research_Data_5_Factors_2x3", "F-F_Momentum_Factor", "F-F_LT_Reversal_Factor", "Portfolios_Formed_on_ME", "Portfolios_Formed_on_BE-ME", "Portfolios_Formed_on_OP", "Portfolios_Formed_on_INV", "Portfolios_Formed_on_E-P", "Portfolios_Formed_on_CF-P", "Portfolios_Formed_on_D-P",
              "10_Portfolios_Prior_12_2", "10_Portfolios_Prior_60_13", "Portfolios_Formed_on_AC", "Portfolios_Formed_on_BETA", "Portfolios_Formed_on_NI", "Portfolios_Formed_on_VAR", "Portfolios_Formed_on_RESVAR", "25_Portfolios_ME_Prior_12_2", "25_Portfolios_5x5", "25_Portfolios_ME_OP_5x5", "25_Portfolios_ME_INV_5x5", "25_Portfolios_BEME_OP_5x5",
              "25_Portfolios_OP_INV_5x5", "32_Portfolios_ME_BEME_OP_2x4x4", "32_Portfolios_ME_OP_INV_2x4x4", "10_Industry_Portfolios", "12_Industry_Portfolios", "49_Industry_Portfolios", "25_Portfolios_ME_NI_5x5", "25_Portfolios_ME_VAR_5x5"):
        grab("ff_" + f, ff + f + "_CSV.zip", True)
    grab("ff_daily3", ff + "F-F_Research_Data_Factors_daily_CSV.zip", True)
    for i in "TB3MS GS10 GS1 AAA BAA USREC CPIAUCSL UNRATE T10Y3M INDPRO FEDFUNDS M2SL".split():
        grab("fred_" + i, f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}&cosd=1900-01-01")
    grab("shiller", "http://www.econ.yale.edu/~shiller/data/ie_data.xls")
    for w in ("vw_cap", "vw"):
        for u in (f"https://jkpfactors.s3.amazonaws.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5B{w}%5D.zip", f"https://jkpfactors.com/data/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5B{w}%5D.zip"):
            grab("jkp_" + w, u, True)
            if "jkp_" + w in got:
                break
    lock(out, "xlong", json.dumps(got).encode())
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openassetpricing"], check=False)
    try:
        import openassetpricing as oap
        a = oap.OpenAP()
        print(a.list_port(), flush=True)
        lock(out, "oap_doc", table(a.dl_signal_doc("pandas").astype(str)))
        for nm in ("op", "deciles_vw", "ex_nyse_p20_me", "quintiles_vw"):
            try:
                d = a.dl_port(nm, "pandas")
                print(nm, d.shape, d.columns.tolist(), flush=True)
                for c in d.columns:
                    if d[c].dtype == object or str(d[c].dtype).startswith("str"):
                        d[c] = d[c].astype(str).astype("category")
                lock(out, "oap_" + nm, table(d))
            except Exception as e:  # noqa: BLE001
                print(nm, repr(e)[:300], flush=True)
    except Exception as e:  # noqa: BLE001
        print("oap", repr(e)[:300], flush=True)
    fr = []
    for y in "^GSPC ^SP500TR ^IXIC ^NDX ^XNDX ^DJI ^RUT ^VIX ^TNX ^IRX SPY QQQ RSP IWM MDY DIA VTI VOO IVV XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC SMH SOXX IGV IBB XBI MTUM QUAL USMV VLUE SIZE SPHQ SPLV SPMO SPHB COWZ MOAT SCHD VIG VYM NOBL DVY DGRO PKW SYLD PRF CALF QMOM IMTM TLT IEF SHY AGG LQD HYG GLD VEA EEM EFA VNQ VFINX VTSMX KRW=X BRK-A BRK-B".split():
        for k in range(4):
            try:
                r = requests.get(f"https://query{1 + k % 2}.finance.yahoo.com/v8/finance/chart/{y}", timeout=40, headers=UA, params=dict(period1=-1577923200, period2=int(time.time()), interval="1d", events="div,split"))
                x = r.json()["chart"]["result"][0]
                q = x["indicators"]
                fr.append(pd.DataFrame(dict(s=y, d=pd.to_datetime(pd.Series(x["timestamp"], dtype="int64") + x["meta"].get("gmtoffset", 0), unit="s").dt.strftime("%Y%m%d").astype(int), c=q["quote"][0]["close"], a=(q.get("adjclose") or [{}])[0].get("adjclose") or q["quote"][0]["close"])).dropna())
                break
            except Exception as e:  # noqa: BLE001
                print(y, type(e).__name__, flush=True)
                time.sleep(3 * (k + 1))
    d = pd.concat(fr, ignore_index=True)
    print("시세", d.s.nunique(), len(d), flush=True)
    lock(out, "xlongpx", table(d))


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]](o)
