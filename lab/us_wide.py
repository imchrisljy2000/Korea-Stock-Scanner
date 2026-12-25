"""미장 연구: 공개 데이터셋 defeatbeta/yahoo-finance-data(허깅페이스, ODC-By)에서 실적 발표일·공시 목록·주식 수·재무·전 종목 일봉을 추립니다.

    python lab/us_wide.py <종류> <나갈 폴더>
wpeek: 표마다 크기·열·예시 / wmeta: 실적 달력, 공시 목록, 주식 수, 업종, 재무 / wpx: 거래가 충분했던 보통주 일봉
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from us_fetch import UA, lock, table

B = "https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/resolve/main/data/US/"
TMP = Path("/tmp/df")
T = "stock_profile stock_tailing_eps stock_earning_calendar stock_statement stock_prices stock_dividend_events stock_split_events stock_shares_outstanding stock_sec_filing stock_news".split()


def get(t: str) -> Path:
    TMP.mkdir(exist_ok=True)
    f = TMP / f"{t}.parquet"
    if not f.exists():
        with requests.get(B + f.name, headers=UA, timeout=600, stream=True) as r:
            r.raise_for_status()
            with open(f, "wb") as o:
                for c in r.iter_content(1 << 20):
                    o.write(c)
        print(t, f"{f.stat().st_size / 1e6:.0f}MB", flush=True)
    return f


def wpeek(out: Path) -> None:
    import pyarrow.parquet as pq
    got = {}
    for t in T:
        try:
            p = pq.ParquetFile(get(t))
            h = next(p.iter_batches(batch_size=2000)).to_pandas()
            got[t] = dict(rows=p.metadata.num_rows, schema=str(p.schema_arrow)[:1500], head=h.head(4).astype(str).to_dict("list"))
        except Exception as e:
            got[t] = repr(e)[:300]
    import duckdb
    q = lambda s: duckdb.sql(s).df().astype(str).to_dict("list")
    f = lambda t: f"'{TMP}/{t}.parquet'"
    got["q_px"] = q(f"select substr(cast(report_date as varchar),1,4) y, count(*) n, count(distinct symbol) s from {f('stock_prices')} group by 1 order by 1")
    got["q_cal"] = q(f"select substr(cast(report_date as varchar),1,4) y, count(*) n, count(distinct symbol) s from {f('stock_earning_calendar')} group by 1 order by 1")
    got["q_end"] = q(f"select substr(cast(m as varchar),1,7) y, count(*) n from (select symbol, max(report_date) m from {f('stock_prices')} group by 1) group by 1 order by 1 desc limit 40")
    for c in ("form_type", "form", "filing_type", "type"):
        try:
            got["q_form"] = q(f"select {c}, count(*) n from {f('stock_sec_filing')} group by 1 order by 2 desc limit 40")
            break
        except Exception:
            continue
    lock(out, "wpeek", json.dumps(got).encode())


def wmeta(out: Path) -> None:
    """실적 달력(2023~), 8-K·10-Q·10-K 접수 시각, 주식 수, 분기 주당이익, 업종"""
    import duckdb
    f = lambda t: f"'{get(t)}'"
    df = lambda q: duckdb.sql(q).df()
    d = df(f"select symbol s, form_type form, acceptance_date_time as ts, report_date as rd from {f('stock_sec_filing')} where form_type in ('8-K','10-Q','10-K','10-K405','20-F','40-F','S-4','SC 13D','SCHEDULE 13D','25-NSE','15-12B','NT 10-Q','NT 10-K','144') and filing_date>='2005-01-01'")
    print("공시", len(d), flush=True)
    lock(out, "wfil", table(d.astype({"s": "category", "form": "category"})))
    d = df(f"select symbol s, form_type form, substr(cast(acceptance_date_time as varchar),1,10) as d, count(*) as n from {f('stock_sec_filing')} where form_type in ('4','6-K') and filing_date>='2005-01-01' group by 1,2,3")
    lock(out, "wform4", table(d.astype({"s": "category", "form": "category", "n": "int16"})))
    a = dict(cal=df(f"select symbol as s, report_date as d, e.time as t, fiscal_quarter_ending as q from {f('stock_earning_calendar')} e"),
             sh=df(f"select symbol s, report_date d, shares_outstanding n from {f('stock_shares_outstanding')}"),
             eps=df(f"select symbol s, report_date d, cast(eps as double) e from {f('stock_tailing_eps')}"),
             prof=df(f"select symbol s, industry, sector, country, full_time_employees emp from {f('stock_profile')}"),
             div=df(f"select symbol s, report_date d, cast(amount as double) a from {f('stock_dividend_events')}"),
             spl=df(f"select symbol s, report_date d, split_factor f from {f('stock_split_events')}"))
    for k, v in a.items():
        print(k, len(v), flush=True)
        lock(out, "w" + k, table(v))


def common() -> list[str]:
    """업종이 있는 보통주 가운데 하루 거래대금(60일 가운데 값)이 3백만 달러를 넘은 적이 있는 종목"""
    import duckdb
    q = f"""with p as (select symbol s, report_date d, cast(close as double)*volume a from '{get('stock_prices')}' where report_date>='2008-01-01'),
        m as (select s, median(a) over (partition by s order by d rows between 59 preceding and current row) x from p)
        select s, max(x) x from m where s in (select symbol from '{get('stock_profile')}' where sector is not null and sector<>'' and industry not like '%Shell%') group by 1 having max(x)>3e6"""
    L = duckdb.sql(q).df().s.tolist()
    print("종목", len(L), flush=True)
    return sorted(L)


def wpx(out: Path) -> None:
    import duckdb
    L = pd.DataFrame(dict(s=common()))
    d = duckdb.sql(f"select symbol s, cast(replace(report_date,'-','') as integer) d, cast(open as float) o, cast(high as float) h, cast(low as float) l, cast(close as float) c, cast(volume as double) v from '{get('stock_prices')}' where report_date>='2007-01-01' and symbol in (select s from L) order by 1,2").df()
    d["s"] = d.s.astype("category")
    print(len(d), d.s.nunique(), d.groupby(d.d // 10000).s.nunique().to_dict(), flush=True)
    lock(out, "wpx", table(d))


def wfinra(out: Path) -> None:
    """날마다 장외 공매도 거래량(모든 종목) + 그날 거래된 종목 수(시세 자료에서 빠진 종목이 얼마나 되는지 보려고)"""
    import io
    import time
    from concurrent.futures import ThreadPoolExecutor
    L = set(common())
    L |= {s.replace("-", "/") for s in L} | {s.replace("-", ".") for s in L}

    def one(d):
        fr = []
        for f in (["CNMS"] if d >= "20180801" else ["FNSQ", "FNYX", "FNQC"]):
            for k in range(3):
                try:
                    r = requests.get(f"https://cdn.finra.org/equity/regsho/daily/{f}shvol{d}.txt", headers=UA, timeout=40)
                    if r.ok:
                        x = pd.read_csv(io.StringIO(r.text), sep="|", dtype=str, on_bad_lines="skip")
                        fr.append(pd.DataFrame(dict(s=x.Symbol, sv=pd.to_numeric(x.ShortVolume, errors="coerce"), tv=pd.to_numeric(x.TotalVolume, errors="coerce"))))
                    break
                except (requests.RequestException, ValueError, AttributeError, KeyError):
                    time.sleep(3 * (k + 1))
        if not fr:
            return None
        g = pd.concat(fr).groupby("s", as_index=False).sum()
        big = g[(g.tv > 150000) & g.s.str.fullmatch(r"[A-Z]{1,4}")]
        g = g[g.s.isin(L)]
        g.insert(0, "d", int(d))
        return g.astype({"sv": "float32", "tv": "float32"}), (int(d), len(big), int(big.s.isin(L).sum()), [s for s in big.s if s not in L] if d.endswith(("0615", "1215", "0614", "1214", "0616", "1216")) else [])
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2009-08-03", pd.Timestamp.now())]
    with ThreadPoolExecutor(6) as ex:
        got = [g for g in ex.map(one, days) if g is not None]
    d = pd.concat([g for g, _ in got], ignore_index=True)
    d["s"] = d.s.str.replace("[/.]", "-", regex=True).astype("category")
    print(len(d), d.s.nunique(), flush=True)
    lock(out, "wfinra", table(d))
    lock(out, "wfinra_cov", json.dumps([c for _, c in got]).encode())


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]](o)
