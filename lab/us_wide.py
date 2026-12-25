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


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]](o)
