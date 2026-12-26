"""연구용 과거 자료 모으기(앱 화면에는 쓰지 않음). 조회만 합니다.

min: 과거 추천 종목의 5분봉(scanner/assets/min_want.csv.gz에 적힌 날짜·종목만). 사는 가격과 시점을 연구하는 데 씁니다.
us : 미국 주요 종목·지수의 일봉. 국내 종목과의 연결을 연구하는 데 씁니다.
dart: 옛 공시 제목(2012-10~2017-12, 주요사항보고·거래소공시). 호재 공시 뒤의 움직임을 더 긴 기간으로 배우고 시험하는 데 씁니다.
결과는 flows 브랜치의 min/, us/ 에 쌓입니다.
"""
from __future__ import annotations

import gzip
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from .flows import KST, push, quiet
from .kis import Kis, KisError

US = """NVDA AVGO MU AMD TSM ASML AMAT LRCX KLAC INTC QCOM MRVL ARM SMCI WDC STX TXN ON MCHP TER ONTO AMKR ENTG COHR LITE CIEN GLW AAOI CRDO ALAB ANET DELL HPE
TSLA GM F RIVN MBLY APTV ALB SQM QS ENPH FSLR RUN SEDG PLUG BE FCEL ISRG ROK SYM SERV PATH
GEV ETN PWR VRT HUBB CEG VST NRG CCJ LEU BWXT OKLO SMR NNE XOM CVX SLB HAL LNG KMI FCX SCCO NUE CLF AA MP DOW LYB
LMT RTX NOC GD LHX KTOS AVAV PLTR BA GE HWM RKLB ASTS LUNR LLY NVO MRNA PFE VRTX REGN AMGN GILD BIIB ALNY VKTX CRSP ILMN TMO DHR
AAPL MSFT GOOGL META AMZN ORCL CRM SNOW NOW ADBE CRWD PANW IBM IONQ RGTI QBTS COIN MSTR HOOD SQ PYPL NFLX DIS SPOT RBLX EA TTWO WBD
EL ELF ULTA KO PEP MCD NKE LULU WMT COST CPNG DAL UAL CCL BKNG ABNB ZIM MATX FDX UPS CAT DE JPM GS BLK
SPY QQQ IWM SOXX SMH XBI IBB LIT URA NLR BOTZ ITA TAN ICLN XLE XLF XLV XLU XLK KWEB FXI EWY EWJ EWT GDX SLX COPX REMX ARKK HACK JETS KORU
^GSPC ^IXIC ^SOX ^VIX ^TNX KRW=X JPY=X DX-Y.NYB CL=F NG=F HG=F GC=F SI=F BTC-USD ETH-USD NQ=F""".split()


def us(fb: Path) -> None:
    def one(s):
        for k in range(5):
            try:
                r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{s}", timeout=30, headers={"User-Agent": "Mozilla/5.0"},
                                 params=dict(period1=1356998400, period2=int(time.time()), interval="1d", events="div,split"))
                x = r.json()["chart"]["result"][0]
                q, off = x["indicators"]["quote"][0], x["meta"].get("gmtoffset", 0)
                adj = (x["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
                return [(datetime.utcfromtimestamp(t + off).strftime("%Y%m%d"), s, *v) for t, *v in
                        zip(x["timestamp"], q["open"], q["high"], q["low"], q["close"], adj, q["volume"]) if v[3]]
            except Exception:
                time.sleep(3 * (k + 1))
        return []
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, US))
    print("받지 못한 것:", [s for s, g in zip(US, got) if not g], flush=True)
    df = pd.DataFrame([r for g in got for r in g], columns=["d", "s", "o", "h", "l", "c", "a", "v"])
    print(len(df), "줄", df.d.min(), df.d.max(), df.s.nunique(), "개", flush=True)
    (fb / "us").mkdir(exist_ok=True)
    with gzip.open(fb / "us" / "daily.csv.gz", "wt") as f:
        df.to_csv(f, index=False, float_format="%.6g")
    print("올림", push(fb, "미국 일봉(연구용)"), flush=True)


def macro(fb: Path) -> None:
    """미국 물가·고용 값(미국 노동통계국 공개 API)과 발표 직전 물가 예측치(클리블랜드 연준). 모두 공개 자료."""
    import json
    out = fb / "macro"
    out.mkdir(exist_ok=True)
    ids = {"CUUR0000SA0": "cpi", "CUUR0000SA0L1E": "core", "CUSR0000SA0": "cpi_sa", "CUSR0000SA0L1E": "core_sa", "CES0000000001": "jobs", "LNS14000000": "unemp"}
    for a, z in ((2012, 2020), (2021, 2026)):
        for k in range(3):
            try:
                r = requests.post("https://api.bls.gov/publicAPI/v2/timeseries/data/", json=dict(seriesid=list(ids), startyear=str(a), endyear=str(z)), timeout=60).json()
                rows = [(ids[s["seriesID"]], x["year"], x["period"], x["value"]) for s in r["Results"]["series"] for x in s["data"]]
                print("노동통계국", a, r.get("status"), len(rows), flush=True)
                pd.DataFrame(rows, columns=["s", "y", "m", "v"]).to_csv(out / f"bls_{a}.csv", index=False)
                break
            except Exception as e:
                print("노동통계국", a, type(e).__name__, flush=True)
                time.sleep(5)
    for f in ("nowcast_month", "nowcast_year"):
        try:
            r = requests.get(f"https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/{f}.json", timeout=25, headers={"User-Agent": "Mozilla/5.0"})
            print(f, r.status_code, len(r.content), r.content[:120], flush=True)
            if r.ok and r.content[:1] in (b"[", b"{"):
                json.loads(r.content)
                (out / f"{f}.json").write_bytes(r.content)
        except Exception as e:
            print(f, type(e).__name__, flush=True)
    print("올림", push(fb, "경제 지표(연구용)"), flush=True)


def dart(fb: Path, a: str = "2012-10-01", z: str = "2017-12-31") -> None:
    """옛 공시 목록(제목만). 한 번에 석 달까지만 되므로 나눠 받습니다. 주소에 키가 있어 오류 내용은 적지 않습니다."""
    key = os.environ["DART_API_KEY"]

    def ask(q, page):
        for k in range(5):
            try:
                r = requests.get("https://opendart.fss.or.kr/api/list.json", timeout=40, params=dict(crtfc_key=key, bgn_de=q[0], end_de=q[1], pblntf_ty=q[2], page_no=page, page_count=100)).json()
            except (requests.RequestException, ValueError):
                time.sleep(3 * (k + 1))
                continue
            if r.get("status") not in ("000", "013"):        # 013 = 자료 없음
                raise SystemExit(f"공시 목록 {r.get('status')}")
            time.sleep(.25)
            return r
        raise SystemExit("공시 목록을 받지 못했습니다")
    ends = pd.date_range(a, z, freq="QE")
    jobs = [(e.to_period("Q").start_time.strftime("%Y%m%d"), e.strftime("%Y%m%d"), kind) for e in ends for kind in "BI"]
    rows, n = [], 0
    with ThreadPoolExecutor(4) as ex:
        first = list(ex.map(lambda q: ask(q, 1), jobs))
        rest = [(q, k) for q, r in zip(jobs, first) for k in range(2, int(r.get("total_page", 0) or 0) + 1)]
        print("석 달 묶음", len(jobs), "남은 쪽", len(rest), flush=True)
        for q, r in [*zip(jobs, first), *zip([q for q, _ in rest], ex.map(lambda t: ask(*t), rest))]:
            rows += [(x["rcept_dt"], x["stock_code"], q[2], x.get("corp_cls", ""), " ".join(x["report_nm"].split()), x["rcept_no"]) for x in r.get("list", []) if x.get("stock_code")]
            n += 1
    df = pd.DataFrame(rows, columns=["d", "c", "ty", "cls", "t", "no"]).drop_duplicates("no").sort_values(["d", "no"])
    print(len(df), "줄", df.d.min(), df.d.max(), df.groupby(df.d.str[:4]).size().to_dict(), flush=True)
    (fb / "lab").mkdir(exist_ok=True)
    with gzip.open(fb / "lab" / "dart_old.csv.gz", "wt", encoding="utf-8") as f:
        df.to_csv(f, index=False, header=False)
    print("올림", push(fb, "옛 공시 제목(연구용)"), flush=True)


def minutes(kis: Kis, fb: Path, chunk: int = 400) -> None:
    want = pd.read_csv(Path(__file__).resolve().parent / "assets" / "min_want.csv.gz", dtype=str)
    out = fb / "min"
    out.mkdir(exist_ok=True)
    have = set()
    for f in out.glob("*.csv.gz"):
        x = pd.read_csv(f, usecols=["d", "c"], dtype=str).drop_duplicates()
        have |= set(zip(x.d, x.c))
    todo = [t for t in zip(want.d, want.c) if t not in have][::-1]     # 최근 것부터
    print(f"남은 것 {len(todo)} / {len(want)}", flush=True)
    kis.delay, t0 = .07, time.time()
    kis._login()
    while todo and not quiet(datetime.now(KST)) and time.time() - t0 < 5.3 * 3600:
        part, todo = todo[:chunk], todo[chunk:]
        errs: dict[str, int] = {}

        def job(t):
            try:
                return [(t[0], t[1], *b) for b in kis.minutes(t[1], t[0])]
            except KisError as e:
                errs[str(e)[:60]] = errs.get(str(e)[:60], 0) + 1
                return None
        with ThreadPoolExecutor(24) as ex:
            got = list(ex.map(job, part))
        rows = [r for g in got if g for r in g]
        if rows:
            with gzip.open(out / f"m{datetime.now(KST):%Y%m%d%H%M%S}.csv.gz", "wt") as f:
                pd.DataFrame(rows, columns=["d", "c", "t", "o", "h", "l", "p", "v"]).to_csv(f, index=False)
        ok = push(fb, f"과거 5분봉 {len(part)}건(연구용)")
        print(f"  {part[0][0]}~{part[-1][0]}: {sum(bool(g) for g in got)}/{len(part)} 받음, 빈 것 {sum(g == [] for g in got)}, {len(rows)}줄, 간격 {kis.delay:.2f}초, "
              f"{int(time.time() - t0)}초, 올림 {ok}", list(errs.items())[:2], flush=True)
        if not any(got):
            print("  더 옛날 자료는 주지 않는 것으로 보고 멈춥니다.", flush=True)
            break


if __name__ == "__main__":
    kind, fb = sys.argv[1], Path(sys.argv[2])
    {"us": us, "macro": macro, "dart": dart}[kind](fb) if kind in ("us", "macro", "dart") else minutes(Kis(), fb)
