"""연구용 과거 자료 모으기(앱 화면에는 쓰지 않음). 조회만 합니다.

min: 과거 추천 종목의 5분봉(scanner/assets/min_want.csv.gz에 적힌 날짜·종목만). 사는 가격과 시점을 연구하는 데 씁니다.
us : 미국 주요 종목·지수의 일봉. 국내 종목과의 연결을 연구하는 데 씁니다.
결과는 flows 브랜치의 min/, us/ 에 쌓입니다.
"""
from __future__ import annotations

import gzip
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


FRED = "CPIAUCNS CPILFENS CPIAUCSL CPILFESL PCEPILFE PAYEMS UNRATE PPIFIS RSAFS DGS2 DGS10 DGS3MO T5YIE T10YIE DFF BAMLH0A0HYM2 DTWEXBGS VIXCLS".split()
DATES = {"CPI": 10, "JOBS": 50, "PPI": 46, "PCE": 54, "RETAIL": 9, "GDP": 53, "FOMC": 101}      # 세인트루이스 연준의 발표 묶음 번호


def macro(fb: Path) -> None:
    """미국 경제 지표 값과 발표일, 발표 직전 물가 예측치(클리블랜드 연준). 모두 공개 자료."""
    out = fb / "macro"
    out.mkdir(exist_ok=True)

    def get(u, **p):
        for k in range(4):
            try:
                r = requests.get(u, params=p, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
                if r.ok:
                    return r.content
                print("  ", u.split("/")[2], p, r.status_code, flush=True)
            except requests.RequestException as e:
                print("  ", u.split("/")[2], p, type(e).__name__, flush=True)
            time.sleep(4 * (k + 1))
        return b""
    for x in FRED:
        b = get("https://fred.stlouisfed.org/graph/fredgraph.csv", id=x, cosd="2012-01-01")
        print(x, len(b), b[-40:].decode(errors="ignore").strip().replace("\n", " "), flush=True)
        if b[:16].lower().startswith((b"observation_date", b"date")):
            (out / f"fred_{x}.csv").write_bytes(b)
    for n, rid in DATES.items():
        b = get("https://alfred.stlouisfed.org/release/downloaddates", rid=rid, ff="txt")
        print(n, len(b), b[-60:].decode(errors="ignore").strip().replace("\n", " "), flush=True)
        if b and b"<html" not in b[:300].lower():
            (out / f"dates_{n}.txt").write_bytes(b)
    for f in ("nowcast_month.json", "nowcast_year.json", "nowcast_quarter.json"):
        b = get(f"https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/{f}")
        print(f, len(b), b[:80], flush=True)
        if b[:1] in (b"[", b"{"):
            (out / f).write_bytes(b)
    print("올림", push(fb, "경제 지표(연구용)"), flush=True)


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
    {"us": us, "macro": macro}[kind](fb) if kind in ("us", "macro") else minutes(Kis(), fb)
