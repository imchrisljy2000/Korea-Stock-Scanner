"""연구용 자료 더 모으기(조회 전용, 앱 화면에는 쓰지 않음).

probe   : 각 자료를 받을 수 있는지, 언제까지 거슬러 올라가는지 확인
결과는 flows 브랜치에 종류마다 폴더 하나로 쌓입니다.

  python -m scanner.extra <종류> <flows 폴더>
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import requests

from .kis import QUOTE, Kis, KisError

KSD = "/uapi/domestic-stock/v1/ksdinfo/"


def _rows(b: dict) -> list:
    """output, output1, output2 가운데 가장 긴 목록"""
    L = [v if isinstance(v, list) else [v] for k, v in b.items() if k.startswith("output") and v]
    return max(L, key=len) if L else []


def probe(kis: Kis) -> None:
    c = "005930"
    J = dict(FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=c)
    T = []
    for d in ("20261223", "20230605", "20180605", "20150605"):
        T += [("신용 " + d, QUOTE + "daily-credit-balance", J | dict(FID_COND_SCR_DIV_CODE="20476", FID_INPUT_DATE_1=d)),
              ("대차 " + d, QUOTE + "daily-loan-trans", dict(MRKT_DIV_CLS_CODE="3", MKSC_SHRN_ISCD=c, START_DATE=str(int(d) - 10000), END_DATE=d, CTS="")),
              ("의견 " + d, QUOTE + "invest-opinion", J | dict(FID_COND_SCR_DIV_CODE="16633", FID_INPUT_DATE_1="00" + str(int(d) - 10000), FID_INPUT_DATE_2="00" + d)),
              ("거래원 " + d, QUOTE + "inquire-member-daily", J | dict(FID_INPUT_ISCD_2="00003", FID_INPUT_DATE_1=str(int(d) - 200), FID_INPUT_DATE_2=d, FID_SCTN_CLS_CODE="")),
              ("VI " + d, QUOTE + "inquire-vi-status", dict(FID_DIV_CLS_CODE="0", FID_COND_SCR_DIV_CODE="20139", FID_MRKT_CLS_CODE="0", FID_INPUT_ISCD="", FID_RANK_SORT_CLS_CODE="0", FID_INPUT_DATE_1=d, FID_TRGT_CLS_CODE="", FID_TRGT_EXLS_CLS_CODE="")),
              ("제목 " + d, QUOTE + "news-title", dict(FID_NEWS_OFER_ENTP_CODE="", FID_COND_MRKT_CLS_CODE="", FID_INPUT_ISCD=c, FID_TITL_CNTT="", FID_INPUT_DATE_1="00" + d, FID_INPUT_HOUR_1="000000", FID_RANK_SORT_CLS_CODE="", FID_INPUT_SRNO="")),
              ("증시자금 " + d, QUOTE + "mktfunds", dict(FID_INPUT_DATE_1=d)),
              ("의무보유 " + d, KSD + "mand-deposit", dict(T_DT=d, SHT_CD="", F_DT=str(int(d) - 100), CTS="")),
              ("상장 " + d, KSD + "list-info", dict(T_DT=d, SHT_CD="", F_DT=str(int(d) - 100), CTS="")),
              ("증자 " + d, KSD + "paidin-capin", dict(T_DT=d, SHT_CD="", F_DT=str(int(d) - 100), CTS="", GB1="1"))]
    T += [("추정실적", QUOTE + "estimate-perform", dict(SHT_CD=c)), ("시간외", QUOTE + "inquire-daily-overtimeprice", J)]
    for d in ("20261224", "20260324", "20250310"):
        T += [("넥스트 일봉 " + d, QUOTE + "inquire-daily-itemchartprice", dict(FID_COND_MRKT_DIV_CODE="NX", FID_INPUT_ISCD=c, FID_INPUT_DATE_1=str(int(d) - 100), FID_INPUT_DATE_2=d, FID_PERIOD_DIV_CODE="D", FID_ORG_ADJ_PRC="1")),
              ("넥스트 분봉 " + d, QUOTE + "inquire-time-dailychartprice", dict(FID_COND_MRKT_DIV_CODE="NX", FID_INPUT_ISCD=c, FID_INPUT_HOUR_1="090000", FID_INPUT_DATE_1=d, FID_PW_DATA_INCU_YN="N", FID_FAKE_TICK_INCU_YN=""))]
    for name, path, p in T:
        try:
            b = kis.get(path, p)
            r = _rows(b)
            show = lambda x: json.dumps(x, ensure_ascii=False)[:420]
            print(f"\n[{name}] {len(r)}줄 {b.get('msg1', '').strip()[:40]}", flush=True)
            if r:
                print("  첫", show(r[0]))
                if len(r) > 1:
                    print("  끝", show(r[-1])[:160])
        except KisError as e:
            print(f"\n[{name}] 안 됨: {str(e)[:90]}", flush=True)
    b = kis.get(QUOTE + "intstock-multprice", {"FID_COND_MRKT_DIV_CODE_1": "J", "FID_INPUT_ISCD_1": c})
    print("\n[여러 종목 현재가 필드]", sorted((_rows(b) or [{}])[0]))


def outside() -> None:
    key = os.getenv("DART_API_KEY")
    from . import finance
    corp = finance.corps(key)
    for u in ("elestock", "majorstock"):
        try:
            r = requests.get(finance.API + u + ".json", params=dict(crtfc_key=key, corp_code=corp["005930"]), timeout=30).json()
            L = r.get("list", [])
            print(f"\n[공시 {u}] {r.get('status')} {len(L)}줄", json.dumps(sorted(x.get("rcept_dt", "") for x in L)[:1]), sorted(L[0]) if L else "")
        except Exception as e:
            print(u, type(e).__name__)
    for s in ("XTEXVA01KRM667S", "DEXKOUS", "DGS10", "T10Y2Y", "BAMLH0A0HYM2", "KORPROINDMISMEI"):
        try:
            r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params=dict(id=s), timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            print(f"[연준 {s}]", r.status_code, r.text.strip().split("\n")[-1][:60])
        except Exception as e:
            print(s, type(e).__name__)


def main(kind: str, fb: Path) -> None:
    if kind == "probe":
        kis = Kis()
        kis.delay = .3                                      # 다른 모으기가 돌고 있을 수 있어 천천히
        kis.hello()
        probe(kis)
        outside()


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
