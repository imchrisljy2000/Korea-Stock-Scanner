"""연구용 자료 더 모으기(조회 전용, 앱 화면에는 쓰지 않음).

probe   : 각 자료를 받을 수 있는지, 언제까지 거슬러 올라가는지 확인
small   : 증시 자금, 증권사 목표가, 넥스트레이드 아침 가격, 늘어난 주식, 의무보유, 추정 실적
big     : 대차 거래, 신용 잔고, 5분봉, 뉴스 제목 (수급 과거치가 끝난 뒤에 시작)
insider : 임원·대주주 매매, 5% 지분 변동(전자공시)
결과는 xdata 브랜치에 종류마다 폴더 하나로 쌓입니다. 증권사에서 받은 것은 잠가서(.box) 올립니다.

  python -m scanner.extra <종류> <xdata 폴더>
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from .flows import KST, last_day, push, quiet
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


# ── 보관: 증권사에서 받은 원자료를 공개 저장소에 그대로 늘어놓지 않도록 잠가서 올림 ──
# 파일마다 새 열쇠로 잠그고, 그 열쇠를 두 가지로 다시 잠가 앞에 적습니다: 연구용 공개키(assets/box_pub.pem)와 앱시크릿.
PUB = Path(__file__).resolve().parent / "assets" / "box_pub.pem"


def _sealer():
    import base64
    import hashlib
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(f"koscan|box|{os.getenv('KIS_APP_SECRET', '')}".encode()).digest()))


def seal(data: bytes) -> bytes:
    import base64
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    k, n = AESGCM.generate_key(256), os.urandom(12)
    r = serialization.load_pem_public_key(PUB.read_bytes()).encrypt(k, padding.OAEP(padding.MGF1(hashes.SHA256()), hashes.SHA256(), None))
    return json.dumps(dict(r=base64.b64encode(r).decode(), s=_sealer().encrypt(k).decode())).encode() + b"\n" + n + AESGCM(k).encrypt(n, data, None)


def unseal(blob: bytes, pem: bytes | None = None) -> bytes:
    """pem(연구용 개인키)이 있으면 그것으로, 없으면 앱시크릿으로 엽니다."""
    import base64
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    head, body = blob.split(b"\n", 1)
    h = json.loads(head)
    k = serialization.load_pem_private_key(pem, None).decrypt(base64.b64decode(h["r"]), padding.OAEP(padding.MGF1(hashes.SHA256()), hashes.SHA256(), None)) if pem else _sealer().decrypt(h["s"].encode())
    return AESGCM(k).decrypt(body[:12], body[12:], None)


def save(fb: Path, kind: str, rows: list, cols: list[str]) -> int:
    import gzip
    (fb / kind).mkdir(parents=True, exist_ok=True)
    data = gzip.compress(pd.DataFrame(rows, columns=cols).to_csv(index=False).encode(), 6)
    (fb / kind / f"{datetime.now(KST):%Y%m%d%H%M%S}.box").write_bytes(seal(data))
    return len(data)


# ── 종류마다 한 묶음(종목 하나, 하루, 한 달)을 받는 법 ──
I = lambda x: int(float(str(x).strip() or 0)) if str(x).strip() not in ("", "-") else 0
START = "20170101"


def back(kis: Kis, ask, date_of, start: str, limit: int = 200, end: str = "") -> list[dict]:
    """끝 날짜(비우면 마지막 거래일)부터 거꾸로 이어 받기. ask(끝 날짜) -> 줄들(새것부터)"""
    out, end = [], end or last_day(datetime.now(KST))
    for _ in range(limit):
        r = [x for x in ask(end) if date_of(x) >= start]
        if not r:
            break
        out += r
        old = min(date_of(x) for x in r)
        nxt = (datetime.strptime(old, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
        if nxt < start or nxt >= end:
            break
        end = nxt
    return out


def credit(kis: Kis, c: str) -> list[tuple]:
    """신용 잔고: 거래일, 결제일, 융자 신규·상환·잔고(주), 잔고율, 대주 잔고율. 앱이 쓸 수 있는 때는 결제일 뒤로 칩니다."""
    r = back(kis, lambda e: _rows(kis.get(QUOTE + "daily-credit-balance", dict(FID_COND_MRKT_DIV_CODE="J", FID_COND_SCR_DIV_CODE="20476", FID_INPUT_ISCD=c, FID_INPUT_DATE_1=e))),
             lambda x: x.get("stlm_date", ""), "20180101")
    return list(dict.fromkeys((x["deal_date"], c, x["stlm_date"], I(x["whol_loan_new_stcn"]), I(x["whol_loan_rdmp_stcn"]), I(x["whol_loan_rmnd_stcn"]), x["whol_loan_rmnd_rate"], x.get("whol_stln_rmnd_rate", "")) for x in r if x.get("deal_date")))


def loan(kis: Kis, c: str) -> list[tuple]:
    """대차 거래: 날짜, 새로 빌린 주식, 갚은 주식, 잔고(주)"""
    r = back(kis, lambda e: [x for x in _rows(kis.get(QUOTE + "daily-loan-trans", dict(MRKT_DIV_CLS_CODE="3", MKSC_SHRN_ISCD=c, START_DATE=START, END_DATE=e, CTS=""))) if x.get("bsop_date")],
             lambda x: x["bsop_date"], START)
    return list(dict.fromkeys((x["bsop_date"], c, I(x["new_stcn"]), I(x["rdmp_stcn"]), I(x["rmnd_stcn"])) for x in r))


def opinion(kis: Kis, c: str) -> list[tuple]:
    """증권사 투자의견과 목표가: 날짜, 증권사, 의견, 직전 의견, 목표가, 전일 종가"""
    r = back(kis, lambda e: [x for x in _rows(kis.get(QUOTE + "invest-opinion", dict(FID_COND_MRKT_DIV_CODE="J", FID_COND_SCR_DIV_CODE="16633", FID_INPUT_ISCD=c, FID_INPUT_DATE_1="0020130101", FID_INPUT_DATE_2="00" + e))) if x.get("stck_bsop_date")],
             lambda x: x["stck_bsop_date"], "20130101")
    return list(dict.fromkeys((x["stck_bsop_date"], c, x.get("mbcr_name", "").strip(), x.get("invt_opnn_cls_code", ""), x.get("rgbf_invt_opnn_cls_code", ""), I(x.get("hts_goal_prc")), I(x.get("stck_prdy_clpr"))) for x in r))


def estimate(kis: Kis, c: str) -> list[tuple]:
    """추정 실적 지금 값(과거로 거슬러 받을 수 없어 오늘부터 쌓음)"""
    b = kis.get(QUOTE + "estimate-perform", dict(SHT_CD=c))
    return [(f"{datetime.now(KST):%Y%m%d}", c, k, q, *[x.get(f"data{n}", "") for n in range(1, 6)]) for k in ("output2", "output3") for q, x in enumerate(b.get(k) or []) if isinstance(x, dict)]


def nxt(kis: Kis, dc: str) -> list[tuple]:
    """넥스트레이드 아침(8:00~8:50) 1분봉: 추천 후보였던 종목과 그 다음 거래일만"""
    d, c = dc.split("_")
    r = kis.get(QUOTE + "inquire-time-dailychartprice", dict(FID_COND_MRKT_DIV_CODE="NX", FID_INPUT_ISCD=c, FID_INPUT_HOUR_1="085500", FID_INPUT_DATE_1=d, FID_PW_DATA_INCU_YN="N", FID_FAKE_TICK_INCU_YN="")).get("output2") or []
    return [(d, c, x["stck_cntg_hour"][:4], I(x["stck_oprc"]), I(x["stck_hgpr"]), I(x["stck_lwpr"]), I(x["stck_prpr"]), I(x["cntg_vol"])) for x in r if x.get("stck_bsop_date") == d and x.get("stck_cntg_hour", "9") < "0900"]


def min5(kis: Kis, dc: str) -> list[tuple]:
    """추천 다음 날의 5분봉(사는 때 연구용). 이미 받은 1,600건은 빼고 남은 것만"""
    d, c = dc.split("_")
    return [(d, c, *b) for b in kis.minutes(c, d)]


def listing(kis: Kis, d: str) -> list[tuple]:
    """예탁원 상장 정보(전환사채 행사, 유상증자, 스톡옵션 등으로 늘어난 주식): 그 주의 하루씩"""
    r = _rows(kis.get(KSD + "list-info", dict(T_DT=d, SHT_CD="", F_DT=d, CTS="")))
    return [("list", x["list_dt"], x["sht_cd"], x.get("issue_type", ""), I(x["issue_stk_qty"]), I(x["tot_issue_stk_qty"]), x.get("issue_price", "").strip(), int(len(r) >= 100)) for x in r if x.get("list_dt")]


def deposit(kis: Kis, d: str) -> list[tuple]:
    """예탁원 의무보유: 시작일 기준. 기간의 끝(풀리는 날)과 물량"""
    r = _rows(kis.get(KSD + "mand-deposit", dict(T_DT=d, SHT_CD="", F_DT=d, CTS="")))
    return [(d, x["sht_cd"], I(x["stk_qty"]), x.get("depo_date", ""), x.get("depo_reason", ""), x.get("tot_issue_qty_per_rate", "").strip(), int(len(r) >= 20)) for x in r if x.get("sht_cd")]


def titles(kis: Kis, d: str) -> list[tuple]:
    """하루치 뉴스·공시 제목(종목이 붙은 것만). 저녁부터 거꾸로"""
    out, day, tm, seen = [], d, "235959", set()
    for _ in range(400):
        r = _rows(kis.get(QUOTE + "news-title", dict(FID_NEWS_OFER_ENTP_CODE="", FID_COND_MRKT_CLS_CODE="", FID_INPUT_ISCD="", FID_TITL_CNTT="", FID_INPUT_DATE_1="00" + day, FID_INPUT_HOUR_1="0000" + tm, FID_RANK_SORT_CLS_CODE="", FID_INPUT_SRNO="")))
        new = [x for x in r if x.get("cntt_usiq_srno") not in seen]
        if not new:
            break
        seen |= {x["cntt_usiq_srno"] for x in new}
        for x in new:
            cs = [x.get(f"iscd{k}", "").strip() for k in range(1, 11)]
            cs = [c for c in cs if len(c) == 6]
            if x["data_dt"] == d and cs:
                out.append((d, x["data_tm"], x.get("dorg", "").strip(), " ".join(cs), " ".join(x["hts_pbnt_titl_cntt"].split())))
        last = min(new, key=lambda x: (x["data_dt"], x["data_tm"]))
        if last["data_dt"] < d:
            break
        day, tm = last["data_dt"], last["data_tm"]
    return out


def funds(kis: Kis, fb: Path, kind: str = "funds", start: str = "20130101", end: str = "") -> None:
    """증시 자금(고객예탁금, 신용융자 전체, 미수금): 한 번에 100일씩. funds_old는 2012년까지의 옛것(찾아낸 규칙을 안 본 기간으로 확인하는 데 씀)"""
    r = back(kis, lambda e: _rows(kis.get(QUOTE + "mktfunds", dict(FID_INPUT_DATE_1=e))), lambda x: x.get("bsop_date", ""), start, end=end)
    print("받은 날", max((x["bsop_date"] for x in r), default="-"), min((x["bsop_date"] for x in r), default="-"), flush=True)
    k = ["bsop_date", "cust_dpmn_amt", "uncl_amt", "crdt_loan_rmnd", "futs_tfam_amt", "secu_lend_amt", "mmf_amt"]
    print("증시 자금", len(r), "일", save(fb, kind, [tuple(x.get(q, "") for q in k) for x in r], k), "바이트", push(fb, "증시 자금(연구용)", BRANCH), flush=True)


BRANCH = "xdata"
KIND = dict(credit=(credit, ["d", "c", "st", "new", "rep", "bal", "rate", "srate"], 100), loan=(loan, ["d", "c", "new", "rep", "bal"], 200),
            opinion=(opinion, ["d", "c", "br", "op", "op0", "goal", "px"], 400), estimate=(estimate, ["d", "c", "t", "q", "v1", "v2", "v3", "v4", "v5"], 700),
            nxt=(nxt, ["d", "c", "t", "o", "h", "l", "p", "v"], 1200), listing=(listing, ["t", "d", "c", "why", "q", "tot", "px", "full"], 500),
            deposit=(deposit, ["d", "c", "q", "term", "why", "pct", "full"], 700), titles=(titles, ["d", "t", "src", "c", "title"], 60),
            min5=(min5, ["d", "c", "t", "o", "h", "l", "p", "v"], 400))


def wanted(kind: str) -> list[str]:
    A = Path(__file__).resolve().parent / "assets"
    if kind in ("nxt", "min5"):
        w = pd.read_csv(A / {"nxt": "nxt_want.csv.gz", "min5": "min_left.csv.gz"}[kind], dtype=str)
        return list((w.d + "_" + w.c)[::-1])
    if kind in ("listing", "deposit", "titles"):
        s = {"titles": "2022-06-01"}.get(kind, "2015-01-01")
        return [f"{d:%Y%m%d}" for d in (pd.date_range if kind == "titles" else pd.bdate_range)(s, datetime.strptime(last_day(datetime.now(KST)), "%Y%m%d"))][::-1]
    return (A / "flow_codes.txt").read_text().split()


def flows_left() -> int:
    """수급 과거치에 남은 종목 수. 수급이 먼저라 큰 자료는 그 뒤에 받습니다."""
    import subprocess
    import tempfile
    from .flows import coverage, older_todo
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "flows", f"https://github.com/{os.getenv('GITHUB_REPOSITORY')}.git", t], check=True, capture_output=True)
        h = Path(t) / "hist"
        read = lambda n: set((h / n).read_text().split()) if (h / n).exists() else set()
        cov = coverage(h)
        return len([c for c in wanted("credit") if c not in cov and c not in read("empty.txt")]) + len(older_todo(cov, read("old_done.txt")))


def gather(kis: Kis, fb: Path, kind: str, budget: float) -> bool:
    """한 종류를 이어 받기. 다 받았으면 True. 중간에 멈춰도 다음에 남은 것부터."""
    f, cols, chunk = KIND[kind]
    df = fb / f"done_{kind}.txt"
    done, t0 = set(df.read_text().split()) if df.exists() else set(), time.time()
    todo = [x for x in wanted(kind) if x not in done]
    print(f"[{kind}] 남은 것 {len(todo)}", flush=True)
    while todo:
        if quiet(datetime.now(KST)) or time.time() - t0 > budget:
            return False
        part, todo = todo[:chunk], todo[chunk:]
        errs: dict[str, int] = {}

        def job(x):
            try:
                return x, f(kis, x)
            except KisError as e:
                m = str(e)[:60]
                errs[m] = errs.get(m, 0) + 1
                return x, ([] if m.startswith("조회 실패") and "TIME LIMIT" not in m else None)
        with ThreadPoolExecutor(24) as ex:
            got = list(ex.map(job, part))
        rows = [r for _, g in got if g for r in g]
        ok = [x for x, g in got if g is not None]
        done |= set(ok)
        size = save(fb, kind, rows, cols) if rows else 0
        df.write_text("\n".join(sorted(done)) + "\n")
        up = push(fb, f"{kind} {len(ok)}건(연구용)", BRANCH)
        print(f"  {len(ok)}/{len(part)} 받음, 빈 것 {sum(g == [] for _, g in got)}, {len(rows)}줄 {size / 1e6:.1f}MB, 남은 {len(todo)}, 간격 {kis.delay:.2f}초, {int(time.time() - t0)}초, 올림 {up}", list(errs.items())[:2], flush=True)
        if not ok:
            return False
    return True


def insider(fb: Path) -> None:
    """임원·주요주주 매매와 5% 이상 지분 변동(전자공시, 최근 2년). 공개 자료라 그대로 둡니다."""
    import gzip
    from . import finance
    t = datetime.now(KST)
    if t.hour == 23:                                        # 전자공시 하루 한도가 자정에 새로 시작되므로 기다림
        time.sleep((t.replace(minute=59, second=59) - t).total_seconds() + 90)
    key = os.getenv("DART_API_KEY")
    corp = finance.corps(key)
    codes = [c for c in wanted("credit") if c in corp]
    keep = dict(elestock=["rcept_dt", "isu_exctv_rgist_at", "isu_main_shrholdr", "isu_exctv_ofcps", "sp_stock_lmp_irds_cnt", "sp_stock_lmp_cnt", "sp_stock_lmp_rate"],
                majorstock=["rcept_dt", "report_tp", "stkqy_irds", "stkrt", "stkrt_irds", "report_resn"])
    for u, k in keep.items():
        bad = {}

        def one(c):
            for _ in range(3):
                try:
                    r = requests.get(finance.API + u + ".json", params=dict(crtfc_key=key, corp_code=corp[c]), timeout=40).json()
                except (requests.RequestException, ValueError):
                    time.sleep(3)
                    continue
                if r.get("status") == "000":
                    return [(c, *[" ".join(str(x.get(q, "")).split())[:60] for q in k]) for x in r["list"]]
                bad[r.get("status")] = bad.get(r.get("status"), 0) + 1
                return []
            bad["응답 없음"] = bad.get("응답 없음", 0) + 1
            return []
        out = []
        with ThreadPoolExecutor(5) as ex:
            for g in ex.map(one, codes):
                out += g
        (fb / "insider").mkdir(exist_ok=True)
        with gzip.open(fb / "insider" / f"{u}.csv.gz", "wt") as f:
            pd.DataFrame(out, columns=["c", *k]).to_csv(f, index=False)
        print(u, len(codes), "종목", len(out), "줄", bad, push(fb, f"{u}(연구용)", BRANCH), flush=True)


ETF = """069500 102110 229200 122630 233740 114800 251340 252670 091160 396500 091180 305720 364980 244580 143860 102960 102970 091170 117680 117460 117700 139260 139250 139270 139220 266370 266390
140700 140710 228790 228800 228810 300610 364970 381180 381170 133690 143850 360750 379800 379810 132030 411060 130680 144600 138230 261240 153130 272580 357870 423160 449170 148070 114260 449450 463250 434730 445290
466920 487240 455850 471990 367380 448290 305540 329200 161510 211560 279530 498400 476550 458730 446720""".split()


def etf(fb: Path) -> None:
    """ETF 일봉(시가·고가·저가·종가·거래량). 상장한 날부터. 네이버 시세라 잠가서 올립니다."""
    import ast
    rows, bad = [], []
    for c in dict.fromkeys(ETF):
        for k in range(3):
            try:
                t = requests.get("https://api.finance.naver.com/siseJson.naver", params=dict(symbol=c, requestType=1, startTime="20080101", endTime=f"{datetime.now(KST):%Y%m%d}", timeframe="day"), headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
                L = ast.literal_eval(t.strip().replace("null", "0"))[1:]
                rows += [(c, str(x[0]), *map(float, x[1:6])) for x in L]
                print(c, len(L), L[0][0] if L else "", flush=True)
                break
            except (requests.RequestException, ValueError, SyntaxError, IndexError):
                time.sleep(2 + 3 * k)
        else:
            bad.append(c)
        time.sleep(.2)
    save(fb, "etf", rows, ["c", "d", "o", "h", "l", "p", "v"])
    print("못 받은 것", bad, "올림", push(fb, f"ETF 일봉 {len(rows)}줄(연구용)", BRANCH))


def more() -> None:
    f = os.getenv("GITHUB_OUTPUT")
    if f:
        with open(f, "a") as o:
            o.write("more=1\n")


GROUP = dict(small=["opinion", "nxt", "listing", "deposit", "estimate"], big=["loan", "credit", "min5", "titles"])      # 신용은 2018년부터 있어 두 기간을 모두 시험할 수 있으므로, 2022년 6월부터뿐인 제목보다 먼저


def main(kind: str, fb: Path) -> None:
    if kind == "insider":
        return insider(fb)
    if kind == "etf":
        return etf(fb)
    if quiet(datetime.now(KST)):
        print("장중에는 받지 않습니다.")
        return
    kis, t0, budget = Kis(), time.time(), 5.2 * 3600
    kis.hello()                                             # 닿지 않는 컴퓨터면 바로 끝내고 새 컴퓨터에서 다시
    if kind == "probe":
        kis.delay = .3                                      # 다른 모으기가 돌고 있을 수 있어 천천히
        probe(kis)
        return outside()
    kis.delay = .1
    if kind in ("big", *GROUP["big"]):
        while (n := flows_left()) > 40:
            if time.time() - t0 > budget - 1200:
                return more()
            print(f"수급이 {n}종목 남아 기다립니다.", flush=True)
            time.sleep(900)
    if kind == "funds_old":
        return funds(kis, fb, kind, "19980101", "20130131")
    if kind == "small" and not list((fb / "funds").glob("*")):
        funds(kis, fb)
    for k in GROUP.get(kind, [kind]):
        if not gather(kis, fb, k, budget - (time.time() - t0)):
            return more()


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
