"""한국투자증권 Open API: 시세 조회 전용.

이 파일에는 주문 기능도 계좌번호를 넣는 곳도 없습니다. 아래 적힌 조회(GET) 주소만 호출할 수 있게 막아 두었습니다.
주소와 필드 이름은 공식 저장소(koreainvestment/open-trading-api)를 따랐습니다.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

QUOTE = "/uapi/domestic-stock/v1/quotations/"
ALLOWED = {QUOTE + "intstock-multprice": "FHKST11300006",     # 여러 종목 현재가(최대 30개)
           QUOTE + "inquire-price": "FHKST01010100",          # 종목 상태(투자경고 등)
           QUOTE + "inquire-investor": "FHKST01010900",       # 투자자별 매매동향
           QUOTE + "inquire-daily-indexchartprice": "FHKUP03500100",  # 국내 지수 일별
           "/uapi/overseas-price/v1/quotations/inquire-time-indexchartprice": "FHKST03030200",      # 미국 지수
           "/uapi/overseas-price/v1/quotations/inquire-time-itemchartprice": "HHDFS76950200",       # 미국 주식 분봉(시간외 포함)
           QUOTE + "inquire-time-dailychartprice": "FHKST03010230",   # 하루치 1분봉(한 번에 최대 120개)
           QUOTE + "investor-trade-by-stock-daily": "FHPTJ04160001",  # 종목별 투자자 매매동향(일별)
           QUOTE + "program-trade-by-stock-daily": "FHPPG04650201",   # 종목별 프로그램 매매(일별)
           QUOTE + "daily-short-sale": "FHPST04830000",               # 공매도 일별
           # 아래는 연구용 자료 모으기(scanner/extra.py)에서만 씀. 모두 조회(GET)
           QUOTE + "daily-credit-balance": "FHPST04760000",           # 신용 잔고 일별
           QUOTE + "daily-loan-trans": "HHPST074500C0",               # 대차 거래 일별
           QUOTE + "invest-opinion": "FHKST663300C0",                 # 증권사 투자의견·목표가
           QUOTE + "estimate-perform": "HHKST668300C0",               # 추정 실적
           QUOTE + "inquire-daily-itemchartprice": "FHKST03010100",   # 기간별 시세(넥스트레이드 포함)
           QUOTE + "inquire-daily-overtimeprice": "FHPST02320000",    # 시간외 일자별
           QUOTE + "inquire-member-daily": "FHPST04540000",           # 거래원 일별
           QUOTE + "inquire-vi-status": "FHPST01390000",              # 변동성 완화장치 발동
           QUOTE + "news-title": "FHKST01011800",                     # 시황·공시 제목
           QUOTE + "mktfunds": "FHKST649100C0",                       # 증시 자금(고객예탁금, 신용융자)
           "/uapi/domestic-stock/v1/ksdinfo/mand-deposit": "HHKDB669110C0",     # 예탁원: 의무보유(보호예수)
           "/uapi/domestic-stock/v1/ksdinfo/list-info": "HHKDB669107C0",        # 예탁원: 상장 정보(추가 상장)
           "/uapi/domestic-stock/v1/ksdinfo/paidin-capin": "HHKDB669100C0",     # 예탁원: 유상증자 일정
           "/uapi/domestic-stock/v1/ksdinfo/dividend": "HHKDB669102C0"}         # 예탁원: 배당 일정
TOKEN = Path(__file__).resolve().parent.parent / "cache" / "kis_token.bin"
WARN = {"02": "투자경고", "03": "투자위험"}


class KisError(RuntimeError):
    pass


class KisSilent(KisError):
    """이 컴퓨터에서 증권사에 아예 닿지 않음. 같은 컴퓨터에서 다시 해도 소용없어 새 컴퓨터에서 다시 합니다."""


def num(x) -> float:
    try:
        return float(str(x).strip() or "nan")
    except ValueError:
        return float("nan")


class Kis:
    BATCH, DELAY = 30, 0.12            # 실전 키 기준 초당 약 8회(한도 20회보다 여유 있게)
    GIVE_UP = 45                       # 아무 답도 없이 이만큼(초) 지나면 포기. GitHub 컴퓨터 가운데 증권사에 아예 닿지 않는 것이 있어(2026-12-24 장중 31번 중 4번), 9분씩 매달리지 않고 새 컴퓨터에서 다시 함

    def __init__(self, key=None, secret=None, mock=None, session=None):
        self.key = key or os.getenv("KIS_APP_KEY", "")
        self.secret = secret or os.getenv("KIS_APP_SECRET", "")
        mock = mock if mock is not None else os.getenv("KIS_MOCK", "0") == "1"
        self.host = "https://openapivts.koreainvestment.com:29443" if mock else "https://openapi.koreainvestment.com:9443"
        self.delay = 0.6 if mock else self.DELAY
        self.http, self.token = session or requests.Session(), None
        self.lock, self.next, self.slowed = threading.Lock(), 0.0, 0.0
        self.heard, self.dead = None, False                 # 마지막으로 답을 들은 때, 포기했는지
        if not (self.key and self.secret):
            raise KisError("KIS_APP_KEY 와 KIS_APP_SECRET 이 없습니다.")

    def _box(self):
        """토큰을 앱시크릿으로 잠그는 자물쇠. 앱시크릿 없이는 보관 파일을 열 수 없습니다."""
        from cryptography.fernet import Fernet
        return Fernet(base64.urlsafe_b64encode(hashlib.sha256(f"koscan|{self.host}|{self.key}|{self.secret}".encode()).digest()))

    def _saved(self) -> str | None:
        try:
            d = json.loads(self._box().decrypt(TOKEN.read_bytes()))
            return d["t"] if d["until"] > time.time() + 600 else None
        except Exception:                                   # 파일이 없거나 키가 바뀌었으면 새로 로그인
            return None

    def _save(self, hours: float):
        try:
            TOKEN.parent.mkdir(exist_ok=True)
            TOKEN.write_bytes(self._box().encrypt(json.dumps(dict(t=self.token, until=time.time() + hours * 3600)).encode()))
        except Exception as e:
            print("  로그인 보관 안 됨:", type(e).__name__)

    def _login(self, fresh: bool = False):
        """하루 한 번만 새로 로그인하고 그 뒤로는 보관한 것을 씁니다. 로그인할 때마다 알림톡이 오고, 1분에 한 번만 되기 때문입니다."""
        self.token = None if fresh else self._saved()
        if self.token:
            return
        body = self._ask()
        if body.get("error_code") == "EGW00133":            # 1분에 한 번 제한
            time.sleep(62)
            body = self._ask()
        if not body.get("access_token"):
            raise KisError(f"한국투자증권 로그인 실패({body.get('error_code') or '응답 없음'}): 앱키와 앱시크릿을 확인해 주세요.")
        self.token = body["access_token"]
        self._save(min(20.0, num(body.get("expires_in") or 0) / 3600 - .5))

    def _ask(self) -> dict:
        try:
            r = self.http.post(self.host + "/oauth2/tokenP", timeout=20,
                               json=dict(grant_type="client_credentials", appkey=self.key, appsecret=self.secret))
            return r.json()
        except (requests.RequestException, ValueError):
            raise KisError("한국투자증권 서버에 연결하지 못했습니다.") from None      # 오류 문구에 키가 섞이지 않게

    def hello(self) -> bool:
        """이 컴퓨터에서 증권사에 닿는지. 알림을 기다리기 전에 미리 확인합니다."""
        return self.get(QUOTE + "inquire-price", dict(FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD="005930")).get("output") is not None

    def _turn(self):
        """여러 개를 동시에 물어도 초당 횟수를 넘지 않게 차례를 나눠 줌. 한도에 걸린 뒤 20초 조용하면 간격을 조금씩 되돌림."""
        with self.lock:
            t = time.monotonic()
            base = getattr(self, "base", None) or self.delay
            self.base = base
            if self.delay > base and t - self.slowed > 20:
                self.delay, self.slowed = max(base, self.delay * .9), t - 10
            at = self.next = max(t, self.next + self.delay)
        time.sleep(max(0.0, at - time.monotonic()))

    def each(self, f, items) -> list:
        """GitHub 서버는 해외에 있어 한 번 묻고 답을 받는 데 2초쯤 걸립니다. 12개씩 동시에 물어 시간을 줄입니다."""
        items = list(items)
        if items and not self.token:
            self._login()
        with ThreadPoolExecutor(12) as ex:
            return list(ex.map(f, items))

    def get(self, path: str, params: dict) -> dict:
        if path not in ALLOWED:
            raise KisError("허용되지 않은 주소입니다.")
        if not self.token:
            self._login()
        begin = time.monotonic()
        for attempt in range(12):
            self._turn()
            if self.dead:
                break
            try:
                r = self.http.get(self.host + path, params=params, timeout=(8, 20), headers={
                    "content-type": "application/json; charset=utf-8", "authorization": f"Bearer {self.token}",
                    "appkey": self.key, "appsecret": self.secret, "tr_id": ALLOWED[path], "custtype": "P"})
                body = r.json()
            except (requests.RequestException, ValueError):
                if time.monotonic() - max(begin, self.heard or 0) > self.GIVE_UP:
                    self.dead = True
                    raise KisSilent(f"한국투자증권에서 {self.GIVE_UP}초 넘게 아무 답이 없어 멈춥니다.") from None
                time.sleep(.5 * min(attempt + 1, 4))
                continue
            self.heard = time.monotonic()
            if str(body.get("rt_cd")) == "0":
                return body
            if body.get("msg_cd") in ("EGW00121", "EGW00123") and attempt < 2:    # 보관한 로그인이 만료됨
                self._login(fresh=True)
                continue
            if body.get("msg_cd") == "EGW00201":              # 초당 한도를 넘었으면 모두의 간격을 넓히고 잠시 쉼(새 키는 한도가 낮음)
                with self.lock:
                    t = time.monotonic()
                    if t - self.slowed > 1.2:                # 같은 때 걸린 것들은 한 번으로 침
                        self.delay, self.next, self.slowed = min(1.1, self.delay * 1.35), max(self.next, t + 1.1), t
                continue
            raise KisError(f"조회 실패({body.get('msg_cd')}): {str(body.get('msg1', '')).strip()}")
        raise KisError("한국투자증권 응답이 없거나 호출 한도를 넘었습니다.")

    def quotes(self, codes, log=lambda s: None, market: str = "J") -> pd.DataFrame:
        """market: J 한국거래소, NX 넥스트레이드"""
        rows, codes = {}, list(codes)

        def ask(i):
            q = {}
            for j, c in enumerate(codes[i:i + self.BATCH], 1):
                q[f"FID_COND_MRKT_DIV_CODE_{j}"], q[f"FID_INPUT_ISCD_{j}"] = market, c
            return self.get(QUOTE + "intstock-multprice", q).get("output") or []
        for out in self.each(ask, range(0, len(codes), self.BATCH)):
            for x in out if isinstance(out, list) else [out]:
                if x.get("inter_shrn_iscd"):
                    rows[x["inter_shrn_iscd"]] = dict(
                        Open=num(x["inter2_oprc"]), High=num(x["inter2_hgpr"]), Low=num(x["inter2_lwpr"]), Close=num(x["inter2_prpr"]),
                        Volume=num(x["acml_vol"]), Amount=num(x["acml_tr_pbmn"]), base=num(x["inter2_sdpr"]), Name=str(x.get("inter_kor_isnm") or "").strip())
        log(f"  {len(rows)} / {len(codes)} 종목 현재가 수신, 조회 간격 {self.delay:.2f}초")
        return pd.DataFrame.from_dict(rows, orient="index")

    def expected(self, codes) -> pd.DataFrame:
        """동시호가의 예상 체결 등락률(비율, 전일 종가 대비)과 예상 수량. 예상 수량이 없으면 빈칸."""
        rows, codes = {}, list(codes)

        def ask(i):
            q = {}
            for j, c in enumerate(codes[i:i + self.BATCH], 1):
                q[f"FID_COND_MRKT_DIV_CODE_{j}"], q[f"FID_INPUT_ISCD_{j}"] = "J", c
            return self.get(QUOTE + "intstock-multprice", q).get("output") or []
        for out in self.each(ask, range(0, len(codes), self.BATCH)):
            for x in out if isinstance(out, list) else [out]:
                if x.get("inter_shrn_iscd"):
                    v, r = num(x.get("intr_antc_vol")), num(x.get("intr_antc_cntg_prdy_ctrt")) / 100
                    if str(x.get("intr_antc_cntg_vrss_sign")) in ("4", "5"):      # 4 하한, 5 하락
                        r = -abs(r)
                    rows[x["inter_shrn_iscd"]] = dict(chg=r if v > 0 else float("nan"), vol=v, ask=num(x.get("total_askp_rsqn")), bid=num(x.get("total_bidp_rsqn")))
        return pd.DataFrame.from_dict(rows, orient="index", columns=["chg", "vol", "ask", "bid"], dtype=float)

    def book(self, codes) -> pd.DataFrame:
        """지금 값과 호가: px 현재가, v 누적 거래량, a1·b1 가장 가까운 매도·매수 호가와 as·bs 그 잔량, at·bt 총 매도·매수 잔량, xr 예상 체결 등락률(비율), xv 예상 수량(동시호가 때만)."""
        rows, codes = {}, list(codes)
        name = dict(px="inter2_prpr", v="acml_vol", a1="inter2_askp", b1="inter2_bidp", bs="shnu_rsqn", at="total_askp_rsqn", bt="total_bidp_rsqn", xv="intr_antc_vol") | {"as": "seln_rsqn"}

        def ask(i):
            q = {}
            for j, c in enumerate(codes[i:i + self.BATCH], 1):
                q[f"FID_COND_MRKT_DIV_CODE_{j}"], q[f"FID_INPUT_ISCD_{j}"] = "J", c
            return self.get(QUOTE + "intstock-multprice", q).get("output") or []
        for out in self.each(ask, range(0, len(codes), self.BATCH)):
            for x in out if isinstance(out, list) else [out]:
                if x.get("inter_shrn_iscd"):
                    r = num(x.get("intr_antc_cntg_prdy_ctrt")) / 100
                    r = -abs(r) if str(x.get("intr_antc_cntg_vrss_sign")) in ("4", "5") else r
                    y = {k: num(x.get(v)) for k, v in name.items()}
                    rows[x["inter_shrn_iscd"]] = y | dict(xr=r if y["xv"] > 0 else float("nan"))
        return pd.DataFrame.from_dict(rows, orient="index", columns=[*name, "xr"], dtype=float)

    def kospi200(self, day: str, n: int = 70) -> dict[str, float]:
        """코스피200 지수의 하루 종가 {날짜: 값}. day(YYYY-MM-DD)까지 n거래일쯤. 한 번에 50거래일까지만 줍니다."""
        out, end = {}, date.fromisoformat(day)
        for _ in range(4):
            rows = self.get(QUOTE + "inquire-daily-indexchartprice", dict(
                FID_COND_MRKT_DIV_CODE="U", FID_INPUT_ISCD="2001", FID_INPUT_DATE_1=(end - timedelta(100)).strftime("%Y%m%d"),
                FID_INPUT_DATE_2=end.strftime("%Y%m%d"), FID_PERIOD_DIV_CODE="D")).get("output2") or []
            got = {f"{d[:4]}-{d[4:6]}-{d[6:]}": num(x.get("bstp_nmix_prpr")) for x in rows if len(d := str(x.get("stck_bsop_date", ""))) == 8}
            got = {d: v for d, v in got.items() if v > 0 and d not in out}
            if not got:
                break
            out |= got
            if len(out) >= n:
                break
            end = date.fromisoformat(min(got)) - timedelta(1)
        return out

    def us_index(self, code: str) -> tuple[str, float] | None:
        """미국 지수의 가장 최근 정규장. (미국 날짜, 등락률 %). code: COMP 나스닥, SOX 반도체, SPX S&P500"""
        b = self.get("/uapi/overseas-price/v1/quotations/inquire-time-indexchartprice",
                     dict(FID_COND_MRKT_DIV_CODE="N", FID_INPUT_ISCD=code, FID_HOUR_CLS_CODE="0", FID_PW_DATA_INCU_YN="Y"))
        x, rows = b.get("output1") or {}, b.get("output2") or []
        now, prev = num(x.get("ovrs_nmix_prpr")), num(x.get("ovrs_nmix_prdy_clpr"))
        if not (rows and now > 0 and prev > 0):
            return None
        d = str(rows[0].get("stck_bsop_date", ""))
        return f"{d[:4]}-{d[4:6]}-{d[6:]}", round((now / prev - 1) * 100, 2)

    def us_after_hours(self, symbol: str) -> float | None:
        """미국 주식의 마지막 정규장 종가 대비 지금 값(%)."""
        for ex in ("NAS", "NYS"):
            rows = self.get("/uapi/overseas-price/v1/quotations/inquire-time-itemchartprice",
                            dict(AUTH="", EXCD=ex, SYMB=symbol, NMIN="5", PINC="1", NEXT="", NREC="120", FILL="", KEYB="")).get("output2") or []
            day = rows and rows[0].get("xymd")
            reg = [r for r in rows if r.get("xymd") == day and "093000" <= str(r.get("xhms")) < "160000"]       # 미국 정규장의 마지막 5분봉
            if rows and reg and num(rows[0].get("last")) > 0 and num(reg[0].get("last")) > 0:
                return round((num(rows[0]["last"]) / num(reg[0]["last"]) - 1) * 100, 1)
        return None

    def warning(self, code: str) -> str:
        x = self.get(QUOTE + "inquire-price", dict(FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=code)).get("output") or {}
        if x.get("temp_stop_yn") == "Y":
            return "거래정지"
        if x.get("sltr_yn") == "Y":
            return "정리매매"
        return WARN.get(str(x.get("mrkt_warn_cls_code")), "") or ("단기과열" if x.get("short_over_yn") == "Y" else "")

    def flow(self, code: str, day: str = "") -> dict:
        """최근 5거래일 외국인·기관 순매수(억 원). 당일 값은 장이 끝난 뒤 나옵니다."""
        rows = self.get(QUOTE + "inquire-investor", dict(FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=code)).get("output") or []
        rows = [x for x in rows if str(x.get("frgn_ntby_tr_pbmn", "")).strip()][:5]
        f, o = ([num(x[k]) for x in rows] for k in ("frgn_ntby_tr_pbmn", "orgn_ntby_tr_pbmn"))
        streak = next((i for i, v in enumerate(f) if not v > 0), len(f))
        days = [[str(x.get("stck_bsop_date", "")), round(a / 100, 1), round(b / 100, 1)] for x, a, b in zip(rows, f, o)]
        return dict(foreign=round(sum(f) / 100, 1), inst=round(sum(o) / 100, 1), streak=streak, days=days)

    def minutes(self, code: str, day: str) -> list[list]:
        """하루치 5분봉 [[시각 "0905", 시, 고, 저, 종, 거래량], ...]. day: YYYYMMDD. 시각은 그 5분이 시작한 때."""
        got, at = {}, "153000"
        for _ in range(6):
            rows = self.get(QUOTE + "inquire-time-dailychartprice", dict(
                FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=code, FID_INPUT_HOUR_1=at, FID_INPUT_DATE_1=day,
                FID_PW_DATA_INCU_YN="N", FID_FAKE_TICK_INCU_YN="")).get("output2") or []
            new = {x["stck_cntg_hour"]: x for x in rows if x.get("stck_bsop_date") == day and "090000" <= x.get("stck_cntg_hour", "") <= "153000"}
            if not set(new) - set(got):
                break
            got.update(new)
            first = min(new)
            if first <= "090000":
                break
            t = int(first[:2]) * 60 + int(first[2:4]) - 1
            at = f"{t // 60:02d}{t % 60:02d}00"
        out = []
        for t in sorted(got):
            x, q = got[t], int(t[:2]) * 60 + int(t[2:4])
            o, h, l, c, v = (num(x[k]) for k in ("stck_oprc", "stck_hgpr", "stck_lwpr", "stck_prpr", "cntg_vol"))
            if not c > 0:
                continue
            key = f"{q // 5 * 5 // 60:02d}{q // 5 * 5 % 60:02d}"
            if out and out[-1][0] == key:
                b = out[-1]
                b[2], b[3], b[4], b[5] = max(b[2], int(h)), min(b[3], int(l)), int(c), b[5] + int(v)
            else:
                out.append([key, int(o), int(h), int(l), int(c), int(v)])
        return out
