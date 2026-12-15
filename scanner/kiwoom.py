"""키움증권 REST API: 조회 전용(주문 기능 없음).

필드 이름은 키움증권 공식 저장소(Kiwoom-Securities/Kiwoom-REST-API)의 명세를 따랐습니다.
  ka10099 종목정보 리스트 · ka10095 지정종목 정보요청 · ka10059 종목별투자자기관별요청
"""
from __future__ import annotations

import os
import time

import pandas as pd
import requests

WARN = {"2": "정리매매", "3": "단기과열", "4": "투자위험", "5": "투자경고"}


class KiwoomError(RuntimeError):
    pass


def number(x, signed=False) -> float:
    """'+156600', '-78900', '--28837' 같은 문자열을 숫자로. 가격의 부호는 등락 표시라 버립니다."""
    s = str(x or "").strip().replace(",", "")
    neg = s.startswith("-")
    s = s.lstrip("+-")
    try:
        v = float(s)
    except ValueError:
        return float("nan")
    return -v if signed and neg else v


class Kiwoom:
    BATCH = 20       # 한 번에 묶어 조회하는 종목 수
    DELAY = 0.3      # 요청 간격(초). 호출 제한 오류가 나면 늘려 주세요

    def __init__(self, key=None, secret=None, mock=None, session=None):
        self.key = key or os.getenv("KIWOOM_APP_KEY", "")
        self.secret = secret or os.getenv("KIWOOM_SECRET", "")
        mock = mock if mock is not None else os.getenv("KIWOOM_MOCK", "0") == "1"
        self.host = "https://mockapi.kiwoom.com" if mock else "https://api.kiwoom.com"
        self.http = session or requests.Session()
        self.token = None
        if not (self.key and self.secret):
            raise KiwoomError(".env 파일에 KIWOOM_APP_KEY 와 KIWOOM_SECRET 을 넣어 주세요.")

    def _login(self):
        r = self.http.post(self.host + "/oauth2/token", timeout=15,
                           json=dict(grant_type="client_credentials", appkey=self.key, secretkey=self.secret))
        body = r.json() if r.ok else {}
        if not body.get("token"):
            raise KiwoomError(f"키움 로그인 실패: {body.get('return_msg') or r.status_code}. "
                              "키움 REST API 홈페이지에 이 PC의 IP가 등록되어 있는지 확인해 주세요.")
        self.token = body["token"]

    def call(self, api: str, body: dict, cont: str = "N", key: str = ""):
        if not self.token:
            self._login()
        for attempt in range(4):
            time.sleep(self.DELAY * (1 + 3 * attempt))
            r = self.http.post(self.host + "/api/dostk/stkinfo", json=body, timeout=20, headers={
                "Content-Type": "application/json;charset=UTF-8", "authorization": f"Bearer {self.token}",
                "api-id": api, "cont-yn": cont, "next-key": key})
            if r.status_code == 429:
                continue
            data = r.json()
            if not r.ok or int(data.get("return_code", 0)) != 0:
                raise KiwoomError(f"{api} 조회 실패: {data.get('return_msg', r.status_code)}")
            return data, r.headers
        raise KiwoomError("키움 호출 제한에 걸렸습니다. 잠시 뒤 다시 실행해 주세요.")

    def pages(self, api, body, field):
        cont, key = "N", ""
        while True:
            data, head = self.call(api, body, cont, key)
            yield from data.get(field, [])
            cont, key = head.get("cont-yn", "N"), head.get("next-key", "")
            if cont != "Y":
                return

    def warnings(self) -> dict[str, str]:
        """투자경고·위험 등으로 지정된 종목 {코드: 이유}."""
        out = {}
        for market in ("0", "10"):
            for x in self.pages("ka10099", {"mrkt_tp": market}, "list"):
                why = WARN.get(str(x.get("orderWarning", "0")))
                if not why and "거래정지" in str(x.get("state", "")):
                    why = "거래정지"
                if why:
                    out[x["code"]] = why
        return out

    def quotes(self, codes, log=lambda s: None) -> pd.DataFrame:
        """현재 시가·고가·저가·현재가·거래량·거래대금(원)."""
        rows, codes = {}, list(codes)
        for i in range(0, len(codes), self.BATCH):
            data, _ = self.call("ka10095", {"stk_cd": "|".join(codes[i:i + self.BATCH])})
            for x in data.get("atn_stk_infr", []):
                rows[x["stk_cd"].split("_")[0]] = dict(
                    Open=number(x["open_pric"]), High=number(x["high_pric"]), Low=number(x["low_pric"]),
                    Close=number(x["cur_prc"]), Volume=number(x["trde_qty"]), Amount=number(x["trde_prica"]) * 1e6,
                    base=number(x["base_pric"]), strength=number(x.get("cntr_str")))
            if i % 500 == 0:
                log(f"  {min(i + self.BATCH, len(codes))} / {len(codes)} 종목")
        return pd.DataFrame.from_dict(rows, orient="index")

    def flow(self, code: str, day: str) -> dict:
        """최근 5거래일 외국인·기관 순매수(억 원)와 연속 순매수 일수."""
        data, _ = self.call("ka10059", dict(dt=day.replace("-", ""), stk_cd=code, amt_qty_tp="1", trde_tp="0", unit_tp="1000"))
        rows = data.get("stk_invsr_orgn", [])[:5]
        f = [number(x["frgnr_invsr"], True) for x in rows]
        o = [number(x["orgn"], True) for x in rows]
        streak = next((i for i, v in enumerate(f) if not v > 0), len(f))
        return dict(foreign=round(sum(f) / 100, 1), inst=round(sum(o) / 100, 1), streak=streak)
