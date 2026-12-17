"""나스닥 종합지수 종가(미국 연방준비은행 FRED 공개 자료). 하루쯤 늦게 올라오므로, 앱이 아침에 찾은 값을 검산하는 기준으로 씁니다."""
from __future__ import annotations

import csv
import io
from datetime import date, timedelta

import time

import requests

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def parse(text: str) -> list:
    """[[날짜, 종가]] 최근 10거래일. 휴장일은 값이 비어 있어 건너뜁니다."""
    out = []
    for row in list(csv.reader(io.StringIO(text)))[1:]:
        try:
            out.append([row[0], float(row[1])])
        except (ValueError, IndexError):
            continue
    return out[-10:]


def after_hours(symbol: str, kis=None) -> float | None:
    """실적을 낸 회사의 정규장 종가 대비 시간외 등락률(%). 야후 차트를 먼저 보고, 안 되면 한국투자증권에 묻습니다."""
    for k in range(2):
        try:
            x = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", params=dict(range="1d", interval="5m", includePrePost="true"),
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json()["chart"]["result"][0]
            last = [v for v in x["indicators"]["quote"][0]["close"] if v][-1]
            return round((last / x["meta"]["regularMarketPrice"] - 1) * 100, 1)
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
            time.sleep(3)
    try:
        return kis and kis.us_after_hours(symbol)
    except Exception:                                   # 알림은 보내야 하므로 어떤 오류든 값 없이 넘어감
        return None


def load(log=print) -> list:
    try:
        r = requests.get(URL, params=dict(id="NASDAQCOM", cosd=str(date.today() - timedelta(days=30))), timeout=30)
        r.raise_for_status()
        return parse(r.text)
    except requests.RequestException as e:
        log(f"나스닥 기준값을 받지 못했습니다({type(e).__name__}).")
        return []
