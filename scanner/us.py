"""나스닥 종합지수 종가(미국 연방준비은행 FRED 공개 자료). 하루쯤 늦게 올라오므로, 앱이 아침에 찾은 값을 검산하는 기준으로 씁니다."""
from __future__ import annotations

import csv
import io
from datetime import date, timedelta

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


def load(log=print) -> list:
    try:
        r = requests.get(URL, params=dict(id="NASDAQCOM", cosd=str(date.today() - timedelta(days=30))), timeout=30)
        r.raise_for_status()
        return parse(r.text)
    except requests.RequestException as e:
        log(f"나스닥 기준값을 받지 못했습니다({type(e).__name__}).")
        return []
