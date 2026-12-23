"""최근 1년 영업이익·매출과 부채비율(DART 분기보고서). 보고서가 접수된 날부터 안 것으로 봅니다.

주도 테마에서 최근 1년 영업적자 기업을 빼는 데 씁니다. DART_API_KEY가 없거나 받지 못하면 빼지 않습니다.
"""
from __future__ import annotations

import io
import json
import os
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import requests

from .data import CACHE

API = "https://opendart.fss.or.kr/api/"
FILE = CACHE / "finance.json"
REPORTS = [("11013", 1, (4, 1)), ("11012", 2, (7, 1)), ("11014", 3, (10, 1)), ("11011", 4, (13, 1))]      # 코드, 분기, 나오기 시작하는 달
NAMES = {"매출액": "rev", "영업이익": "op", "영업이익(손실)": "op", "부채총계": "debt", "자본총계": "eq"}


def periods(today: date, n: int = 4) -> list[tuple[int, str, int]]:
    """이미 나왔을 최근 보고서 n개와, 그 1년 합계를 구하는 데 필요한 사업보고서. 새것부터 (해, 코드, 분기)."""
    out = []
    for y in range(today.year, today.year - 4, -1):
        for code, q, (m, d) in REPORTS[::-1]:
            if date(y + (m > 12), m % 12 if m > 12 else m, d) <= today:
                out.append((y, code, q))
    got = out[:n]
    need = {(y - 1, "11011", 4) for y, _, q in got if q < 4} - set(got)
    return got + sorted(need, reverse=True)


def _num(x) -> float | None:
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def parse(rows: list[dict]) -> dict:
    """DART 응답 → {(종목코드): {접수일, op, rev, debt, eq, ...}}. 연결재무제표가 있으면 그것을 씁니다."""
    out = {}
    for x in rows:
        k = NAMES.get(str(x.get("account_nm", "")).replace(" ", ""))
        if not k:
            continue
        a = out.setdefault(x["stock_code"], dict(d=x["rcept_no"][:8]))
        if k in a and x.get("fs_div") != "CFS":
            continue
        a[k] = dict(cur=_num(x.get("thstrm_amount")), cum=_num(x.get("thstrm_add_amount")), pcum=_num(x.get("frmtrm_add_amount")), prev=_num(x.get("frmtrm_amount")))
    return out


def trailing(a: dict, q: int, annual: dict | None, k: str) -> float | None:
    """최근 1년 합계 = 올해 누적 + 작년 전체 - 작년 같은 때까지의 누적."""
    x = a.get(k)
    if not x:
        return None
    if q == 4:
        return x["cur"]
    cum, pcum = (x["cur"], x["prev"]) if q == 1 and x["cum"] is None else (x["cum"], x["pcum"])
    last = (annual or {}).get(k, {}).get("cur")
    return None if None in (cum, pcum, last) else cum + last - pcum


def build(got: dict) -> dict[str, list]:
    """{(해, 코드, 분기): parse 결과} → {종목코드: [[접수일, 1년 영업이익(억), 1년 매출(억), 부채비율(%)], ...]} 오래된 순."""
    out = {}
    for (y, _, q), table in got.items():
        before = got.get((y - 1, "11011", 4), {})
        for code, a in table.items():
            op, rev = (trailing(a, q, before.get(code), k) for k in ("op", "rev"))
            debt, eq = (a.get(k, {}).get("cur") for k in ("debt", "eq"))
            if op is not None:
                d = a["d"]
                out.setdefault(code, []).append([f"{d[:4]}-{d[4:6]}-{d[6:]}", round(op / 1e8), None if rev is None else round(rev / 1e8),
                                                 round(100 * debt / eq) if debt is not None and eq and eq > 0 else None])
    return {c: sorted(v) for c, v in out.items()}


def corps(key: str, fresh_days: int = 7) -> dict[str, str]:
    """{종목코드: DART 회사 코드}"""
    path = CACHE / "corp.json"
    if path.exists() and time.time() - path.stat().st_mtime < fresh_days * 86400:
        return json.loads(path.read_text(encoding="utf-8"))
    z = zipfile.ZipFile(io.BytesIO(requests.get(API + "corpCode.xml", params=dict(crtfc_key=key), timeout=60).content))
    out = {(e.findtext("stock_code") or "").strip(): e.findtext("corp_code").strip() for e in ET.fromstring(z.read(z.namelist()[0])).iter("list")}
    out.pop("", None)
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def holdings(rows: list[dict], since: str) -> list | None:
    """임원·주요주주 보유 변동 요약 [늘린 건수, 줄인 건수, 합계(주), 마지막 보고일]. 처음 하는 보고는 가진 수량 전체가 증가로 적혀 있어 뺍니다."""
    up = down = total = 0
    last = ""
    for x in rows:
        day, ch, have = x["rcept_dt"], _num(x.get("sp_stock_lmp_irds_cnt")), _num(x.get("sp_stock_lmp_cnt"))
        if day < since or not ch or (have is not None and abs(ch) == have):
            continue
        up, down, total, last = up + (ch > 0), down + (ch < 0), total + ch, max(last, day)
    return [up, down, int(total), last] if last else None


def insiders(codes, today: date | None = None, days: int = 60, limit: float = 150) -> dict[str, list]:
    """추천·예비 후보의 최근 보유 변동. 참고용이며 확률에는 넣지 않습니다(DART가 최근 2년만 제공해 검증할 수 없음)."""
    key, today, path = os.getenv("DART_API_KEY"), today or date.today(), CACHE / "insider.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old = old if old.get("day") == str(today) else dict(day=str(today), rows={})
    todo, t0 = [c for c in codes if c not in old["rows"]], time.time()
    if key and todo and limit > 0:
        try:
            corp = corps(key)
        except (requests.RequestException, zipfile.BadZipFile, ET.ParseError):
            corp = {}
        since = str(today - timedelta(days))

        def one(c):
            if time.time() - t0 > limit or c not in corp:          # 이 조회는 한 건에 10초 넘게 걸리기도 해서 전체 시간을 제한
                return c, False
            try:
                r = requests.get(API + "elestock.json", timeout=40, params=dict(crtfc_key=key, corp_code=corp[c])).json()
            except (requests.RequestException, ValueError):
                return c, False
            return c, holdings(r["list"], since) if r.get("status") == "000" else None if r.get("status") == "013" else False
        with ThreadPoolExecutor(6) as ex:
            got = {c: v for c, v in ex.map(one, todo) if v is not False}
        old["rows"].update(got)
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(old), encoding="utf-8")
        print(f"임원·주요주주 보유 변동: {len(got)}/{len(todo)}개 종목 확인")
    return {c: v for c, v in old["rows"].items() if v}


def load(codes, today: date | None = None, fresh_hours: int = 20, limit: float = 240) -> dict[str, list]:
    """limit초 안에 다 받지 못하면(낮에는 DART가 느림) 지난번 자료를 씁니다. 재무 자료는 분기마다만 바뀌어 하루 늦어도 괜찮습니다."""
    t0 = time.time()
    old = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else None
    key = os.getenv("DART_API_KEY")
    if old and (not key or time.time() - old["at"] < fresh_hours * 3600):
        return old["rows"]
    if not key:
        return {}
    try:
        corp = corps(key)
        ids = [corp[c] for c in codes if c in corp]
        jobs = [(p, ids[i:i + 100]) for p in periods(today or date.today()) for i in range(0, len(ids), 100)]

        def one(job):
            (y, code, _), part = job
            for attempt in range(3):
                if time.time() - t0 > limit:
                    raise ValueError("DART가 느려 지난 자료를 씁니다")
                try:
                    r = requests.get(API + "fnlttMultiAcnt.json", timeout=40, params=dict(crtfc_key=key, corp_code=",".join(part), bsns_year=y, reprt_code=code)).json()
                except (requests.RequestException, ValueError):
                    time.sleep(2 * (attempt + 1))
                    continue
                if r.get("status") in ("000", "013"):
                    return job[0], r.get("list", [])
                raise ValueError(r.get("status"))
            raise ValueError("응답 없음")
        got = {}
        with ThreadPoolExecutor(4) as ex:
            for p, rows in ex.map(one, jobs):
                got.setdefault(p, {}).update(parse(rows))
        rows = build(got)
        if len(rows) < 0.5 * len(ids):
            raise ValueError("자료 부족")
    except (requests.RequestException, zipfile.BadZipFile, ET.ParseError, ValueError, KeyError) as e:
        print("  재무 자료를 새로 받지 못했습니다:", type(e).__name__, "" if isinstance(e, requests.RequestException) else e)      # 주소에 키가 있어 통신 오류 내용은 적지 않음
        return old["rows"] if old else {}
    CACHE.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(dict(at=time.time(), rows=rows), ensure_ascii=False), encoding="utf-8")
    print(f"재무 자료: {len(rows):,}개 종목, 최근 1년 영업적자 {sum(v[-1][1] < 0 for v in rows.values()):,}개")
    return rows


def at(rows: list | None, day: str) -> list | None:
    """그날 밤까지 접수된 가장 최근 값."""
    now = [x for x in rows or [] if x[0] <= day]
    return now[-1] if now else None


def expect(fin: dict, cap: pd.Series, amt20: pd.Series, day) -> pd.DataFrame:
    """시가총액 중 지금 이익으로 설명되지 않는 몫(기대감). cap·amt20은 원.

    pv: 1 - (1년 영업이익 × 0.78 ÷ 9%) ÷ 시가총액. 세금을 뺀 이익이 그대로 이어질 때의 값을 뺀 나머지입니다.
    rk: 하루 거래대금 10억 원 이상 흑자 기업 가운데 기대감이 높은 순위(0~1). gq: 최근 분기 영업이익이 1년 전보다 늘어난 폭(매출 대비)."""
    day, out = str(day)[:10], {}
    for c, v in fin.items():
        v = [x for x in v or [] if x[0] <= day]
        if not v or v[-1][1] is None or not cap.get(c, 0) > 0:
            continue
        op, rev = v[-1][1], v[-1][2]
        gq = (op - v[-2][1]) / (rev / 4) if len(v) > 1 and v[-2][1] is not None and rev and rev > 0 else None
        out[c] = (1 - op * 1e8 * .78 / .09 / cap[c] if op > 0 else None, gq)
    d = pd.DataFrame.from_dict(out, orient="index", columns=["pv", "gq"], dtype=float)
    d["rk"] = d.pv.where(amt20.reindex(d.index) >= 1e9).rank(pct=True)
    return d


def rebound(e: pd.DataFrame) -> frozenset:
    """스윙에서 먼저 볼 종목: 기대감 상위 30%인데 최근 분기 이익이 줄어든 종목. 많이 빠진 뒤의 반등이 두 기간 모두 더 컸습니다."""
    return frozenset(e.index[(e.rk >= .7) & (e.gq < -.01)])


def losses(fin: dict, day: str) -> set[str]:
    return {c for c, v in fin.items() if (x := at(v, day)) and x[1] < 0}
