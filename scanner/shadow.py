"""숨은 실전 기록(연구용): 매일 밤 급락 위험·급등 후보·호재 종목 모델의 점수를 남깁니다.

앱 화면과 알림에는 쓰지 않습니다. 과거 시험을 통과한 모델이 실제로도 맞는지 몇 주 뒤에 채점하려고 쌓는 기록입니다.
- crash: 다음 날 시가에 사서 5일 안에 -10%에 닿을 위험
- surge: 비슷하게 출렁이는 종목보다 +20%에 먼저 닿을 가능성(변동성 자체는 변수에서 뺌)
- good : 호재 공시가 난 종목끼리 비교한 순위 점수
모델은 /assets/shadow 에 있고, 변수 계산은 연구 때와 같은 식입니다(tests의 값 비교로 확인).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import data, filing, finance, trust
from .flows import KST, push

HERE = Path(__file__).resolve().parent / "assets" / "shadow"
WINDOWS = {"contract": r"^단일판매ㆍ?\S*공급계약\s*체결", "earn": r"영업\(?잠정\)?실적|잠정.*실적|손익구조", "buyback": r"자기주식\s*취득\s*결정|무상증자결정",
           "dilute": r"유상증자결정|(?:전환사채|신주인수권부사채|교환사채)권?발행결정",
           "risk": r"상장폐지|상장적격성|횡령|배임|불성실공시|회생절차|감사의견|감자결정|매매거래\s*정지|최대주주\s*변경",
           "ir": r"기업설명회", "rumor": r"조회공시|풍문", "any": r"."}
KINDS = {"d_con": r"^단일판매ㆍ?\S*공급계약\s*체결", "d_ear": r"영업\(?잠정\)?실적|잠정.*실적", "d_pl": r"손익구조", "d_buy": r"자기주식\s*취득\s*결정",
         "d_free": r"무상증자결정", "d_canc": r"소각", "d_pat": r"특허", "d_clin": r"임상|품목허가|기술이전|라이선스", "d_inv": r"신규시설투자|타법인\s*주식",
         "d_div": r"배당\s*결정", "d_bad": r"유상증자결정|전환사채권?발행결정|신주인수권부사채|횡령|배임|불성실|감자결정|최대주주\s*변경"}
ALL = 3447       # 학습 자료의 종목 수(없어진 종목 포함). 20일선 위 비율을 학습 때와 같은 분모로 계산
GOOD = ["d_con", "d_ear", "d_pl", "d_buy", "d_free", "d_canc", "d_pat", "d_clin", "d_inv"]


def technical(px: dict[str, np.ndarray], themes: list[list[int]]) -> dict[str, np.ndarray]:
    """[날 × 종목] 표 → 마지막 날의 변수. 연구 코드(dl_prep.py)와 같은 식."""
    O, H, L, C, V, A = (np.asarray(px[k], dtype=np.float32) for k in ("Open", "High", "Low", "Close", "Volume", "Amount"))
    n, m = C.shape

    def sh(a, k):
        o = np.full_like(a, np.nan)
        o[k:] = a[:-k]
        return o

    def roll(a, w, q, f="mean"):
        return getattr(pd.DataFrame(a).rolling(w, min_periods=q), f)().values.astype(np.float32)

    def rm(a, w):
        return roll(a, w, int(w * .8))
    last = lambda a: a[-1]
    pc = sh(C, 1)
    r1 = C / pc - 1
    F = {}
    for k in (1, 3, 5, 10, 20, 60, 120):
        F[f"ret{k}"] = last(C / sh(C, k) - 1)
    for w in (5, 20, 60, 120):
        F[f"ma{w}"] = last(C / rm(C, w) - 1)
    F["hi250"], F["lo60"] = last(C / roll(C, 250, 200, "max") - 1), last(C / roll(C, 60, 50, "min") - 1)
    tr = np.fmax(H - L, np.fmax(abs(H - pc), abs(L - pc))) / C
    a14, a60 = rm(tr, 14), rm(tr, 60)
    F["atr14"], F["atrsq"] = last(a14), last(a14 / a60)
    F["volsq"] = last(roll(r1, 20, 16, "std") / roll(r1, 120, 90, "std"))
    v60, am20 = sh(rm(V, 60), 1), sh(rm(A, 20), 1)
    F["vr1"], F["vr5"], F["vr20"] = last(V / v60), last(rm(V, 5) / v60), last(rm(V, 20) / v60)
    F["lam"], F["amtr"] = last(np.log10(np.maximum(am20, 1))), last(rm(A, 5) / am20)
    F["clpos"], F["upsh"], F["body"] = last((C - L) / np.maximum(H - L, 1e-6)), last((H - np.fmax(O, C)) / C), last((C - O) / O)
    F["maxr20"], F["nup10_60"] = last(roll(r1, 20, 16, "max")), last(roll((r1 >= .1).astype(np.float32), 60, 40, "sum"))
    F["lpx"] = last(np.log10(np.maximum(C, 1)))
    mk = np.nanmedian(r1, 1)
    full = lambda x: np.full(m, x, np.float32)
    F["mk1"], F["mk20"] = full(mk[-1]), full(mk[-20:].sum())
    with np.errstate(invalid="ignore"):
        F["breadth"], F["hot_mk"] = full((last(C) > last(rm(C, 20))).sum() / ALL), full(np.nansum(last(r1) >= .15))
    r, r5 = last(r1), F["ret5"]
    b1, b5, hot, nth = (np.full(m, np.nan, np.float32) for _ in range(4))
    nth[:] = 0
    for cs in themes:
        cs = np.asarray(cs)
        x1, x5, xh = np.nanmean(r[cs]), np.nanmean(r5[cs]), np.nansum(r[cs] >= .1) / len(cs)
        b1[cs], b5[cs], hot[cs] = np.fmax(b1[cs], x1), np.fmax(b5[cs], x5), np.fmax(hot[cs], xh)
        nth[cs] += 1
    F.update(th1=b1, th5=b5, thhot=hot, thlag=b5 - r5, nth=nth)
    return F


def filed(f: pd.DataFrame, dates: list[str], codes: list[str]) -> dict[str, np.ndarray]:
    """공시 → 마지막 날의 변수. f: d(YYYYMMDD), c, t. f_*는 전날까지 나온 것, d_*는 그날까지 나온 것."""
    n, at = len(dates), {c: k for k, c in enumerate(codes)}
    f = f[f.c.isin(at) & ~f.t.str.contains("정정")]
    i, j = np.searchsorted(dates, f.d.values), f.c.map(at).values.astype(int)      # 쉬는 날 공시는 다음 거래일 것으로 침
    x = f.t.str.replace(r"^(\[[^\]]+\]\s*)+", "", regex=True)
    out = {}

    def count(hit, lo, hi, once=False):
        z = np.zeros((n, len(codes)), np.float32) if once else np.zeros(len(codes), np.float32)
        k = hit & (i >= max(lo, 0)) & (i < hi)
        if once:                                         # 하루에 여러 건이어도 한 번으로
            z[i[k], j[k]] = 1
            return z.sum(0)
        np.add.at(z, j[k], 1)
        return z
    for k, p in WINDOWS.items():
        hit = x.str.contains(p, regex=True).values
        out[f"f_{k}5"], out[f"f_{k}20"] = count(hit, n - 6, n - 1), count(hit, n - 21, n - 1)
    for k, p in KINDS.items():
        hit = x.str.contains(p, regex=True).values
        out[k], out[k + "60"] = count(hit, n - 1, n, True), count(hit, n - 60, n, True)
    return out


def quarters(tables: list[dict]) -> dict[str, list]:
    """최근 분기 보고서(새것부터) → {종목: [접수일, 자본, 부채비율, 이익 증가(매출 대비), 매출 증가율]}. 종목마다 가장 새 보고서만."""
    out = {}
    for t in tables:
        for c, a in t.items():
            if c in out or "op" not in a:
                continue
            g = lambda k, f: (a.get(k) or {}).get(f)
            op, op0, rev, rev0, eq, debt = g("op", "cur"), g("op", "prev"), g("rev", "cur"), g("rev", "prev"), g("eq", "cur"), g("debt", "cur")
            out[c] = [a["d"], eq, debt / eq if debt is not None and eq else None,
                      (op - op0) / abs(rev) if None not in (op, op0) and rev else None, rev / rev0 - 1 if rev is not None and rev0 else None]
    return out


def reports(path: Path, codes: list[str], today) -> dict[str, list]:
    """최근 두 분기 보고서를 받아 저장. 받지 못하면 지난번 것을 씁니다."""
    box, key = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}), os.getenv("DART_API_KEY")
    old = box.get("rows", {})
    if old and (today - datetime.strptime(box["at"], "%Y-%m-%d").date()).days < 3:      # 분기마다만 바뀌고 저녁엔 DART가 느려 3일에 한 번
        return old
    try:
        corp = finance.corps(key)
        ids, tables = [corp[c] for c in codes if c in corp], []
        for y, code, _ in finance.periods(today, 2)[:2]:
            t = {}

            def get(i, y=y, code=code):
                for _ in range(3):
                    try:
                        r = requests.get(finance.API + "fnlttMultiAcnt.json", timeout=40, params=dict(
                            crtfc_key=key, corp_code=",".join(ids[i:i + 100]), bsns_year=y, reprt_code=code)).json()
                    except (requests.RequestException, ValueError):
                        time.sleep(3)
                        continue
                    if r.get("status") not in ("000", "013"):
                        raise RuntimeError(str(r.get("status")))
                    return finance.parse(r.get("list", []))
                raise RuntimeError("응답 없음")
            with ThreadPoolExecutor(4) as ex:
                for x in ex.map(get, range(0, len(ids), 100)):
                    t.update(x)
            tables.append(t)
        new = quarters(tables)
        if len(new) < .5 * len(ids):
            raise RuntimeError("자료 부족")
        path.write_text(json.dumps(dict(at=str(today), rows=new)), encoding="utf-8")
        return new
    except Exception as e:                               # 주소에 키가 있어 종류만 적음
        print(f"  분기 재무를 새로 받지 못해 지난 자료({len(old)}종목)를 씁니다: {type(e).__name__}")
        return old


def money(fin: dict, codes: list[str], cap: np.ndarray, day: str, quarter: dict | None = None) -> dict[str, np.ndarray]:
    v = np.full((7, len(codes)), np.nan, np.float32)
    for q, c in enumerate(codes):
        x = finance.at(fin.get(c), day)
        if x:
            op, rev, debt = x[1], x[2], x[3]
            if op is not None:
                v[0, q] = op / rev if rev else np.nan
                v[2, q] = op * 1e8 / cap[q] if cap[q] > 0 else np.nan
            if debt is not None:
                v[1, q] = debt / 100
        z = (quarter or {}).get(c)
        if z and z[0] <= day.replace("-", ""):
            for k, x in ((1, z[2]), (4, z[1] / cap[q] if z[1] is not None and cap[q] > 0 else None), (5, z[3]), (6, z[4])):
                if x is not None:
                    v[k, q] = x
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"마진": v[0], "부채": v[1], "익수익률": v[2], "순자산비": v[4], "이익성장": v[5], "매출성장": v[6], "시총": np.log10(np.where(cap > 0, cap, np.nan)).astype(np.float32)}


def models(only: list[str] | None = None) -> dict:
    import lightgbm as lgb
    meta = json.loads((HERE / "meta.json").read_text(encoding="utf-8"))
    meta = {k: v for k, v in meta.items() if not only or k in only}
    for v in meta.values():
        v["m"] = {k: [lgb.Booster(model_str=gzip.decompress((HERE / f).read_bytes()).decode()) for f in fs] for k, fs in v["files"].items()}
    return meta


def score(F: dict[str, np.ndarray], ok: np.ndarray, common: np.ndarray, meta: dict) -> pd.DataFrame:
    """종목마다 세 모델의 점수. 조건에 맞지 않으면 빈칸."""
    m = len(ok)
    pred = lambda v, k, rows: np.mean([b.predict(np.stack([F[c][rows] for c in v["cols"]], 1)) for b in v["m"][k]], 0)
    out = {k: np.full(m, np.nan) for k in ("crash", "surge", "good")}
    rows = np.flatnonzero(ok)
    out["crash"][rows] = pred(meta["crash"], "p", rows)
    big = ok & common & (F["lam"] >= np.log10(3e9)) & (F["d_bad"] == 0)
    rows = np.flatnonzero(big & (np.abs(F["ret1"]) < .15))
    out["surge"][rows] = pred(meta["surge"], "p", rows)
    if "safe" in meta:                                   # 닮은 종목(같은 날, 비슷한 변동성·거래대금)보다 -10%에 먼저 닿을 위험이 낮을수록 높은 점수
        out["safe"] = np.full(m, np.nan)
        rows = np.flatnonzero(big & (np.abs(F["ret1"]) < .15))
        out["safe"][rows] = -pred(meta["safe"], "p", rows)
    good = big & (sum(F[k] for k in GOOD) > 0) & (F["ret1"] < .29)
    rows = np.flatnonzero(good)
    if len(rows):
        out["good"][rows] = pred(meta["good"], "up", rows) - pred(meta["good"], "dw", rows)
    return pd.DataFrame(out)


def filings(path: Path, today: datetime) -> pd.DataFrame:
    """최근 공시 목록(100일치 보관, 새 날짜만 더 받음). 주소에 키가 있어 오류 내용은 적지 않습니다."""
    old = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["d", "c", "t", "no"])
    key = os.getenv("DART_API_KEY")
    since = (datetime.strptime(old.d.max(), "%Y%m%d") - timedelta(days=1)) if len(old) else today.replace(tzinfo=None) - timedelta(days=100)
    new, stop = [], today.replace(tzinfo=None)

    def ask(a, b, cls, kind, page):
        for _ in range(3):
            try:
                r = requests.get("https://opendart.fss.or.kr/api/list.json", timeout=30, params=dict(
                    crtfc_key=key, bgn_de=a, end_de=b, corp_cls=cls, pblntf_ty=kind, page_no=page, page_count=100)).json()
            except (requests.RequestException, ValueError):
                time.sleep(3)
                continue
            if r.get("status") not in ("000", "013"):    # 013 = 자료 없음
                raise RuntimeError(f"공시 목록 {r.get('status')}")
            return r
        raise RuntimeError("공시 목록을 받지 못했습니다")
    jobs = []
    while since <= stop:                                 # 한 번에 3개월까지만 되므로 30일씩
        to = min(since + timedelta(days=29), stop)
        jobs += [(since.strftime("%Y%m%d"), to.strftime("%Y%m%d"), cls, kind) for cls in "YK" for kind in "BI"]
        since = to + timedelta(days=1)
    with ThreadPoolExecutor(6) as ex:
        first = list(ex.map(lambda q: ask(*q, 1), jobs))
        rest = [(*q, k) for q, r in zip(jobs, first) for k in range(2, int(r.get("total_page", 0) or 0) + 1)]
        for r in [*first, *ex.map(lambda q: ask(*q), rest)]:
            new += [(x["rcept_dt"], x["stock_code"], " ".join(x["report_nm"].split()), x["rcept_no"]) for x in r.get("list", []) if x.get("stock_code")]
    df = pd.concat([old, pd.DataFrame(new, columns=old.columns)], ignore_index=True).drop_duplicates("no")
    df = df[df.d >= (today - timedelta(days=100)).strftime("%Y%m%d")].sort_values(["d", "no"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def today(m: data.Market, D: dict, f: pd.DataFrame, fin: dict, quarter: dict | None) -> tuple[dict, np.ndarray, np.ndarray]:
    """마지막 날 전 종목의 변수, 볼 만한 종목인지, 학습에 넣었던 종류인지."""
    codes, dates = list(m.px["Close"].columns), [str(d)[:10] for d in m.dates]
    at = {c: k for k, c in enumerate(codes)}
    th = [[at[c] for c in cs if c in at] for _, cs in D["themes"]]
    F = technical({k: m.px[k].values for k in ("Open", "High", "Low", "Close", "Volume", "Amount")}, [t for t in th if len(t) >= 3])
    F.update(filed(f, [d.replace("-", "") for d in dates], codes))
    F.update(money(fin, codes, m.info.Marcap.reindex(codes).values.astype(float), dates[-1], quarter))
    F["has_dart"] = np.ones(len(codes), np.float32)
    F["dow"] = np.full(len(codes), datetime.strptime(dates[-1], "%Y-%m-%d").weekday(), np.float32)
    C = m.px["Close"].values[-1]
    ok = (F["lam"] >= 9) & (C >= 1000) & np.isfinite(F["ret1"]) & np.isfinite(F["ret120"]) & (F["f_risk5"] == 0)
    common = np.array([c[-1] == "0" and c not in ("005930", "000660") for c in codes])      # 우선주와 초대형 두 종목은 급등·호재 모델에서 뺌(학습 때와 같게)
    return F, ok, common


def pull(name: str, to: Path, keep: bool = False) -> bool:
    """밤마다 쌓는 연구 자료(flows 브랜치) 한 파일을 받습니다. 없는 파일이면 False. keep이면 받아 둔 것을 그대로 쓰고, 끝내 받지 못하면 지난번에 받아 둔 것을 씁니다."""
    if keep and to.exists():
        return True
    repo = os.getenv("GITHUB_REPOSITORY") or "imchrisljy2000/Korea-Stock-Scanner"
    for wait in (4, 15, 0):                              # 받다가 끊기거나 잠깐 막히면 쉬었다가 두 번 더
        try:
            r = requests.get(f"https://raw.githubusercontent.com/{repo}/flows/{name}", timeout=30)
            if r.status_code == 404:
                return False
            r.raise_for_status()
            {".gz": gzip.decompress, ".json": json.loads}.get(Path(name).suffix, len)(r.content)      # 깨진 파일은 저장하지 않음
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(r.content)
            return True
        except (requests.RequestException, OSError, EOFError, ValueError):
            if wait:
                time.sleep(wait)
            elif to.exists():
                print(f"  {name}을 새로 받지 못해 지난번에 받아 둔 것을 씁니다.")
                return True
            else:
                raise
    return False


def known(m: data.Market, fin: dict | None = None) -> dict:
    """그날까지 나온 공시·재무까지 넣은 마지막 날의 변수. '급락 위험 낮음'과 주도 테마 순서가 함께 씁니다. m은 1년 반 넘는 시세(data.load(620))."""
    root, day = data.CACHE / "shadow", str(m.dates[-1])[:10]
    for n in ("filings.csv", "quarter.json"):
        if not pull(f"shadow/{n}", root / n):
            raise RuntimeError(f"{n} 없음")
    fresh = bool(os.getenv("DART_API_KEY"))
    try:                                                 # 어젯밤 목록에 오늘 새로 나온 공시만 더함
        f = filings(root / "filings.csv", datetime.now(KST)) if fresh else None
    except (RuntimeError, requests.RequestException) as e:
        f, fresh = None, False
        print("  오늘 공시를 받지 못해 어젯밤 목록을 씁니다:", str(e) if isinstance(e, RuntimeError) else type(e).__name__)
    filed_all = pd.read_csv(root / "filings.csv", dtype=str) if f is None else f
    f = filed_all[filed_all.d <= day.replace("-", "")]
    q = json.loads((root / "quarter.json").read_text(encoding="utf-8"))["rows"]
    if fin is None:
        fin = json.loads(finance.FILE.read_text(encoding="utf-8"))["rows"] if finance.FILE.exists() else {}
    F, ok, common = today(m, dict(themes=[]), f, fin, q)      # 테마 구성은 변수에 쓰지 않음
    codes, days = list(m.px["Close"].columns), [str(d)[:10] for d in m.dates[:-1]]      # late: 전 거래일까지 나온 공시와 재무만 아는 셈
    late = {k: v for k, v in filed(f, [d.replace("-", "") for d in days], codes).items() if k[:2] == "d_"}
    late |= {k: v for k, v in money(fin, codes, m.info.Marcap.reindex(codes).values.astype(float), days[-1], q).items() if k != "시총"}
    return dict(day=day, codes=codes, F=F, ok=ok, common=common, fresh=fresh, late=late, filed=filed_all)


CALM = 2 / 3                                             # 그날 볼 만한 종목 가운데 위험이 낮은 쪽 3분의 1


def calm(D: dict, K: dict | None = None) -> list[str]:
    """주도 테마 추천·예비 가운데 급락 위험이 낮은 종목. 화면의 '급락 위험 낮음' 표시에 쓰고, 추천 순서는 바꾸지 않습니다. K: known()이 만든 변수.

    비슷한 종목(같은 날, 비슷한 변동성·거래대금)보다 -10%에 먼저 닿을 위험을 모델 다섯 개로 봅니다.
    과거 주도 테마 추천에서 10% 넘게 잃은 매매: 낮음 4.3%(2021~23)·6.5%(2024~26), 나머지 12.3%·11.2%. 스윙은 최근 기간에 갈리지 않아 표시하지 않습니다.
    테마 구성과 수정 주가 값은 지금 아는 것이 과거 시험에 섞일 수 있어 변수에서 뺐습니다(2026-12-25)."""
    want = list(dict.fromkeys([*(D["gate"].get("lead") or []), *(D["picks"].get("lead") or [])]))
    if not want:
        return []
    K = K or known(data.load(620))
    if K["day"] != D["asof"]:
        return []
    if os.getenv("DART_API_KEY") and not K["fresh"]:     # 오늘 나온 악재를 모르면 표시하지 않음
        raise RuntimeError("오늘 공시를 모름")
    F = K["F"]
    v = models(["risk"])["risk"]
    rows = np.flatnonzero(K["ok"] & K["common"] & (F["lam"] >= np.log10(3e9)) & (F["d_bad"] == 0) & (np.abs(F["ret1"]) < .15))
    x = np.stack([F[c][rows] for c in v["cols"]], 1)
    s = sum(pd.Series(-b.predict(x)).rank(pct=True) for b in v["m"]["p"])
    p = pd.Series(s.rank(pct=True).values, [K["codes"][k] for k in rows])
    return [c for c in want if p.get(c, 0) >= CALM]


def build(m: data.Market, D: dict, f: pd.DataFrame, fin: dict, meta: dict, quarter: dict | None = None) -> tuple[dict, pd.DataFrame]:
    """그날의 기록: 추천 종목의 위험 순위, 급등 후보·호재 상위, 그리고 전 종목 점수표."""
    codes, dates = list(m.px["Close"].columns), [str(d)[:10] for d in m.dates]
    at = {c: k for k, c in enumerate(codes)}
    F, ok, common = today(m, D, f, fin, quarter)
    s = score(F, ok, common, meta)
    s.insert(0, "c", codes)
    s["rank"] = s.crash.rank(pct=True)                   # 1에 가까울수록 그날 가장 위험한 쪽
    s["atr"], s["lam"] = F["atr14"], F["lam"]
    if os.getenv("SHADOW_CHECK"):                        # 연구 때 값과 맞는지 볼 때만: 변수 전부를 남김
        s = pd.concat([s, pd.DataFrame({"x_" + k: x for k, x in F.items()})], axis=1)
    s = s[ok].reset_index(drop=True)
    r = s.set_index("c")
    num = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)
    top = lambda k, n: [dict(c=c, s=num(v)) for c, v in r[k].dropna().sort_values(ascending=False).head(n).items()]
    pick = {k: [dict(c=c, rank=num(r["rank"].get(c, np.nan)), p=num(r.crash.get(c, np.nan))) for c in (D["gate"].get(k) or [])[:3]] for k in ("lead", "swing", "overnight")}
    # 스윙 추천과 예비 후보 중 목표가를 1.5배로 넓히는 편이 나을 종목: 예상 차이가 0.3%p를 넘으면 넓힘(2026-12-23부터 기록)
    G = dict(F, crank=pd.Series(s["rank"].values, s.c.values).reindex(codes).values)
    want = [c for c in dict.fromkeys([*(D["gate"].get("swing") or []), *((D.get("spare") or {}).get("swing") or [])]) if c in at]
    v, rows = meta.get("target"), np.array([at[c] for c in want], int)
    more = np.mean([b.predict(np.stack([G[k][rows] for k in v["cols"]], 1)) for b in v["m"]["p"]], 0) if v and len(rows) else []
    wide = [dict(c=c, more=num(x), wide=int(x > .003)) for c, x in zip(want, more)]
    return dict(d=dates[-1], at=datetime.now(KST).strftime("%Y-%m-%d %H:%M"), n=len(s), picks=pick, surge=top("surge", 10), good=top("good", 5), n_good=int(r.good.notna().sum()), target=wide), s


STRONG = "단일판매|공급계약|잠정|손익구조|매출액또는|자기주식취득|무상증자|소각|특허|임상|신규시설투자|수주"
KEEP = 10                                                # 소식 반영 표시를 남겨 두는 거래일


def reflected(m: data.Market, D: dict, f: pd.DataFrame, meta: dict, old: dict | None = None) -> dict:
    """호재 공시가 나온 종목이 '이미 반영'(0)·'중간'(1)·'덜 반영'(2) 중 어디인지. 앱의 참고 표시용이고 추천에는 쓰지 않습니다.

    기준선은 처음 보는 해의 예측에서 정한 하위·상위 20%. {종목: [날짜, 단계]}로 최근 10거래일 것만. 그 사이 해지된 계약은 표시를 지웁니다."""
    v = meta.get("read")
    if not v:
        return {}
    codes, dates = list(m.px["Close"].columns), [str(d)[:10] for d in m.dates]
    at, days = {c: k for k, c in enumerate(codes)}, dates[-KEEP:]
    out = {c: x for c, x in ((old or {}).get("rows") or {}).items() if x[0] >= days[0]}
    done = set((old or {}).get("days") or [])
    th = [t for t in ([at[c] for c in cs if c in at] for _, cs in D["themes"]) if len(t) >= 3]
    px = {k: m.px[k].values for k in ("Open", "High", "Low", "Close", "Volume", "Amount")}
    hit = f.t.str.contains(STRONG, regex=True) & ~f.t.str.contains("정정|해지|철회", regex=True) & f.c.isin(at)
    day = np.searchsorted([d.replace("-", "") for d in dates], f.d.values)      # 쉬는 날 공시는 다음 거래일 것으로
    gone = f.no.isin(list(filing.undone(f, dates[-KEEP - 1].replace("-", ""))))      # 맺었다가 해지한 계약
    hit &= ~gone
    for k in range(len(dates) - KEEP, len(dates)):
        rows = np.unique(f.c[hit & (day == k)].map(at).values.astype(int))
        if dates[k] in done or not len(rows):
            continue
        F = technical({a: b[:k + 1] for a, b in px.items()}, th)
        F.update(filed(f, [d.replace("-", "") for d in dates[:k + 1]], codes))
        F["has_dart"] = np.ones(len(codes), np.float32)
        F["dow"] = np.full(len(codes), datetime.strptime(dates[k], "%Y-%m-%d").weekday(), np.float32)
        ok = (F["lam"] >= np.log10(3e9)) & (px["Close"][k] >= 1000) & np.isfinite(F["ret1"]) & np.isfinite(F["ret120"]) & (F["f_risk5"] == 0)
        rows = rows[ok[rows]]
        if len(rows):
            p = np.mean([b.predict(np.stack([F[c][rows] for c in v["cols"]], 1)) for b in v["m"]["p"]], 0)
            out.update({codes[r]: [dates[k], int(x > v["lo"]) + int(x >= v["hi"])] for r, x in zip(rows, p)})
    for c, k in zip(f.c[gone], day[gone]):
        if k < len(dates) and c in out and out[c][0] == dates[k] and not (hit & (f.c == c) & (day == k)).any():
            del out[c]
    return dict(asof=dates[-1], days=days, rows=out)


def tries(D: dict, read: dict) -> dict:
    """실제 추천에는 넣지 않고 채점만 할 두 가지(2026-12-24부터).

    order: 스윙 추천·예비 네 종목 안에서 기대감 상위 30%이면서 최근 분기 이익이 줄어든 종목을 앞에 두면 고를 두 종목.
      과거 평균 1.14→1.33%(2018~23), 1.20→1.22%(2024~26)이고 최근 40거래일은 1.43→0.85%라 바로 넣지 않음.
    read: 추천 종목의 호재 반영 단계. 주도 테마에서 '덜 반영'이 두 기간 모두 나았지만(1.87 대 0.39%, 0.87 대 0.55%) 30·73건뿐이라 더 모음."""
    four = [*(D["gate"].get("swing") or []), *((D.get("spare") or {}).get("swing") or [])]
    hot = {c for c, x in (D.get("exp") or {}).items() if (x[1] or 0) >= 70 and x[2] is not None and x[2] < -1}
    rows = (read or {}).get("rows") or {}
    seen = dict.fromkeys(c for k in ("lead", "swing", "overnight") for c in [*(D["gate"].get(k) or []), *((D["picks"].get(k) or [])[:6] if k == "lead" else [])])
    return dict(order=dict(now=four[:2], new=sorted(four, key=lambda c: c not in hot)[:2], hot=[c for c in four if c in hot]), read={c: rows[c] for c in seen if c in rows})


def traded(m: data.Market, D: dict, fin: dict, meta: dict) -> dict:
    """실제 매매 결과로 배운 순위(연구용). 앱의 스윙 모델은 '5일 뒤 종가'로 배웠고, 이 모델은 앱과 같은 규칙(다음 날 시가에 사서 계단 목표·넓은 손절로 팔기)의 결과로 배웠습니다.

    두 순위를 반씩 더해 스윙 상위 4종목과 주도 테마 상위 3종목을 남깁니다. 과거 시험에서 주도 테마 평균은 0.99→1.28%(2018~23), 1.05→1.25%(2024~26)로
    나았지만 실제로 추천하는 스윙 상위 2종목은 1.33→1.25%(2024~26)로 나빠서 바로 넣지 않고 기록만 합니다."""
    from . import export, model
    v = meta.get("trade")
    if not v:
        return {}
    f, tech = export.features(m), model.features(m)
    group, _ = model.Peers(m, tech, export.universe(m, f)).at(-1)
    t = model.score(tech, export.allowed(m, f)["swing"].iloc[-1], "swing", -1, group)
    p = np.mean([b.predict(model.matrix(tech, t.index, -1, v["cols"])) for b in v["m"]["p"]], 0)
    t["s"] = t.s.rank(pct=True) + pd.Series(p, t.index).rank(pct=True)
    t = t.sort_values("s", ascending=False).drop(index=[s[0] for s in D["stocks"] if s[15] and s[0] in t.index])
    loss = finance.losses(fin, D["asof"])
    return dict(swing=[c for c in t.index if c not in loss][:4], lead=list(model.leaders(t, group, loss).index[:3]),
                now=dict(swing=[*(D["gate"].get("swing") or []), *((D.get("spare") or {}).get("swing") or [])], lead=(D["gate"].get("lead") or [])[:3]))


def safest(m: data.Market, D: dict, fin: dict, s: pd.DataFrame, n: int = 20) -> dict:
    """스윙 순위 상위 20종목 가운데 급락 위험이 가장 낮은 두 종목이면 어땠을지(연구용, 2026-12-24부터).

    과거 시험에서 지금 추천과 평균은 비슷한데(1.05→1.27% 2021~23, 1.35→1.32% 2024~26) -10% 넘게 잃은 매매가 7.3→5.8%, 9.7→6.1%로 줄고 승률은 2~3%p 낮았습니다.
    20은 2021~23 자료로만 정했습니다. 나중에 다른 폭도 채점할 수 있게 20종목의 점수를 모두 남깁니다."""
    from . import export, model
    if "safe" not in s:
        return {}
    f, tech = export.features(m), model.features(m)
    group, _ = model.Peers(m, tech, export.universe(m, f)).at(-1)
    t = model.score(tech, export.allowed(m, f)["swing"].iloc[-1], "swing", -1, group)
    out = finance.losses(fin, D["asof"]) | {x[0] for x in D["stocks"] if x[15]}
    rank = pd.Series(s.safe.rank(pct=True).values, s.c.values)
    top = [(c, float(rank.get(c, np.nan))) for c in t.index if c not in out][:n]
    top = [(c, round(v, 4) if np.isfinite(v) else 0.) for c, v in top]
    return dict(pick=[c for c, _ in sorted(top, key=lambda x: -x[1])[:2]], pool=top)


WHO = ("fr", "org", "ind", "pen", "tr", "pe", "prog")      # 외국인·기관·개인·연기금·투신·사모(백만 원), 프로그램(원)


def flow_raw(fdir: Path, m: data.Market, lag: int = 0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(투자자별 순매수(원)와 공매도 비중 [60일 × 종목], 같은 날들의 거래대금). 마지막 날(lag=1이면 그 전 거래일)까지."""
    codes, days = list(m.px["Close"].columns), [str(d)[:10].replace("-", "") for d in m.dates]
    days = days[:len(days) - lag][-60:]
    use = ["d", "c", "fr", "org", "ind", "pen", "tr", "pe", "prog", "ssr"]
    read = lambda f: pd.read_csv(f, usecols=use, dtype={"d": str, "c": str})
    got = [read(f) for f in (fdir / "d" / f"{d}.csv.gz" for d in days) if f.exists()]
    if len(got) < len(days):                             # 하루 파일이 없는 옛날은 과거치 묶음에서
        got = [x[x.d.isin(days)] for x in map(read, sorted((fdir / "hist").glob("*.csv.gz")))] + got
    t = pd.concat(got, ignore_index=True).drop_duplicates(["d", "c"], keep="last")
    t = t[t.d.isin(days) & t.c.isin(codes)]
    G = {k: t.pivot(index="d", columns="c", values=k).reindex(index=days, columns=codes).to_numpy("float64") * (1 if k in ("prog", "ssr") else 1e6) for k in use[2:]}
    dead = (G["fr"] == 0) & (G["org"] == 0) & (G["ind"] == 0)
    for g in G.values():
        g[dead] = np.nan
    return G, m.px["Amount"].to_numpy("float64")[:len(m.dates) - lag][-60:]


def flow_table(fdir: Path, m: data.Market, lag: int = 0, raw: tuple | None = None) -> dict[str, np.ndarray]:
    """마지막 날(lag=1이면 그 전 거래일)까지 알던 수급 변수: 순매수/거래대금 1·5·20일, 함께 산 날, 공매도 비중. 연구 코드(fl6.py)와 같은 식. raw: flow_raw()의 결과."""
    G, A = raw or flow_raw(fdir, m, lag)

    def add(a, w, least=None, mean=False):               # 끝에서 w일 합(또는 평균). 빈 날이 많으면 빈칸
        x, n = a[-w:], np.isfinite(a[-w:]).sum(0)
        v = np.nansum(x, 0) / (np.maximum(n, 1) if mean else 1)
        return np.where(n >= (least or max(3, w * 3 // 5)), v, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = {}
        for k in WHO:
            S[k + "1"], S[k + "5"], S[k + "20"] = G[k][-1] / A[-1], add(G[k], 5) / add(A, 5), add(G[k], 20) / add(A, 20)
        S["fo5"], S["fo20"] = S["fr5"] + S["org5"], S["fr20"] + S["org20"]
    both = np.where(np.isfinite(G["fr"]), (G["fr"] > 0) & (G["org"] > 0), np.nan)
    S["both5"], S["both20"], S["acc"] = add(both, 5), add(both, 20), S["fo5"] - S["fo20"]
    S["ss5"] = add(G["ssr"], 5, 3, True)
    S["ssd"] = S["ss5"] - add(G["ssr"], 60, 30, True)
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in S.items()}


def outcome(m: data.Market, D: dict, F: dict, fdir: Path, fin: dict, meta: dict) -> dict:
    """매매 결과로 배운 순위 2(연구용, 2026-12-28부터): 다음 날 시가에 사서 앱 규칙으로 판 결과가 '같은 날 비슷하게 출렁이는 종목들의 평균'보다 얼마나 나은지를 배운 모델.

    지금 순위와 반씩 더합니다. 과거 시험(실제로 사는 꼴)에서 주도 3종목 평균은 0.81→1.27%(2020~23)·1.04→1.19%(2024~26)로 나아졌고 승률은 73%쯤으로 같았습니다.
    스윙 2종목은 1.04→0.98%·1.14→1.15%로 나아지지 않았습니다. 실전에서도 같은지 보려고 스윙 10·주도 6종목을 지금 순위의 것과 나란히 적습니다."""
    from . import export, model
    v = meta.get("outcome")
    if not v:
        return {}
    f, tech = export.features(m), model.features(m)
    group, _ = model.Peers(m, tech, export.universe(m, f)).at(-1)
    t = model.score(tech, export.allowed(m, f)["swing"].iloc[-1], "swing", -1, group)
    at = {c: k for k, c in enumerate(m.px["Close"].columns)}
    rows = np.array([at[c] for c in t.index], int)
    S = flow_table(fdir, m, v.get("lag", 0)) if any(k.startswith("s_") for k in v["cols"]) else {}
    X = np.column_stack([F[k[2:]][rows] if k[:2] == "p_" else S[k[2:]][rows] if k[:2] == "s_" else model.matrix(tech, t.index, -1, [k])[:, 0] for k in v["cols"]])
    pr = sum(pd.Series(b.predict(X), t.index).rank(pct=True) for b in v["m"]["p"]).rank(pct=True)
    out, loss = {}, finance.losses(fin, D["asof"])
    bad = [s[0] for s in D["stocks"] if s[15] and s[0] in t.index]
    for nm, score in (("now", t.s.rank(pct=True)), ("new", t.s.rank(pct=True) + pr), ("only", pr)):
        r = t.assign(s=score).sort_values("s", ascending=False).drop(index=bad)
        out[nm] = dict(swing=[c for c in r.index if c not in loss][:10], lead=list(model.leaders(r, group, loss).index[:6]))
    return out


def run(fb: Path, site: Path) -> None:
    D = json.loads((site / "data.json").read_text(encoding="utf-8"))
    root, now = fb / "shadow", datetime.now(KST)
    if D["mode"] == "live":
        print("아직 장중 시세라 기록하지 않습니다.")
        return
    out = root / f"{D['asof'].replace('-', '')}.json"
    box = root / "read.json"
    old = json.loads(box.read_text(encoding="utf-8")) if box.exists() else None
    had = out.exists() and not os.getenv("SHADOW_CHECK")
    if had and old and old.get("asof", "") >= D["asof"]:
        print(f"{D['asof']} 기록이 이미 있습니다.")
        return
    data.update()
    m = data.load(620)
    check = bool(os.getenv("SHADOW_CHECK"))              # 값 대조용: 실제 기록과 섞이지 않게 check 파일로만 남김
    if check:
        D["asof"] = str(m.dates[-1])[:10]
    if str(m.dates[-1])[:10] != D["asof"]:
        print(f"확정 시세가 아직 아닙니다: 시세 {str(m.dates[-1])[:10]}, 추천 {D['asof']}. 다음 실행에서 기록합니다.")
        return
    f = filings(root / "filings.csv", now)
    try:                                                 # 회사마다 3년 치 공시 기록(앱의 '공시 기록 주의'). 실패하면 지난밤 표를 그대로 둠
        print(f"회사 공시 기록 {trust.keep(root, f, D['asof'])}건")
    except (OSError, ValueError, KeyError) as e:
        print("회사 공시 기록을 더하지 못함:", type(e).__name__)
    read = {}
    try:                                                 # 앱에 보여 줄 소식 반영 정도. 실패해도 기록은 남김
        read = reflected(m, D, f, models(), None if check else old)
        (root / ("read_check.json" if check else "read.json")).write_text(json.dumps(read, ensure_ascii=False), encoding="utf-8")
        L = [x[1] for x in read.get("rows", {}).values()]
        print(f"소식 반영 정도: {len(L)}종목 (덜 {L.count(2)}, 중간 {L.count(1)}, 이미 {L.count(0)})")
    except Exception as e:
        print("소식 반영 정도를 만들지 못함:", type(e).__name__, str(e)[:120])
    if had:                                              # 그날 기록은 한 번만 남기고 고치지 않음
        print("그날 기록은 이미 있어 소식 반영 정도만 올림:", "됨" if push(fb, f"소식 반영 {D['asof']}") else "실패")
        return
    fin = json.loads(finance.FILE.read_text(encoding="utf-8"))["rows"] if finance.FILE.exists() else {}
    q = reports(root / "quarter.json", list(m.px["Close"].columns), now.date())
    rec, s = build(m, D, f, fin, models(), q)
    rec["try"] = tries(D, read)
    try:
        rec["try"]["trade"] = traded(m, D, fin, models())
        print("매매 결과로 배운 순위:", {k: len(x) for k, x in rec["try"]["trade"].items()})
    except Exception as e:                               # 연구 기록 하나가 실패해도 나머지는 남김
        print("매매 결과로 배운 순위를 만들지 못함:", type(e).__name__, str(e)[:120])
    try:
        rec["try"]["safe"] = safest(m, D, fin, s)
        print("급락 위험이 낮은 스윙:", rec["try"]["safe"].get("pick"))
    except Exception as e:
        print("급락 위험이 낮은 스윙을 만들지 못함:", type(e).__name__, str(e)[:120])
    try:
        F, ok, common = today(m, D, f, fin, q)
        seen = ok & common & (F["lam"] >= np.log10(3e9))         # 하루 거래대금 30억이 안 되는 종목은 배울 때도 공시·재무 칸이 비어 있었음
        rec["try"]["outcome"] = outcome(m, D, {k: np.where(seen, v, np.nan) for k, v in F.items()}, fb, fin, models(["outcome"]))
        print("매매 결과로 배운 순위 2:", {k: x["swing"][:2] + x["lead"][:3] for k, x in rec["try"]["outcome"].items()})
    except Exception as e:
        print("매매 결과로 배운 순위 2를 만들지 못함:", type(e).__name__, str(e)[:120])
    try:                                                 # 이슈에 든 테마의 종목 전부: 이슈 자리 하나보다 훨씬 많은 종목으로 이슈의 힘을 나중에 견줌
        from . import longterm
        nf = site / "news.json"
        iss = longterm.issues(D["asof"], json.loads(nf.read_text(encoding="utf-8")) if nf.exists() else None)
        rec["try"]["hot"] = dict(why=iss, codes=sorted(longterm.issue_map(D["themes"], iss)))
        print("이슈 테마:", ", ".join(iss), len(rec["try"]["hot"]["codes"]), "종목")
    except Exception as e:
        print("이슈 테마를 적지 못함:", type(e).__name__, str(e)[:120])
    if check:
        out = root / "check.json"
    s.round(5).to_csv(out.with_suffix(".csv.gz"), index=False)
    out.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    ok = push(fb, f"숨은 기록 {D['asof']}")
    print(f"{D['asof']}: {rec['n']}종목 점수, 호재 {rec['n_good']}종목, 재무 {len(fin)}·분기 {len(q)}, 공시 {len(f)}건, 거래일 {len(m.dates)}, 올림 {'됨' if ok else '실패'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
