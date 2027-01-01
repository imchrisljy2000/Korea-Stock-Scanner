"""호재 변수: 공시 제목으로 본 호재의 종류와 나온 때, 그리고 발표 뒤 시장의 반응. 급등 후보를 고를 때 가장 크게 봅니다.

- 2018~2026년 공시로 확인한 것: 이름난 호재(공급계약, 실적 등)를 발표 다음 날 시가에 따라 사면 남는 것이 없었습니다. 이미 값에 담기기 때문입니다.
  그래서 호재가 있는지만 보지 않고 며칠 지났는지, 발표한 날과 그 뒤에 시장보다 얼마나 올랐는지를 함께 배운 점수를 씁니다.
- 좁은 호재(NARROW)가 20거래일 안에 있는 종목만 급등 후보가 됩니다.
- 해지·철회·취소 공시(공급계약 해지, 자사주 신탁 해지 등)는 후보 조건과 화면에 보이는 호재에서 뺍니다(2026-12-31). 모델이 보는 h_, hn_ 변수는 배울 때와 같아야 하므로 그대로 셉니다.
- 20거래일 안에 맺었다가 해지한 공급계약도 같은 곳에서 뺍니다(2027-01-04부터, filing.undone).
- 정정 공시는 세지 않고, 쉬는 날 나온 공시는 앞 거래일 저녁에 나온 것으로 봅니다(다음 거래일 시가 전에 알 수 있으므로).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

KINDS = dict(con=r"^단일판매", ear=r"영업\(?잠정\)?실적|잠정.*실적|영업실적", pl=r"손익구조", buy=r"자기주식\s*취득\s*결정|자기주식취득", free=r"무상증자", canc=r"소각",
             pat=r"특허", clin=r"임상|품목허가|기술이전|라이선스", key=r"투자판단", inv=r"신규\s*시설\s*투자", oth=r"타법인.*취득결정", mna=r"합병결정|분할결정|양수결정",
             own=r"최대주주\s*변경", paid=r"유상증자결정", cb=r"전환사채권?발행결정|신주인수권부사채", rum=r"조회공시|풍문", ir=r"기업설명회", val=r"기업가치", div=r"배당결정",
             halt=r"매매거래\s*정지|상장폐지|상장적격성|불성실|횡령|배임")
NARROW = ("con", "buy", "free", "canc", "pat", "inv", "val")
WIDE = (*NARROW, "ear", "pl", "ir", "clin", "key", "oth")
NAME = dict(con="공급계약", buy="자사주 취득", free="무상증자", canc="주식 소각", pat="특허", inv="시설 투자", val="기업가치 제고", ear="실적 발표", pl="실적 크게 바뀜", ir="기업설명회",
            clin="임상·기술이전", key="주요 경영사항", oth="다른 회사 지분 취득")
OTHER = dict(own="최대주주 변경", paid="유상증자", cb="전환사채 같은 빚", rum="조회공시·풍문", mna="합병·분할", div="배당", halt="거래정지 같은 위험")      # 호재가 아닌 종류(이유를 말할 때만 씀)
LAST, SPAN = 59, 20
OFF = r"해지|철회|취소"                                       # 호재가 없던 일이 되거나 끝난 공시
MONEY = re.compile(r"(\d[\d,]*조(?: [\d,]+억)?|\d[\d,]*(?:\.\d+)?억) 원")


def chip(kind: str, read: dict | None = None) -> str:
    """카드에 쓸 짧은 말: '공급계약 3,690억', '무상증자 1주당 1주'. read: 공시 원문을 읽은 것(filing.load)."""
    text = " ".join((read or {}).get("e") or [])
    m = re.search(r"([\d.]+)주를 공짜로", text) if kind == "free" else MONEY.search(text)
    return NAME.get(kind, "호재") + (f" 1주당 {m[1]}주" if m and kind == "free" else f" {m[1]}" if m else "")


def _sum(z: np.ndarray, w: int) -> np.ndarray:
    return z[-w:].sum(0)


def features(f: pd.DataFrame, days: list[str], codes: list[str], close: np.ndarray, void=()) -> tuple[pd.DataFrame, pd.Series, dict[str, list]]:
    """(종목 × h_ 변수, 좁은 호재가 20거래일 안에 있는지, {종목: [[종류, 날짜, 접수번호, 제목]...]}).
    f: 공시 목록(d YYYYMMDD, c, t, no), days: 거래일(YYYYMMDD, 오래된 것부터 90일 넘게), close: 날 × 종목 종가, void: 맺었다가 해지한 계약의 접수번호."""
    n, m, dn, at = len(days), len(codes), np.array(days), {c: k for k, c in enumerate(codes)}
    f = f[f.c.isin(at) & ~f.t.str.contains("정정") & (f.d >= days[0])]
    x = f.t.str.replace(r"^(\[[^\]]+\]\s*)+", "", regex=True)
    k = np.searchsorted(dn, f.d.values)
    i, j = np.where(np.isin(f.d.values, dn), k, k - 1), f.c.map(at).values.astype(int)
    keep = (i >= 0) & (i < n)
    cf = pd.DataFrame(np.asarray(close, np.float64)).ffill(limit=10).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.vstack([np.full((1, m), np.nan), cf[1:] / cf[:-1] - 1])
    r[~np.isfinite(r) | (np.abs(r) > .305)] = np.nan
    mid = np.array([np.nanmedian(v) if np.isfinite(v).any() else 0. for v in r])
    ex = np.nan_to_num(r - mid[:, None])
    cum = np.cumsum(ex, 0)
    off = x.str.contains(OFF, regex=True).to_numpy(bool) | (f.no.isin(list(void)).to_numpy(bool) if "no" in f else False)
    out, wide, narrow, kinds, said, gate = {}, np.zeros((n, m)), np.zeros((n, m)), np.zeros(m), {}, np.zeros(m, bool)
    for name, p in KINDS.items():
        h = x.str.contains(p, regex=True).to_numpy() & keep
        z = np.zeros((n, m))
        np.add.at(z, (i[h], j[h]), 1)
        z = np.minimum(z, 3)
        for w in (1, 5, SPAN):
            out[f"h_{name}{w}"] = _sum(z, w)
        if name in WIDE:
            wide += z > 0
            kinds += _sum(z, SPAN) > 0
            for q in np.flatnonzero(h & ~off & (i >= n - SPAN)):
                said.setdefault(codes[j[q]], []).append([name, f.d.iat[q], str(f.no.iat[q]) if "no" in f else "", x.iat[q]])
        if name in NARROW:
            narrow += z > 0
            gate[j[h & ~off & (i >= n - SPAN)]] = True
    out["h_kinds20"] = kinds

    def after(g, pre):
        """마지막 호재가 나온 날부터: 며칠째인지, 그날 시장보다 오른 폭, 그 뒤 오른 폭, 그 전 닷새 오른 폭"""
        some = (g[-(LAST + 1):] > 0).any(0)
        li = np.where(some, n - 1 - np.argmax(g[::-1] > 0, 0), 0)
        jj = np.arange(m)
        v = lambda a: np.where(some, a, np.nan)
        out[pre + "age"], out[pre + "react"], out[pre + "since"] = v(n - 1. - li), v(ex[li, jj]), v(cum[-1] - cum[li, jj])
        out[pre + "pre5"] = np.where(some & (li > 5), cum[np.maximum(li - 1, 0), jj] - cum[np.maximum(li - 6, 0), jj], np.nan)
    after(wide, "h_")
    after(narrow, "hn_")
    out["hn_n20"] = _sum(narrow, SPAN)
    for v in said.values():
        v.sort(key=lambda a: a[1], reverse=True)
    return pd.DataFrame(out, codes), pd.Series(gate, codes), said
