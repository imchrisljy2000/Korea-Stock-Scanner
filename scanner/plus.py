"""더 보는 변수: 새 오버나잇·스윙 모델이 쓰는 시세와 60일 수급 변수. 연구(lab/gbrows.py)와 앱이 이 파일의 같은 식을 씁니다.

모두 그날 종가까지의 시세와 하루 전까지의 수급만 봅니다. 입력은 [날 × 종목] 표이고, 앱은 1년 반 치 시세의 마지막 줄만 씁니다.
밤사이·장중 수익의 오랜 버릇, 평균 매입가와 견준 평가이익, 머리 위 매물, 되돌림 버릇, 치우침, 이 종목에서 앱의 파는 규칙이 통했던 정도 등입니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP, STOP, CAP, HOLD, COST = (1., .7, .5, .3, .2), 4., .25, 5, .0043      # 배울 때 쓴 파는 규칙(앱 규칙이 바뀌어도 여기는 그대로)


def sh(a, k):
    o = np.full_like(a, np.nan)
    if k > 0:
        o[k:] = a[:-k]
    elif k < 0:
        o[:k] = a[-k:]
    else:
        o[:] = a
    return o


def roll(a, w, q, f="mean"):
    return getattr(pd.DataFrame(a).rolling(w, min_periods=q), f)().to_numpy(np.float32, copy=True)


def skew(a, w, q):
    """치우침. 판다스의 rolling skew는 긴 표에서 값이 비는 종목이 생겨 직접 계산(짧은 표를 쓰는 앱과 긴 표를 쓰는 연구의 값이 같게)."""
    m1, m2, m3 = (pd.DataFrame(np.asarray(a, np.float64) ** k).rolling(w, min_periods=q).mean().to_numpy() for k in (1, 2, 3))
    v = m2 - m1 * m1
    return np.where(v > 1e-10, (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / np.maximum(v, 1e-10) ** 1.5, np.nan).astype(np.float32)


def outcome(O, H, L, atr):
    """그날 고른 종목을 다음 날 시가에 사서 앱 규칙대로 판 결과(비용 전). 마지막 며칠은 빈칸."""
    e = sh(O, -1)
    s = e * (1 - np.minimum(STOP * atr, CAP))
    live, out = np.isfinite(e) & np.isfinite(atr), np.full_like(O, np.nan)
    live[-(HOLD + 1):] = False
    for d in range(1, HOLD + 2):
        o, h, l = sh(O, -d), sh(H, -d), sh(L, -d)
        k, t = live & np.isfinite(o), e * (1 + (STEP[d - 1] if d <= HOLD else 0) * atr)
        if d > 1:
            q = k & ((o <= s) | (o >= t) | (d == HOLD + 1))
            out[q] = o[q]
            live &= ~q
            k &= ~q
        q = k & (l <= s)
        out[q] = s[q]
        live &= ~q
        k &= ~q
        q = k & (h >= t)
        out[q] = t[q]
        live &= ~q
    return out / e - 1


def price(px: dict, mc: np.ndarray):
    """(이름, [날 × 종목] 표)를 하나씩 내놓음."""
    O, H, L, C, AM = (np.asarray(px[k], np.float32) for k in ("Open", "High", "Low", "Close", "Amount"))
    mc = np.asarray(mc, np.float32)
    pc = sh(C, 1)
    r1, on, idr = C / pc - 1, O / pc - 1, C / O - 1
    mk, mko, mki = (np.nanmedian(a, 1) for a in (r1, on, idr))
    xr, xo, xi = (np.clip(a - b[:, None], -.3, .3) for a, b in ((r1, mk), (on, mko), (idr, mki)))
    for w in (60, 120, 250):
        a, b = roll(xo, w, w * 3 // 4), roll(xi, w, w * 3 // 4)
        yield f"on{w}", a
        yield f"id{w}", b
        if w == 120:
            yield "tug120", a - b
    yield "onhit60", roll(np.where(np.isfinite(xo), xo > 0, np.nan).astype(np.float32), 60, 45)
    yield "onvol60", roll(xo, 60, 45, "std")
    del xo, xi
    to, cf = np.nan_to_num(np.clip(AM / np.maximum(mc, 1), 0, .5)), pd.DataFrame(C).ffill(limit=5).to_numpy(np.float32, copy=True)
    num, den, keep = np.zeros_like(C), np.zeros_like(C), np.ones_like(C)      # 거래대금 회전으로 본 평균 매입가(최근 250일)
    for k in range(250):
        t, p = np.nan_to_num(sh(to, k)), sh(cf, k)
        w = np.where(np.isfinite(p), t * keep, 0)
        num += w * np.nan_to_num(p)
        den += w
        keep *= 1 - t
    yield "cgo", np.where(den > .02, C / np.where(den > 0, num / np.maximum(den, 1e-9), np.nan) - 1, np.nan)
    del num, den, keep
    for w in (20, 60):                                       # 최근 w일 거래 가운데 지금보다 비싸게 산 몫(머리 위 매물)
        hi, al = np.zeros_like(C), np.zeros_like(C)
        for k in range(1, w + 1):
            a = np.nan_to_num(sh(AM, k))
            hi += a * (sh(C, k) > C * 1.02)
            al += a
        yield f"over{w}", np.where(np.isfinite(C), hi / np.maximum(al, 1), np.nan)
    mr = np.repeat(mk[:, None].astype(np.float32), C.shape[1], 1)
    vm = pd.Series(mk).rolling(120, min_periods=90).var(ddof=0).to_numpy()
    yield "beta", (roll(r1 * mr, 120, 90) - roll(r1, 120, 90) * roll(mr, 120, 90)) / vm[:, None]
    yield "idvol", roll(xr, 60, 45, "std")
    yield "skew60", skew(xr, 60, 45)
    yield "skew120", skew(xr, 120, 90)
    s1 = roll(xr, 120, 90, "std")
    yield "rev120", roll(xr * sh(xr, 1), 120, 90) / (s1 * s1)
    yield "illiq", np.log(np.maximum(roll(np.abs(r1) / np.maximum(AM / 1e8, .01), 20, 15), 1e-6))
    cl = (C - L) / np.maximum(H - L, 1e-6)
    yield "clv5", roll(cl, 5, 4)
    yield "clv20", roll(cl, 20, 15)
    yield "turn20", roll(to, 20, 15)
    yield "turnv", roll(to, 20, 15) / roll(to, 120, 90)
    yield "dn20", roll(np.minimum(xr, 0) ** 2, 20, 15)
    yield "min20", roll(xr, 20, 15, "min")
    yield "hi250d", C / roll(H, 250, 200, "max") - 1
    yield "lo250", C / roll(L, 250, 200, "min") - 1
    yield "mom12", sh(C, 21) / sh(C, 250) - 1
    yield "mom6", sh(C, 21) / sh(C, 120) - 1
    yield "r3to20", sh(C, 3) / sh(C, 20) - 1
    tr = np.fmax(H - L, np.fmax(np.abs(H - pc), np.abs(L - pc))) / C
    ys = sh(outcome(O, H, L, np.clip(roll(tr, 14, 11), .015, .12)) - COST, 8).astype(np.float32)      # 이 종목에서 파는 규칙이 최근에 통했는지(이미 끝난 것만)
    yield "ys60", roll(ys, 60, 40)
    yield "ys250", roll(ys, 250, 150)
    yield "yh250", roll(np.where(np.isfinite(ys), ys > 0, np.nan).astype(np.float32), 250, 150)


def flows(G: dict, AM: np.ndarray, mc: np.ndarray):
    """60일 수급과 시가총액에 견준 20일 수급. G: 투자자별 순매수(원) [날 × 종목]. 부르는 쪽에서 하루 전 줄을 씁니다."""
    rs = lambda a, w: pd.DataFrame(a).rolling(w, min_periods=max(3, w * 3 // 5)).sum().to_numpy(np.float32, copy=True)
    a60 = rs(AM, 60)
    for k in ("fr", "org", "ind", "pen", "tr", "pe", "prog"):
        yield k + "60", rs(G[k], 60) / a60
    yield "frmc20", rs(G["fr"], 20) / mc
    yield "orgmc20", rs(G["org"], 20) / mc
