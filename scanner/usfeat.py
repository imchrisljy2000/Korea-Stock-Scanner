"""미국 종목 신호 221개(연구 때와 같은 공식). 모두 그날 종가까지 알 수 있는 값만 씁니다.

연구 코드(lab/us_swing의 feat·wfeat·pfeat·vfeat·vfund·fixsk)를 마지막 며칠만 계산하도록 옮긴 것입니다. 이름과 공식을 바꾸면 배운 모델과 맞지 않습니다.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

try:
    import numba as nb
except ImportError:                                                          # 아침 가격 반영처럼 신호를 계산하지 않는 실행에는 numba가 없음
    class nb:
        prange = range

        @staticmethod
        def njit(*a, **k):
            return a[0] if a and callable(a[0]) else lambda f: f

warnings.filterwarnings("ignore")
SEC = "XLK XLF XLE XLV XLI XLY XLP XLU XLB SOXX XBI KRE XHB XRT ITA IGV".split()      # 가장 비슷하게 움직인 업종 ETF를 고르는 후보
FACT = (("tlt", "TLT"), ("gld", "GLD"), ("xle", "XLE"), ("hyg", "HYG"), ("krw", "KRW=X"), ("iwm", "IWM"), ("smh", "SMH"))
ETFS = list(dict.fromkeys(["SPY", "QQQ", *SEC, *(e for _, e in FACT)]))


def F32(a):
    return np.array(a, np.float32)


@nb.njit(parallel=True, cache=True)
def _rsum(a, w, mp, kind):
    T, N = a.shape
    o = np.full((T, N), np.nan, np.float32)
    for j in nb.prange(N):
        s, q, n, m = 0., 0., 0, 0.
        for t in range(T):
            if a[t, j] == a[t, j]:
                m = a[t, j]
                break
        for t in range(T):
            x = a[t, j]
            if x == x and np.isfinite(x):
                d = x - m
                s += d
                q += d * d
                n += 1
            if t >= w:
                y = a[t - w, j]
                if y == y and np.isfinite(y):
                    d = y - m
                    s -= d
                    q -= d * d
                    n -= 1
            if t % 500 == 499:                     # 쌓인 오차를 털어 냄
                s, q, n = 0., 0., 0
                for k in range(max(0, t - w + 1), t + 1):
                    y = a[k, j]
                    if y == y and np.isfinite(y):
                        d = y - m
                        s += d
                        q += d * d
                        n += 1
            if n >= mp and n > 0:
                if kind == 0:
                    o[t, j] = s / n + m
                elif kind == 1:
                    o[t, j] = s + m * n
                elif n > 1:
                    v = (q - s * s / n) / (n - 1)
                    o[t, j] = np.sqrt(v) if v > 0 else 0.
    return o


@nb.njit(parallel=True, cache=True)
def _rmax(a, w, mp, sg):
    T, N = a.shape
    o = np.full((T, N), np.nan, np.float32)
    for j in nb.prange(N):
        dq = np.empty(T, np.int64)
        h, e, n = 0, 0, 0
        for t in range(T):
            x = a[t, j] * sg
            if x == x:
                n += 1
                while e > h and a[dq[e - 1], j] * sg <= x:
                    e -= 1
                dq[e] = t
                e += 1
            if t >= w and a[t - w, j] == a[t - w, j]:
                n -= 1
            while e > h and dq[h] <= t - w:
                h += 1
            if n >= mp and e > h:
                o[t, j] = a[dq[h], j]
    return o


def roll(a, w, f="mean", mp=None):
    mp = mp or max(2, int(w * .8))
    a = np.asarray(a)
    if f in ("mean", "sum", "std") and a.ndim == 2:
        return _rsum(np.ascontiguousarray(a, np.float32), w, mp, dict(mean=0, sum=1, std=2)[f])
    if f in ("max", "min") and a.ndim == 2:
        return _rmax(np.ascontiguousarray(a, np.float32), w, mp, 1. if f == "max" else -1.)
    return F32(getattr(pd.DataFrame(a).rolling(w, min_periods=mp), f)().to_numpy())


def sh(a, k):
    o = np.full_like(a, np.nan)
    if k > 0:
        o[k:] = a[:-k]
    else:
        o[:] = a
    return o


@nb.njit(cache=True)
def _rank(v, out):
    """그날 안에서의 순위(1~255, 0은 빈칸)"""
    g = np.flatnonzero(np.isfinite(v))
    n = len(g)
    if n < 20:
        return
    y = v[g]
    o = np.argsort(y)
    k = 0
    while k < n:
        e = k
        while e + 1 < n and y[o[e + 1]] == y[o[k]]:
            e += 1
        r = ((k + e) * .5 + .5) / n
        for m in range(k, e + 1):
            out[g[o[m]]] = 1 + int(r * 254.999)
        k = e + 1


class Live:
    """날짜×종목 표. O·H·L·C·V는 분할을 반영한 값, K는 그날의 원래 주가를 되찾는 배수(원래 주가 = C×K)"""

    def __init__(s, cal, tick, O, H, L, C, V, A, K, E, liq=1e7, minp=5.):
        s.cal, s.tick, s.O, s.H, s.L, s.C, s.V, s.amt1, s.K, s.E = np.asarray(cal), np.asarray(tick).astype(str), O, H, L, C, V, A, K, E
        s.T, s.N = C.shape
        s.Praw, s.Vraw = F32(C * K), F32(V / K)
        s.amt = roll(A, 20, "mean", 15)
        s.Cf = F32(pd.DataFrame(C).ffill(limit=5).to_numpy())
        pc = sh(s.Cf, 1)
        s.r1 = F32(C / pc - 1)
        bad = np.nan_to_num(np.abs(np.log(C / pc))) > np.log(3.5)
        hist = np.cumsum(np.isfinite(C), 0)
        s.ok = np.isfinite(C) & (s.amt >= liq) & (s.Praw >= minp) & (hist >= 250) & (roll(bad.astype(np.float32), 60, "sum", 1) == 0) & (np.nan_to_num(roll(s.r1, 60, "std", 30)) > .005)
        tr = np.fmax(H - L, np.fmax(np.abs(H - pc), np.abs(L - pc))) / pc
        s.atr = np.clip(roll(tr, 14, "mean", 10), .004, .25)
        o = np.zeros_like(s.ok)
        o[1:] = s.ok[:-1]
        s.mk = np.nan_to_num(np.nanmean(np.where(o, np.clip(s.r1, -.5, .5), np.nan), 1))


class View:
    def __init__(s, D, c):
        for a in ("O", "H", "L", "C", "V", "Cf", "r1", "atr", "amt", "ok", "Vraw", "Praw"):
            setattr(s, a, getattr(D, a)[:, c])
        s.mk, s.E, s.T, s.N, s.cal = D.mk, D.E, D.T, len(c), D.cal


def ema(a, n):
    return F32(pd.DataFrame(a).ewm(alpha=1 / n, min_periods=n).mean().to_numpy())


@nb.njit(parallel=True, cache=True)
def _exact(a, w, mp, ts):
    """60일 비대칭·뾰족함을 마지막 며칠만 정확히"""
    N = a.shape[1]
    S, K = np.full((len(ts), N), np.nan, np.float32), np.full((len(ts), N), np.nan, np.float32)
    for j in nb.prange(N):
        for z in range(len(ts)):
            t = ts[z]
            n, m = 0, 0.
            for q in range(max(0, t - w + 1), t + 1):
                x = a[q, j]
                if np.isfinite(x):
                    n += 1
                    m += x
            if n < mp:
                continue
            m /= n
            b2 = b3 = b4 = 0.
            for q in range(max(0, t - w + 1), t + 1):
                x = a[q, j]
                if np.isfinite(x):
                    d = x - m
                    b2 += d * d
                    b3 += d * d * d
                    b4 += d * d * d * d
            if b2 / n < 1e-10:
                continue
            S[z, j] = (b3 / n) / (b2 / n) ** 1.5 * np.sqrt(n * (n - 1.)) / (n - 2.)
            K[z, j] = (n - 1.) / ((n - 2.) * (n - 3.)) * ((n + 1.) * ((b4 / n) / (b2 / n) ** 2 - 3.) + 6.)
    return S, K


def tech(D):
    """1 차트 신호"""
    O, H, L, C, V, r1, F = D.O, D.H, D.L, D.Cf, D.V, D.r1, {}
    pc = sh(C, 1)
    for n in (1, 2, 3, 5, 10, 20, 60, 120, 250):
        F[f"ret{n}"] = C / sh(C, n) - 1
    F["m12_1"] = sh(C, 21) / sh(C, 252) - 1
    F["m6_1"] = sh(C, 21) / sh(C, 126) - 1
    F["m12_7"] = sh(C, 126) / sh(C, 252) - 1
    F["m36_13"] = sh(C, 252) / sh(C, 756) - 1
    ma = {n: roll(C, n) for n in (5, 20, 50, 200)}
    for n in ma:
        F[f"gap{n}"] = C / ma[n] - 1
    F["slope50"] = ma[50] / sh(ma[50], 10) - 1
    F["slope200"] = ma[200] / sh(ma[200], 20) - 1
    for n in (20, 60, 250):
        F[f"hi{n}"] = C / roll(H, n, "max") - 1
    for n in (60, 250):
        F[f"lo{n}"] = C / roll(L, n, "min") - 1
    F["atr"] = D.atr
    for n in (20, 60, 250):
        F[f"vol{n}"] = roll(r1, n, "std")
    F["volr"] = F["vol20"] / F["vol250"]
    F["squeeze"] = D.atr / roll(D.atr, 60)
    F["maxr20"], F["minr20"] = roll(r1, 20, "max"), roll(r1, 20, "min")
    rng = np.where(H > L, H - L, np.nan)
    F["clv"], F["body"], F["gap_open"] = (D.C - L) / rng, (D.C - O) / rng, O / pc - 1
    F["uw"], F["lw"] = (H - np.fmax(O, D.C)) / rng, (np.fmin(O, D.C) - L) / rng
    F["clv5"] = roll(F["clv"], 5)
    F["range_atr"] = (H - L) / pc / sh(D.atr, 1)
    for n in (2, 14):
        u, d = ema(np.fmax(r1, 0), n), ema(np.fmax(-r1, 0), n)
        F[f"rsi{n}"] = 100 * u / (u + d + 1e-9)
    F["boll"] = (C - ma[20]) / (2 * roll(C, 20, "std") + 1e-9)
    F["vr1"] = V / sh(roll(V, 20), 1)
    F["vr5"] = roll(V, 5) / roll(V, 60)
    F["vr20"] = roll(V, 20) / roll(V, 250)
    F["amt"] = np.log10(D.amt + 1)
    F["amihud"] = np.log10(roll(np.abs(r1) / (D.C * V + 1), 20) * 1e9 + 1e-6)
    F["updown"] = roll(np.where(r1 > 0, V, 0), 20, "sum") / roll(V, 20, "sum")
    F["obv60"] = roll(V * np.sign(r1), 60, "sum") / roll(V, 60, "sum")
    F["vtrend"] = roll(V, 60) / roll(V, 250)
    on, idr = O / pc - 1, D.C / O - 1
    for n in (5, 20, 60, 250):
        F[f"on{n}"], F[f"id{n}"] = roll(on, n), roll(idr, n)
    F["tug60"] = F["on60"] - F["id60"]
    m = D.mk[:, None]
    x = r1 - m
    F["r_ex5"], F["r_ex20"] = roll(x, 5, "sum"), roll(x, 20, "sum")
    mk = np.where(np.isfinite(r1), np.repeat(m, D.N, 1).astype(np.float32), np.nan)
    b = (roll(r1 * mk, 250) - roll(r1, 250) * roll(mk, 250)) / (roll(mk * mk, 250) - roll(mk, 250) ** 2)
    F["beta"] = b
    e = r1 - sh(b, 1) * m
    F["ivol60"] = roll(e, 60, "std")
    F["res5"], F["res20"] = roll(e, 5, "sum") / F["ivol60"], roll(e, 20, "sum") / F["ivol60"]
    ce = np.nancumsum(np.nan_to_num(e), 0).astype(np.float32)
    F["res12_1"] = (sh(ce, 21) - sh(ce, 252)) / roll(e, 250, "std")
    F["res6_1"] = (sh(ce, 21) - sh(ce, 126)) / roll(e, 120, "std")
    F["smooth"] = np.sign(F["m12_1"]) * (roll((r1 > 0).astype(np.float32), 250) - roll((r1 < 0).astype(np.float32), 250))
    q = np.log(np.where(C > 0, C, np.nan)) - np.nancumsum(np.nan_to_num(np.log1p(D.mk)))[:, None]
    f = [sh(q, 252 * y - 21) - sh(q, 252 * y) for y in (1, 2, 3, 4, 5)]
    F["season"], F["season1"] = np.nanmean(np.stack(f), 0), f[0]
    return F


def finra(D, sv, tv, se):
    """3 장외 공매도 신호. sv 공매도, tv 장외 거래 전체, se 면제 공매도(모두 그날 주식 수)"""
    F, r, V = {}, np.where(tv > 0, sv / tv, np.nan).astype(np.float32), D.Vraw
    for n in (1, 3, 5, 10, 20, 60):
        F[f"sr{n}"] = r if n == 1 else roll(sv, n, "sum", max(1, int(n * .6))) / roll(tv, n, "sum", max(1, int(n * .6)))
    m, sd = roll(r, 250, "mean", 120), roll(r, 250, "std", 120)
    F["srlong"], F["srz5"], F["srz20"] = m, (roll(r, 5, "mean", 3) - m) / sd, (roll(r, 20, "mean", 12) - m) / sd
    F["srsd20"], F["srmin5"], F["srmax5"] = roll(r, 20, "std", 12), roll(r, 5, "min", 3), roll(r, 5, "max", 3)
    lt = tv - sv
    for n in (5, 20):
        for k, a in (("svV", sv), ("lvV", lt), ("off", tv)):
            F[f"{k}{n}"] = roll(a, n, "sum", 3) / roll(V, n, "sum", 3)
    F["ltr5"], F["svr5"] = roll(lt, 5, "sum", 3) / roll(lt, 60, "sum", 35), roll(sv, 5, "sum", 3) / roll(sv, 60, "sum", 35)
    up = D.r1 > 0
    F["srup20"], F["srdn20"] = roll(np.where(up, r, np.nan), 20, "mean", 5), roll(np.where(~up, r, np.nan), 20, "mean", 5)
    F["sex20"] = roll(se, 20, "sum", 5) / roll(tv, 20, "sum", 5)
    return F


def etc(v, ts):
    """6 요인 민감도, 신고가 뒤 날 수, 낙폭 등"""
    F, C, r = {}, v.Cf, v.r1

    def beta(f, n=120):
        f = np.where(np.isfinite(r), f[:, None], np.nan).astype(np.float32)
        return (roll(r * f, n) - roll(r, n) * roll(f, n)) / (roll(f * f, n) - roll(f, n) ** 2 + 1e-9)
    for nm, e in FACT:
        p = pd.Series(v.E[e][:, 3]).ffill().to_numpy()
        f = np.nan_to_num(np.r_[0, p[1:] / p[:-1] - 1])
        b = beta(f)
        F["b_" + nm] = b
        q = np.full(v.T, np.nan, np.float32)
        q[20:] = p[20:] / p[:-20] - 1
        F["bm_" + nm] = b * q[:, None]
    for nm, sg in (("since_hi", 1), ("since_lo", -1)):
        o = np.full(C.shape, np.nan, np.float32)
        for t in ts:
            w = C[max(0, t - 249):t + 1]
            o[t] = np.where(np.isfinite(w).sum(0) >= 120, len(w) - 1 - np.argmax(w * sg, 0), np.nan)
        F[nm] = o
    F["dd60"], F["dd120"] = C / roll(C, 60, "max", 30) - 1, C / roll(C, 120, "max", 60) - 1
    u = (r > 0).astype(np.float32)
    F["upd10"], F["upd60"], F["prc"] = roll(u, 10, "sum"), roll(u, 60, "mean"), np.log(v.Praw)
    F["semi60"] = roll(np.where(r < 0, r * r, 0).astype(np.float32), 60) / (roll(r * r, 60) + 1e-9)
    F["ac20"] = roll(r * sh(r, 1), 20) / (roll(r * r, 20) + 1e-9)
    V = v.V
    x = np.log(V / roll(V, 60))
    o = np.full(C.shape, np.nan, np.float32)
    for t in ts:
        a, b = r[t - 19:t + 1].astype(np.float64), x[t - 19:t + 1].astype(np.float64)
        g = np.isfinite(a) & np.isfinite(b)
        n = g.sum(0)
        a, b = np.where(g, a, 0), np.where(g, b, 0)
        ma, mb = a.sum(0) / n, b.sum(0) / n
        c = (a * b).sum(0) / n - ma * mb
        o[t] = np.where(n >= 15, c / np.sqrt(((a * a).sum(0) / n - ma ** 2) * ((b * b).sum(0) / n - mb ** 2)), np.nan)
    F["vp20"] = o
    F["vstd20"] = roll(V, 20, "std") / roll(V, 20)
    F["hl20"] = roll((v.H - v.L) / C, 20) / (roll(np.abs(r), 20) + 1e-4)
    F["ret5_vr"] = (C / sh(C, 5) - 1) * np.log(roll(V, 5) / roll(V, 60) + 1e-3)
    F["ret20_vr"] = (C / sh(C, 20) - 1) * np.log(roll(V, 20) / roll(V, 250) + 1e-3)
    return F


def sector(D, ts):
    """지난 250일 가장 비슷하게 움직인 업종 ETF(한 달에 한 번 정함). ts마다 종목별 번호"""
    P = np.stack([D.E[e][:, 3] for e in SEC], 1)
    spy = D.E["SPY"][:, 3]
    R = np.full_like(P, np.nan)
    R[1:] = P[1:] / P[:-1] - 1
    m = np.r_[np.nan, spy[1:] / spy[:-1] - 1]
    R0, r0, has, S = np.nan_to_num(R - m[:, None]), np.nan_to_num(D.r1 - m[:, None]), np.isfinite(R), {}
    ym = D.cal // 100
    for t in ts:
        a = int(np.searchsorted(ym, ym[t]))
        w = slice(max(0, a - 250), a)
        x, y = r0[w] - r0[w].mean(0), R0[w] - R0[w].mean(0)
        c = (x.T @ y) / (np.sqrt((x ** 2).sum(0))[:, None] * np.sqrt((y ** 2).sum(0))[None] + 1e-9)
        c[:, has[w].mean(0) <= .8] = -9
        S[t] = c.argmax(1)
    return S


def secf(D, S, ts):
    """2 업종 ETF 신호 → {이름: len(ts)×종목}"""
    F, C, spy, P = {}, D.Cf, D.E["SPY"][:, 3], np.stack([D.E[e][:, 3] for e in SEC], 1)
    G = lambda f: F32(np.stack([f(t, S[t]) for t in ts]))
    for k in (5, 20, 60, 250):
        F[f"s_ret{k}"] = G(lambda t, s: (P[t] / P[t - k] - 1 - (spy[t] / spy[t - k] - 1))[s])
        F[f"s_rel{k}"] = G(lambda t, s: C[t] / C[t - k] - 1 - (P[t] / P[t - k] - 1)[s])
    F["s_m12_1"] = G(lambda t, s: (P[t - 21] / P[t - 252] - 1)[s])
    F["s_rel12_1"] = G(lambda t, s: C[t - 21] / C[t - 252] - 1) - F["s_m12_1"]
    F["s_gap50"] = G(lambda t, s: (P[t] / P[t - 49:t + 1].mean(0) - 1)[s])
    return F


def peers(D, ts, K=8, W=120):
    """4 가장 비슷하게 움직인 8종목(그 주 첫 거래일에 정함)의 움직임"""
    out = {k: np.full((len(ts), D.N), np.nan, np.float32) for k in ("p_ret1", "p_ret5", "p_ret20", "p_ret60", "p_corr", "p_lead5", "p_lead20")}
    C, r = D.Cf, np.clip(np.nan_to_num(D.r1), -.3, .3)
    wk = np.array([int("%d%02d" % pd.Timestamp(str(d)).isocalendar()[:2]) for d in D.cal[-40:]])
    for z, t in enumerate(ts):
        a0 = D.T - 40 + int(np.searchsorted(wk, wk[t - (D.T - 40)]))
        cols = np.flatnonzero(D.ok[a0])
        x = r[a0 - W:a0][:, cols]
        x = x - np.median(x, 1, keepdims=True)
        x = x - x.mean(0)
        y = (x / (np.sqrt((x ** 2).sum(0)) + 1e-9)).astype(np.float32)
        c = y.T @ y
        np.fill_diagonal(c, -1)
        tp = np.argpartition(-c, K, 1)[:, :K]
        top, a = cols[tp], {}
        for n in (1, 5, 20, 60):
            v = C[t] / C[t - n] - 1
            v = v - np.nanmedian(v[cols])
            a[n] = (v[cols], np.nanmean(v[top], 1))
        for n in (1, 5, 20, 60):
            out[f"p_ret{n}"][z, cols] = a[n][1]
        out["p_corr"][z, cols] = np.take_along_axis(c, tp, 1).mean(1)
        out["p_lead5"][z, cols], out["p_lead20"][z, cols] = a[5][0] - a[5][1], a[20][0] - a[20][1]
    return out


def events(D, ts):
    """5 거래량 사건: 거래량이 평소의 2.2배를 넘고 앞 40일 안에 더 큰 날이 없던 날(대개 실적 발표)"""
    T, N, ks = D.T, D.N, ("e_age", "e_ret", "e_z", "e_gap", "e_intr", "e_vol", "e_drift", "e_prev", "e_sum4", "e_to", "e_to_vol")
    G, S, ii = {k: np.full((len(ts), N), np.nan, np.float32) for k in ks}, pd.Series, np.array(ts)
    for q in np.flatnonzero(D.ok[ii].any(0)):
        c = D.C[:, q].astype(np.float64)
        cf = S(c).ffill(limit=5).to_numpy()
        pc = np.r_[np.nan, cf[:-1]]
        r = c / pc - 1
        x = np.nan_to_num(r - D.mk)
        cs = np.cumsum(x)
        v0 = D.V[:, q].astype(np.float64)
        v = np.nan_to_num(v0 / S(v0).rolling(20, min_periods=10).mean().shift(1).to_numpy())
        sd = S(r).rolling(60, min_periods=30).std().shift(1).to_numpy()
        op, L, lv, lt = D.O[:, q], [], 0, -999
        for t in np.flatnonzero(v >= 2.2):
            if t - lt >= 40 or v[t] > lv * 1.2:
                if L and t - L[-1] < 12:
                    if v[t] > lv * 1.2:
                        L[-1] = t
                else:
                    L.append(t)
                lt, lv = t, v[t]
        for z, i in enumerate(ts):
            n = int(np.searchsorted(L, i, side="right")) - 1
            if n >= 0 and i < L[n] + 95:
                t = L[n]
                for k, y in (("e_age", i - t), ("e_ret", x[t]), ("e_z", x[t] / max(np.nan_to_num(sd[t], nan=.02), .005)), ("e_gap", op[t] / pc[t] - 1), ("e_intr", c[t] / op[t] - 1), ("e_vol", v[t]), ("e_drift", cs[i] - cs[t])):
                    G[k][z, q] = y
                if n:
                    G["e_prev"][z, q] = x[L[n - 1]]
                if n >= 3:
                    G["e_sum4"][z, q] = x[L[n - 3:n + 1]].sum()
            if i >= 262:
                w = np.r_[v, np.zeros(60)][i - 251:i - 251 + 45]
                G["e_to"][z, q] = w.argmax() + 1 if w.max() >= 1.6 else np.nan
                G["e_to_vol"][z, q] = w.max()
    near(G, "e_age", (("n5", 0, 5), ("n20", 0, 20), ("n40", 5, 40)), ("e_z", "e_gap"))
    return G


def near(G, age, win, ks):
    for nm, lo, hi in win:
        for k in ks:
            G[f"{k}_{nm}"] = np.where((G[age] >= lo) & (G[age] <= hi), G[k], np.nan).astype(np.float32)


def ind_lab(D, ind):
    """세부 업종. ind: 종목별 야후 업종 이름(모르면 빈칸). 모르는 종목은 가장 비슷하게 움직인 업종으로"""
    cnt = pd.Series(ind[ind != ""]).value_counts()
    us = [u for u in cnt.index if cnt[u] >= 6]
    x = np.where(D.ok, np.clip(D.r1 - D.mk[:, None], -.3, .3), np.nan).astype(np.float32)
    A = np.stack([np.nan_to_num(np.nanmean(x[:, ind == u], 1)) for u in us], 1).astype(np.float32)
    at, lab = {u: q for q, u in enumerate(us)}, np.full(D.N, -1)
    for j in range(D.N):
        if ind[j] in at:
            lab[j] = at[ind[j]]
            continue
        g = np.isfinite(x[:, j])
        if g.sum() < 60:
            continue
        a, b = A[g] - A[g].mean(0), x[g, j] - x[g, j].mean()
        lab[j] = int(((a * b[:, None]).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum() + 1e-12)).argmax())
    return lab, us


def indf(D, ic, ts):
    """6 세부 업종 안 움직임(자기 자신은 빼고 거래대금 제곱근 가중)"""
    n, C, F, g0, ci = ic.max() + 1, D.Cf, {}, ic >= 0, np.maximum(ic, 0)
    w = np.sqrt(np.maximum(np.nan_to_num(D.amt), 0)).astype(np.float32)
    w[~D.ok] = 0
    m50 = roll(C, 50)

    def grp(v, t):
        o = np.full(D.N, np.nan, np.float32)
        q = np.flatnonzero(np.isfinite(v) & (w[t] > 0) & g0)
        if len(q) < 50:
            return o
        a = v[q] * w[t, q]
        N_ = np.bincount(ci[q], a, n)[ci[q]] - a
        E_ = np.bincount(ci[q], w[t, q], n)[ci[q]] - w[t, q]
        k = (np.bincount(ci[q], minlength=n)[ci[q]] >= 4) & (E_ > 0)
        o[q[k]] = N_[k] / E_[k]
        return o

    def both(nm, f, rel):
        v = [f(t) for t in ts]
        m = [grp(a, t) for a, t in zip(v, ts)]
        F["i_" + nm] = np.stack(m)
        if rel:
            F["i_rel" + nm.replace("ret", "").lstrip("m")] = np.stack([a - b for a, b in zip(v, m)])
    for k in (1, 5, 20, 60, 120):
        both(f"ret{k}", lambda t: np.clip(C[t] / C[t - k] - 1, -.6, 1.5).astype(np.float32), k > 1)
    both("m12_1", lambda t: np.clip(C[t - 21] / C[t - 252] - 1, -.8, 3).astype(np.float32), True)
    both("brd", lambda t: np.where(np.isfinite(C[t]), (C[t] > m50[t]).astype(np.float32), np.nan), False)
    return F


# ── 공시 ──
norm = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
DAY = lambda s: pd.to_datetime(s, errors="coerce").to_numpy().astype("datetime64[D]").astype(np.int64)


def cikmap(D, idn, cus):
    """회사 번호(CIK) → 종목 자리. 기호가 같고 기간이 가장 많이 겹치는 것"""
    G = {}
    for c, t, a, b, n in zip(idn.cik.astype(str), idn.ticker.astype(str), DAY(idn.a), DAY(idn.b), idn.n):
        G.setdefault(norm(t), []).append((a, b, c.zfill(10), n))
    cus = cus[cus.cik.astype(str).str.isdigit()]
    for c, t, a, b in zip(cus.cik.astype(str), cus.ticker.astype(str), DAY(cus.a), DAY(cus.b)):
        G.setdefault(norm(t), []).append((a, b, c.zfill(10), 1))
    cd, M = pd.to_datetime(D.cal.astype(str)).to_numpy().astype("datetime64[D]").astype(np.int64), {}
    for j, s in enumerate(D.tick):
        g = np.flatnonzero(np.isfinite(D.C[:, j]))
        if not len(g):
            continue
        da, db, best = cd[g[0]], cd[g[-1]], (0, None)
        for u, v, c, m in G.get(norm(s), []):
            o = min(db, v + 200) - max(da, u - 400)
            if o > 0 and o + min(m, 300) * .01 > best[0]:
                best = (o + min(m, 300) * .01, c)
        if best[1]:
            M.setdefault(best[1], []).append(j)
    return M


def when(D, k):
    """접수 시각(UTC) → 그 내용을 알고 종가 판단에 쓸 수 있는 첫 거래일(뉴욕 16시 전 접수는 그날)"""
    e = pd.to_datetime(k, utc=True).dt.tz_convert("America/New_York")
    day, hm = (e.dt.year * 10000 + e.dt.month * 100 + e.dt.day).to_numpy(), (e.dt.hour * 60 + e.dt.minute).to_numpy()
    t = np.searchsorted(D.cal, day)
    on = D.cal[np.minimum(t, D.T - 1)] == day
    return np.where(on & (hm >= 960), t + 1, t)


IT = {"1.01": "c101", "2.01": "c201", "2.03": "c203", "3.02": "c302", "5.02": "c502", "7.01": "c701", "8.01": "c801", "2.05": "c205", "2.06": "c205", "4.02": "c402", "4.01": "c402", "3.01": "c301", "1.02": "c102"}


def ev8k(D, M, x, ts):
    """A 8-K: 실적 발표일의 반응과 그 뒤 흐름, 사건 종류별 건수. x: cik·item·k(접수 시각)"""
    x = x.assign(cik=x.cik.astype(str).str.zfill(10), item=x["item"].astype(str))
    x = x[x.cik.isin(M)]
    x = x.assign(t=when(D, x.k))
    first = int(D.cal[0])
    x = x[(x.t < D.T) & ((pd.to_datetime(x.k, utc=True).dt.year * 10000 + 1231) >= first)]
    ks = ("a_age", "a_ret", "a_z", "a_gap", "a_intr", "a_vol", "a_drift", "a_prev", "a_sum4", "a_to")
    G = {k: np.full((len(ts), D.N), np.nan, np.float32) for k in ks}
    for nm in dict.fromkeys(IT.values()):
        for w in (5, 20, 60):
            G[f"{nm}_{w}"] = np.zeros((len(ts), D.N), np.float32)
    sd, va, ab, pc = roll(D.r1, 60, "std", 30), roll(D.V, 20, "mean", 10), np.nan_to_num(D.r1 - D.mk[:, None]), sh(D.Cf, 1)
    for c, g in x.groupby("cik"):
        gt, gi = g.t.to_numpy(), g["item"].to_numpy()
        for j in M[c]:
            L = []
            for t in np.unique(gt[gi == "2.02"]):
                if (not L or t - L[-1] > 25) and np.isfinite(D.r1[t, j]):
                    L.append(int(t))
            A = np.array(L)
            if len(A):
                cs, re_ = np.cumsum(ab[:, j]), ab[A, j]
            for z, i in enumerate(ts):
                n = int(np.searchsorted(A, i, side="right")) - 1 if len(A) else -1
                if n >= 0 and i - A[n] <= 100:
                    t = A[n]
                    G["a_age"][z, j], G["a_ret"][z, j] = i - t, re_[n]
                    G["a_z"][z, j] = re_[n] / max(np.nan_to_num(sd[max(t - 1, 0), j], nan=.02), .005)
                    G["a_gap"][z, j], G["a_intr"][z, j] = D.O[t, j] / pc[t, j] - 1, D.C[t, j] / D.O[t, j] - 1
                    G["a_vol"][z, j], G["a_drift"][z, j] = D.V[t, j] / va[max(t - 1, 0), j], cs[i] - cs[t]
                    if n:
                        G["a_prev"][z, j] = re_[n - 1]
                    if n >= 3:
                        G["a_sum4"][z, j] = re_[n - 3:n + 1].sum()
                    f = [A[u] + 252 for u in range(max(0, n - 6), n + 1) if A[u] + 252 > t + 20]
                    if f:
                        G["a_to"][z, j] = np.clip(min(f) - i, -15, 70)
            for it, nm in IT.items():
                a = np.sort(gt[gi == it])
                if len(a):
                    for z, i in enumerate(ts):
                        for w in (5, 20, 60):
                            G[f"{nm}_{w}"][z, j] += np.searchsorted(a, i, side="right") - np.searchsorted(a, i - w, side="right")
    near(G, "a_age", (("n2", 0, 2), ("n5", 0, 5), ("n20", 0, 20), ("n40", 5, 40)), ("a_z", "a_gap"))
    return G


# ── 재무(장기의 느린 점수) ──
FL = "revenue gross_profit cost_of_revenue net_income research_and_development operating_cash_flow capital_expenditure share_repurchase stock_issued dividends_paid shares_diluted_weighted shares_basic_weighted".split()
IN = "total_assets shares_outstanding".split()


def slowf(D, M, f, ts):
    """주식 수 증가(1년·3년), 순주주환원, 총이익/자산, 잉여현금흐름/자산, 연구개발비/시총. 접수된 것까지만 씀"""
    G = {k: np.full((len(ts), D.N), np.nan, np.float32) for k in ("f_iss", "f_gpa", "f_rdp", "c_iss3", "c_ny", "c_fcfa")}
    f = f.assign(cik=f.cik.astype(str).str.zfill(10))
    f = f[f.cik.isin(M) & f.form.astype(str).str.startswith(("10-K", "10-Q", "20-F", "40-F"))]
    f = f.assign(t=when(D, f.accepted_at), pe=DAY(f.period_end), quarters=f.quarters.astype(int))
    f = f[(f.t < D.T) & f.quarters.isin([0, 1, 2, 3, 4])].sort_values(["cik", "t", "accession_number"], kind="stable")
    K = pd.DataFrame(D.K).ffill().bfill().to_numpy()
    nz = lambda x: np.nan if x is None else x
    z0 = lambda x: 0. if x is None or x != x else x
    for ck, g in f.groupby("cik", sort=False):
        qn, pe, tt = g.quarters.to_numpy(), g.pe.to_numpy(), g.t.to_numpy()
        ref = np.sort(pe[qn == 1])[(qn == 1).sum() // 2] if (qn == 1).any() else pe[0]
        ix = np.round((pe - ref) / 91.3125).astype(int)
        V = {c: g[c].to_numpy(np.float64) for c in FL + IN}
        has = np.isfinite(V["net_income"]) | np.isfinite(V["total_assets"])
        acc = g.accession_number.astype(str).to_numpy()
        for z, i in enumerate(ts):
            n = int((tt <= i).sum())
            use = np.flatnonzero(has[:n] & (qn[:n] > 0))
            if not len(use) or i - tt[use[-1]] > 170:
                continue
            S, last = {}, use[-1]
            P = ix[:n][(acc[:n] == acc[last]) & (qn[:n] > 0) & has[:n]].max()
            for r in range(n):
                for c in FL:
                    if qn[r] and V[c][r] == V[c][r]:
                        S[(c, ix[r], qn[r])] = V[c][r]
                for c in IN:
                    if V[c][r] == V[c][r]:
                        S[(c, ix[r], 0)] = V[c][r]

            def q1(c, p):
                x = S.get((c, p, 1))
                if x is not None:
                    return x
                a, b = S.get((c, p, 4)), S.get((c, p - 1, 3))
                if a is not None and b is not None:
                    return a - b
                for m in (2, 3):
                    a, b = S.get((c, p, m)), S.get((c, p - 1, m - 1))
                    if a is not None and b is not None:
                        return a - b
                return None

            def ttm(c, p):
                x = S.get((c, p, 4))
                if x is not None:
                    return x
                w = [q1(c, p - m) for m in range(4)]
                return sum(w) if None not in w else None
            shr = lambda p: nz(S.get(("shares_diluted_weighted", p, 1)) or S.get(("shares_diluted_weighted", p, 4)) or S.get(("shares_basic_weighted", p, 1)))
            ta, gp = nz(S.get(("total_assets", P, 0))), ttm("gross_profit", P)
            if gp is None and ttm("revenue", P) is not None and ttm("cost_of_revenue", P) is not None:
                gp = ttm("revenue", P) - ttm("cost_of_revenue", P)
            fcf = nz(ttm("operating_cash_flow", P)) - z0(ttm("capital_expenditure", P))
            rd, so = nz(ttm("research_and_development", P)), nz(S.get(("shares_outstanding", P, 0)))
            pay = z0(ttm("dividends_paid", P)) + z0(ttm("share_repurchase", P)) - z0(ttm("stock_issued", P))
            tr = min(int(tt[last]), D.T - 1)
            for j in M[ck]:
                if not np.isfinite(D.Praw[i, j]):
                    continue
                mc = (so if so > 1e5 else shr(P)) * K[tr, j] / K[i, j] * D.Praw[i, j]
                mc = mc if 2e7 < mc < 8e12 else np.nan
                if ta > 0:
                    G["f_gpa"][z, j], G["c_fcfa"][z, j] = nz(gp) / ta, fcf / ta
                G["f_rdp"][z, j] = rd / mc if rd > 0 else np.nan
                G["c_ny"][z, j] = pay / mc
                for k, m, w, lim, top in (("f_iss", 4, 252, .45, 1), ("c_iss3", 12, 756, .6, 1.5)):
                    a, b = shr(P), shr(P - m)
                    if a > 0 and b > 0:
                        y = np.log(a / b)
                        y = y if abs(y) < lim else y - np.log(K[max(tr - w, 0), j] / K[tr, j])
                        G[k][z, j] = y if abs(y) < top else np.nan
    return G


# ── 모아서 계산 ──
def build(D, cols, short, M, items, ind, ts, fund=None, step=400, log=print):
    """마지막 며칠(ts)의 신호표. cols: '묶음:이름' 순서. → (줄의 ts 번호, 줄의 종목 자리, 0~255 표, 원래 값들)"""
    row = [np.flatnonzero(D.ok[t]) for t in ts]
    want, raw = {}, {}
    for c in cols:
        want.setdefault(c[0], []).append(c[2:])
    for g in "136":
        for c in want[g]:
            raw[f"{g}:{c}"] = np.full((len(ts), D.N), np.nan, np.float32)
    for a in range(0, D.N, step):
        c = np.arange(a, min(a + step, D.N))
        v = View(D, c)
        for g, F in (("1", tech(v)), ("3", finra(v, *(x[:, c] for x in short))), ("6", etc(v, ts))):
            for k in want[g]:
                if k in F:
                    raw[f"{g}:{k}"][:, c] = F[k][ts]
    sk, ku = _exact(D.r1, 60, 48, np.array(ts))
    raw["1:skew60"], raw["6:kurt60"] = sk, ku
    log("  차트·공매도·민감도")
    S = sector(D, ts)
    for k, x in secf(D, S, ts).items():
        raw["2:" + k] = x
    for k, x in peers(D, ts).items():
        raw["4:" + k] = x
    for k, x in events(D, ts).items():
        raw["5:" + k] = x
    lab, us = ind_lab(D, ind)
    for k, x in indf(D, lab, ts).items():
        raw["6:" + k] = x
    log("  업종·무리·거래량 사건")
    for k, x in ev8k(D, M, items, ts).items():
        raw["A:" + k] = x
    if fund is not None:
        for k, x in slowf(D, M, fund, ts).items():
            raw["S:" + k] = x
    log("  공시·재무")
    z = np.concatenate([np.full(len(r), n) for n, r in enumerate(row)])
    j = np.concatenate(row)
    extra = [k for k in raw if k not in set(cols)]
    X, E = np.zeros((len(z), len(cols)), np.uint8), {}
    for q, k in enumerate(list(cols) + extra):
        u = np.zeros(len(z), np.uint8)
        for n, r in enumerate(row):
            o = np.zeros(len(r), np.uint8)
            _rank(raw[k][n, r].astype(np.float32), o)
            u[z == n] = o
        if q < len(cols):
            X[:, q] = u
        else:
            E[k] = u
    return z, j, X, E, dict(sector=S, lab=lab, us=us, raw=raw)
