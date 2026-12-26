"""네이버 검색량(잠긴 파일) → 줄마다 관심 변수 여섯. 고르는 날 t에는 전날(달력)까지의 검색만 씀.

A1 = 전날 ÷ 그 앞 28일, A7 = 최근 7일 ÷ 그 앞 56일, A28 = 최근 28일 ÷ 그 앞 168일 (평균의 비, 로그). s는 '이름+주가·주식', n은 이름만.
검색이 있던 날이 견주는 기간의 절반 아래이거나, 그 이름을 쓴 지 63일이 안 됐으면 빈칸."""
import io
import numpy as np, pandas as pd

COLS = [f'v_{a}{k}' for k in 'sn' for a in ('A1', 'A7', 'A28')]


def wide(blob, days, codes):
    """잠금을 푼 npz 글자 → {변수: 거래일 × 종목}"""
    z = np.load(io.BytesIO(blob)); V, cal, c, a, b = z['V'].astype(np.float64), pd.to_datetime(z['days']), z['c'], pd.to_datetime(z['a']), pd.to_datetime(z['z'])
    S = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V, 0)]); N = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V > 0, 0)]); p = (days - cal[0]).days.values      # S[p]까지가 전날까지의 합
    at = {str(x): q for q, x in enumerate(codes)}; F = {k: np.full((len(days), len(codes)), np.nan, np.float32) for k in ('A1', 'A7', 'A28')}; g = np.flatnonzero((p >= 200) & (p <= len(cal)))
    for q in range(V.shape[1]):
        k = at.get(str(c[q]))
        if k is None: continue
        x = g[(days[g] >= max(a[q], cal[0])) & (days[g] <= b[q]) & ((days[g] - a[q]).days >= 63)]; y = p[x]
        if not len(x): continue
        s, n = S[:, q], N[:, q]; m = lambda e, w: (s[e] - s[e - w]) / w
        with np.errstate(all='ignore'):
            for nm, w, o in (('A1', 1, 28), ('A7', 7, 56), ('A28', 28, 168)):
                old = m(y - w, o); F[nm][x, k] = np.where(n[y - w] - n[y - w - o] >= o / 2, np.log((m(y, w) + .05 * old) / (1.05 * old)), np.nan)
    return F


def bins(v):
    """고정 간격으로 0~254칸(자료를 보고 정하지 않음), 빈칸 255"""
    return np.where(np.isfinite(v), np.clip((v + 2.5) / 6.5 * 254, 0, 254), 255).astype(np.uint8)


def rows(folder, idx, codes, i, j, unseal):
    days = pd.to_datetime([str(d)[:10] for d in idx]); X = np.full((len(i), 6), 255, np.uint8)
    for q, k in enumerate('sn'):
        F = wide(unseal(open(f'{folder}/naver/hist_{k}.box', 'rb').read()), days, codes)
        for r, a in enumerate(('A1', 'A7', 'A28')): X[:, q * 3 + r] = bins(F[a][i, j])
    return X
