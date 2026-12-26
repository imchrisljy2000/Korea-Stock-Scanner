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


# ── 누가 찾는가(여성·나이대·PC의 몫이 평소보다 얼마나 늘었나), 시장 전체의 투심 ──
SEGS = ('f', 'a2', 'a3', 'a4', 'a5', 'a6', 'pc')
WCOLS = [f'w_{k}{a}' for k in SEGS for a in ('A7', 'A28')]
GP = {'공포': ['공포_폭락', '공포_손절', '공포_반대매매', '공포_서킷', '공포_인버스', '공포_하락장', '공포_존버'], '탐욕': ['탐욕_빚투', '탐욕_급등주', '탐욕_추천주', '탐욕_테마주', '탐욕_레버리지', '탐욕_공모주', '탐욕_영끌', '탐욕_상승장', '탐욕_익절'], '새참여': ['탐욕_계좌개설', '탐욕_입문', '탐욕_주린이'],
      '관심': ['관심_코스피', '관심_코스닥', '관심_주식', '관심_증시', '관심_증권사이트', '관심_삼전'], '해외': ['해외_나스닥', '해외_다우', '해외_미국주식', '해외_테슬라', '해외_엔비디아', '해외_선물'], '경기걱정': ['경기_침체', '경기_파산', '경기_실업', '경기_대출이자', '경기_폐업', '경기_알바', '경기_금값', '경기_달러투자'],
      '거시': ['거시_환율', '거시_금리인상', '거시_기준금리', '거시_물가', '거시_유가', '거시_연준'], '정책불안': ['정책_탄핵', '정책_대선', '정책_세금', '정책_관세', '정책_전쟁', '정책_규제']}
FCOLS = [f'f_{k}{a}' for k in GP for a in ('A7', 'A28', 'L')]


def who(folder, idx, codes, i, j, unseal, names):
    """자기 전체 검색이 는 만큼을 뺀, 그 몫만의 변화"""
    days = pd.to_datetime([str(d)[:10] for d in idx]); N = pd.read_csv(names, dtype=str); O = np.full((len(i), len(WCOLS)), 255, np.uint8); T = None

    def one(V, cal):
        b = io.BytesIO(); np.savez(b, V=V, days=np.array([str(d)[:10] for d in cal]), c=N.c.to_numpy(str), a=N.a.to_numpy(str), z=N.z.to_numpy(str)); return wide(b.getvalue(), days, codes)
    z = np.load(io.BytesIO(unseal(open(f'{folder}/naver/hist_s.box', 'rb').read()))); T = one(z['V'], z['days']); del z
    for q, k in enumerate(SEGS):
        z = np.load(io.BytesIO(unseal(open(f'{folder}/naver/who_{k}.box', 'rb').read()))); F = one(z['V'], z['days']); del z
        for r, a in enumerate(('A7', 'A28')): O[:, q * 2 + r] = bins((F[a] - T[a])[i, j])
    return O


def mood(folder, idx, i, unseal, shift=0):
    """시장 투심 합친 지수 여덟 × (A7, A28, L). 지난 3년(적어도 250거래일)으로 맞춘 z. shift: 가짜(그만큼 옛날 것을 붙임)"""
    import json
    days = pd.to_datetime([str(d)[:10] for d in idx]); z = np.load(io.BytesIO(unseal(open(f'{folder}/naver/mood.box', 'rb').read()))); V, cal, nm = z['mood'].astype(np.float64), pd.to_datetime(z['days']), json.loads(str(z['names']))['mood']
    S = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V, 0)]); N = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V > 0, 0)]); p = (days - cal[0]).days.values; m = lambda e, w: (S[e] - S[e - w]) / w; X = {}
    for k, w, o in (('A7', 7, 56), ('A28', 28, 168)):
        F = np.full((len(days), V.shape[1]), np.nan); g = np.flatnonzero((p >= w + o) & (p <= len(cal))); y = p[g]; old = m(y - w, o)
        with np.errstate(all='ignore'): F[g] = np.where(N[y - w] - N[y - w - o] >= o / 2, np.log((m(y, w) + .05 * old) / (1.05 * old)), np.nan)
        X[k] = F
    R7 = np.full((len(cal) + 1, V.shape[1]), np.nan); R7[7:] = (S[7:] - S[:-7]) / 7; F = np.full((len(days), V.shape[1]), np.nan)
    for t in np.flatnonzero((p >= 372) & (p <= len(cal))): F[t] = (R7[p[t] - 364:p[t] + 1] <= R7[p[t]]).mean(0)
    X['L'] = np.where(np.isfinite(X['A7']), F, np.nan); O = np.full((len(days), len(FCOLS)), np.nan)
    for r, a in enumerate(('A7', 'A28', 'L')):
        d = pd.DataFrame(X[a]); w = d.rolling(756, min_periods=250); Z = ((d - w.mean()) / w.std()).clip(-4, 4).values
        for q, (k, g) in enumerate(GP.items()): Y = Z[:, [nm.index(x) for x in g]]; n = np.isfinite(Y).sum(1); O[:, q * 3 + r] = np.where(n >= len(g) / 2, np.nansum(Y, 1) / np.maximum(n, 1), np.nan)
    if shift: O = np.vstack([np.full((shift, O.shape[1]), np.nan), O[:-shift]])
    return np.where(np.isfinite(O), np.clip((O + 3) / 6 * 254, 0, 254), 255).astype(np.uint8)[i]
