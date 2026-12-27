"""투심 예보(추천에는 쓰지 않고, 앱에는 '시험 중'으로 보여 줌. scanner/mood.py가 부름): 시장 낱말 53묶음의 검색 변화 → 앞 20거래일 코스피200 어림. 무게는 2026-12-27에 얼려 둔 mood_fc.json만 씀(나중에 고치지 않음).

고르는 날 t에는 달력으로 t-1까지의 검색만. A7 = 최근 7일 ÷ 그 앞 56일, A28 = 최근 28일 ÷ 그 앞 168일(로그), 그날까지의 지난 756거래일 평균·표준편차로 맞춤(±4).
예보 순위(지난 756거래일 가운데 몇 번째)가 0.3 이하인 날이 '쉬는 날' 후보."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

F = json.loads((Path(__file__).parent / "mood_fc.json").read_text("utf-8"))


def feats(V, cal, days):
    """(달력날 × 낱말), 달력 날짜, 거래일 → 거래일 × (A7 낱말들 + A28 낱말들)의 맞춘 값"""
    V = np.asarray(V, np.float64); S = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V, 0)]); N = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(V > 0, 0)]); p = (days - cal[0]).days.values; m = lambda e, w: (S[e] - S[e - w]) / w; out = []
    for w, o in ((7, 56), (28, 168)):
        X = np.full((len(days), V.shape[1]), np.nan); g = np.flatnonzero((p >= w + o) & (p <= len(cal))); y = p[g]; old = m(y - w, o)
        with np.errstate(all="ignore"): X[g] = np.where(N[y - w] - N[y - w - o] >= o / 2, np.log((m(y, w) + .05 * old) / (1.05 * old)), np.nan)
        d = pd.DataFrame(X); r = d.rolling(756, min_periods=250); out.append(((d - r.mean()) / r.std()).clip(-4, 4).values)
    return np.nan_to_num(np.concatenate(out, 1))


def forecast(V, cal, names, days, kind="k200_20"):
    """names: V의 낱말 묶음 이름. days: 채점할 날까지의 모든 거래일(적어도 4년) → 날마다 (예보값, 순위 0~1)"""
    m, q = F["models"][kind], [list(names).index(k) for k in F["words"]]; X = feats(np.asarray(V)[:, q], cal, days); P = pd.Series(m["hist"]["p"], pd.to_datetime(m["hist"]["days"])); new = days[days > P.index[-1]]; z = {}
    for d in new: w = m[str(max(2026, min(2027, d.year)))]; z[d] = float((X[days.get_loc(d)] - np.array(w["mu"])) / np.array(w["sd"]) @ np.array(w["b"]))
    P = pd.concat([P, pd.Series(z, dtype=float)]); return pd.DataFrame(dict(p=P, rank=P.rolling(756, min_periods=120).rank(pct=True)))
