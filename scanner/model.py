"""오를 확률과 순위.

2014~2025년 전 종목(상장폐지 포함)으로 학습한 결정나무 모델 5개를 파일(assets/models.npz)로 저장해 두고 매일 계산만 합니다.
매일 새로 학습하지 않으므로, 앱이 쓰는 모델은 2024~2026년 봉인 시험에서 성적을 확인한 모델과 같은 것입니다.
  오버나잇: 종가 매수 → 다음 날 시가 매도
  스윙: 다음 날 시가가 종가보다 하루 평균 움직임의 0.2배 이상 낮을 때만 매수, 손절 -2배, 목표 +1배, 최대 5거래일
단타(시가 매수 → 종가 매도)는 봉인 시험에서 손실이라 추천하지 않습니다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, technical
from .data import Market

KINDS = {"swing": "스윙", "overnight": "오버나잇", "day": "단타"}
PARTS = {"overnight": ["on_dm", "on_beat"], "swing": ["co5_dm", "co3_dm", "co5_beat"]}
ASSETS = Path(__file__).resolve().parent / "assets"
_npz = np.load(ASSETS / "models.npz")
CAL = json.loads((ASSETS / "calib.json").read_text(encoding="utf-8"))
FEATURES = CAL["features"]

# 이유 설명: 특징 → (값이 높은 편, 낮은 편)
SAY = {
    "turnover": ("시가총액에 비해 거래가 활발하다", "시가총액에 비해 거래가 조용하다"), "amt": ("거래대금이 크다", "거래대금이 작다"),
    "amt_r20": ("평소보다 거래가 몰렸다", "평소보다 거래가 줄었다"), "amt_r5": ("이번 주 들어 거래가 늘었다", "이번 주 들어 거래가 줄었다"), "marcap": ("덩치가 큰 편이다", "덩치가 작은 편이다"),
    "gap5": ("5일선 위로 벌어졌다", "5일선 아래로 눌렸다"), "gap20": ("20일선 위로 벌어졌다", "20일선 아래로 눌렸다"), "gap60": ("60일선보다 높다", "60일선보다 낮다"), "gap120": ("120일선보다 높다", "120일선보다 낮다"),
    "slope5": ("5일선이 오른다", "5일선이 내려간다"), "slope20": ("20일선이 오른다", "20일선이 내려간다"), "slope60": ("60일선이 오른다", "60일선이 내려간다"), "align": ("이동평균이 정배열이다", "이동평균이 역배열이다"),
    "ret1": ("당일 올랐다", "당일 밀렸다"), "ret2": ("이틀 동안 올랐다", "이틀 동안 밀렸다"), "ret3": ("사흘 동안 올랐다", "사흘 동안 밀렸다"), "ret5": ("5일 동안 올랐다", "5일 동안 밀렸다"), "ret10": ("10일 동안 올랐다", "10일 동안 밀렸다"),
    "ret20": ("한 달 동안 올랐다", "한 달 동안 밀렸다"), "ret60": ("석 달 동안 올랐다", "석 달 동안 밀렸다"), "rsi14": ("RSI가 높다", "RSI가 낮다(과매도)"), "rsi2": ("단기 RSI가 높다", "단기 RSI가 낮다(급한 눌림)"),
    "boll": ("볼린저밴드 위쪽이다", "볼린저밴드 아래쪽이다"), "pull_big": ("최근 장대양봉 자리를 지키고 있다", "장대양봉 자리에서 멀다"), "since_big": ("최근 장대양봉이 없었다", "장대양봉이 나온 지 얼마 안 됐다"),
    "hi20": ("20일 고점에 가깝다", "20일 고점에서 많이 내려왔다"), "hi60": ("60일 고점에 가깝다", "60일 고점에서 많이 내려왔다"), "hi120": ("120일 고점에 가깝다", "120일 고점에서 많이 내려왔다"), "lo20": ("20일 저점에서 많이 올랐다", "20일 저점 근처다"), "lo60": ("60일 저점에서 많이 올랐다", "60일 저점 근처다"),
    "since_hi20": ("고점을 찍은 지 오래됐다", "최근에 고점을 찍었다"), "brk60": ("거래를 실어 60일 고점을 돌파했다", "60일 고점 돌파는 아니다"), "atr": ("하루 움직임이 크다", "하루 움직임이 작다"), "range_atr": ("평소보다 크게 흔들렸다", "평소보다 조용했다"),
    "squeeze": ("변동폭이 벌어졌다", "변동폭이 좁혀졌다(응축)"), "vol20": ("한 달 변동성이 크다", "한 달 변동성이 작다"), "clv": ("고가 근처에서 마감했다", "저가 근처에서 마감했다"), "body": ("양봉 몸통이 크다", "음봉 몸통이 크다"),
    "up_wick": ("윗꼬리가 길다", "윗꼬리가 짧다"), "low_wick": ("아랫꼬리가 길다", "아랫꼬리가 짧다"), "gap_open": ("갭 상승으로 시작했다", "갭 하락으로 시작했다"), "engulf": ("상승 장악형 캔들이다", "하락 장악형 캔들이다"), "hammer": ("망치형 캔들이다", "망치형 캔들은 아니다"),
    "streak": ("연속으로 올랐다", "연속으로 내렸다"), "dry": ("최근 거래량이 늘었다", "거래량이 말랐다"), "updown_vol": ("오른 날 거래량이 많았다", "내린 날 거래량이 많았다"), "obv20": ("거래량이 매수 쪽으로 쌓였다", "거래량이 매도 쪽으로 쌓였다"),
    "macd": ("MACD가 개선되고 있다", "MACD가 나빠지고 있다"), "on20": ("밤사이 잘 오르던 종목이다", "밤사이 약하던 종목이다"), "id20": ("장중에 잘 오르던 종목이다", "장중에 약하던 종목이다"), "limit20": ("최근 상한가가 있었다", "최근 상한가가 없었다"), "kosdaq": ("코스닥 종목이다", "코스피 종목이다"),
}


class Trees:
    def __init__(self, name):
        g = lambda k: _npz[f"{name}_{k}"]
        self.off, self.feat, self.thr, self.left, self.right, self.val, self.dl = (g(k) for k in ("off", "feat", "thr", "left", "right", "val", "dl"))
        self.binary = name.endswith("beat")

    def run(self, x: np.ndarray, explain: bool = False):
        """예측값. explain이면 특징별로 예측을 얼마나 움직였는지도 돌려줍니다."""
        n, rows = len(x), np.arange(len(x))
        out, part = np.zeros(n), np.zeros((n, x.shape[1])) if explain else None
        for a in self.off[:-1]:
            node = np.full(n, a)
            while True:
                f = self.feat[node]
                go = f >= 0
                if not go.any():
                    break
                v = x[rows, np.maximum(f, 0)]
                left = np.where(np.isnan(v), self.dl[node] == 1, v <= self.thr[node])
                nxt = np.where(go, a + np.where(left, self.left[node], self.right[node]), node)
                if explain:
                    np.add.at(part, (rows[go], f[go]), self.val[nxt[go]] - self.val[node[go]])
                node = nxt
            out += self.val[node]
        return (1 / (1 + np.exp(-out)) if self.binary else out), part


MODELS = {p: Trees(p) for ps in PARTS.values() for p in ps}


def features(m: Market) -> dict[str, pd.DataFrame]:
    idx = pd.to_datetime(m.dates)
    gap = pd.Series(np.r_[np.diff(idx.values).astype("timedelta64[D]").astype(int), 1], m.dates)
    return technical.compute(m.px, m.px["Marcap"], m.info.Market.eq("KOSDAQ"), gap)


def matrix(tech, ok: pd.Series, day: int) -> tuple[pd.Index, np.ndarray]:
    codes = ok.index[ok.fillna(False)]
    return codes, np.stack([tech[k].iloc[day].reindex(codes).to_numpy("float64") for k in FEATURES], axis=1) if len(codes) else np.zeros((0, len(FEATURES)))


def score(tech, ok: pd.Series, kind: str, day: int = -1) -> pd.DataFrame:
    """하루치 순위표: prob(과거 같은 순위대의 실제 승률), gate(확신 기준 통과), rank 점수."""
    codes, x = matrix(tech, ok, day)
    cal = CAL[kind]
    if not len(codes):
        return pd.DataFrame(columns=["s", "prob", "conf", "gate"])
    preds = [MODELS[p].run(x)[0] for p in PARTS[kind]]
    d = pd.DataFrame(index=codes)
    d["s"] = sum(pd.Series(p, codes).rank(pct=True) for p in preds)
    d["prob"] = np.interp(d.s.rank(pct=True), cal["pct"], cal["win"])
    q = np.linspace(0, 1, 101)
    d["conf"] = np.mean([np.interp(p, np.maximum.accumulate(r), q) for p, r in zip(preds, cal["ref"])], axis=0)
    d["gate"] = d.conf >= cal["gate"]
    return d.sort_values("s", ascending=False)


def reasons(tech, codes: list[str], kind: str, day: int = -1, n: int = 6) -> dict[str, list]:
    """기대수익 예측을 가장 많이 움직인 특징(단위: %p)."""
    if not codes:
        return {}
    x = np.stack([tech[k].iloc[day].reindex(codes).to_numpy("float64") for k in FEATURES], axis=1)
    mid = np.array([np.nanmedian(tech[k].iloc[day]) for k in FEATURES])
    part = MODELS[PARTS[kind][0]].run(x, True)[1] * 100
    out = {}
    for r, c in enumerate(codes):
        agg: dict[str, float] = {}
        for j, f in enumerate(FEATURES):
            agg[f.removeprefix("r_")] = agg.get(f.removeprefix("r_"), 0) + part[r, j]
        top = sorted((f for f in agg if f in SAY), key=lambda f: -abs(agg[f]))[:n]
        out[c] = [[SAY[f][0 if x[r, FEATURES.index(f)] >= mid[FEATURES.index(f)] else 1], round(agg[f], 2)] for f in top]
    return out
