"""오를 확률과 순위.

2014~2025년 전 종목(상장폐지 포함)으로 학습한 결정나무 모델 5개를 파일(assets/models.npz)로 저장해 두고 매일 계산만 합니다.
매일 새로 학습하지 않으므로, 앱이 쓰는 모델은 2024~2026년 봉인 시험에서 성적을 확인한 모델과 같은 것입니다.
  오버나잇: 종가 매수 → 다음 날 시가 매도
  스윙: 다음 날 시가가 종가보다 하루 평균 움직임의 0.2배 이상 낮을 때만 매수, 손절 -2.5배, 목표 +0.7배, 최대 5거래일
단타(시가 매수 → 종가 매도)는 봉인 시험에서 손실이라 추천하지 않습니다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, peers, technical
from .data import Market

KINDS = {"lead": "주도 테마", "swing": "스윙", "overnight": "오버나잇", "day": "단타"}
SCORED = ["swing", "overnight", "day"]                    # 전 종목 확률을 저장하는 순서
PARTS = {"overnight": ["on_dm", "on_beat"], "swing": ["co5_dm", "co3_dm", "co5_beat"]}
ASSETS = Path(__file__).resolve().parent / "assets"
_npz = np.load(ASSETS / "models.npz")
CAL = json.loads((ASSETS / "calib.json").read_text(encoding="utf-8"))
FEATURES = CAL["features"]                              # 스윙
USES = {"swing": FEATURES, "overnight": FEATURES + peers.NAMES}      # 오버나잇은 같은 무리의 강도도 봅니다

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
    "p_ret1": ("함께 움직이는 종목들이 오늘 강했다", "함께 움직이는 종목들이 오늘 약했다"), "p_ret5": ("같은 무리가 5일 동안 강했다", "같은 무리가 5일 동안 약했다"), "p_ret20": ("같은 무리가 한 달 동안 강했다", "같은 무리가 한 달 동안 약했다"), "p_up2": ("같은 무리에 크게 오른 종목이 많다", "같은 무리에 크게 오른 종목이 적다"), "p_corr": ("무리와 뚜렷하게 함께 움직인다", "혼자 움직이는 편이다"), "p_amt": ("같은 무리에 거래가 몰렸다", "같은 무리의 거래가 줄었다"),
    "p_lead1": ("오늘 무리보다 앞서 올랐다", "오늘 무리보다 덜 올랐다"), "p_lead5": ("5일 동안 무리보다 앞섰다", "5일 동안 무리보다 뒤처졌다"), "p_lead20": ("한 달 동안 무리보다 앞섰다", "한 달 동안 무리보다 뒤처졌다"), "p_rank5": ("5일 강한 무리에 속한다", "5일 약한 무리에 속한다"), "p_rank20": ("한 달 강한 무리에 속한다", "한 달 약한 무리에 속한다"),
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


class Peers:
    """날마다 종목별 무리 강도 표를 만들어 둡니다. universe: 날짜×종목, 그날 살 만한 종목(상한가 마감 포함)."""

    def __init__(self, m: Market, tech, universe: pd.DataFrame):
        self.close, self.codes = m.px["Close"].ffill(limit=5).to_numpy("float64"), m.px["Close"].columns
        self.amt, self.ok, self.done = tech["amt_r20"].to_numpy("float64"), universe.reindex(columns=self.codes).fillna(False).to_numpy(bool), {}

    def at(self, day: int) -> tuple[pd.DataFrame, dict]:
        """(특징 표, {종목: 함께 움직인 8종목})"""
        d = day % len(self.close)
        if d not in self.done:
            cols = np.flatnonzero(self.ok[d])
            if d < peers.W or len(cols) < 50:
                self.done[d] = pd.DataFrame(index=self.codes[cols], columns=peers.NAMES, dtype="float64"), {}
            else:
                f, top = peers.day(self.close, self.amt[d], d, cols)
                self.done[d] = pd.DataFrame(f.astype("float64"), self.codes[cols], peers.NAMES), dict(zip(self.codes[cols], (list(self.codes[t]) for t in top)))
        return self.done[d]


def matrix(tech, codes, day: int, names, group: pd.DataFrame | None = None) -> np.ndarray:
    col = lambda k: (tech[k].iloc[day] if k in tech else group[k]).reindex(codes).to_numpy("float64")
    return np.stack([col(k) for k in names], axis=1) if len(codes) else np.zeros((0, len(names)))


def score(tech, ok: pd.Series, kind: str, day: int = -1, group: pd.DataFrame | None = None, boost=()) -> pd.DataFrame:
    """하루치 순위표: prob(과거 같은 순위대의 실제 승률), gate(확신 기준 통과), rank 점수.
    boost: 순서를 조금 앞으로 당길 종목(최근 실적 개선 발표). 두 기간 모두 성적이 나아진 폭(+0.1)만큼만 당깁니다."""
    codes = ok.index[ok.fillna(False)]
    x = matrix(tech, codes, day, USES[kind], group)
    cal = CAL[kind]
    if not len(codes):
        return pd.DataFrame(columns=["s", "prob", "conf", "gate"])
    preds = [MODELS[p].run(x)[0] for p in PARTS[kind]]
    d = pd.DataFrame(index=codes)
    d["s"] = sum(pd.Series(p, codes).rank(pct=True) for p in preds) + EARN_BOOST * d.index.isin(list(boost))
    d["prob"] = np.interp(d.s.rank(pct=True), cal["pct"], cal["win"])
    q = np.linspace(0, 1, 101)
    d["conf"] = np.mean([np.interp(p, np.maximum.accumulate(r), q) for p, r in zip(preds, cal["ref"])], axis=0)
    d["gate"] = d.conf >= cal["gate"]
    d = d.sort_values("s", ascending=False)
    best = d.gate & (np.arange(len(d)) < config.PICK_N)          # 기준을 넘은 상위 5종목은 그 조건의 실제 승률(두 기간 중 낮은 쪽)을 보여 줌
    d.loc[best, "prob"] = np.maximum(d.prob[best], cal["gate_win"])
    return d


EARN_BOOST = .1


def daily(t: pd.DataFrame, kind: str, loss=frozenset(), first=frozenset()) -> pd.DataFrame:
    """그날의 추천(gate)을 정합니다. 상위 5종목 중 확신 기준을 넘은 종목이 먼저입니다.

    넘은 종목이 없는 날에는 따로 검증한 방법으로 고릅니다. 스윙은 영업적자 기업을 뺀 상위 종목입니다.
    first: 스윙 1~4순위 안에서 앞으로 옮길 종목(finance.rebound). 1·2순위의 과거 평균 수익이 1.14→1.33%, 1.20→1.22%로 두 기간 모두 나빠지지 않음.
    오버나잇은 채우지 않고 쉽니다(2026-12: 확신 기준 0.6→0.65, 채우기 없앰. 두 기간 모두 승률과 평균이 나아짐). 이틀에 한 번쯤 쉬는 날이 나옵니다."""
    t = t.copy()
    r, show = CAL[kind].get("rest"), config.SHOW_N + config.SPARE_N
    ahead = lambda x: list(x[:show]) if kind != "swing" else sorted(x[:show], key=lambda c: c not in first)     # 순서만 바꿈(고른 4종목은 그대로)
    t["gate"] = t.gate.astype(bool) & (np.arange(len(t)) < config.PICK_N)
    t["spare"] = 0                                           # 예비 후보 순서(1, 2). 0이면 아님
    if t.gate.sum() > config.SHOW_N:                         # 하루 최대 2종목: 확신이 높은 순(두 기간 모두 점수 순보다 조금 나음)
        order = ahead(t[t.gate].sort_values("conf", ascending=False, kind="stable").index)
        t["gate"] = t.index.isin(order[:config.SHOW_N])
        spare = order[config.SHOW_N:]
        t.loc[spare, "spare"] = np.arange(1, len(spare) + 1)
    if r and len(t) and not t.gate.any():
        top = t.head(config.RESERVE_N)
        top = (top[~top.index.isin(list(loss))] if r["loss"] else top).head(r["n"]).index
        order = ahead(top)
        top, spare = pd.Index(order[:config.SHOW_N], dtype=object), pd.Index(order[config.SHOW_N:], dtype=object)
        t.loc[top, "gate"] = True
        t.loc[spare, "spare"] = np.arange(1, len(spare) + 1)
        t.loc[top.union(spare), "prob"] = np.maximum(t.prob[top.union(spare)], r["win"])
    return t


def leaders(swing: pd.DataFrame, group: pd.DataFrame, loss=frozenset()) -> pd.DataFrame:
    """주도 테마: 한 달 강도 상위 20%이면서 5일 강도도 평균 이상인 무리 안에서, 스윙 순위가 높은 종목.
    loss: 최근 1년 영업적자 기업. 빼면 두 기간 모두 성적이 나아졌습니다."""
    c = CAL["lead"]
    g = group.reindex(swing.index)
    t = swing[(g.p_rank20 > c["rank20"]) & (g.p_rank5 > c["rank5"]) & ~swing.index.isin(list(loss))].copy()
    r = np.arange(1, len(t) + 1)
    t["prob"] = np.where(r <= 3, c["win"][0], np.where(r <= 6, c["win"][1], c["win"][2]))
    t["gate"] = r <= c["pick"]                             # 검증한 것은 상위 3종목
    return t


def reasons(tech, codes: list[str], kind: str, day: int = -1, n: int = 6, group: pd.DataFrame | None = None) -> dict[str, list]:
    """기대수익 예측을 가장 많이 움직인 특징(단위: %p)."""
    if not codes:
        return {}
    names = USES[kind]
    x = matrix(tech, codes, day, names, group)
    mid = np.array([np.nanmedian(tech[k].iloc[day] if k in tech else group[k]) for k in names])
    part = MODELS[PARTS[kind][0]].run(x, True)[1] * 100
    out = {}
    for r, c in enumerate(codes):
        agg: dict[str, float] = {}
        for j, f in enumerate(names):
            agg[f.removeprefix("r_")] = agg.get(f.removeprefix("r_"), 0) + part[r, j]
        top = sorted((f for f in agg if f in SAY), key=lambda f: -abs(agg[f]))[:n]
        out[c] = [[SAY[f][0 if x[r, names.index(f)] >= mid[names.index(f)] else 1], round(agg[f], 2)] for f in top]
    return out
