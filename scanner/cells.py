"""새로 배운 순위(오버나잇·스윙·급등)가 함께 쓰는 변수 표와 모델 읽기.

연구 자료(lab/gbrows.py)와 같은 식으로 마지막 날의 표를 만들고, 배울 때처럼 값을 255칸 번호로 바꿔 모델에 넣습니다.
t 차트 / g 무리 강도 / p 공시·재무 모델의 차트와 전날까지 나온 공시 / q 하루 늦게 안 셈 친 공시·재무 / s 하루 늦은 수급 / l 60일 수급 / n 새 시세 변수.
q를 하루 늦추는 것은 장이 끝난 뒤 나온 공시를 미리 본 것처럼 배우지 않게 하려는 것입니다.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, peers, plus, shadow, technical

HERE = Path(__file__).resolve().parent / "assets" / "new"
FIN = ("마진", "부채", "이익성장", "매출성장", "익수익률", "순자산비")


def table(wide: data.Market, seen: dict, G: dict, A: np.ndarray, S: dict, tech, group: pd.DataFrame, codes) -> pd.DataFrame:
    """[종목 × 변수] 표. wide: 1년 반 넘는 시세, seen: shadow.known(), G·A·S: 하루 전까지의 수급(shadow.flow_raw, flow_table)."""
    F, all_ = seen["F"], seen["codes"]
    vis = seen["common"] & (F["lam"] >= np.log10(3e9))       # 하루 거래대금 30억이 안 되는 종목은 배울 때도 공시·재무 칸이 비어 있었음
    x = {f"p_{k}": np.where(vis, v, np.nan) for k, v in F.items() if k[:2] != "d_" and k not in FIN}
    x |= {f"q_{k}": np.where(vis, v, np.nan) for k, v in seen["late"].items()}
    x |= {f"s_{k}": v for k, v in S.items()}
    mc = wide.px["Marcap"].to_numpy(np.float32)
    x |= {f"l_{k}": v[-1] for k, v in plus.flows(G, A, mc[-1 - len(A):-1])}
    x |= {f"n_{k}": v[-1] for k, v in plus.price({k: wide.px[k].to_numpy(np.float32) for k in ("Open", "High", "Low", "Close", "Amount")}, mc)}
    X = pd.DataFrame(x, all_).reindex(codes)
    t = pd.DataFrame({f"t_{k}": tech[k].iloc[-1].reindex(codes).to_numpy() for k in technical.ALL}, codes)
    g = pd.DataFrame({f"g_{k}": group[k].reindex(codes).to_numpy() for k in peers.NAMES}, codes)
    return pd.concat([t, g, X], axis=1).astype("float64").replace([np.inf, -np.inf], np.nan)


def encode(X: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """값 → 배울 때의 칸 번호(0~254). 빈칸은 그대로."""
    out = {}
    for k in X:
        v = X[k].to_numpy(np.float32)
        out[k] = np.where(np.isfinite(v), np.searchsorted(edges[k], v, side="left").clip(0, 254), np.nan) if k in edges else np.full(len(X), np.nan)
    return pd.DataFrame(out, X.index)


def load(kind: str) -> dict:
    """kind(over, swing, surge)의 모델들. {spec: dict(cols, m=[모델...], mid, sd)}와 칸 경계."""
    import lightgbm as lgb
    meta = json.loads((HERE / "meta.json").read_text(encoding="utf-8"))
    v = {k: dict(x) for k, x in meta[kind]["models"].items()}
    for k, x in v.items():
        x["m"] = [lgb.Booster(model_str=gzip.decompress((HERE / f).read_bytes()).decode()) for f in x["files"]]
    z = np.load(HERE / "edges.npz")
    return dict(meta[kind], models=v, edges={k: z[k] for k in z.files})


def score(v: dict, X: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """(모델마다 낸 그날 순위의 합, 모델마다의 예측값). X: encode()를 거친 표, 줄은 그날 살 수 있는 종목."""
    s, raw = pd.Series(0., X.index), {}
    for k, x in v["models"].items():
        P = [b.predict(X[x["cols"]].to_numpy("float64")) for b in x["m"]]
        s += pd.Series(np.mean([pd.Series(p).rank(pct=True) for p in P], 0), X.index).rank(pct=True)
        raw[k] = np.mean(P, 0)
    return s, pd.DataFrame(raw, X.index)
