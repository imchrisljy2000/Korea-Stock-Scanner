"""새로 배운 순위(오버나잇·스윙·급등·장기)가 함께 쓰는 변수 표, 모델 읽기, 점수, 고른 이유.

연구 자료(lab/gbrows.py)와 같은 식으로 마지막 날의 표를 만들고, 배울 때처럼 값을 255칸 번호로 바꿔 모델에 넣습니다.
t 차트 / g 무리 강도 / p 공시·재무 모델의 차트와 전날까지 나온 공시 / q 하루 늦게 안 셈 친 공시·재무 / s 하루 늦은 수급 / l 60일 수급 / n 새 시세 변수 / h 호재(good.py).
q를 하루 늦추는 것은 장이 끝난 뒤 나온 공시를 미리 본 것처럼 배우지 않게 하려는 것입니다.
"""
from __future__ import annotations

import gzip
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, good, lead, model, peers, plus, technical

HERE = Path(__file__).resolve().parent / "assets" / "new"
FIN = ("마진", "부채", "이익성장", "매출성장", "익수익률", "순자산비")


def base(wide: data.Market, seen: dict | None = None, flow: tuple | None = None) -> pd.DataFrame:
    """전 종목 × (n, 그리고 자료가 있으면 p·q·s·l). wide: 1년 반 넘는 시세, seen: shadow.known(), flow: lead.flows()의 결과(하루 전까지)."""
    mc, x = wide.px["Marcap"].to_numpy(np.float32), {}
    if seen:
        F = seen["F"]
        vis = seen["common"] & (F["lam"] >= np.log10(3e9))   # 하루 거래대금 30억이 안 되는 종목은 배울 때도 공시·재무 칸이 비어 있었음
        x |= {f"p_{k}": np.where(vis, v, np.nan) for k, v in F.items() if k[:2] != "d_" and k not in FIN}
        x |= {f"q_{k}": np.where(vis, v, np.nan) for k, v in seen["late"].items()}
    if flow:
        G, A, S = flow
        x |= {f"s_{k}": v for k, v in S.items()} | {f"l_{k}": v[-1] for k, v in plus.flows(G, A, mc[-1 - len(A):-1])}
    x |= {f"n_{k}": v[-1] for k, v in plus.price({k: wide.px[k].to_numpy(np.float32) for k in ("Open", "High", "Low", "Close", "Amount")}, mc)}
    return pd.DataFrame(x, wide.px["Close"].columns)


def table(W: pd.DataFrame, tech, group: pd.DataFrame, codes) -> pd.DataFrame:
    """그날 살 수 있는 종목 × 모든 변수. W: base()의 결과."""
    t = pd.DataFrame({f"t_{k}": tech[k].iloc[-1].reindex(codes).to_numpy() for k in technical.ALL}, codes)
    g = pd.DataFrame({f"g_{k}": group[k].reindex(codes).to_numpy() for k in peers.NAMES}, codes)
    return pd.concat([t, g, W.reindex(codes)], axis=1).astype("float64").replace([np.inf, -np.inf], np.nan)


def encode(X: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """값 → 배울 때의 칸 번호(0~254). 빈칸은 그대로."""
    out = {}
    for k in edges:
        v = X[k].to_numpy(np.float32)
        out[k] = np.where(np.isfinite(v), np.searchsorted(edges[k], v, side="left").clip(0, 254), np.nan)
    return pd.DataFrame(out, X.index)


@lru_cache(maxsize=None)
def _booster(f: str):
    """모델 파일 하나. 급등의 여러 방식이 같은 파일을 함께 씀."""
    import lightgbm as lgb
    return lgb.Booster(model_str=gzip.decompress((HERE / f).read_bytes()).decode())


def load(kind: str) -> dict:
    """kind(night, swing, surge, surge0~3, long)의 모델들과 칸 경계. models: {이름: dict(cols, files, mid, sd, m=[모델...])}"""
    meta = json.loads((HERE / "meta.json").read_text(encoding="utf-8"))[kind]
    meta["models"] = {k: dict(x, m=[_booster(f) for f in x["files"]]) for k, x in meta["models"].items()}
    use = {c for x in meta["models"].values() for c in x["cols"]}
    z = np.load(HERE / "edges.npz")
    meta["edges"] = {k: z[k] for k in z.files if k in use}
    return meta


def score(v: dict, E: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """(모델마다 낸 그날 순위의 합, 모델마다의 예측값). E: encode()를 거친 표."""
    s, raw = pd.Series(0., E.index), {}
    for k, x in v["models"].items():
        P = [b.predict(E[x["cols"]].to_numpy("float64")) for b in x["m"]]
        s += pd.Series(np.mean([pd.Series(p).rank(pct=True) for p in P], 0), E.index).rank(pct=True)
        raw[k] = np.mean(P, 0)
    return s, pd.DataFrame(raw, E.index)


# ── 고른 이유 ──────────────────────────────────
SAY = {"n_on60": ("석 달 동안 밤사이 잘 올랐다", "석 달 동안 밤사이 약했다"), "n_id60": ("석 달 동안 장중에 잘 올랐다", "석 달 동안 장중에 밀렸다"),
       "n_on120": ("여섯 달 동안 밤사이 잘 올랐다", "여섯 달 동안 밤사이 약했다"), "n_id120": ("여섯 달 동안 장중에 잘 올랐다", "여섯 달 동안 장중에 밀렸다"),
       "n_on250": ("1년 동안 밤사이 잘 올랐다", "1년 동안 밤사이 약했다"), "n_id250": ("1년 동안 장중에 잘 올랐다", "1년 동안 장중에 밀렸다"),
       "n_tug120": ("장중보다 밤사이에 더 오르는 종목이다", "밤사이보다 장중에 더 오르는 종목이다"), "n_onhit60": ("밤사이 오른 날이 많다", "밤사이 오른 날이 적다"), "n_onvol60": ("밤사이 출렁임이 크다", "밤사이 출렁임이 작다"),
       "n_cgo": ("산 사람들이 평균으로 이익을 보고 있다", "산 사람들이 평균으로 손해를 보고 있다", 0), "n_over20": ("한 달 안에 더 비싸게 산 물량이 많다", "한 달 안에 더 비싸게 산 물량이 적다"),
       "n_over60": ("석 달 안에 더 비싸게 산 물량이 많다", "석 달 안에 더 비싸게 산 물량이 적다"), "n_beta": ("시장보다 크게 움직이는 종목이다", "시장보다 작게 움직이는 종목이다"),
       "n_idvol": ("혼자 출렁이는 폭이 크다", "혼자 출렁이는 폭이 작다"), "n_skew60": ("가끔 크게 튀어 오르는 종목이다", "크게 튀어 오르는 일이 드물다"), "n_skew120": ("가끔 크게 튀어 오르는 종목이다", "크게 튀어 오르는 일이 드물다"),
       "n_rev120": ("오른 다음 날 또 오르는 편이다", "오른 다음 날 되돌리는 편이다"), "n_illiq": ("적은 거래에도 값이 크게 움직인다", "거래가 두터워 값이 덜 흔들린다"),
       "n_clv5": ("닷새 동안 고가 근처에서 마감했다", "닷새 동안 저가 근처에서 마감했다"), "n_clv20": ("한 달 동안 고가 근처에서 마감했다", "한 달 동안 저가 근처에서 마감했다"),
       "n_turn20": ("한 달 동안 손바뀜이 많았다", "한 달 동안 손바뀜이 적었다"), "n_turnv": ("평소보다 손바뀜이 늘었다", "평소보다 손바뀜이 줄었다"), "n_dn20": ("한 달 동안 크게 밀린 날이 많았다", "한 달 동안 크게 밀린 날이 적었다"),
       "n_min20": ("한 달 안에 크게 떨어진 날이 없었다", "한 달 안에 크게 떨어진 날이 있었다"), "n_hi250d": ("1년 고점에 가깝다", "1년 고점에서 많이 내려왔다"), "n_lo250": ("1년 저점에서 많이 올랐다", "1년 저점에서 멀지 않다"),
       "n_mom12": ("1년 동안 올랐다", "1년 동안 밀렸다", 0), "n_mom6": ("여섯 달 동안 올랐다", "여섯 달 동안 밀렸다", 0), "n_r3to20": ("사흘 전까지 한 달 동안 올랐다", "사흘 전까지 한 달 동안 밀렸다", 0),
       "n_ys60": ("요즘 이 종목에서 앱의 매매 방법이 잘 맞았다", "요즘 이 종목에서 앱의 매매 방법이 잘 안 맞았다", 0), "n_ys250": ("1년 동안 이 종목에서 앱의 매매 방법이 잘 맞았다", "1년 동안 이 종목에서 앱의 매매 방법이 잘 안 맞았다", 0),
       "n_yh250": ("1년 동안 이 종목에서 앱의 매매 방법이 잘 맞았다", "1년 동안 이 종목에서 앱의 매매 방법이 잘 안 맞았다"),
       "l_frmc20": ("한 달 동안 외국인이 회사 크기에 비해 많이 샀다", "한 달 동안 외국인이 회사 크기에 비해 많이 팔았다", 0), "l_orgmc20": ("한 달 동안 기관이 회사 크기에 비해 많이 샀다", "한 달 동안 기관이 회사 크기에 비해 많이 팔았다", 0)}
for _k, _n in {"fr": "외국인이", "org": "기관이", "ind": "개인이", "pen": "연기금이", "tr": "투신이", "pe": "사모펀드가"}.items():
    SAY[f"l_{_k}60"] = (f"석 달 동안 {_n} 샀다", f"석 달 동안 {_n} 팔았다", 0)
SAY["l_prog60"] = ("석 달 동안 프로그램 매수가 많았다", "석 달 동안 프로그램 매도가 많았다", 0)
# 호재 변수: 공시 종류는 한 달 안에 나온 적이 있을 때만, 나머지는 마지막 호재가 나온 날을 기준으로 한 것
for _k, _n in (good.NAME | good.OTHER).items():
    SAY[f"h_{_k}{good.SPAN}"] = (f"한 달 안에 {_n} 공시가 있었다", None, 0)
SAY |= {"h_kinds": ("한 달 안에 여러 가지 호재가 나왔다", "한 달 안에 나온 호재의 종류가 적다"), "h_n": ("한 달 안에 뚜렷한 호재가 여러 번 나왔다", "한 달 안에 뚜렷한 호재가 한 번 나왔다"),
        "h_age": ("호재가 나온 지 조금 지났다", "호재가 나온 지 얼마 안 됐다"), "h_react": ("호재가 나온 날 시장보다 더 올랐다", "호재가 나온 날 시장보다 덜 올랐다", 0),
        "h_since": ("호재가 나온 뒤에도 시장보다 더 올랐다", "호재가 나온 뒤로는 시장보다 덜 올랐다", 0), "h_pre5": ("호재가 나오기 전 닷새 동안 먼저 올랐다", "호재가 나오기 전 닷새 동안 오르지 않았다", 0)}
# 뜻이 같은 칸은 한데 묶음
SAME = {"n_skew60": "n_skew120", "n_hi250d": "p_hi250", "n_mom6": "p_ret120", "n_yh250": "n_ys250", "n_clv5": "clv", "n_turn20": "turnover"}


def key(c: str):
    """변수 이름 → 이유를 묶을 이름. 공시는 종류 번호."""
    if c[:2] == "h_" or c[:3] == "hn_":                       # 호재: 1·5·20일 칸은 20일 칸으로, 좁은 호재와 넓은 호재는 한데 묶음
        k = c.split("_", 1)[1]
        name = re.sub(r"\d+$", "", k)
        return f"h_{name}{good.SPAN}" if name in good.KINDS else f"h_{k}" if k == "pre5" else f"h_{name}"
    k = c.replace("q_", "p_", 1) if c[:2] == "q_" else c
    if k in lead.GROUP:
        return lead.GROUP[k]
    k = SAME.get(k, k)
    k = lead.SAME.get(k, k)
    return k[2:].removeprefix("r_") if k[:2] in ("t_", "g_") else k


def reasons(v: dict, X: pd.DataFrame, E: pd.DataFrame, codes: list[str], n: int = 6, share: dict[str, float] | None = None) -> dict[str, list]:
    """예측을 가장 많이 움직인 특징(단위: %p). X: 값 표, E: 칸 번호 표. 수익률을 맞히도록 배운 모델만 씀(이길지 여부로 배운 것은 단위가 다름).
    share: 모델마다의 몫(합 1). 없으면 같은 몫."""
    codes = [c for c in codes if c in X.index]
    use = [k for k, x in v["models"].items() if x.get("unit") == "ret" and (share is None or share.get(k))]
    if not codes or not use:
        return {}
    part: list[dict] = [{} for _ in codes]
    for k in use:
        x = v["models"][k]
        p = np.mean([b.predict(E.loc[codes, x["cols"]].to_numpy("float64"), pred_contrib=True)[:, :-1] for b in x["m"]], 0) * 100 * (share[k] if share else 1 / len(use))
        for r, d in enumerate(part):
            for c, a in zip(x["cols"], p[r]):
                d[key(c)] = d.get(key(c), 0.) + a
    mid, first, out = X.median(), {}, {}
    for c in dict.fromkeys(c for k in use for c in v["models"][k]["cols"]):      # 이유를 말할 때 볼 칸: 묶음마다 이름이 같은 칸 먼저
        q = key(c)
        if q not in first or c in (q, f"t_{q}", f"g_{q}"):
            first[q] = c
    for r, code in enumerate(codes):
        say, had = [], set()
        for q, a in sorted(part[r].items(), key=lambda z: -abs(z[1])):
            if isinstance(q, int):                            # 공시 묶음: 60일 안에 나온 적이 있을 때만
                f = lead.FILED[q][1].replace("p_d_", "q_d_", 1)
                text = lead.FILED[q][2] if f in X and X.at[code, f] > 0 else None
            else:
                w, c = SAY.get(q) or lead.SAY.get(q) or model.SAY.get(q), first[q]
                y = X.at[code, c]
                text = None if w is None or not np.isfinite(y) else w[0 if (y > 0 if len(w) > 2 else y >= mid[c]) else 1]
            if text and text not in had:
                had.add(text)
                say.append([text, round(float(a), 2)])
            if len(say) == n:
                break
        out[code] = say
    return out
