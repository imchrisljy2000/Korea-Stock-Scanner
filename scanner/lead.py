"""주도 테마 추천 순서(2026-12-28 추천부터): 지금까지의 스윙 순위 반 + 매매 결과로 배운 순위 반.

뒤엣것은 '다음 날 시가에 사서 앱 규칙대로 판 결과가 같은 날 비슷하게 출렁이는 종목들의 평균보다 얼마나 나았나'를
배운 모델 다섯 개(assets/shadow/outcome*.txt.gz)입니다. 차트 특징 61가지에 공시·재무와 하루 늦은 수급을 더 봅니다.
후보(강한 무리, 영업적자 아님)와 하루 3종목은 그대로이고 순서만 바뀝니다. 스윙 추천에는 나아지지 않아 쓰지 않습니다.
자료를 받지 못한 날은 예전 순서로 고르고, 어느 순서였는지 기록에 남깁니다(by=2가 새 순서).
예전 순서로 골랐을 3종목도 lead0으로 나란히 적어 나중에 견줍니다.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data, model, shadow

FIRST = "20261211"                                       # 하루 수급 파일이 시작된 날. 그 앞은 한 묶음(shadow/flow_base.csv.gz)
PAST = Path(__file__).resolve().parent / "assets" / "lead_past.json"      # 바꾸기 전 날들에 이 순서로 골랐을 종목. 2025년까지만 배운 모델로 계산


def due(day: str) -> bool:
    return str(day)[:10] >= config.LEAD_FROM or bool(os.getenv("LEAD_NOW"))


def flows(m: data.Market) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    """하루 전까지의 투자자별 순매수·프로그램·공매도: (날짜별 표, 거래대금, 변수). 최근 자료가 많이 비면 오류를 냅니다."""
    root, days = data.CACHE / "shadow" / "flow", [str(d)[:10].replace("-", "") for d in m.dates][:-1][-60:]
    if days[0] < FIRST and not shadow.pull("shadow/flow_base.csv.gz", root / "hist" / "base.csv.gz", keep=True):
        raise RuntimeError("옛 수급 묶음 없음")
    new = [d for d in days if d >= FIRST]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda d: shadow.pull(f"d/{d}.csv.gz", root / "d" / f"{d}.csv.gz", keep=d < days[-2]), new))
    lost = [d for d, ok in zip(new, got) if not ok]
    if len(lost) > 12 or sum(d in lost for d in days[-5:]) > 2:
        raise RuntimeError(f"수급이 {len(lost)}일 비어 있음")
    raw = shadow.flow_raw(root, m, 1)
    return *raw, shadow.flow_table(root, m, 1, raw)


def prepare(K: dict, wide: data.Market, flow: tuple | None = None) -> dict:
    """K: shadow.known()이 만든 변수, flow: 이미 받아 둔 flows(). 모델과, 종목별 공시·재무·수급 칸."""
    v, F = shadow.models(["outcome"])["outcome"], K["F"]
    seen = K["ok"] & K["common"] & (F["lam"] >= np.log10(3e9))      # 하루 거래대금 30억이 안 되는 종목은 배울 때도 공시·재무 칸이 비어 있었음
    G, A, S = flow or flows(wide)
    x = {k: np.where(seen, F[k[2:]], np.nan) if k[:2] == "p_" else S[k[2:]] for k in v["cols"] if k[:2] in ("p_", "s_")}
    return dict(v=v, x=pd.DataFrame(x, K["codes"]), flow=(G, A, S))


def order(more: dict, tech, ok: pd.Series, group: pd.DataFrame, loss=frozenset(), out=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(순위표, 모델에 넣은 표). out: 투자경고 등으로 먼저 뺄 종목."""
    t = model.score(tech, ok, "swing", -1, group)
    cols = more["v"]["cols"]
    own = [k for k in cols if k[:2] not in ("p_", "s_")]
    X = pd.concat([pd.DataFrame(model.matrix(tech, t.index, -1, own, group), t.index, own), more["x"].reindex(t.index)], axis=1)[cols]
    new = sum(pd.Series(b.predict(X.to_numpy("float64")), t.index).rank(pct=True) for b in more["v"]["m"]["p"]).rank(pct=True)
    t["s"] = t.s.rank(pct=True) + new
    t = t[~t.index.isin(list(out))].sort_values("s", ascending=False)
    return model.leaders(t, group, loss, model.CAL["lead2"]["win"]), X


def past(rec: dict) -> dict[str, list[str]]:
    """날짜마다 이 순서로 고른 종목: 실제로 추천한 날은 그 목록, 그 전은 미리 계산해 둔 것."""
    out = json.loads(PAST.read_text(encoding="utf-8"))["days"] if PAST.exists() else {}
    real: dict[str, list] = {}
    for x in rec.get("rows", []):
        if x["k"] == "lead" and x["d"] >= config.LEAD_FROM:
            real.setdefault(x["d"], []).append(x["c"])
    return out | real


# ── 고른 이유 ──────────────────────────────────
# 공시·재무 칸 가운데 차트 특징과 같은 뜻인 것은 한데 묶음
SAME = {"p_ret1": "ret1", "p_ret3": "ret3", "p_ret5": "ret5", "p_ret10": "ret10", "p_ret20": "ret20", "p_ret60": "ret60", "p_ma5": "gap5", "p_ma20": "gap20", "p_ma60": "gap60",
        "p_ma120": "gap120", "p_lo60": "lo60", "p_atr14": "atr", "p_atrsq": "squeeze", "p_vr1": "amt_r20", "p_vr5": "dry", "p_lam": "amt", "p_amtr": "amt_r5", "p_clpos": "clv",
        "p_upsh": "up_wick", "p_body": "body", "p_시총": "marcap"}
# 변수 → (높은 편, 낮은 편). 뒤에 0이 있으면 0보다 큰지, 없으면 그날 종목들의 가운데와 견줌
SAY = {"p_ret120": ("여섯 달 동안 올랐다", "여섯 달 동안 밀렸다", 0), "p_hi250": ("1년 고점에 가깝다", "1년 고점에서 많이 내려왔다"), "p_volsq": ("요즘 더 출렁인다", "요즘 덜 출렁인다"),
       "p_vr20": ("한 달 거래량이 늘었다", "한 달 거래량이 줄었다"), "p_maxr20": ("한 달 안에 크게 오른 날이 있었다", "한 달 동안 크게 오른 날이 없었다"), "p_nup10_60": ("석 달 안에 10% 넘게 오른 날이 있었다", "석 달 동안 10% 넘게 오른 날이 없었다", 0),
       "p_마진": ("이익률이 높다", "이익률이 낮다"), "p_부채": ("빚이 많은 편이다", "빚이 적은 편이다"), "p_익수익률": ("버는 돈에 비해 주가가 싸다", "버는 돈에 비해 주가가 비싸다"),
       "p_순자산비": ("가진 자산에 비해 주가가 싸다", "가진 자산에 비해 주가가 비싸다"), "p_이익성장": ("최근 분기 이익이 늘었다", "최근 분기 이익이 줄었다", 0), "p_매출성장": ("최근 분기 매출이 늘었다", "최근 분기 매출이 줄었다", 0),
       "s_both5": ("5일 안에 외국인과 기관이 함께 산 날이 많다", "5일 안에 외국인과 기관이 함께 산 날이 적다"), "s_both20": ("한 달 안에 외국인과 기관이 함께 산 날이 많다", "한 달 안에 외국인과 기관이 함께 산 날이 적다"),
       "s_acc": ("외국인·기관 매수세가 강해졌다", "외국인·기관 매수세가 약해졌다", 0), "s_ss5": ("공매도가 많은 편이다", "공매도가 적은 편이다"), "s_ssd": ("공매도가 평소보다 늘었다", "공매도가 평소보다 줄었다", 0)}
for _k, _n in {"fr": "외국인이", "org": "기관이", "ind": "개인이", "pen": "연기금이", "tr": "투신이", "pe": "사모펀드가", "fo": "외국인과 기관이", "prog": "프로그램으로"}.items():
    for _d, _w in {"1": "추천 전날", "5": "5일 동안", "20": "한 달 동안"}.items():
        SAY[f"s_{_k}{_d}"] = (f"{_w} {_n} 샀다", f"{_w} {_n} 팔았다", 0) if _k != "prog" else (f"{_w} 프로그램 매수가 많았다", f"{_w} 프로그램 매도가 많았다", 0)
# 공시는 종류마다 묶어, 60일 안에 나온 적이 있을 때만 이유로 보여 줌: (묶을 칸, 있었는지 볼 칸, 말)
FILED = [(("p_f_contract5", "p_f_contract20", "p_d_con", "p_d_con60"), "p_d_con60", "최근 공급계약 공시가 있었다"),
         (("p_f_earn5", "p_f_earn20", "p_d_ear", "p_d_ear60"), "p_d_ear60", "최근 실적 공시가 있었다"), (("p_d_pl", "p_d_pl60"), "p_d_pl60", "최근 손익이 크게 바뀌었다는 공시가 있었다"),
         (("p_f_buyback5", "p_f_buyback20", "p_d_buy", "p_d_buy60"), "p_d_buy60", "최근 자사주 매입 공시가 있었다"), (("p_d_free", "p_d_free60"), "p_d_free60", "최근 무상증자 공시가 있었다"),
         (("p_d_canc", "p_d_canc60"), "p_d_canc60", "최근 자사주 소각 공시가 있었다"), (("p_d_pat", "p_d_pat60"), "p_d_pat60", "최근 특허 공시가 있었다"),
         (("p_d_clin", "p_d_clin60"), "p_d_clin60", "최근 임상·허가 공시가 있었다"), (("p_d_inv", "p_d_inv60"), "p_d_inv60", "최근 투자·출자 공시가 있었다"), (("p_d_div", "p_d_div60"), "p_d_div60", "최근 배당 공시가 있었다"),
         (("p_f_dilute5", "p_f_dilute20", "p_d_bad", "p_d_bad60", "p_f_risk5", "p_f_risk20"), "p_d_bad60", "최근 유상증자 같은 부담스러운 공시가 있었다"),
         (("p_f_ir5", "p_f_ir20"), "p_f_ir20", "최근 기업설명회를 열었다"), (("p_f_rumor5", "p_f_rumor20"), "p_f_rumor20", "최근 조회공시·풍문이 있었다"), (("p_f_any5", "p_f_any20"), "p_f_any20", "최근 공시가 나왔다")]
GROUP = {k: q for q, (ks, _, _) in enumerate(FILED) for k in ks}


def reasons(more: dict, X: pd.DataFrame, tech, codes: list[str], group: pd.DataFrame, n: int = 6) -> dict[str, list]:
    """두 모델의 기대수익을 가장 많이 움직인 특징(반씩 더한 것, 단위: %p)."""
    codes = [c for c in codes if c in X.index]
    if not codes:
        return {}
    names, cols = model.USES["swing"], list(X.columns)
    a = model.matrix(tech, codes, -1, names, group)
    p = model.MODELS[model.PARTS["swing"][0]].run(a, True)[1] * 50
    x = X.loc[codes].to_numpy("float64")
    q = np.mean([b.predict(x, pred_contrib=True)[:, :-1] for b in more["v"]["m"]["p"]], 0) * 50
    mid, out = X.median(), {}
    base = {k.removeprefix("r_"): (a[:, j], float(np.nanmedian(tech[k].iloc[-1] if k in tech else group[k]))) for j, k in reversed(list(enumerate(names)))}
    for r, c in enumerate(codes):
        agg: dict = {}
        for j, k in enumerate(names):
            agg[k.removeprefix("r_")] = agg.get(k.removeprefix("r_"), 0) + p[r, j]
        for j, k in enumerate(cols):
            key = SAME.get(k) or (GROUP[k] if k in GROUP else k.removeprefix("r_") if k[:2] not in ("p_", "s_") else k)
            agg[key] = agg.get(key, 0) + q[r, j]
        say = []
        for k, v in sorted(agg.items(), key=lambda z: -abs(z[1])):
            if isinstance(k, int):                       # 공시 묶음
                text = FILED[k][2] if x[r, cols.index(FILED[k][1])] > 0 else None
            elif k in SAY:
                y, w = x[r, cols.index(k)], SAY[k]
                text = None if not np.isfinite(y) else w[0 if (y > 0 if len(w) > 2 else y >= mid[k]) else 1]
            elif k in model.SAY and k in base:
                text = model.SAY[k][0 if base[k][0][r] >= base[k][1] else 1]
            else:
                text = None
            if text:
                say.append([text, round(float(v), 2)])
            if len(say) == n:
                break
        out[c] = say
    return out
