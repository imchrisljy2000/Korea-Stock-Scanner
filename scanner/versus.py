"""방식 겨루기: 뒤에서만 도는 방식이 화면의 방식보다 정말 나은지 밤마다 다시 셉니다. 순서를 바꾸지는 않습니다(바꾸는 것은 먼저 여쭙고 정함).

속지 않으려고 지키는 것
- 고르기와 팔기를 나눔: 두 방식이 고른 종목을 똑같은 때에 사서 똑같은 규칙으로 판 셈 치고 견줍니다. 파는 법이 좋아서 이긴 것을 고르는 힘으로 여기지 않으려는 것입니다.
- 같은 날끼리: 두 방식이 모두 추천한 날만, 그날 같은 수의 종목으로 견줍니다. 한쪽이 좋은 날만 골라 쉰 덕은 따로 봅니다. 같은 종목을 고른 날은 차이 0으로 셉니다.
- 우연 거르기: 이어진 날은 서로 닮아 있어 열흘(장기는 40일)씩 묶고, 묶음의 부호를 뒤섞었을 때 이만한 차이가 나오는 확률을 봅니다.
  한꺼번에 여러 방식을 견주면 하나쯤은 우연히 좋아 보이므로, 견주는 수만큼 엄하게 봅니다(Holm).
- 판정은 미리 정한 날에만: 날마다 들여다보다 좋을 때 멈추지 않으려는 것입니다. 그 전에는 '모으는 중'.
결과는 flows 브랜치의 shadow/versus.json에 적고, 앱은 성적 탭의 '시험 중인 방식' 칸에 그대로 보여 줍니다(view). 코드와 이름은 scanner/names.py.

  python -m scanner.versus <flows 폴더> <record 폴더>
"""
from __future__ import annotations

import itertools
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

from . import config, data, names, risk, surge

FIRST = "2026-12-28"                                        # 화면의 방식이 지금 꼴이 된 날(급등은 아래에서 따로)
SURE, COST = .10, config.ROUND_TRIP                         # 우연일 확률의 기준
HOW = {"급등": ("jump", 10, 60), "주도·스윙": ("five", 10, 60), "오버나잇": ("night", 10, 60), "장기": ("month", 40, 120)}      # 파는 규칙, 묶는 날 수, 판정에 필요한 가장 적은 날
# 두 달(30일)이면 묶음이 서넛뿐이라 차이가 아무리 커도 우연이 아니라고 할 수 없습니다. 그래서 1월 26일과 2월 24일은 중간 점검으로만 보고, 반년이 쌓이는 날 판정합니다.
HALF, YEAR = "2027-06-30", "2027-12-30"
# (방식, 갈래, 자료, 견줄 화면 방식(없으면 쉬는 것), 그 자료, 판정하는 날)
ARENA = [("last10", "오버나잇", "l:last10", "overnight", "l:now", HALF), ("night0", "오버나잇", "r:night0", "overnight", "r:overnight", HALF),
         ("pine", "장기", "t:alt", "long", "t:slot", YEAR),
         ("surge3", "급등", "r:surge3", "surge", "r:surge", HALF), ("surge2", "급등", "r:surge2", "surge", "r:surge", HALF),
         ("surge1", "급등", "r:surge1", "surge", "r:surge", HALF), ("surge0", "급등", "r:surge0", "surge", "r:surge", HALF),
         ("shadow.surge", "급등", "s:surge", "surge", "r:surge", HALF), ("shadow.good", "급등", "s:good", "surge", "r:surge", HALF),
         ("lead0", "주도·스윙", "r:lead0", "lead", "r:lead", HALF),
         ("try.outcome", "주도·스윙", "s:try.outcome.new.swing", "swing", "r:swing", HALF), ("try.trade", "주도·스윙", "s:try.trade.swing", "swing", "r:swing", HALF),
         ("try.order", "주도·스윙", "s:try.order.new", "swing", "r:swing", HALF), ("pre", "주도·스윙", "p:08:58", "swing", "r:swing", HALF),
         ("try.safe", "주도·스윙", "s:try.safe.pick", "swing", "r:swing", HALF), ("swing0", "주도·스윙", "r:swing0", "", "", HALF)]
T90 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812)      # 자유도 1~10에서 90% 범위의 폭


class Prices:
    def __init__(self, m: data.Market):
        self.O, self.H, self.L, self.C = (m.px[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        self.day, self.col, self.last = {str(d)[:10]: i for i, d in enumerate(m.dates)}, {c: j for j, c in enumerate(m.px["Close"].columns)}, len(m.dates) - 1

    def gain(self, d: str, c: str, how: str) -> float:
        """그날 고른 종목을 정해 둔 규칙으로 사고판 수익(비용 전). 아직 끝나지 않았거나 살 수 없었으면 빈칸."""
        i, j = self.day.get(d), self.col.get(c)
        if i is None or j is None or i + 1 > self.last:
            return np.nan
        if how == "night":
            q = next((k for k in range(i + 1, self.last + 1) if np.isfinite(self.O[k, j])), None)
            return np.nan if q is None else self.O[q, j] / self.C[i, j] - 1
        buy = self.O[i + 1, j]
        if how == "jump":
            r = surge.result(self.O, self.H, self.L, self.C, j, i + 1, self.last, surge.RULE, risk.to_tick) if np.isfinite(buy) else None
            return r[0] if r else np.nan
        e = i + (5 if how == "five" else 20)
        if e > self.last or not np.isfinite(buy):
            return np.nan
        c_ = self.C[i + 1:e + 1, j]
        c_ = c_[np.isfinite(c_)]
        return c_[-1] / buy - 1 if len(c_) else np.nan


def lists(src: str, rec: dict, days: dict[str, dict], pre: dict[str, dict], last: dict, pine: dict) -> dict[str, list[str]]:
    """날짜 → 고른 종목(순위 순)."""
    kind, _, name = src.partition(":")
    out: dict[str, list[str]] = {}
    if kind == "r":
        new = dict(surge=lambda x: bool(x.get("ru")), lead=lambda x: x.get("by") == 2, overnight=lambda x: x.get("by") == 2).get(name, lambda x: True)
        for x in sorted((x for x in rec["rows"] if x["k"] == name and x["d"] >= FIRST and new(x)), key=lambda x: x["r"]):
            out.setdefault(x["d"], []).append(x["c"])
    elif kind == "s":
        for d, x in days.items():
            for k in name.split("."):
                x = x.get(k) if isinstance(x, dict) else None
            if x and d >= FIRST:
                out[d] = [y["c"] if isinstance(y, dict) else y for y in x]
    elif kind == "p":
        out = {x["asof"]: x["pick"][name] for x in pre.values() if x.get("pick", {}).get(name) and x["asof"] >= FIRST}
    elif kind == "l":
        gate = config.SHOW_N
        out = {d: x["pick"] if name == "last10" else x["now"][:gate] for d, x in last.items()}
    elif kind == "t":
        out = {r[0]: [r[2 if name == "alt" else 1]] for r in pine.get("rows", [])}
    return {d: v for d, v in out.items() if v}


def chance(v: np.ndarray, at: np.ndarray, size: int, rounds: int = 20000) -> float:
    """날마다의 차이 v(날 번호 at)가 우연일 확률: size일씩 묶은 합의 부호를 뒤섞어 양쪽으로 봄. 묶음이 적으면 저절로 큰 값이 나옴."""
    s = np.array([v[at // size == b].sum() for b in np.unique(at // size)])
    if not len(s) or not np.any(s):
        return 1.
    every = len(s) <= 14
    sign = np.array(list(itertools.product((1, -1), repeat=len(s)))) if every else np.random.default_rng(0).choice((1, -1), (rounds, len(s)))
    hit = int((np.abs(sign @ s) >= abs(s.sum()) - 1e-12).sum())
    return hit / len(sign) if every else (hit + 1) / (rounds + 1)


def span(v: np.ndarray, at: np.ndarray, size: int) -> list[float | None]:
    """평균의 90% 범위: 묶음끼리 얼마나 다른지로 잼. 묶음이 적을수록 넓어지고(t 분포), 하나뿐이면 잴 수 없어 빈칸."""
    _, w = np.unique(at // size, return_inverse=True)
    s, n, m = np.bincount(w, v), np.bincount(w), v.mean()
    f = len(n) - 1
    if not f:
        return [None, None]
    t = T90[f - 1] if f <= len(T90) else 1.6449 + 1.5238 / f + 1.4203 / f ** 2
    r = t * np.sqrt((f + 1) / f * ((s - m * n) ** 2).sum()) / n.sum()
    return [round(float(m - r), 5), round(float(m + r), 5)]


def duel(P: Prices, new: dict, old: dict | None, how: str, size: int) -> dict:
    """old가 None이면 쉬는 것(0)과 견줌. a·b: 추천 한 건 평균(비용 뺌), diff: 하루 평균 차이."""
    rows, A, B = [], [], []
    for d in sorted(new if old is None else set(new) & set(old)):
        y = (old or {}).get(d, [])
        x = new[d] if old is None else new[d][:len(y)]
        y = y[:len(x)]
        a, b = (np.array([P.gain(d, c, how) for c in z]) for z in (x, y))
        if not len(a) or not np.isfinite(a).any() or (old is not None and not np.isfinite(b).any()) or d not in P.day:
            continue
        if old is not None and (np.isnan(a).any() or np.isnan(b).any()) and how != "night":
            k = P.day[d]                                    # 한쪽만 아직 안 끝난 날은 기다림. 살 수 없었던 종목만 빠진 날은 남은 종목으로
            if k + (6 if how != "month" else 21) > P.last:
                continue
        va = np.nanmean(a) - (COST if old is None else 0)
        rows.append((P.day[d], va - (0 if old is None else np.nanmean(b)), old is not None and set(x) == set(y)))
        A += list(a[np.isfinite(a)] - COST)
        B += list(b[np.isfinite(b)] - COST)
    n = len(rows)
    out = dict(days=n, same=sum(r[2] for r in rows), a=None, b=None, diff=None, lo=None, hi=None, p=1.)
    if n:
        at, v = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        at = np.searchsorted(np.unique(at), at)             # 추천한 날만 이어 세어 묶음
        lo, hi = span(v, at, size)
        out |= dict(a=round(float(np.mean(A)), 5), b=round(float(np.mean(B)), 5) if B else 0., diff=round(float(v.mean()), 5), lo=lo, hi=hi, p=round(chance(v, at, size), 5))
    return out


def holm(p: list[float]) -> list[float]:
    """한꺼번에 견주는 수만큼 엄하게 고친 확률."""
    out, top = [1.] * len(p), 0.
    for r, k in enumerate(sorted(range(len(p)), key=lambda k: p[k])):
        top = max(top, min(1., p[k] * (len(p) - r)))
        out[k] = round(top, 5)
    return out


def table(m: data.Market, rec: dict, days: dict, pre: dict, last: dict, pine: dict) -> dict:
    P, rows = Prices(m), []
    for key, arena, a, foe, b, when in ARENA:
        how, size, _ = HOW[arena]
        get = lambda s: lists(s, rec, days, pre, last, pine)
        x, y = get(a), get(b) if b else None
        rows.append(dict(k=key, code=names.code(key), name=names.name(key), kind=arena, foe=foe, judge=when, made=len(x)) | duel(P, x, y, how, size))
    for when in {r["judge"] for r in rows}:                 # 같은 날 판정하는 방식들을 한 무리로
        g = [r for r in rows if r["judge"] == when]
        for r, q in zip(g, holm([r["p"] for r in g])):
            r["q"] = q
    today = str(m.dates[-1])[:10]
    for r in rows:
        r["now"] = ("모으는 중" if today < r["judge"] else "날이 모자람" if r["days"] < HOW[r["kind"]][2] else
                    "앞섬" if r["q"] < SURE and r["diff"] > 0 else "뒤짐" if r["q"] < SURE and r["diff"] < 0 else "차이 없음")
    return dict(asof=today, sure=SURE, rows=rows)


def run(fb: Path, rb: Path) -> dict:
    from .flows import push
    read = lambda f: json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    days = {x["d"]: x for x in (read(f) for f in sorted((fb / "shadow").glob("20??????.json")))}
    pre = {f.stem: read(f) for f in sorted((fb / "pre").glob("20??????.json"))}
    last = {d: x | dict(now=[c for c, v in x["t"]["14:47"][:config.SHOW_N] if v >= x.get("gate", 0)]) for d, x in read(fb / "shadow" / "last10.json").items()}
    t = table(data.load(620), read(rb / "record.json"), days, pre, last, read(rb / "pine.json"))
    f = fb / "shadow" / "versus.json"
    if read(f) != t:
        f.write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
        print("올림", "됨" if push(fb, f"방식 겨루기 {t['asof']}") else "실패")
    for r in t["rows"]:
        wide = "" if r["lo"] is None else f"({r['lo']:+.2%}~{r['hi']:+.2%})"
        print(f"  {r['code']} {r['name']}: {r['days']}일(같은 종목 {r['same']}일)" + (f", 한 건 평균 {r['a']:+.2%} 대 {r['b']:+.2%}, 하루 차이 {r['diff']:+.2%}{wide}, 우연일 확률 {r['p']:.2f}→{r['q']:.2f}" if r["days"] else "") + f", {r['now']}(판정 {r['judge']})")
    return t


def view(asof: str) -> dict:
    """성적 탭의 '시험 중인 방식' 칸에 넣을 것. 밤마다 적어 둔 것을 받아 이름과 설명을 붙임. 받지 못하거나 열흘 넘게 새로 세지 못했으면 빈 값: 칸을 숨깁니다."""
    from .shadow import pull
    f = data.CACHE / "reads" / "versus.json"
    try:
        if not pull("shadow/versus.json", f):
            return {}
        t = json.loads(f.read_text(encoding="utf-8"))
        if (date.fromisoformat(asof) - date.fromisoformat(t["asof"])).days > 10:
            return {}
        rows = [{k: r[k] for k in ("kind", "days", "same", "a", "b", "diff", "lo", "hi", "now", "judge")}
                | dict(c=names.code(r["k"]), n=names.name(r["k"]), sp=names.spell(r["k"]), one=names.DOES[r["k"]], why=names.ALL[r["k"]][2], foe=names.name(r["foe"]) if r["foe"] else "쉬기", fc=names.code(r["foe"]) if r["foe"] else "")
                for r in t["rows"] if r.get("k") in names.DOES]
        return dict(asof=t["asof"], rows=rows) if rows else {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:          # requests의 오류도 OSError
        print("  시험 중인 방식을 받지 못했습니다:", type(e).__name__)
        return {}


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
