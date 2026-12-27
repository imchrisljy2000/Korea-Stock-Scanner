"""회사마다 최근 3년 동안 낸 공시를 세어 '공시 기록 주의'를 붙입니다. 추천 순서와 거르기에는 쓰지 않습니다.

- 열두 가지(ITEMS)를 상한까지 세어 같은 무게로 더하고, 시가총액 아래 3분의 1(보통주, 스팩·리츠 뺌) 가운데 점수 위 10%에만 붙입니다. 고친 공시([기재정정] 등)는 세지 않습니다.
- 잰 결과(2014~2026년 전 종목, 하루 677곳 가운데 68곳): 다음 날 시가부터 20거래일 뒤에 20% 넘게 떨어져 있던 몫이 11.6%, 나머지 작은 회사는 4.0%. 13해 모두 더 높고,
  비슷하게 출렁이는 회사끼리 견줘도 11.6% 대 6.8%. 평균 수익은 낮지 않으므로 화면에는 '크게 떨어진 일이 더 잦다'고만 적습니다(2026-12-27).
- 추천에서 빼 보아도 나아지지 않아 추천에는 넣지 않았습니다. 큰 회사는 자회사 보증이나 풍문 해명이 많아 같은 점수로 견주면 억울하므로 붙이지 않습니다.
- 세어 둔 표는 flows 가지의 shadow/notice.csv.gz. 밤마다 scanner/shadow.py가 새 공시를 더합니다.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from .data import CACHE

FILE = CACHE / "marks" / "trust.json"
NAME = "notice.csv.gz"
YEARS = 3
NOT = r"스팩\d*호?$|스팩$|리츠$|기업인수목적"
ITEMS = [       # (찾을 말, 뺄 말, 상한). 순서는 화면(index.html의 CAUN)과 같아야 함. 끝의 12번은 '불성실공시 지정 예고'로, 점수에서는 0번과 합침
    (r"불성실공시", r"미지정", 2),
    (r"공급계약해지|거래중단|영업정지|계약해지|공급계약체결.*해지", r"신탁|지정자문인|담보", 2),
    (r"대표이사.*변경", None, 3),
    (r"최대주주변경|경영권변경", r"담보", 3),
    (r"횡령|배임|벌금", r"해소|무혐의", 1),
    (r"소송등의제기|경영권분쟁소송|소송등의신청", None, 3),
    (r"유상증자결정|전환사채권?발행결정|신주인수권부사채권?발행결정|교환사채권?발행결정|유무상증자결정", r"철회", 5),
    (r"가액의조정|가액ㆍ?.*의조정", None, 5),
    (r"거래정지|관리종목|상장폐지|상장적격성|의견부적정|의견거절|회생절차|부도|미지급발생|연체사실|해산사유", r"해제|무상증자|병합|분할|전자등록|합병|주식배당|주식교환|이전상장|변경상장", 3),
    (r"조회공시요구|풍문또는보도", None, 3),
    (r"최대주주변경을수반하는주식담보제공계약체결", None, 2),
    (r"금전대여|채무보증결정|담보제공결정|선급금|채무인수", None, 3),
]
SOON = len(ITEMS)
FIRST = (0, 4, 8, 6, 7, 3, 1, 10, 5, 2, 11, 9)             # 똑같이 상한을 채웠으면 이 차례로 보여 줌


def events(f: pd.DataFrame) -> pd.DataFrame:
    """공시 목록(d 날짜, c 종목, t 제목, no 접수번호) → 열두 가지에 드는 것만 (d, c, k 항목, no)."""
    f = f[~f.t.str.contains(r"정정|첨부추가")]
    u = f.t.str.replace(r"\[.*?\]", "", regex=True).str.replace(r"[\sㆍ·,]", "", regex=True)
    out = []
    for k, (yes, no, _) in enumerate(ITEMS):
        g = u.str.contains(yes)
        if no:
            g &= ~u.str.contains(no)
        out.append(f.loc[g, ["d", "c", "no"]].assign(k=k))
    E = pd.concat(out, ignore_index=True)
    soon = set(f.no[u.str.contains(r"지정예고")])
    E.loc[(E.k == 0) & E.no.isin(soon), "k"] = SOON
    return E[["d", "c", "k", "no"]].astype(str)


def since(day: str) -> str:
    """그날에서 3년 앞(YYYYMMDD). day: YYYY-MM-DD"""
    d = date.fromisoformat(day)
    return (d.replace(day=28) if (d.month, d.day) == (2, 29) else d).replace(year=d.year - YEARS).strftime("%Y%m%d")


def join(old: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """세어 둔 표 + 새 공시 목록. 같은 공시는 한 번만."""
    return pd.concat([old, events(f)], ignore_index=True).drop_duplicates(["no", "k"])


def keep(root: Path, f: pd.DataFrame, day: str) -> int:
    """밤마다: 표에 새 공시를 더하고 3년이 지난 것은 지웁니다."""
    p = root / NAME
    E = join(pd.read_csv(p, dtype=str), f)
    E = E[E.d >= since(day)].sort_values(["d", "no", "k"])
    E.to_csv(p, index=False, compression=dict(method="gzip", mtime=0))
    return len(E)


def mark(stocks: list, E: pd.DataFrame, day: str, live: set | None = None) -> dict:
    """앱의 종목 표(0 코드, 1 이름, 10 시총) → {코드: [[항목, 횟수], …]}, 점수에 크게 보탠 것부터.

    live: 그날 거래가 있던 종목. 순위는 이들끼리만 매기고(잴 때와 같게), 거래정지 종목은 같은 점수를 넘으면 붙입니다(화면에서는 급락 통계를 빼고 기록만 보여 줌)."""
    s = pd.DataFrame([(x[0], str(x[1]), x[10] or 0) for x in stocks], columns=["c", "n", "cap"]).set_index("c")
    s = s[s.index.str.endswith("0") & ~s.n.str.contains(NOT) & (s.cap > 0)]
    on = s.index.isin(live) if live else s.cap > 0
    s = s[s.cap <= s.cap[on].quantile(1 / 3)]
    x = E[(E.d > since(day)) & (E.d <= day.replace("-", "")) & E.c.isin(s.index)]
    T = x.groupby(["c", x.k.astype(int)]).size().unstack(fill_value=0).reindex(index=s.index, columns=range(SOON + 1), fill_value=0).fillna(0).astype(int)
    U = pd.DataFrame({k: T[k] + (T[SOON] if k == 0 else 0) for k in range(SOON)})
    part = pd.DataFrame({k: U[k].clip(upper=cap) / cap for k, (_, _, cap) in enumerate(ITEMS)})
    score = part.sum(axis=1).round(6)
    rank = (score[score.index.isin(live)] if live else score).rank(pct=True)
    if not (rank > .9).any():
        return {}
    low = score[rank.index[rank > .9]].min()
    out = {}
    for c in score.index[(score >= low) & (score > 0)]:
        n = sorted((k for k in range(SOON) if U.at[c, k]), key=lambda k: (-part.at[c, k], FIRST.index(k)))
        sure = int(T.at[c, 0])                               # 불성실공시는 지정된 적이 있으면 지정 횟수만, 예고뿐이면 예고 횟수
        out[c] = [[0, sure] if k == 0 and sure else [k or SOON, int(U.at[c, k])] for k in n]
    return out


def today(result: dict, filed: pd.DataFrame, live: set | None = None) -> dict | None:
    """그날의 표시를 만들어 적어 둡니다(장중 계산은 이것을 그대로 씀)."""
    from .shadow import pull
    to = CACHE / "shadow" / NAME
    if not pull(f"shadow/{NAME}", to):
        raise RuntimeError(f"{NAME} 없음")
    v = dict(day=result["asof"], rows=mark(result["stocks"], join(pd.read_csv(to, dtype=str), filed), result["asof"], live))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    return v


def read(day: str, days: int = 10) -> dict | None:
    """적어 둔 표시. 열흘 넘게 새로 만들지 못했으면 없는 것으로."""
    try:
        v = json.loads(FILE.read_text(encoding="utf-8"))
        return v if (date.fromisoformat(day) - date.fromisoformat(v["day"])).days <= days else None
    except (OSError, ValueError, KeyError):
        return None
