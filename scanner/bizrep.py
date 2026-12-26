"""사업보고서의 '사업의 내용'에 나온 낱말 모으기(연구용, 앱 화면과 추천에는 쓰지 않음).

- 까닭: 하는 일이 닮은 회사를 업종 이름이나 주가가 아니라 글로 묶어, 한 회사의 호재가 닮은 회사로 며칠 늦게 번지는지 시험하려는 것.
- 사업보고서는 해마다 3월쯤 나옵니다. 접수일을 함께 적어, 시험할 때는 그날 뒤로만 씁니다. 상장폐지된 회사의 것도 받습니다.
- 낱말(명사)과 횟수만 남기고 문장은 남기지 않습니다.
- DART 하루 한도를 앱·임원 보고(insider.py)와 나눠 쓰므로 정해 준 건수까지만 받고 다음 날 이어서 받습니다.
- 원문이 한 건에 400KB쯤이고, 많이 받으면 전자공시가 연결마다 초당 15KB로 늦춥니다(2026-12-26). 하는 일은 천천히 바뀌므로 세 해 간격의 것(FIRST_Y)부터 받습니다.
결과는 biz 브랜치에: list.csv.gz(접수번호·날짜·종목·사업연도), 숫자.jsonl.gz(낱말과 횟수).
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from .firms import sections, text
from .flows import KST, push
from .insider import API, busy, have, listing

FIRST, LAST = "2017-01-01", "2026-12-24"
CHUNK, LONG, TOP = 100, 40_000, 600
FIRST_Y = ("2025", "2022", "2019", "2016")                    # 사업연도. 나머지는 그 뒤에
HOURS = 3.5


def choose(a: pd.DataFrame) -> pd.DataFrame:
    """회사와 사업연도마다 처음 낸 사업보고서 하나. 고쳐 낸 것(정정)은 처음 것이 없을 때만."""
    y = a.t.str.extract(r"사업보고서\s*\((\d{4})\.(\d{2})\)")
    a = a.assign(y=y[0] + y[1], fix=a.t.str.contains("정정|첨부추가")).dropna(subset=["y"])
    return a.sort_values(["fix", "no"]).drop_duplicates(["c", "y"]).sort_values("no")[["no", "d", "c", "y"]]


def fetch(key: str, no: str):
    """→ '사업의 내용' 글, None(원문이나 그 장이 없음), 'limit'(하루 한도), 'fail'(다시 시도할 것)"""
    try:
        x = requests.get(API + "document.xml", params=dict(crtfc_key=key, rcept_no=no), timeout=(10, 40))
    except requests.RequestException:
        return "fail"
    try:
        z = zipfile.ZipFile(io.BytesIO(x.content))
    except zipfile.BadZipFile:
        return "limit" if b"<status>020" in x.content else None if b"<status>01" in x.content else "fail"
    name = next((n for n in z.namelist() if n.split(".")[0] == no), None) or max(z.namelist(), key=lambda n: z.getinfo(n).file_size)
    raw = z.read(name)
    try:
        doc = raw.decode("utf-8")
    except UnicodeDecodeError:
        doc = raw.decode("cp949", "replace")
    return " ".join(f"{a} {text(b)}" for a, b in sections(doc))[:LONG] or None


def words(texts: list[str], split) -> list[dict[str, int]]:
    """글마다 두 글자 넘는 명사와 영어 낱말의 횟수(많은 것부터 TOP개). 표가 많아 마침표 없이 긴 글은 통째로 나누면 여덟 배쯤 느려 300자씩 끊습니다."""
    cut = [(q, x) for q, t in enumerate(texts) for x in re.findall(r".{1,300}(?:\s|$)|.{300}", t)]
    n = [Counter() for _ in texts]
    for (q, _), tokens in zip(cut, split([x for _, x in cut])):
        n[q].update(t.form.lower() for t in tokens if t.tag in ("NNG", "NNP", "SL") and len(t.form) > 1)
    return [dict(c.most_common(TOP)) for c in n]


def run(fb: Path, cap: int) -> int:
    """→ 쓴 건수"""
    key = os.getenv("DART_API_KEY")
    if not key or cap < 1:
        print("사업보고서: 오늘은 받지 않습니다.")
        return 0
    from kiwipiepy import Kiwi
    fb.mkdir(parents=True, exist_ok=True)
    book, used = fb / "list.csv.gz", 0
    if not book.exists():
        a = choose(listing(key, FIRST, LAST, "A001", "YKE"))
        a.to_csv(book, index=False)
        used = 700
        print("목록", len(a), a.groupby(a.y.str[:4]).size().to_dict(), "올림", push(fb, "사업보고서 목록(연구용)", "biz"), flush=True)
    a = pd.read_csv(book, dtype=str).iloc[::-1]             # 최근 것부터
    a = a.assign(k=a.y.str[:4].map({y: q for q, y in enumerate(FIRST_Y)}).fillna(9)).sort_values("k", kind="stable")
    todo = a[~a.no.isin(have(fb))]
    print(f"사업보고서: 남은 {len(todo)} / {len(a)}", flush=True)
    todo, t0, kiwi = todo.head(max(0, cap - used)), time.time(), Kiwi(num_workers=os.cpu_count() or 2)
    for q in range(0, len(todo), CHUNK):
        if busy() or time.time() - t0 > HOURS * 3600:
            print("  앱이 공시를 찾는 때이거나 시간이 다 돼 오늘은 멈춥니다.", flush=True)
            break
        part = todo.iloc[q:q + CHUNK]
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda n: fetch(key, n), part.no))
        used, t1 = used + len(part), time.time()
        print(f"  {q + len(part)}건째까지 받음 {int(t1 - t0)}초, 글 {sum(len(x) for x in res if x and x not in ('limit', 'fail')) // 1000}천 자", flush=True)
        ok = [(r, x) for r, x in zip(part.itertuples(), res) if x not in ("limit", "fail")]
        W = words([x or "" for _, x in ok], kiwi.tokenize)
        if ok:
            with gzip.open(fb / f"{datetime.now(KST):%Y%m%d%H%M%S}_{q:05d}.jsonl.gz", "wt", encoding="utf-8") as h:
                for (r, x), w in zip(ok, W):
                    h.write(json.dumps(dict(no=r.no, d=r.d, c=r.c, y=r.y, n=len(x or ""), w=w), ensure_ascii=False, separators=(",", ":")) + "\n")
        up = push(fb, f"사업보고서 낱말 {len(ok)}건(연구용)", "biz")
        some = sorted(len(w) for w in W if w)
        print(f"  {q + len(part)}건째 {part.y.iloc[0]}~{part.y.iloc[-1]}: 받음 {len(ok)}, 글 없음 {sum(x is None for _, x in ok)}, 낱말 가운데 {some[len(some) // 2] if some else 0}개, 실패 {len(part) - len(ok)}, "
              f"{int(time.time() - t0)}초, 올림 {'됨' if up else '실패'}", flush=True)
        if "limit" in res or not some:
            print("  하루 한도이거나 읽기 문제라 오늘은 멈춥니다.", flush=True)
            break
    return used


def probe(fb: Path) -> None:
    """원문을 몇 건 받아 크기와 걸린 시간만 봄."""
    key, a = os.environ["DART_API_KEY"], pd.read_csv(fb / "list.csv.gz", dtype=str)

    def one(no):
        t, n = time.time(), 0
        try:
            with requests.get(API + "document.xml", params=dict(crtfc_key=key, rcept_no=no), timeout=(10, 30), stream=True) as r:
                first = time.time() - t
                for b in r.iter_content(1 << 16):
                    n += len(b)
                    if time.time() - t > 60:
                        return no, n // 1024, round(first, 1), "60초 넘음"
            return no, n // 1024, round(first, 1), round(time.time() - t, 1)
        except requests.RequestException as e:
            return no, n // 1024, "-", type(e).__name__
    for name, part, k in (("최근 하나씩", a.no.iloc[-4:], 1), ("3월 하나씩", a.no.iloc[-2000:-1996], 1), ("3월 여섯씩", a.no.iloc[-1900:-1888], 6)):
        t = time.time()
        with ThreadPoolExecutor(k) as ex:
            print(name, list(ex.map(one, part)), round(time.time() - t, 1), "초", flush=True)


if __name__ == "__main__":
    probe(Path(sys.argv[1])) if sys.argv[2] == "probe" else run(Path(sys.argv[1]), int(sys.argv[2]))
