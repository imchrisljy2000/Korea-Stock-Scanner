"""과거 공시 원문 모으기(연구용): 공급계약·잠정실적·손익변동 공시의 표를 그대로 보관합니다.

DART 하루 한도를 앱과 나눠 쓰므로 하루 CAP건까지만 받고, 다음 날 이어서 받습니다. 주소에 키가 있어 오류 내용은 출력하지 않습니다.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from .filing import rows
from .flows import KST, push

CAP, CHUNK = 10000, 500


def fetch(key: str, no: str):
    """→ 표 줄 목록, None(원문 없음), 'limit'(하루 한도), 'fail'(다시 시도할 것)"""
    try:
        r = requests.get("https://opendart.fss.or.kr/api/document.xml", params=dict(crtfc_key=key, rcept_no=no), timeout=40)
    except requests.RequestException:
        return "fail"
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        return [[c[:120] for c in x[:12]] for x in rows(z.read(z.infolist()[0]))[:60]]
    except zipfile.BadZipFile:
        return "limit" if b"<status>020" in r.content else None if b"<status>01" in r.content else "fail"
    except (IndexError, ValueError):
        return None


def have(root: Path) -> set[str]:
    out = set()
    for f in root.glob("*.jsonl.gz"):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            out |= {json.loads(x)["no"] for x in h}
    return out


def run(fb: Path, cap: int = CAP) -> None:
    key = os.getenv("DART_API_KEY")
    if not key:
        raise SystemExit("DART 키가 없습니다.")
    a = pd.read_csv(Path(__file__).resolve().parent / "assets" / "filing_nos.csv.gz", header=None, names=["no", "k"], dtype=str)
    root = fb / "filing"
    root.mkdir(parents=True, exist_ok=True)
    got = have(root)
    todo = a[~a.no.isin(got)]
    print(f"공시 원문: 남은 {len(todo)} / {len(a)}", flush=True)
    todo, t0 = todo.head(cap), time.time()
    for q in range(0, len(todo), CHUNK):
        part = todo.iloc[q:q + CHUNK]
        with ThreadPoolExecutor(6) as ex:
            res = list(ex.map(lambda n: fetch(key, n), part.no))
        ok = [(n, k, x) for n, k, x in zip(part.no, part.k, res) if not isinstance(x, str)]
        if ok:
            with gzip.open(root / f"{datetime.now(KST):%Y%m%d%H%M%S}_{q:05d}.jsonl.gz", "wt", encoding="utf-8") as h:
                for n, k, x in ok:
                    h.write(json.dumps(dict(no=n, k=k, r=x), ensure_ascii=False) + "\n")
        up = push(fb, f"공시 원문 {len(ok)}건")
        print(f"  {q + len(part)}건째: 받음 {sum(1 for x in ok if x[2])}, 원문 없음 {sum(1 for x in ok if x[2] is None)}, 실패 {len(part) - len(ok)}, {int(time.time() - t0)}초, 올림 {'됨' if up else '실패'}", flush=True)
        if "limit" in res or not ok:
            print("  하루 한도이거나 서버 문제라 오늘은 멈춥니다.", flush=True)
            break


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else CAP)
