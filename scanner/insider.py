"""임원·주요주주가 자기 회사 주식을 사고판 기록 모으기(연구용, 앱 화면과 추천에는 아직 쓰지 않음).

- 자료: 전자공시의 '임원ㆍ주요주주 특정증권등 소유상황보고서'. 공개 조회(API)는 최근 2년만 주므로 옛것은 원문의 '세부변동내역' 표에서 읽습니다.
- 까닭: 임원이 장에서 산 뒤 20거래일 동안 닮은 종목보다 더 올랐는데(2025-04~2026-12), 2026년에만 뚜렷해 기간이 더 필요합니다.
- 보고한 사람의 이름·생년월일·주소는 읽지도 남기지도 않습니다. 등기 여부, 대표·회장인지, 주요주주인지만 남깁니다.
- DART 하루 한도(2만 건)를 앱과 나눠 쓰므로 하루 room()건까지만 받고 다음 날 이어서 받습니다. 다 받으면 스스로 바로 끝납니다. 주소에 키가 있어 오류 내용은 적지 않습니다.
- 지금 상장된 회사만 보면 임원이 산 뒤 망한 회사가 빠져 결과가 좋게 보이므로, 상장폐지된 회사의 보고(list_e)도 받습니다(2026-12-26).
결과는 flows 브랜치의 insider/ 에: list.csv.gz와 list_e.csv.gz(접수번호·날짜·종목), 숫자.jsonl.gz(읽은 내용).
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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from . import config
from .filing import rows
from .flows import KST, push

CHUNK = 500
FIRST, LAST = "2018-01-01", "2026-12-24"
OLD = ("20180101", "20241231")                               # 먼저 받을 때: API가 주지 않는 옛 기록(최근 것부터 거꾸로)
API = "https://opendart.fss.or.kr/api/"


def room(now: datetime | None = None) -> int:
    """연구에 쓸 하루 건수. 앱이 공시를 거의 찾지 않는 쉬는 날에는 조금 더."""
    now = now or datetime.now(KST)
    return 16500 if now.weekday() > 4 or now.strftime("%Y-%m-%d") in config.HOLIDAYS else 15000


def busy(now: datetime | None = None) -> bool:
    """평일 6시부터 장이 끝날 때까지는 앱이 공시를 찾으므로 비켜 줍니다. 같은 키로 함께 받으면 전자공시가 느려짐(2026-12-26)."""
    now = now or datetime.now(KST)
    return room(now) == 15000 and "0600" <= now.strftime("%H%M") < "2200"


def _num(s: str) -> float | None:
    t = re.sub(r"[,\s주원]", "", s or "")
    t = "-" + t.strip("()△▲") if re.match(r"^[(△▲]", t) else t
    try:
        return float(t)
    except ValueError:
        return None


def read(R: list[list[str]]) -> dict:
    """표 줄들 → dict(reg 등기 여부, top 대표·회장, main 주요주주, r=[[까닭, 날짜, 종류, 늘고 준 수, 바뀐 뒤 수, 단가]...])."""
    out, r = dict(reg="", top=0, main=""), []
    for c in R:
        for k, v in enumerate(c[:-1]):
            key = re.sub(r"\s", "", v)
            if key.startswith("임원(등기"):
                out["reg"] = c[k + 1][:8]
            elif key == "직위명":
                out["top"] = int(bool(re.search(r"대표|회장|사장", c[k + 1])) and "부사장" not in c[k + 1] and "부회장" not in c[k + 1])
            elif key == "주요주주":
                out["main"] = c[k + 1][:10]
        d = re.findall(r"\d+", c[1]) if len(c) > 5 else []
        if len(d) >= 3 and re.search(r"\(\s*[+\-±]\s*\)", c[0]):
            r.append([re.sub(r"\s", "", c[0])[:20], f"{int(d[0]):04d}{int(d[1]):02d}{int(d[2]):02d}", c[2][:8], _num(c[4]), _num(c[5]), _num(c[6]) if len(c) > 6 else None])
    return out | dict(r=r)


def fetch(key: str, no: str):
    """→ read()의 결과, None(원문 없음), 'limit'(하루 한도), 'fail'(다시 시도할 것)"""
    try:
        x = requests.get(API + "document.xml", params=dict(crtfc_key=key, rcept_no=no), timeout=40)
    except requests.RequestException:
        return "fail"
    try:
        z = zipfile.ZipFile(io.BytesIO(x.content))
        return read(rows(z.read(z.infolist()[0])))
    except zipfile.BadZipFile:
        return "limit" if b"<status>020" in x.content else None if b"<status>01" in x.content else "fail"
    except (IndexError, ValueError):
        return None


def listing(key: str, a: str = FIRST, z: str = LAST, ty: str = "D002", cls: str = "YK") -> pd.DataFrame:
    """보고서 접수번호 목록. 회사를 정하지 않으면 한 번에 석 달까지만 되므로 나눠 받습니다. cls: Y 코스피, K 코스닥, E 지금은 상장되지 않은 회사."""
    def ask(q, page):
        for k in range(5):
            try:
                r = requests.get(API + "list.json", timeout=40, params=dict(crtfc_key=key, bgn_de=q[0], end_de=q[1], pblntf_detail_ty=ty, page_no=page, page_count=100)).json()
            except (requests.RequestException, ValueError):
                time.sleep(3 * (k + 1))
                continue
            if r.get("status") not in ("000", "013"):
                raise SystemExit(f"공시 목록 {r.get('status')}")
            time.sleep(.2)
            return r
        raise SystemExit("공시 목록을 받지 못했습니다")
    ends = pd.date_range(a, pd.Timestamp(z) + pd.offsets.QuarterEnd(0), freq="QE")
    jobs = [(e.to_period("Q").start_time.strftime("%Y%m%d"), min(e, pd.Timestamp(z)).strftime("%Y%m%d")) for e in ends]
    got = []
    with ThreadPoolExecutor(4) as ex:
        first = list(ex.map(lambda q: ask(q, 1), jobs))
        rest = [(q, k) for q, r in zip(jobs, first) for k in range(2, int(r.get("total_page", 0) or 0) + 1)]
        print("석 달 묶음", len(jobs), "남은 쪽", len(rest), flush=True)
        for r in [*first, *ex.map(lambda t: ask(*t), rest)]:
            got += [(x["rcept_no"], x["rcept_dt"], x["stock_code"].strip(), " ".join(x["report_nm"].split())) for x in r.get("list", []) if (x.get("stock_code") or "").strip() and x.get("corp_cls") in list(cls)]
    return pd.DataFrame(got, columns=["no", "d", "c", "t"]).drop_duplicates("no").sort_values(["d", "no"])


def have(root: Path) -> set[str]:
    out = set()
    for f in root.glob("2*.jsonl.gz"):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            out |= {json.loads(x)["no"] for x in h}
    return out


def run(fb: Path, cap: int) -> int:
    """→ 쓴 건수"""
    key = os.getenv("DART_API_KEY")
    if not key:
        raise SystemExit("DART 키가 없습니다.")
    root = fb / "insider"
    root.mkdir(parents=True, exist_ok=True)
    used = 0
    for name, cls in (("list", "YK"), ("list_e", "E")):
        if not (root / f"{name}.csv.gz").exists():
            a = listing(key, cls=cls)[["no", "d", "c"]]
            a.to_csv(root / f"{name}.csv.gz", index=False)
            used += 1200
            print(name, len(a), a.groupby(a.d.str[:4]).size().to_dict(), "올림", push(fb, "임원 보고 목록(연구용)"), flush=True)
    a = pd.concat([pd.read_csv(root / f"{name}.csv.gz", dtype=str) for name in ("list", "list_e")]).sort_values(["d", "no"])
    old = a.d.between(*OLD)
    a = pd.concat([a[old].iloc[::-1], a[~old].iloc[::-1]])
    todo = a[~a.no.isin(have(root))]
    print(f"임원 보고 원문: 남은 {len(todo)} / {len(a)}", flush=True)
    todo, t0, empty = todo.head(max(0, cap - used)), time.time(), 0
    for q in range(0, len(todo), CHUNK):
        if busy():
            print("  앱이 공시를 찾는 때라 오늘은 멈춥니다.", flush=True)
            return room()
        part = todo.iloc[q:q + CHUNK]
        with ThreadPoolExecutor(6) as ex:
            res = list(ex.map(lambda n: fetch(key, n), part.no))
        used += len(part)
        ok = [(n, d, c, x) for n, d, c, x in zip(part.no, part.d, part.c, res) if not isinstance(x, str)]
        if ok:
            with gzip.open(root / f"{datetime.now(KST):%Y%m%d%H%M%S}_{q:05d}.jsonl.gz", "wt", encoding="utf-8") as h:
                for n, d, c, x in ok:
                    h.write(json.dumps(dict(no=n, d=d, c=c, **(x or dict(none=1))), ensure_ascii=False) + "\n")
        up = push(fb, f"임원 보고 {len(ok)}건(연구용)")
        lines = sum(len(x["r"]) for *_, x in ok if x)
        empty = empty + 1 if ok and not lines else 0
        print(f"  {q + len(part)}건째 {part.d.iloc[0]}~{part.d.iloc[-1]}: 받음 {len(ok)}, 원문 없음 {sum(x is None for *_, x in ok)}, 읽은 줄 {lines}, 장내매수 {sum(y[0].startswith('장내매수') for *_, x in ok if x for y in x['r'])}, "
              f"실패 {len(part) - len(ok)}, {int(time.time() - t0)}초, 올림 {'됨' if up else '실패'}", flush=True)
        if "limit" in res or not ok or empty > 1:
            print("  하루 한도이거나 서버·읽기 문제라 오늘은 멈춥니다.", flush=True)
            return room() if "limit" in res else used
    return used


def probe(nos: list[str] | None = None) -> None:
    """원문을 몇 건 읽어 표 모양만 확인(이름이 든 줄은 내보내지 않음)."""
    key = os.environ["DART_API_KEY"]
    for a, z in (("2018-05-02", "2018-05-02"), ("2021-08-10", "2021-08-10"), ("2024-11-05", "2024-11-05")):
        r = requests.get(API + "list.json", timeout=40, params=dict(crtfc_key=key, bgn_de=a.replace("-", ""), end_de=z.replace("-", ""), pblntf_detail_ty="D002", page_no=1, page_count=100)).json()
        L = [x for x in r.get("list", []) if x.get("stock_code") and x.get("corp_cls") in ("Y", "K")][:4]
        print("##", a, r.get("status"), "하루", r.get("total_count"), "건")
        for x in L:
            b = requests.get(API + "document.xml", params=dict(crtfc_key=key, rcept_no=x["rcept_no"]), timeout=40).content
            f = zipfile.ZipFile(io.BytesIO(b))
            R = rows(f.read(f.infolist()[0]))
            v = read(R)
            print("  ", len(b) // 1000, "KB, 표", len(R), "줄", {k: v[k] for k in ("reg", "top", "main")}, v["r"][:3])
            if not v["r"]:
                print("     모양:", [[re.sub(r"[가-힣]{2,4}$", "", c)[:10] for c in y[:3]] for y in R if "성명" not in "".join(y) and "생년" not in "".join(y)][-14:])


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe()
    else:                                                   # 남은 몫은 사업보고서(bizrep.py)가 씀
        all_ = room()
        left = all_ - run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else all_)
        if os.getenv("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as h:
                h.write(f"left={max(0, left)}\n")
