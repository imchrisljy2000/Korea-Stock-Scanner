"""네이버 검색어 트렌드(연구용): 종목 이름이 날마다 얼마나 검색됐는지. 앱의 투심 칸은 scanner/mood.py가 ask만 빌려 씁니다.

- 한 번에 다섯 묶음을 묻습니다. 값은 그 요청에서 가장 많이 검색된 날을 100으로 둔 비율이라, 종목끼리가 아니라 '자기 평소보다 몇 배'로만 씁니다.
- 묶음 두 가지: n = 이름만, s = 이름에 '주가'·'주식'을 붙인 것. 이름이 흔한 낱말인 종목(대상, 리드 등)은 n이 흐려지므로 s를 함께 봅니다.
- 이름이 바뀐 회사와 상장폐지된 회사도 그때 이름으로 받습니다(assets/naver_names.csv.gz: 종목, 이름, 그 이름을 쓴 첫날과 끝날).
- 무료 한도는 월 5만 건이고 넘으면 저절로 막힙니다. 모두 받는 데 1,500건쯤 듭니다. 받은 값은 다시 나눠 주지 않도록 잠가서(.box) xdata 브랜치에 둡니다.

- mood: 시장 전체의 마음(공포·탐욕·관심·해외·경기·거시·정책·사회 낱말), 테마 이름과 'OO 관련주', 그리고 견줄 가짜(주식과 상관없는 낱말 100개). 낱말은 assets/naver_mood.json
- who: 종목 이름을 성별·나이대·PC로 나눠 받은 것(누가 찾는지). 마찬가지로 '자기 평소보다'로만 씁니다.

  python -m scanner.naver probe
  python -m scanner.naver hist <xdata 폴더>
  python -m scanner.naver mood <xdata 폴더>
  python -m scanner.naver who <xdata 폴더> f,a2,pc
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .flows import KST, push

URL = "https://naverapihub.apigw.ntruss.com/search-trend/v1/search"
FIRST = "2016-01-01"
NAMES = Path(__file__).resolve().parent / "assets" / "naver_names.csv.gz"
WORDS = Path(__file__).resolve().parent / "assets" / "naver_mood.json"
SEG = dict(f=dict(gender="f"), m=dict(gender="m"), a2=dict(ages=["3", "4"]), a3=dict(ages=["5", "6"]), a4=dict(ages=["7", "8"]), a5=dict(ages=["9", "10"]), a6=dict(ages=["11"]),
           pc=dict(device="pc"), mo=dict(device="mo"))      # 여성, 남성, 19~29살, 30대, 40대, 50대, 60살부터, PC, 휴대폰
KINDS = {"n": lambda x: [x], "s": lambda x: [f"{x} 주가", f"{x}주가", f"{x} 주식", f"{x}주식"]}


class Stop(Exception):
    pass


def ask(groups: list[tuple[str, list[str]]], a: str, z: str, tries: int = 9, wait: int = 60, **more) -> list[dict]:
    """[(이름표, 낱말들)] 다섯까지 → [{날짜: 비율}]. more: 성별·나이·기기. 키나 한도 문제이거나 tries번 안에 답이 없으면 Stop."""
    head = {"X-NCP-APIGW-API-KEY-ID": os.getenv("NAVER_CLIENT_ID", "").strip(), "X-NCP-APIGW-API-KEY": os.getenv("NAVER_CLIENT_SECRET", "").strip()}
    body = dict(startDate=a, endDate=z, timeUnit="date", keywordGroups=[dict(groupName=k, keywords=w) for k, w in groups], **more)
    why = ""
    for k in range(tries):                                   # 한꺼번에 여럿이 물으면 서버가 느려지거나 500을 냄 → 점점 길게 쉬며 기다림
        try:
            r = requests.post(URL, headers=head, json=body, timeout=(10, wait))
        except requests.RequestException as e:
            why = type(e).__name__
            time.sleep(min(60, 2 ** (k + 1)))
            continue
        if r.ok:
            got = {x["title"]: {d["period"]: d["ratio"] for d in x.get("data", [])} for x in r.json().get("results", [])}
            return [got.get(k_, {}) for k_, _ in groups]
        why = f"{r.status_code} {r.text[:160]}"
        if r.status_code in (401, 403):
            raise Stop("키가 맞지 않거나 검색어 트렌드를 고르지 않았습니다: " + why)
        if r.status_code == 429 and any(x in r.text for x in ("quota", "Quota", "한도")):
            raise Stop("한 달 한도를 다 썼습니다: " + why)
        time.sleep(min(60, 1.5 ** (k + 1)))
    raise Stop("응답이 없습니다: " + why)


def probe() -> None:
    z = datetime.now(KST) - timedelta(1)
    for f in KINDS.values():
        L = ask([(x, f(x)) for x in ("삼성전자", "SK하이닉스", "한전기술", "ISC", "웹케시")], (z - timedelta(29)).strftime("%Y-%m-%d"), z.strftime("%Y-%m-%d"))
        print("됩니다. 30일 가운데 값이 있는 날:", [len(x) for x in L], "마지막 날:", [max(x, default="-") for x in L], flush=True)
    for k, more in SEG.items():
        L = ask([(x, KINDS["s"](x)) for x in ("삼성전자", "SK하이닉스", "한전기술", "ISC", "웹케시")], (z - timedelta(29)).strftime("%Y-%m-%d"), z.strftime("%Y-%m-%d"), **more)
        print("  나눠 받기", k, [len(x) for x in L], flush=True)


def table(words: list[list[str]], z: str, tell: str = "", k: int = 5, **more) -> tuple[np.ndarray, list[str]]:
    """낱말 묶음들 → (날짜 × 묶음) 비율. 검색이 없던 날은 0."""
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(FIRST, z)]
    at = {d: q for q, d in enumerate(days)}
    V, t0 = np.zeros((len(days), len(words)), np.float32), time.time()
    jobs = [range(q, min(q + k, len(words))) for q in range(0, len(words), k)]

    def one(ix):
        for q, x in zip(ix, ask([(f"g{q}", words[q]) for q in ix], FIRST, z, **more)):
            for d, v in x.items():
                V[at[d], q] = float(f"{v:.4g}")
    with ThreadPoolExecutor(4) as ex:
        for q, _ in enumerate(ex.map(one, jobs), 1):
            if q % 100 == 0 or q == len(jobs):
                print(f"  {tell} {q}/{len(jobs)} {int(time.time() - t0)}초", flush=True)
    return V, days


def save(fb: Path, name: str, note: str, **D) -> None:
    from .extra import seal
    b = io.BytesIO()
    np.savez_compressed(b, **D)
    (fb / "naver").mkdir(exist_ok=True)
    (fb / "naver" / f"{name}.box").write_bytes(seal(b.getvalue()))
    print(name, f"{len(b.getvalue()) // 1024}KB 올림", push(fb, f"{note}(연구용, 잠금)", "xdata"), flush=True)


def day2() -> str:
    return (datetime.now(KST) - timedelta(2)).strftime("%Y-%m-%d")


def mood(fb: Path) -> None:
    J, z, D = json.loads(WORDS.read_text("utf-8")), day2(), {}
    for g, W in J.items():
        for k in (SEG if g == "split" else [""]):
            V, days = table(list(W.values()), z, f"{g} {k}", **SEG.get(k, {}))
            D[g + ("_" + k if k else "")] = V
            print(g, k, V.shape, "값이 있는 날의 몫", round(float((V > 0).mean()), 3), flush=True)
    save(fb, "mood", "시장 투심·테마 검색량", days=np.array(days), names=np.array(json.dumps({g: list(W) for g, W in J.items()}, ensure_ascii=False)), **D)


def who(fb: Path, segs: str) -> None:
    N, z = pd.read_csv(NAMES, dtype=str), day2()
    for k in segs.split(","):
        if (fb / "naver" / f"who_{k}.box").exists():
            continue
        V, days = table([KINDS["s"](x) for x in N.n], z, k, **SEG[k])
        print(k, "값이 있는 날의 몫", round(float((V > 0).mean()), 3), flush=True)
        save(fb, f"who_{k}", f"누가 찾는지 {k}", V=V.astype(np.float16), days=np.array(days))


def hist(fb: Path) -> None:
    names, z = pd.read_csv(NAMES, dtype=str), day2()
    for kind, f in KINDS.items():
        if (fb / "naver" / f"hist_{kind}.box").exists():
            continue
        V, days = table([f(x) for x in names.n], z, kind)
        print(kind, V.shape, "하루라도 검색된 이름", int((V > 0).any(0).sum()), "값이 있는 날의 몫", round(float((V > 0).mean()), 3), flush=True)
        save(fb, f"hist_{kind}", f"검색량 {kind}", V=V, days=np.array(days), c=names.c.to_numpy(str), n=names.n.to_numpy(str), a=names.a.to_numpy(str), z=names.z.to_numpy(str))


if __name__ == "__main__":
    try:
        probe() if sys.argv[1] == "probe" else dict(hist=hist, mood=mood, who=who)[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
    except Stop as e:
        raise SystemExit(str(e))
