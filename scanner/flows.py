"""수급 자료 모으기: 종목별 외국인·기관·개인 순매수, 프로그램 순매수, 공매도.

한국투자증권 조회(GET) 주소만 씁니다. 모은 자료는 flows 브랜치에 하루 한 파일씩 쌓이고,
나중에 종목 고르기 연구(딥러닝 포함)와 숨은 실전 기록에 씁니다. 금액 단위는 한국투자증권이 주는 그대로(백만 원)입니다.
"""
from __future__ import annotations

import gzip
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import config
from .kis import QUOTE, Kis, KisError, num

KST = ZoneInfo("Asia/Seoul")
INV, PRG, SHORT = QUOTE + "investor-trade-by-stock-daily", QUOTE + "program-trade-by-stock-daily", QUOTE + "daily-short-sale"
# 줄인 이름: 투자자 금액 필드
IFIELDS = {"fr": "frgn_ntby_tr_pbmn", "org": "orgn_ntby_tr_pbmn", "ind": "prsn_ntby_tr_pbmn", "tr": "ivtr_ntby_tr_pbmn",
           "pe": "pe_fund_ntby_tr_pbmn", "pen": "fund_ntby_tr_pbmn", "corp": "etc_corp_ntby_tr_pbmn"}
COLS = ["d", "c", *IFIELDS, "prog", "ss", "ssr"]


def _rows(body: dict, *keys) -> list[dict]:
    for k in keys:
        v = body.get(k)
        if isinstance(v, list) and v:
            return v
    return []


def investor(kis: Kis, code: str, day: str) -> dict[str, dict]:
    """day(YYYYMMDD)까지 거슬러 받은 날짜별 투자자 순매수 금액."""
    b = kis.get(INV, dict(FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=code, FID_INPUT_DATE_1=day, FID_ORG_ADJ_PRC="", FID_ETC_CLS_CODE=""))
    out = {}
    for x in _rows(b, "output2", "output"):
        d = str(x.get("stck_bsop_date", "")).strip()
        if len(d) == 8 and str(x.get(IFIELDS["fr"], "")).strip() != "":
            out[d] = {k: num(x.get(f)) for k, f in IFIELDS.items()}
    return out


def program(kis: Kis, code: str, day: str) -> dict[str, float]:
    b = kis.get(PRG, dict(FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=code, FID_INPUT_DATE_1=day))
    return {str(x["stck_bsop_date"]): num(x.get("whol_smtn_ntby_tr_pbmn")) for x in _rows(b, "output", "output2", "output1") if x.get("stck_bsop_date")}


def short(kis: Kis, code: str, d1: str, d2: str) -> dict[str, tuple]:
    b = kis.get(SHORT, dict(FID_COND_MRKT_DIV_CODE="J", FID_INPUT_ISCD=code, FID_INPUT_DATE_1=d1, FID_INPUT_DATE_2=d2))
    return {str(x["stck_bsop_date"]): (num(x.get("ssts_tr_pbmn")), num(x.get("ssts_tr_pbmn_rlim"))) for x in _rows(b, "output2", "output") if x.get("stck_bsop_date")}


def one(kis: Kis, code: str, day: str, start: str) -> list[dict]:
    """한 종목: start~day 사이 날짜별 한 줄씩. 투자자 자료가 있는 날만 남깁니다."""
    inv, end = {}, day
    for _ in range(100):                                  # 날짜를 앞으로 당겨 가며 이어 받기
        got = investor(kis, code, end)
        new = {d: v for d, v in got.items() if d not in inv}
        inv.update(new)
        if not new or min(new) <= start:
            break
        end = (datetime.strptime(min(new), "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
    prg, end = {}, day
    for _ in range(100):
        got = program(kis, code, end)
        new = {d: v for d, v in got.items() if d not in prg}
        prg.update(new)
        if not new or min(new) <= start:
            break
        end = (datetime.strptime(min(new), "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
    ss, end = {}, day
    for _ in range(100):
        got = short(kis, code, start, end)
        new = {d: v for d, v in got.items() if d not in ss}
        ss.update(new)
        if not new or min(new) <= start:
            break
        end = (datetime.strptime(min(new), "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
    rows = []
    for d in sorted(x for x in inv if start <= x <= day):
        s = ss.get(d, (float("nan"), float("nan")))
        rows.append(dict(d=d, c=code, **inv[d], prog=prg.get(d, float("nan")), ss=s[0], ssr=s[1]))
    return rows


def universe(min_amount: float = 3e8) -> list[str]:
    """최근 상장 종목표에서 거래대금이 너무 적지 않은 보통주."""
    from . import data
    today = datetime.now(KST).date()
    for k in range(10):
        day = today - timedelta(days=k)
        if data._download(day) == "ok":
            df = pd.read_csv(data.CACHE / f"{day}.csv.gz", dtype={"Code": str})
            df = df[df.Code.str.fullmatch(r"\d{5}0") & (pd.to_numeric(df.Amount, errors="coerce") >= min_amount)]
            return sorted(df.Code)
    raise RuntimeError("종목표를 받지 못했습니다.")


def save(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLS)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        df.to_csv(f, index=False, float_format="%.6g")


def probe(kis: Kis) -> None:
    """주소마다 한 번에 며칠치가 오는지, 몇 년 전까지 되는지 확인(값은 일부만 출력)."""
    today = last_day(datetime.now(KST))
    for code in ("005930", "247540"):
        for day in (today, "20230315", "20180315"):
            try:
                a, p, s = investor(kis, code, day), program(kis, code, day), short(kis, code, "20170101", day)
                f = lambda z: f"{len(z)}일 {min(z) if z else '-'}~{max(z) if z else '-'}"
                print(f"{code} {day}: 투자자 {f(a)} | 프로그램 {f(p)} | 공매도 {f(s)}", flush=True)
                if a and day == today:
                    d = max(a)
                    print("  예시", d, {k: a[d][k] for k in ("fr", "org", "ind")}, "프로그램", p.get(d), "공매도", s.get(d), flush=True)
            except KisError as e:
                print(f"{code} {day}: 실패 {e}", flush=True)


def last_day(t: datetime) -> str:
    """조회할 마지막 날. 한투는 0시~15:40에 오늘 날짜 조회를 막으므로(OPSQ2001) 16시 전에는 어제까지만."""
    return (t if t.hour >= 16 else t - timedelta(days=1)).strftime("%Y%m%d")


def quiet(t: datetime) -> bool:
    """아침 알림·장중 시세·장 마감 작업이 한투를 쓰는 때(06:40~17:00, 장이 열리는 날)."""
    return t.weekday() < 5 and t.strftime("%Y-%m-%d") not in config.HOLIDAYS and "0640" <= t.strftime("%H%M") < "1700"


def coverage(hist: Path) -> dict[str, tuple[str, int]]:
    """종목별 (가장 오래된 날, 줄 수)."""
    parts = []
    for f in hist.glob("*.csv.gz"):
        try:
            parts.append(pd.read_csv(f, usecols=["c", "d"], dtype={"c": str, "d": str}))
        except Exception:
            pass
    if not parts:
        return {}
    g = pd.concat(parts).drop_duplicates().groupby("c").d.agg(["min", "size"])
    return {c: (r["min"], int(r["size"])) for c, r in g.iterrows()}


def done_codes(hist: Path) -> set[str]:
    return set(coverage(hist))


OLDEST = "20170101"


def older_todo(cov: dict, olddone: set) -> list[tuple[str, str]]:
    """처음 받을 때 5년(1,200일)에서 끊긴 종목: 그 앞 구간을 더 받아야 함."""
    out = []
    for c, (mn, k) in cov.items():
        if k >= 1150 and mn > "20170301" and c not in olddone:
            out.append((c, (datetime.strptime(mn, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")))
    return out


def push(fb: Path, msg: str, branch: str = "flows") -> bool:
    """자료 브랜치(기본 flows)에 올리기(주소에 든 토큰이 출력되지 않게 결과는 숨김).

    여러 작업이 같은 브랜치에 올립니다. 남이 먼저 올렸으면 그 위에 이번에 바꾼 파일만 다시 얹습니다.
    (2026-12-23: 합치기(rebase)가 서버에서 실패한 채 멈춰, 받은 자료가 올라가지 않던 문제를 고침)"""
    import subprocess
    g = lambda *a: subprocess.run(["git", "-C", str(fb), "-c", "user.name=github-actions[bot]", "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com", *a],
                                  capture_output=True, text=True)
    base = "refs/kos/base"                                   # 원격과 마지막으로 같았던 때
    if g("rev-parse", "-q", "--verify", base).returncode:
        g("update-ref", base, "HEAD")
    g("add", "-A")
    if g("diff", "--cached", "--quiet").returncode:
        g("commit", "-qm", msg)
    mine = [x for x in g("diff", "--name-only", "-z", "--no-renames", base, "HEAD").stdout.split("\0") if x]
    if not mine:
        return True
    for k in range(6):
        if g("push", "-q", "origin", f"HEAD:{branch}").returncode == 0:
            g("update-ref", base, "HEAD")
            return True
        time.sleep(2 * k)
        if g("fetch", "-q", "origin", branch).returncode:
            continue
        keep = {x: (fb / x).read_bytes() if (fb / x).exists() else None for x in mine}
        g("reset", "-q", "--hard", "FETCH_HEAD")
        g("update-ref", base, "HEAD")
        for x, v in keep.items():
            (fb / x).parent.mkdir(parents=True, exist_ok=True)
            (fb / x).write_bytes(v) if v is not None else (fb / x).unlink(missing_ok=True)
        g("add", "-A")
        if g("diff", "--cached", "--quiet").returncode == 0:
            return True
        g("commit", "-qm", msg)
    return False


def auto(kis: Kis, fb: Path, budget: float = 4.3 * 3600, chunk: int = 120) -> None:
    """과거치 이어 채우기: 아직 없는 종목만 조금씩 받아 바로바로 올림(중간에 멈춰도 다음 밤에 이어서)."""
    codes = (Path(__file__).resolve().parent / "assets" / "flow_codes.txt").read_text().split()
    hist = fb / "hist"
    hist.mkdir(parents=True, exist_ok=True)
    ef, of = hist / "empty.txt", hist / "old_done.txt"
    empty = set(ef.read_text().split()) if ef.exists() else set()
    olddone = set(of.read_text().split()) if of.exists() else set()
    cov = coverage(hist)
    todo = [(c, None) for c in codes if c not in cov and c not in empty] + older_todo(cov, olddone)
    print(f"과거치: 남은 종목 {len(todo)} / {len(codes)} (앞 구간 더 받을 것 {len(todo) - sum(1 for _, e in todo if e is None)})", flush=True)
    if not todo:
        return
    kis.delay, t0, day = .07, time.time(), last_day(datetime.now(KST))
    kis._login()
    while todo and time.time() - t0 < budget and not (quiet(datetime.now(KST)) or quiet(datetime.now(KST) + timedelta(minutes=65))):      # 한 묶음에 한 시간쯤: 아침 알림 전에 끝나게
        part, todo = todo[:chunk], todo[chunk:]
        errs: dict[str, int] = {}

        def job(ce):
            c, end = ce
            try:
                return ce, one(kis, c, end or day, OLDEST)
            except KisError as e:
                m = str(e)[:60]
                errs[m] = errs.get(m, 0) + 1
                return c, ("api" if m.startswith("조회 실패") and "OPSQ2001" not in m and "TIME LIMIT" not in m else None)
        with ThreadPoolExecutor(32) as ex:
            got = list(ex.map(job, part))
        rows = [r for _, x in got if isinstance(x, list) for r in x]
        emp = [ce[0] for ce, x in got if (x == [] or x == "api") and ce[1] is None]
        olds = [ce[0] for ce, x in got if x is not None and ce[1] is not None]
        fail = [ce for ce, x in got if x is None]
        for m, k in sorted(errs.items(), key=lambda x: -x[1])[:3]:
            print(f"  오류 {k}회: {m}", flush=True)
        if rows:
            save(rows, hist / f"b{datetime.now(KST):%Y%m%d%H%M%S}.csv.gz")
        if emp:
            empty |= set(emp)
            ef.write_text("\n".join(sorted(empty)) + "\n")
        if olds:
            olddone |= set(olds)
            of.write_text("\n".join(sorted(olddone)) + "\n")
        ok = push(fb, f"수급 과거치 {len(part) - len(fail)}종목")
        print(f"  {len(part)}종목: 받음 {len(part) - len(fail) - len(emp)}, 자료 없음 {len(emp)}, 실패 {len(fail)}, {len(rows)}줄, "
              f"남은 {len(todo) + len(fail)}, 간격 {kis.delay:.2f}초, {int(time.time() - t0)}초, 올림 {'됨' if ok else '실패'}", flush=True)
        if len(fail) == len(part):
            print("  모두 실패해서 오늘은 멈춥니다(로그인·서버 문제). 다음 밤에 이어서 합니다.", flush=True)
            break
        todo = todo + fail                               # 실패한 것은 뒤로 돌려 다시


def run(mode: str, out: str, part: int = 0, parts: int = 1, start: str = "20170101") -> None:
    kis = Kis()
    if mode == "probe":
        return probe(kis)
    if mode == "auto":
        return auto(kis, Path(out))
    now = datetime.now(KST)
    day = last_day(now)
    if mode == "backfill":                               # 지금은 없어진 종목까지(살아남은 종목만 보면 연구가 유리하게 나옴)
        codes = (Path(__file__).resolve().parent / "assets" / "flow_codes.txt").read_text().split()
        kis.delay, threads = .07, 32                     # 밤에만 돌리므로 한도(초당 20회) 안에서 빠르게
        if quiet(now):
            print("장 시간 앞뒤라 쉽니다(다른 작업이 한투를 씀)."); return
    else:
        codes, threads = universe(), 12
    codes = codes[part::parts]
    first = start if mode == "backfill" else (now - timedelta(days=12)).strftime("%Y%m%d")
    t0, rows, bad = time.time(), [], 0
    kis._login()

    errs: dict[str, int] = {}

    def job(c):
        if mode == "backfill" and quiet(datetime.now(KST)):
            return "skip"
        for k in range(2):                               # 잠깐 끊긴 경우 한 번 더
            try:
                return one(kis, c, day, first)
            except KisError as e:
                m = str(e)[:60]
                errs[m] = errs.get(m, 0) + 1
                if k == 0:
                    time.sleep(5)
        return None
    skipped = []
    with ThreadPoolExecutor(threads) as ex:
        for k, (c, r) in enumerate(zip(codes, ex.map(job, codes)), 1):
            if r == "skip":
                skipped.append(c)
            elif r is None:
                bad += 1
                skipped.append(c)
            else:
                rows += r
            if k % 200 == 0:
                print(f"  {k}/{len(codes)} 종목, {len(rows)}줄, {int(time.time() - t0)}초", flush=True)
    for m, k in sorted(errs.items(), key=lambda x: -x[1])[:5]:
        print(f"  오류 {k}회: {m}", flush=True)
    print(f"{mode}: {len(codes)}종목 중 실패 {bad}, 미룸 {len(skipped) - bad}, {len(rows)}줄, {int(time.time() - t0)}초", flush=True)
    if not rows:
        raise SystemExit(1)
    root = Path(out)
    if mode == "backfill":
        tag = f"part{part:02d}of{parts:02d}"
        save(rows, root / "hist" / f"{tag}.csv.gz")
        miss = root / "hist" / f"{tag}.todo.txt"
        if skipped:
            miss.write_text("\n".join(skipped) + "\n")
    else:                                                # 날짜별 파일로 나눠 저장(같은 날 파일은 새 값으로 바꿈)
        df = pd.DataFrame(rows, columns=COLS)
        for d, g in df.groupby("d"):
            save(g.to_dict("records"), root / "d" / f"{d}.csv.gz")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1] if len(a) > 1 else "flows_out", int(a[2]) if len(a) > 2 else 0, int(a[3]) if len(a) > 3 else 1)
