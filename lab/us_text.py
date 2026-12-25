"""미장 연구: 공개 연구용 데이터셋(허깅페이스 finsaber-team)의 뉴스와 공시 원문을 종목·날짜별 숫자로 바꿉니다. 원문은 저장하지 않습니다.

news   : 사건 낱말이 나온 기사 수(실적 상회·하회, 전망 상향·하향, 투자의견, 목표가, 자사주, 소송 …)와 좋은 말·나쁜 말 수
filings: 매출·주당이익(이번 분기와 1년 전 같은 분기), 지난해 같은 보고서와의 비슷한 정도, 위험·부정 낱말 비율
"""
import io
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from us_fetch import hf, lock, table

UPW = r"(?:rais\w+|lift\w*|boost\w*|hik\w+|increas\w+|up(?:s|ped)|rev\w+ up)"
DNW = r"(?:cut\w*|lower\w*|slash\w*|trim\w*|reduc\w+|decreas\w+|rev\w+ down)"
EV = dict(
    earn=r"\bearnings\b|\bEPS\b|\bQ[1-4]\b|\b[1-4]Q\b|quarter(?:ly)? (?:results|profit|loss|revenue|sales)", call=r"earnings call|conference call|transcript",
    beat=r"\bbeat\w*|top(?:s|ped|ping)? (?:q[1-4] |earnings |revenue |consensus |zacks |street |wall street |analysts?'? )*(?:estimates?|expectations?|views?|consensus)|surpass\w*|better[- ]than[- ]expected|above (?:estimates|expectations|consensus)|positive (?:earnings )?surprise",
    miss=r"\bmiss(?:es|ed)?\b|lag(?:s|ged)? (?:q[1-4] |earnings |revenue |consensus )*(?:estimates?|expectations?)|below (?:estimates|expectations|consensus)|worse[- ]than[- ]expected|falls? short|disappoint\w*|negative (?:earnings )?surprise",
    gup=UPW + r".{0,40}(?:guidance|outlook|forecast|full[- ]year|fy ?\d\d)|(?:strong|upbeat|solid|better) (?:guidance|outlook|forecast)", gdn=DNW + r".{0,40}(?:guidance|outlook|forecast|full[- ]year|fy ?\d\d)|(?:weak|soft|disappointing|cautious|downbeat|bleak) (?:guidance|outlook|forecast)|profit warning|warns",
    upg=r"\bupgrad\w+", dng=r"\bdowngrad\w+", init=r"\binitiat\w+ .{0,40}(?:coverage|buy|outperform|overweight|neutral|hold)|coverage (?:initiated|started)",
    ptu=UPW + r".{0,40}(?:price target|\bPT\b|target price)|price target .{0,20}(?:raised|increased|lifted)", ptd=DNW + r".{0,40}(?:price target|\bPT\b|target price)|price target .{0,20}(?:cut|lowered|reduced)",
    esu=r"estimate revisions?.{0,30}(?:up|higher|positive)|(?:rising|upward|positive) (?:earnings )?estimate|estimates? (?:have |has )?(?:moved|been revised|going|trending|gone) (?:up|higher|upward|north)", esd=r"(?:falling|downward|negative) (?:earnings )?estimate|estimates? (?:have |has )?(?:moved|been revised|going|trending|gone) (?:down|lower|downward|south)",
    z1=r"zacks rank #?1|strong buy", z2=r"zacks rank #?2|\(buy\)", z3=r"zacks rank #?3|\(hold\)", z45=r"zacks rank #?[45]|strong sell|\(sell\)",
    bback=r"repurchas\w+|buy-?back", divu=UPW + r".{0,30}dividend|dividend (?:hike|increase)|special dividend", divd=DNW + r".{0,30}dividend|suspend\w* .{0,20}dividend", insb=r"insider (?:buy|purchas)\w*", inss=r"insider (?:sell|sale)\w*",
    offer=r"(?:public|stock|share|secondary|notes?|debt|convertible) offering|convertible (?:senior )?notes", mna=r"\bacqui(?:re|res|red|sition)\b|\bmerger\b|takeover|buyout|\bto buy\b", legal=r"lawsuit|\bsu(?:es|ed|ing)\b|probe|investigat\w+|\bfined?\b|class action|antitrust|settle(?:s|ment)|subpoena|recall\w*|fraud",
    fda=r"\bFDA\b|phase (?:1|2|3|i+)\b|clinical trial", exec=r"\bC[EF]O\b.{0,60}(?:resign|step\w* down|depart|retire|replac|appoint|named|leav)", layoff=r"lay-?offs?|job cuts|cut\w* .{0,20}jobs|restructur\w+", opt=r"options? (?:activity|trad\w+|volume)|call options|put options|implied volatility",
    hi=r"52[- ]week high|new high|all[- ]time high|record high", lo=r"52[- ]week low|new low|multi-?year low", jump=r"(?:shares?|stock)\b.{0,25}(?:jump|soar|surg|rall(?:y|ies)|climb|gain|popp|rocket|spik|higher)\w*", drop=r"(?:shares?|stock)\b.{0,25}(?:plung|tumbl|sink|sank|slump|fall|fell|drop|slid|dip|crash|lower)\w*",
    ma=r"(?:50|100|200)[- ]day moving average", short=r"short interest|short squeeze|days to cover|short sellers?", etf=r"\bETF\b|index fund", contract=r"\bcontract\b|\bpartnership\b|collaborat\w+|\bwins?\b .{0,30}(?:contract|deal|order)", launch=r"\blaunch\w*|unveil\w*|introduc\w+", ai=r"\bAI\b|artificial intelligence")
POS = set("""able abundance accomplish achieve achieved achievement advance advancing advantage attractive beat beats benefit best better boom boost boosted boosts breakthrough bullish climb confident creative delight efficient enhance enhanced excellent exceed exceeded exceeding exceeds exceptional expand expanding favorable gain gained gaining gains good great greater growth grow growing happy high higher highest improve improved improvement improving impressive increase increased innovation innovative jump jumped jumps leading momentum opportunity optimistic outperform outperformed outperforming outstanding outpace positive profitable profitability progress rally rallied rebound record recover recovered recovery resilient rise rises rising robust smooth soar soared solid stable strength strengthen strong stronger strongest succeed success successful superior surge surged surging surpass surpassed top topped tops tremendous upbeat upgrade upgraded upside upturn win winner winning wins""".split())
NEG = set("""abandon adverse adversely against alleged bad bankrupt bankruptcy bearish below burden cautious challenge challenged challenges challenging claim claims collapse complaint concern concerned concerns crash crisis critical cut cuts damage damages decline declined declines declining decrease decreased default deficit delay delayed delays deteriorate deteriorating difficult difficulties disappoint disappointed disappointing disappointment disruption disrupt doubt down downgrade downgraded downside downturn drag drop dropped drops erosion fail failed failing fails failure fall fallen falling falls fear fears fell fraud halt headwind headwinds hurt impair impaired impairment inability investigation investigations lack lag lagging lags lawsuit lawsuits layoffs lose loses losing loss losses lost low lower lowered lowest miss missed misses negative penalty plunge plunged poor pressure pressured problem problems recall recession reject restructuring risk risks risky selloff severe sharply shortage shrink slash slashed slid slide sluggish slow slowdown slowed slower slowing slump slumped soft struggle struggled struggling subdued sued suffer suffered suffers suspend tough tumble tumbled uncertain uncertainty underperform underperformed unfavorable volatile volatility warn warned warning warns weak weaken weakened weaker weakness worries worry worse worst worsen writedown""".split())
RX = {k: re.compile(v, re.I) for k, v in EV.items()}
W = re.compile(r"[a-z]+")


def _news(part):
    out = np.zeros((len(part), len(RX) + 4), np.float32)
    for q, t in enumerate(part):
        t = t[:700]
        for a, r in enumerate(RX.values()):
            if r.search(t):
                out[q, a] = 1
        w = W.findall(t.lower())
        p, n = sum(x in POS for x in w), sum(x in NEG for x in w)
        h = W.findall(t[:110].lower())
        out[q, -4:] = p, n, sum(x in POS for x in h), sum(x in NEG for x in h)
    return out


def news(out: Path) -> None:
    fr = []
    with ProcessPoolExecutor(4) as ex:
        for y in range(2009, 2026):
            t = time.time()
            d = hf("news_items", y, ["date", "symbol", "news_text", "text_len", "text_crc32"]).drop_duplicates(["date", "symbol", "text_crc32"])
            L = d.news_text.fillna("").astype(str).tolist()
            m = np.concatenate(list(ex.map(_news, [L[i:i + 4000] for i in range(0, len(L), 4000)])))
            g = pd.DataFrame(m, columns=[*RX, "pos", "neg", "tpos", "tneg"])
            tone = (g.pos - g.neg) / (g.pos + g.neg + 1)
            g["tone"], g["tp"], g["tn"], g["n"] = tone, (g.tpos > g.tneg).astype("float32"), (g.tneg > g.tpos).astype("float32"), 1.
            for k in ("beat", "miss", "gup", "gdn", "upg", "dng", "ptu", "ptd", "z1", "z45"):       # 기사 하나가 한 종목만 다룰 때(제목 앞부분)만 따로 셈
                g["h_" + k] = np.array([bool(RX[k].search(t_[:130])) for t_ in L], np.float32)
            g["date"], g["symbol"] = d.date.astype(str).str[:10].values, d.symbol.astype(str).values
            s = g.groupby(["date", "symbol"], as_index=False).sum()
            fr.append(s.astype({c: "float32" for c in s.columns[2:]}))
            print(y, len(d), len(s), f"{time.time() - t:.0f}초", flush=True)
    a = pd.concat(fr, ignore_index=True)
    a["symbol"] = a.symbol.astype("category")
    lock(out, "news", table(a))


NUM = re.compile(r"\(?-?\$?\s?\(?\d[\d,]*\.?\d*\)?")
REVK = re.compile(r"^\s*(?:total (?:net )?revenues?|net revenues?|net sales|total net sales|revenues?|total revenues? and other income|sales|total operating revenues?|operating revenues?|net sales and revenues?|sales and revenues?)\b", re.I)
EPSK = re.compile(r"^\s*(?:.{0,60}\bdiluted\b|assuming dilution)", re.I)
NIK = re.compile(r"^\s*net (?:income|earnings|\(loss\) income|income \(loss\)|loss|earnings \(loss\))\b", re.I)
RISK = set("litigation lawsuit adverse adversely impairment decline declines declined loss losses default covenant uncertainty uncertainties weakness restatement investigation claims terminated termination delays failure penalties deterioration downturn restructuring".split())


def nums(line):
    o = []
    for x in NUM.findall(line):
        v = re.sub(r"[^\d.]", "", x)
        if v and v != ".":
            try:
                f = float(v)
            except ValueError:
                continue
            o.append(-f if "(" in x or "-" in x else f)
    return o


def _filing(a):
    sym, cik, date, acc, kind, t = a
    t = t or ""
    r = dict(symbol=sym, cik=cik, date=date, acc=acc, kind=kind, len=len(t))
    m = re.search(r"statements? of (?:consolidated )?(?:operations|income|earnings|comprehensive income)", t, re.I)
    got = {}
    for st in [x.start() for x in re.finditer(r"statements? of (?:consolidated )?(?:operations|income|earnings)", t, re.I)][:12]:
        for line in t[st:st + 9000].split("\n"):
            if len(line) > 400:
                continue
            for k, rx, lo in (("rev", REVK, 10), ("ni", NIK, 1), ("eps", EPSK, 0)):
                if k not in got and rx.search(line):
                    v = [x for x in nums(line) if not (k != "eps" and abs(x) in (2, 3, 4, 5, 6))]
                    if k == "eps":
                        v = [x for x in v if abs(x) < 500 and x != int(x)] or [x for x in v if abs(x) < 50]
                    if len(v) >= 2 and abs(v[0]) >= lo:
                        got[k] = v[:4]
        if len(got) == 3:
            break
    for k, v in got.items():
        for q, x in enumerate(v):
            r[f"{k}{q}"] = x
    w = W.findall(t.lower())
    n = max(len(w), 1)
    r["words"], r["risk"], r["neg"], r["pos"] = n, sum(x in RISK for x in w) / n, sum(x in NEG for x in w) / n, sum(x in POS for x in w) / n
    c = defaultdict(int)
    for x in w:
        if len(x) > 2:
            c[hash_(x)] += 1
    k = np.fromiter(c.keys(), np.int32, len(c))
    v = np.log1p(np.fromiter(c.values(), np.float32, len(c)))
    o = np.argsort(k)
    return r, k[o], v[o] / (np.sqrt((v ** 2).sum()) + 1e-9)


def hash_(x):
    h = 5381
    for ch in x:
        h = (h * 33 + ord(ch)) & 0x7FFFFFFF
    return h % 200003


def filings(out: Path) -> None:
    keep, rows = defaultdict(list), []
    with ProcessPoolExecutor(4) as ex:
        for y in range(2003, 2026):
            t = time.time()
            for part, kind in (("filingq", "q"), ("filingk", "k")):
                d = hf(part, y, ["date", "symbol", "cik", "accession", "filing_text"])
                L = list(zip(d.symbol.astype(str), d.cik.astype(str), d.date.astype(str).str[:10], d.accession.astype(str), [kind] * len(d), d.filing_text.astype(str)))
                del d
                for r, k, v in ex.map(_filing, L, chunksize=16):
                    day = pd.Timestamp(r["date"])
                    old = [(abs((day - q[0]).days - 364), q) for q in keep[r["cik"], kind] if 300 < (day - q[0]).days < 430]
                    if old:
                        q = min(old, key=lambda z: z[0])[1]
                        _, i, j = np.intersect1d(k, q[1], assume_unique=True, return_indices=True)
                        r["sim"], r["dlen"] = float((v[i] * q[2][j]).sum()), r["words"] / q[3] - 1
                        r["drisk"], r["dneg"] = r["risk"] - q[4], r["neg"] - q[5]
                    keep[r["cik"], kind] = keep[r["cik"], kind][-5:] + [(day, k, v, r["words"], r["risk"], r["neg"])]
                    rows.append(r)
                del L
            print(y, len(rows), f"{time.time() - t:.0f}초", flush=True)
    d = pd.DataFrame(rows)
    print(d[["rev0", "eps0", "ni0", "sim"]].notna().mean().round(3).to_dict(), flush=True)
    lock(out, "filings", table(d))


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    {"news": news, "filings": filings}[sys.argv[1]](o)
