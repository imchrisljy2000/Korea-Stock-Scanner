"""회사 소개: 정기보고서(DART)의 '사업의 내용'에서 하는 일과 부문별 매출 비중을 뽑습니다.

분기마다 한 번 `python -m scanner.firms`로 새로 만듭니다(GitHub에서는 firms.yml). 문장과 숫자는 회사가 보고서에 쓴 것입니다.
결과는 site/firm/0~15.json: {종목코드: {d 하는 일, s [[부문, 비중%, 품목]], p 주요 제품, h 홈페이지, b 대표, l 상장일, a 지역, q 기준 보고서}}
"""
from __future__ import annotations

import html
import io
import json
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests

from .data import BASE

API = "https://opendart.fss.or.kr/api/"
OUT = Path(__file__).resolve().parent.parent / "site" / "firm"
SHARDS = 16
TOTAL = r"^(합|총|소|누|중|전체)?\s*계$|합\s*계|소\s*계|총\s*계|총\s*매\s*출|조정|상계|제거|내부거래|^-?$"

MONEY = "대출|유가증권|현금|차입금|예수금|예금|자기자본|사채"                  # 매출이 아니라 자금 표


def shard(code: str) -> int:
    """화면의 계산과 같아야 합니다."""
    return sum(ord(c) * (k + 1) for k, c in enumerate(code)) % SHARDS


def text(x: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()


def sections(doc: str) -> list[tuple[str, str]]:
    """'사업의 내용' 안의 (소제목, 내용)."""
    m = re.search(r"<TITLE[^>]*>[^<]*사업의\s*내용[^<]*</TITLE>", doc)
    if not m:
        return []
    s = re.split(r"(?is)<SECTION-1\b[^>]*>\s*<TITLE[^>]*>\s*(?:III|Ⅲ)", doc[m.start():m.start() + 400_000])[0]
    p = re.split(r"(?is)<TITLE[^>]*>(.*?)</TITLE>", s)
    return [(text(p[q]), p[q + 1]) for q in range(1, len(p) - 1, 2)]


# ── 하는 일 ──
DOES = r"영위|제조|생산|판매|공급|서비스|개발|운영|유통|시공|전문\s*(기업|업체|회사)|주력|주요\s*사업|사업을"
DULL = r"설립되|설립하|분할|합병|상장(되|하|을)|본점|연결대상|보고서|참고하|기재|매출액|영업이익|억\s*원|백만원|전년|다음과\s*같|아래와\s*같|시장\s*규모|경쟁이|성장률|전망|예상|K-IFRS|지주회사의\s*정의|공정거래법|산업은|산업의\s*특성|시장은|의미하며|의미합니다|계획입니다|노력하고|나가고\s*있|추구|비율은|유동성|힘써|집중했|도전을|가치를\s*제공|성장\s*동력|없어서는|판매경로|대금회수|출처"
LATER = r"^(이처럼|뿐만|또한|특히|그\s*외|이와|이러한|이에|이를|최근|한편|향후|구체적|아울러|그리고|중국|자체개발)"


def does(body: str) -> list[str]:
    """회사가 무엇을 하는지 말하는 문장 둘. 앞에 있을수록, 사업을 말하는 낱말이 많을수록 고릅니다."""
    t = text(re.sub(r"(?is)<TABLE\b.*?</TABLE>", " ", body))[:3500]
    t = re.sub(r"\((?=[^()]*[A-Za-z]{4})[^()]*\)|\(이하[^()]*\)", "", t)                 # 영어 풀이는 빼야 읽기 쉬움
    S = [x.strip() for x in re.split(r"(?<=다\.)\s*|(?<=[]】※☞])\s*", t)]
    got = []
    for q, x in enumerate(S[:22]):
        x = re.sub(r"^(?:[\[【].*?[\]】]|[가-하]\.|\(?\d+\)|\d+\.|[-·•○●■□▶]|[①-⑩])\s*", "", x).strip()
        x = re.sub(r"^.{0,60}(개요|현황|소개|특징|내용)\s+(?=\S{2})", "", x)
        x = re.sub(r"^.{0,40}?(?=(당사|회사|동사|연결회사|지배회사|주식회사)[는은의와 ])", "", x) if re.match(r"(사업|산업|회사|영업).{0,20}(개요|현황|소개|내용)", x) else x
        if not (22 <= len(x) <= 230 and x.endswith("다.")):
            continue
        n = len(re.findall(DOES, x)) - 3 * len(re.findall(DULL, x)) + (2 if re.match(r"(당사|회사|동사|지배회사|연결회사|저희)", x) else 0) + (2 if re.search(r"영위|전문|주력|주된|주요\s*사업", x) else 0) - q * .25 - (1.5 if len(x) > 150 else 0) - (2 if re.match(LATER, x) else 0)
        if re.match(r"(당사|회사|동사|지배회사|연결회사|저희)", x) or re.search(r"영위|전문\s*(기업|업체|회사)|주력|주된|주요\s*(사업|제품|영업)|사업부문을|부문(이|으로|과)|(기업|회사|업체|소재사|그룹|은행)입니다", x):
            got.append((n, q, x))
    top = sorted(got, reverse=True)[:2]
    if len(top) == 2 and (top[1][0] < 2 or len(top[0][2]) + len(top[1][2]) > 260):      # 둘째 문장은 꼭 필요할 때만
        top = top[:1]
    return [plain(x) for n, q, x in sorted(top, key=lambda z: z[1]) if n > 0]


def plain(x: str) -> str:
    x = re.sub(r"^(당사와 연결종속회사는|당사 및 종속회사는|당사 및 연결종속회사는|연결회사는|지배회사는|당사는|동사는|회사는|저희 회사는)", "이 회사는", x)
    x = re.sub(r"(을|를)\s*(주된 사업으로|주요 사업으로|주요 영업으로|주 사업으로|주력사업으로)\s*(영위)?하", r"\1 주로 하", x)
    return re.sub(r"\s+([,.])", r"\1", re.sub(r"영위하", "하", x)).replace("당사", "이 회사").strip()


# ── 부문별 매출 비중 ──
def grid(t: str) -> list[list[str]]:
    """합쳐진 칸(rowspan, colspan)을 풀어 네모난 표로."""
    out, hang = [], {}
    for tr in re.findall(r"(?is)<TR\b[^>]*>(.*?)</TR>", t):
        row, col = [], 0
        cells = re.findall(r"(?is)<T[DEUH]\b([^>]*)>(.*?)</T[DEUH]>", tr)
        while cells or col in hang:
            if col in hang:
                v, left = hang.pop(col)
                if left > 1:
                    hang[col] = (v, left - 1)
                row.append(v)
                col += 1
                continue
            at, body = cells.pop(0)
            n = lambda k: min(40, int((re.search(rf'(?i)\b{k}\s*=\s*"?(\d+)', at) or [0, 1])[1]))
            v = text(body)
            for _ in range(n("COLSPAN")):
                if n("ROWSPAN") > 1:
                    hang[col] = (v, n("ROWSPAN") - 1)
                row.append(v)
                col += 1
        out.append(row)
    return out


def share(x: str) -> float | None:
    m = re.search(r"\(?\s*([△-]?\s*\d[\d,]*\.?\d*)\s*%\s*\)?", x) or re.fullmatch(r"\s*([△-]?\s*\d{1,3}(?:\.\d+)?)\s*", x)
    if not m:
        return None
    v = float(re.sub(r"[^\d.]", "", m[1]) or 0)
    return -v if re.match(r"\s*\(?\s*[△-]", x) else v


def sales(t: str) -> list[list]:
    """표 하나 → [[부문, 비중, 품목]]. 비중을 모두 더해 100% 안팎일 때만 믿습니다."""
    G = [r for r in grid(t) if any(r)]
    w = max((len(r) for r in G), default=0)
    G = [r + [""] * (w - len(r)) for r in G]
    if len(G) < 2 or w < 2:
        return []
    numeric = lambda r: sum(re.fullmatch(r"[\s(△-]*[\d,.]+[\s%)]*(\(.*%\))?", c) is not None and re.search(r"\d", c) is not None for c in r)
    h = next((q for q, r in enumerate(G) if numeric(r) and q), 0)
    if not 0 < h <= 4:
        return []
    head = [" ".join(dict.fromkeys(G[q][c] for q in range(h))) for c in range(w)]
    if re.search(r"매출처|거래처|고객|원재료|매입|가동률|점유율|지역|자산|운용|조달|수신|여신", " ".join(head)):
        return []
    body = G[h:]
    cand = [c for c in range(1, w) if re.search(r"비\s*율|비\s*중|구성비|점유비|%", head[c])] + [c for c in range(1, w) if sum("%" in r[c] for r in body) >= max(1, len(body) // 2)]
    for c in dict.fromkeys(cand):
        names = [k for k in range(c) if not re.search(r"매출액|금액|비율|비중|용도|상표|회사|업체|기능|형태|유형", head[k]) and not all(numeric([r[k]]) or not r[k].strip(" -") for r in body)]
        if not names:
            continue
        a, b = names[0], next((k for k in names[1:] if re.search(r"품\s*목|제품|재화|분야|서비스|내용|구분", head[k])), names[-1])
        out, items = {}, {}
        for r in body:
            v = share(r[c])
            if v is None or re.search(TOTAL, r[a].strip()) or any(re.search(TOTAL, r[k].strip()) and r[k].strip(" -") for k in names):
                continue
            out[r[a]] = out.get(r[a], 0) + v
            if b != a and r[b].strip(" -"):
                items.setdefault(r[a], []).append((v, r[b]))
        flat = [z for v in items.values() for z in v]
        if len({x for _, x in flat}) > 1 and (len(out) == 1 or all(re.search(r"(제품|상품|용역|기타)\s*(매출)?$", k) for k in out)):    # 부문이 하나거나 '제품·상품' 구분뿐이면 품목별로
            out = {}
            for v, x in flat:
                out[x] = out.get(x, 0) + v
            items = {}
        items = {k: v for k, v in items.items() if not all(re.fullmatch(r"(수출|내수|국내|해외|합계|\s)+", x) for _, x in v)}
        if not out or not 90 <= sum(out.values()) <= 115 or all(re.search(r"수출|내수|국내|해외", k) for k in out) or re.search(MONEY, " ".join(out)):
            continue
        tidy = lambda x, n: (lambda y: y if len(y) <= n else y[:n - 1].rstrip() + "…")(re.sub(r"\s*\((?=[^()]*[A-Za-z]{6})[^()]*\)", "", x).strip(" -·"))
        rows = sorted(out.items(), key=lambda z: (re.fullmatch(r"기\s*타.{0,4}", z[0].strip()) is not None, -z[1]))
        if out[rows[0][0]] < 20 and len(rows) > 1 and re.match(r"기\s*타", rows[-1][0]) and out[rows[-1][0]] > 50:
            continue
        return [[tidy(k, 26), min(100.0, round(v, 1)), tidy(", ".join(dict.fromkeys(x for _, x in sorted(items.get(k, []), reverse=True)[:3])), 60)] for k, v in rows if v >= .5][:5]
    return []


def read(doc: str) -> dict:
    S = sections(doc)
    over = " ".join(b for a, b in S if re.search(r"사업의\s*개요|회사의\s*현황|영업의\s*(개황|현황)", a))
    goods = [b for a, b in S if re.search(r"주요\s*제품|매출\s*및|영업의\s*현황|영업\s*종류", a)]
    d = does(over) or does(" ".join(goods[:1])) or (does(S[0][1]) if S else [])
    s = []
    for b in goods + [over]:
        for t in re.findall(r"(?is)<TABLE\b.*?</TABLE>", b)[:12]:
            s = s or sales(t)
    return {k: v for k, v in dict(d=d, s=s).items() if v}


# ── 모으기 ──
def reports(key: str, days: int = 260) -> dict[str, tuple[str, str]]:
    """종목마다 가장 최근 정기보고서 (접수번호, 이름)."""
    last, end, stop = {}, date.today(), date.today() - timedelta(days)
    while end > stop:
        begin = max(stop, end - timedelta(88))
        for cls in "YK":
            page = total = 1
            while page <= total:
                r = requests.get(API + "list.json", timeout=40, params=dict(crtfc_key=key, bgn_de=begin.strftime("%Y%m%d"), end_de=end.strftime("%Y%m%d"), corp_cls=cls, pblntf_ty="A", page_no=page, page_count=100)).json()
                if r.get("status") != "000":
                    break
                total = int(r["total_page"])
                for x in r["list"]:
                    c, n = x["stock_code"].strip(), re.sub(r"\s+", " ", x["report_nm"]).strip()
                    if c and re.search("분기보고서|반기보고서|사업보고서", n) and (c not in last or x["rcept_no"] > last[c][0]):
                        last[c] = (x["rcept_no"], n)
                page += 1
        end = begin - timedelta(1)
    return last


def listing():
    import pandas as pd
    for back in range(10):
        r = requests.get(f"{BASE}/desc/{date.today() - timedelta(back)}.csv", timeout=40)
        if r.ok:
            return pd.read_csv(io.BytesIO(r.content), dtype=str).fillna("").drop_duplicates("Code").set_index("Code")
    return pd.DataFrame()


def basics(x) -> dict:
    site = re.sub(r"^(https?:/*)+", "", str(x.get("HomePage", "")).strip().lower()).strip("/")
    p = re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", str(x.get("Products", "")))).strip(" -")
    return {k: v for k, v in dict(p=p if len(p) <= 90 else p[:89].rstrip() + "…", h=site if re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}(/[\w./-]*)?", site) else "",
                                  b=str(x.get("Representative", "")).strip()[:40], l=str(x.get("ListingDate", ""))[:10], a=str(x.get("Region", "")).strip()).items() if v}


def main():
    key, t0, loc = os.environ["DART_API_KEY"], time.time(), {}
    R, L = reports(key), listing()
    print(f"보고서 {len(R)}개, 상장사 {len(L)}개", flush=True)

    def one(c):
        for _ in range(2):
            try:
                r = requests.get(API + "document.xml", params=dict(crtfc_key=key, rcept_no=R[c][0]), timeout=90)
                z = zipfile.ZipFile(io.BytesIO(r.content))
                raw = z.read(max(z.infolist(), key=lambda i: i.file_size))
                for enc in ("utf-8", "cp949"):
                    try:
                        return read(raw.decode(enc))
                    except UnicodeDecodeError:
                        continue
                return read(raw.decode("utf-8", "replace"))
            except (requests.RequestException, zipfile.BadZipFile, ValueError, IndexError, KeyError):      # 주소에 키가 있어 내용은 적지 않음
                time.sleep(2)
        return {}

    with ThreadPoolExecutor(6) as ex:
        got = dict(zip(R, ex.map(one, R)))
    out = [{} for _ in range(SHARDS)]
    for c in sorted(set(got) | set(L.index)):
        v = {**(basics(L.loc[c]) if c in L.index else {}), **got.get(c, {})}
        if got.get(c):
            m = re.search(r"\((\d{4})\.(\d\d)\)", R[c][1])
            v["q"] = f"{m[1]}년 {int(m[2])}월" if m else ""
        if v:
            out[shard(c)][c] = v
    n = lambda k: sum(k in v for v in got.values())
    print(f"하는 일 {n('d')}개, 매출 비중 {n('s')}개, {time.time() - t0:.0f}초")
    if n("d") < .6 * max(1, len(R)):
        raise SystemExit("읽은 회사가 너무 적어 저장하지 않습니다")
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in enumerate(out):
        (OUT / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
