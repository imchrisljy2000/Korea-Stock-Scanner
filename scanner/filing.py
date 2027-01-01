"""공시 원문(DART)의 표를 읽어 쉬운 문장으로 바꿉니다. 문장의 숫자와 이름은 모두 원문에 적힌 값입니다.

결과: e 쉬운 요약(최대 4줄), m 주가에 주는 의미, r 공시에 이름이 적힌 상장사 [[코드, 관계]], z 중대한 내용이면 1, 너무 작아 의미가 없으면 -1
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
from pathlib import Path

import requests

CACHE = Path(__file__).resolve().parent.parent / "cache" / "filing.json"
VERSION, KEEP, LIMIT, BUDGET = 2, 1200, 300, 240          # 문장 규칙 버전, 보관 건수, 한 번에 새로 받을 건수, 쓸 시간(초)
GRAVE = r"상장폐지\s*결정|상장적격성\s*실질심사\s*대상\s*(결정|해당)|횡령|배임|의견거절|파산|부도"
LOW = "2018~2026년 공시로 확인했을 때 이런 공시가 나온 뒤 3일은 다른 종목보다 이익 확률이 5~7%p 낮았습니다. 그래서 스윙과 주도 테마에서 확률을 5%p 낮춰 봅니다."
FLAT = "과거에는 이런 공시가 나왔다고 해서 그 뒤 3일의 이익 확률이 더 높지는 않았습니다. 그래서 확률을 올리지 않습니다."
OUT = "위험이 커서 새로 사는 추천에서는 뺍니다."


# ── 표 읽기 ──
def rows(raw: bytes) -> list[list[str]]:
    for enc in ("utf-8", "cp949"):
        try:
            t = raw.decode(enc)
            break
        except UnicodeDecodeError:
            t = raw.decode("utf-8", "replace")
    t = re.sub(r"(?is)<(style|script)\b.*?</\1>", "", t)
    out = []
    for tr in re.findall(r"(?is)<tr\b.*?</tr>", t):
        cells = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip() for c in re.findall(r"(?is)<t[deuh]\b[^>]*>(.*?)</t[deuh]>", tr)]
        if any(cells):
            out.append(cells)
    return out


def body(R: list[list[str]]) -> list[list[str]]:
    """정정 공시는 앞에 고치기 전 값이 나오므로 본문이 시작되는 '1.' 줄부터 씁니다."""
    first = lambda q, n: bool(R[q]) and re.match(rf"{n}\s*\.", R[q][0]) is not None
    if not any("정정" in " ".join(c)[:60] for c in R[:6]):
        return R
    top = next((q for q, c in enumerate(R) if q and (re.sub(r"\s", "", c[0]).endswith("귀중") or (c[0].strip() == "-" and len(c) == 1))), 0)
    return R[next((q for q in range(top, len(R)) if first(q, 1) and "정정" not in R[q][0] and any(first(k, 2) for k in range(q + 1, min(q + 9, len(R))))), 0):]


class Table:
    """[번호 붙은 항목, 묶음, 이름, 값] 목록. 칸이 병합된 줄은 앞줄의 항목과 묶음을 이어받습니다."""

    def __init__(self, R):
        self.a, sec, sub = [], "", ""
        for c in R:
            if re.match(r"\d{1,2}\s*\.(?!\d)", c[0]):
                sec, sub, c = c[0], "", c[1:]
                if len(c) == 1:
                    self.a.append((sec, "", sec, c[0]))
                    continue
                if len(c) == 3 and "번호" in c[1]:            # 사건의 명칭 | 이름 | 사건번호 | 번호
                    self.a.append((sec, "", sec, c[0]))
            if len(c) % 2 and len(c) > 1:
                sub, c = c[0], c[1:]
            self.a += [(sec, sub, c[q], c[q + 1]) for q in range(0, len(c) - 1, 2)]

    def get(self, sec, name="", sub="") -> str:
        hit = lambda p, x: re.search(p, re.sub(r"\s", "", x)) is not None
        for s, b, n, v in self.a:
            if hit(sec, s) and hit(name, n) and hit(sub, b) and v.strip(" -") and v != "해당사항 없음":
                return v.strip()
        return ""

    def num(self, *a) -> float:
        v = re.sub(r"[^\d.\-]", "", self.get(*a).split("(")[0])
        try:
            return float(v)
        except ValueError:
            return 0.0


# ── 쉬운 말 ──
def won(x: float) -> str:
    if x >= 1e12:
        j, e = divmod(round(x / 1e8), 10000)
        return f"{j:,}조 {e:,}억 원" if e else f"{j:,}조 원"
    if x >= 1e8:
        return f"{x / 1e8:,.0f}억 원" if x >= 1e9 else f"{x / 1e8:.1f}".removesuffix(".0") + "억 원"
    return f"{x / 1e4:,.0f}만 원" if x >= 1e4 else f"{x:,.0f}원"


def day(v: str) -> str:
    m = re.search(r"(20\d\d)\D{1,3}(\d{1,2})\D{1,3}(\d{1,2})", v)
    return f"{m[1]}년 {int(m[2])}월 {int(m[3])}일" if m else ""


def cut(v: str, n: int) -> str:
    v = re.sub(r"\s+", " ", v).strip()
    if len(v) <= n:
        return v
    head = v[:n]
    stop = max(head.rfind("다. "), head.rfind("다."))
    return head[:stop + 2] if stop > n * .4 else head.rstrip() + "…"


def josa(w: str, a: str, b: str) -> str:
    """받침이 있으면 a, 없으면 b."""
    k = re.sub(r"\([^)]*\)|[^가-힣A-Za-z0-9]", "", w)[-1:]
    if "가" <= k <= "힣":
        has = (ord(k) - 0xAC00) % 28 > 0
    else:
        has = k in "136780" or k.lower() in "lmnr"
    return w + (a if has else b)


def pc(x: float) -> str:
    if x < .05:
        return "0.1% 미만"
    return f"{x:.1f}%".replace(".0%", "%") if x < 10 else f"{x:.0f}%"


def simple(name: str) -> str:
    """주식회사 같은 말을 떼고 짧게."""
    return cut(re.sub(r"주식회사|\(주\)|㈜", "", name).strip(), 60)


USE = [("시설자금", "시설 투자"), ("영업양수", "사업 인수"), ("운영자금", "운영 자금"), ("채무상환", "빚 상환"), ("타법인", "다른 회사 주식 인수"), ("기타자금", "기타")]


def purpose(t: Table) -> str:
    a = sorted(((t.num("자금조달의목적", k), n) for k, n in USE), reverse=True)
    a = [x for x in a if x[0] > 0]
    return "쓰는 곳은 " + ", ".join(f"{n} {won(v)}" for v, n in a[:2]) + "입니다." if a else ""


def explain(title: str, R: list[list[str]]) -> tuple[list[str], str, list[tuple[str, str]], int]:
    """→ (쉬운 문장들, 의미, [(공시에 적힌 이름, 관계)], 중대 여부)"""
    t, e, who, z = Table(body(R)), [], [], 0
    k = re.sub(r"\s", "", title)
    sub_ = re.search(r"종속회사|자회사", k) is not None
    mean = ""
    if re.search(r"공급계약(?!해지)", k) and "해지" not in k:
        amt, per, p = t.num("계약", "(계약|확정).*금액"), t.num("계약", "매출액대비"), simple(t.get("계약상대"))
        p = "" if re.search(r"비공개|유보|미공개|영업비밀", p) else p
        what = cut(t.get("", "체결계약명") or t.get(r"^1\."), 60)
        e += [f"{josa(p, '과', '와')} {won(amt)} 규모의 계약을 맺었습니다." if p and amt else f"{won(amt)} 규모의 계약을 맺었습니다." if amt else "계약을 맺었습니다.", f"내용은 '{what}'입니다." if what else "",
              f"최근 1년 매출의 {pc(per)}에 해당합니다." if per else "", (lambda a, b: f"기간은 {a}부터 {b}까지입니다." if a and b else "")(day(t.get("계약기간", "시작일")), day(t.get("계약기간", "종료일")))]
        who, mean = [(p, "계약 상대")], ("계약 규모가 매출에 비해 작아 실적에 주는 영향이 크지 않습니다. " if 0 < per < 10 else "앞으로 여러 해에 걸쳐 매출로 잡힐 일감입니다. " if per else "") + FLAT
    elif re.search(r"유상증자|유무상증자", k) and "철회" not in k:
        n = sum(t.num("신주의종류와수", x) for x in ("보통", "종류|기타")); old = sum(t.num("증자전발행주식", x) for x in ("보통", "종류|기타")); px = t.num("신주발행가액", "보통", "확정") or t.num("신주발행가액", "보통", "예정") or t.num("신주발행가액", "보통")
        way, body_ = t.get("증자방식"), simple(t.get("종속회사인") or next((c[1] for c in R if c[0].startswith("종속회사인") and len(c) > 1), ""))
        if sub_:
            e += [f"자회사{' ' + josa(body_, '이', '가') if body_ else '가'} 새 주식을 발행합니다.", purpose(t)]
            mean = "이 회사가 아니라 자회사의 증자라서, 이 회사의 주식 수는 늘지 않습니다. 이 회사가 그 주식을 사 준다면 돈이 나가는 일입니다."
        else:
            e += [f"새 주식 {n:,.0f}주를 {'한 주 ' + format(px, ',.0f') + '원에 ' if px else ''}발행합니다." if n else "새 주식을 발행합니다.", f"지금 있는 주식의 {pc(n / old * 100)}만큼 늘어납니다." if n and old > 1 else "", f"방식은 {way}입니다." if way else "", purpose(t)]
            mean = "주식 수가 늘어 한 주가 차지하는 몫이 줄어듭니다. 새 주식이 싸게 풀리면 주가에 부담이 됩니다. " + OUT
    elif re.search(r"(전환사채|신주인수권부사채|교환사채).*발행", k):
        amt, px, per, st = t.num("권면"), t.num("(전환|행사|교환)에관한사항", "(전환|행사|교환)가액"), t.num("(전환|행사|교환)에관한사항", "주식총수대비"), day(t.get("(전환|행사|교환)에관한사항", "시작일"))
        e += [f"나중에 주식으로 바꿀 수 있는 빚을 {won(amt)} 냅니다." if amt else "나중에 주식으로 바꿀 수 있는 빚을 냅니다.", f"한 주 {px:,.0f}원에 바꿀 수 있고, 모두 바꾸면 주식이 {pc(per)} 늘어납니다." if px and per else "", f"{st}부터 주식으로 바꿀 수 있습니다." if st else "", purpose(t)]
        mean = "주식으로 바뀌면 주식 수가 늘어 주가에 부담이 됩니다. " + OUT
    elif re.search(r"전환사채매도", k):
        amt = t.num("매도금액") or t.num("매도", "매도금액") or t.num("매도대상사채의만기전취득내역", "권면")
        e += [f"회사가 되사 둔 전환사채 {won(amt)}어치를 다시 팝니다." if amt else "회사가 되사 둔 전환사채를 다시 팝니다."]
        mean = "없앨 수 있던 빚이 다시 주식으로 바뀔 수 있게 되어 주가에 부담이 됩니다. " + OUT
    elif re.search(r"타법인.*(취득|양수)결정", k):
        co, amt, per, own, why = simple(t.get("발행회사", "회사명")), t.num("(취득|양수)내역", "(취득|양수)금액"), t.num("(취득|양수)내역", "자기자본대비"), t.num("후소유주식수", "지분비율"), cut(t.get("(취득|양수)목적"), 70)
        biz = cut(t.get("발행회사", "주요사업"), 40)
        e += [f"{co or '다른 회사'}{f'({biz})' if biz else ''} 주식을 {won(amt)}에 삽니다." if amt else f"{co or '다른 회사'} 주식을 삽니다.", f"사고 나면 지분이 {pc(own)}가 됩니다." if own else "", f"회사 자기자본의 {pc(per)}를 쓰는 큰돈입니다." if per >= 10 else f"회사 자기자본의 {pc(per)}입니다." if per else "", f"목적은 '{why}'입니다." if why else ""]
        who, mean = [(co, "주식을 사들이는 회사")], "큰돈이 나가고 성과는 나중에 나옵니다. " + LOW
    elif re.search(r"타법인.*(처분|양도)결정", k):
        co, amt = simple(t.get("발행회사", "회사명")), t.num("(처분|양도)내역", "(처분|양도)금액")
        e += [f"가지고 있던 {co or '다른 회사'} 주식을 {won(amt)}에 팝니다." if amt else "가지고 있던 다른 회사 주식을 팝니다.", (lambda w: f"목적은 '{w}'입니다." if w else "")(cut(t.get("(처분|양도)목적"), 70))]
        who, mean = [(co, "주식을 파는 회사")], "현금이 들어오는 일입니다. 과거 검증에서 주가 방향은 뚜렷하지 않았습니다."
    elif "양수도계약" in k or "주식및경영권양수도" in k:
        buyer, amt, px, per, d = simple(t.get("계약당사자", "양수인")), t.num("계약내역", "양수도대금"), t.num("계약내역", "1주당"), t.num("변경예정최대주주", "소유비율"), day(t.get("변경예정최대주주", "예정일자"))
        e += [f"최대주주가 가진 주식을 {buyer + '에' if buyer else '다른 곳에'} {won(amt)}에 넘기기로 했습니다." if amt else "최대주주가 지분을 넘기기로 했습니다.", f"한 주 가격은 {px:,.0f}원입니다." if px else "", f"새 최대주주의 지분은 {pc(per)}가 됩니다." if per else "", f"{d}에 주인이 바뀔 예정입니다." if d else ""]
        who, mean = [(buyer, "새 최대주주")], "회사의 주인이 바뀌는 일이라 앞날을 예상하기 어렵습니다. " + LOW
    elif "담보제공" in k:
        amt, per = t.num("채무.*금액"), t.num("담보제공자", "지분율", "공시일현재")
        e += [f"최대주주가 {'지분 ' + pc(per) + '를' if per else '지분을'} 담보로 {won(amt)}을 빌렸습니다." if amt else "최대주주가 지분을 담보로 돈을 빌렸습니다.", "갚지 못하면 최대주주가 바뀔 수 있습니다."]
        mean = "주가가 많이 내리면 담보로 잡힌 주식이 시장에 나올 수 있습니다. " + LOW
    elif re.search(r"최대주주(등소유주식변동신고서\()?변경|최대주주변경", k):
        a, b, p1, p2 = simple(t.get("변경내용", "최대주주", "변경전")), simple(t.get("변경내용", "최대주주", "변경후")), t.num("변경내용", "소유비율", "변경전"), t.num("변경내용", "소유비율", "변경후")
        why = cut(t.get("변경사유"), 90)
        e += [f"최대주주가 {a}에서 {josa(b, '으로', '로')} 바뀌었습니다." if a and b else "최대주주가 바뀌었습니다.", f"지분은 {pc(p1)}에서 {pc(p2)}가 됐습니다." if p1 and p2 and p1 != p2 else f"지분은 {pc(p2)}입니다." if p2 else "", f"이유는 '{re.sub(r'^[0-9]+[.] *', '', why)}'입니다." if why else ""]
        who, mean = [(b, "새 최대주주"), (a, "이전 최대주주")], LOW
    elif "소각결정" in k:
        n, old, amt, d = t.num("소각할주식", "보통"), t.num("발행주식총수", "보통"), t.num("소각예정금액"), day(t.get("소각예정일"))
        e += [f"회사가 가진 주식 {n:,.0f}주, {won(amt)}어치를 없앱니다." if n and amt else "회사가 가진 주식을 없앱니다.", f"전체 주식의 {pc(n / old * 100)}입니다." if n and old else "", f"없애는 날은 {d}입니다." if d else ""]
        mean = "주식 수가 줄어 한 주가 차지하는 몫이 커집니다. " + FLAT
        if n and old and n / old < .001:
            z, mean = -1, "양이 아주 적어 주가에 주는 영향이 거의 없습니다."
    elif re.search(r"자기주식취득(신탁계약체결)?결정", k):
        amt = t.num("취득예정금액", "보통") or t.num("계약금액"); a, b = day(t.get("기간", "시작일")), day(t.get("기간", "종료일")); why = cut(t.get("목적"), 50)
        e += [f"회사가 자기 주식을 {won(amt)}어치 사들입니다." if amt else "회사가 자기 주식을 사들입니다.", f"기간은 {a}부터 {b}까지입니다." if a and b else "", f"목적은 '{why}'입니다." if why else ""]
        mean = "정해진 기간 동안 회사가 주식을 사 주는 일입니다. " + FLAT
        if 0 < amt < 5e8:
            z, mean = -1, "금액이 아주 적어 주가에 주는 영향이 거의 없습니다."
    elif "무상증자결정" in k:
        r_, d, q = t.num("1주당신주배정", "보통"), day(t.get("신주배정기준일")), day(t.get("신주의?상장예정일"))
        e += [f"한 주를 가지고 있으면 {r_:g}주를 공짜로 더 줍니다." if r_ else "가진 주식 수에 따라 새 주식을 공짜로 줍니다.", f"{d}에 주주 명부에 있어야 받습니다." if d else "", f"새 주식은 {q}에 상장됩니다." if q else ""]
        mean = "주식 수가 늘어난 만큼 한 주 가격은 낮아지므로 회사의 가치는 그대로입니다. " + FLAT
    elif "불성실공시" in k:
        kind, what, pt = t.get("", "유형"), cut(t.get("", "^내용"), 70), t.get("", "^부과벌점")
        e += [f"거래소가 공시를 제대로 하지 않은 회사로 {'지정했습니다' if '지정예고' not in k and '미지정' not in k else '지정하지 않기로 했습니다' if '미지정' in k else '지정하겠다고 예고했습니다'}.", f"이유는 '{what}'입니다." if what else f"이유는 '{kind}'입니다." if kind else "", f"벌점은 {pt}점입니다." if re.fullmatch(r"[\d.]+", pt) and float(pt) else ""]
        mean = "" if "미지정" in k else "벌점이 쌓이면 거래가 멈추거나 관리종목이 될 수 있습니다. " + OUT
    elif "소송" in k:
        case, by = cut(t.get("사건의명칭"), 60), simple(t.get(r"원고|신청인"))
        e += [f"'{case}' 소송이 있습니다." if case else "소송이 있습니다.", f"소송을 낸 쪽은 {by}입니다." if by else "", cut(t.get("향후대책"), 90)]
        mean = "결과가 나올 때까지 불확실합니다. 과거 검증에서는 주가에 주는 영향이 뚜렷하지 않았습니다."
    elif "공급계약해지" in k or "계약해지" in k and "신탁" not in k:
        amt, per, why = t.num("해지", "해지금액") or t.num("", "해지금액"), t.num("", "매출액대비"), cut(t.get("해지사유", "사유") or t.get("사유"), 90)
        e += [f"맺었던 계약 {won(amt)}이 취소됐습니다." if amt else "맺었던 계약이 취소됐습니다.", f"최근 1년 매출의 {pc(per)}에 해당합니다." if per else "", f"이유는 '{why}'입니다." if why else ""]
        mean = "잡혀 있던 일감이 사라지는 일이라 앞으로의 매출이 줄 수 있습니다."
    elif "신탁계약해지" in k:
        amt, why = t.num("계약금액", "해지전") or t.num("계약금액"), cut(t.get("해지목적"), 60)
        e += [f"자기 주식을 사 주던 {won(amt)} 규모의 계약을 끝냅니다." if amt else "자기 주식을 사 주던 계약을 끝냅니다.", f"이유는 '{why}'입니다." if why else ""]
        mean = "기간이 끝나서 마치는 경우가 많고, 회사가 이미 산 주식은 그대로 남습니다."
    elif "만기전" in k and "사채" in k:
        amt, why = t.num("취득금액") or t.num("", "취득금액") or t.num("권면"), cut(t.get("취득(목적|사유|방법)|만기전취득(사유|목적)"), 70)
        e += [f"나중에 주식으로 바뀔 수 있는 빚 {won(amt)}어치를 미리 갚습니다." if amt else "나중에 주식으로 바뀔 수 있는 빚을 미리 갚습니다.", f"이유는 '{why}'입니다." if why else ""]
        mean = "주식으로 바뀔 수 있는 물량이 줄지만, 회사의 현금도 나갑니다."
    elif "자기주식처분" in k:
        n, amt, why = t.num("처분예정주식", "보통"), t.num("처분예정금액", "보통"), cut(t.get("처분목적"), 70)
        e += [f"회사가 가진 자기 주식 {n:,.0f}주, {won(amt)}어치를 내놓습니다." if n and amt else "회사가 가진 자기 주식을 내놓습니다.", f"목적은 '{why}'입니다." if why else ""]
        mean = "직원 보상처럼 적은 양이면 영향이 작고, 많은 양이면 시장에 풀리는 주식이 늘어납니다."
    elif "합병결정" in k and "철회" not in k:
        e += [cut(t.get("합병방법"), 110), (lambda x: f"목적은 '{x}'입니다." if x else "")(cut(t.get("합병목적"), 90))]
        who, mean = [(simple(t.get("합병상대회사", "회사명")), "합치는 회사")], "합치는 비율에 따라 주주마다 유리하고 불리한 점이 달라집니다. 원문에서 비율을 확인하세요." if not sub_ else "자회사의 합병입니다."
    elif "감자결정" in k:
        per, why = t.num("감자비율", "보통") or t.num("감자비율"), cut(t.get("감자사유"), 80)
        e += [f"주식 수를 {pc(per)} 줄입니다." if per else "주식 수를 줄입니다.", f"이유는 '{why}'입니다." if why else "", f"방법은 '{cut(t.get('감자방법'), 80)}'입니다." if t.get("감자방법") else ""]
        mean = "쌓인 손실을 털어 내려고 하는 경우가 많고, 주주에게 돈을 돌려주지 않는 감자라면 손해가 됩니다. " + OUT
    elif "배당결정" in k:
        a, p, d = t.num("1주당배당금", "보통"), t.num("시가배당", "보통"), day(t.get("배당기준일"))
        own = next((c[1] for c in R if c[0].startswith("자회사인") and len(c) > 1), "")
        e += [f"자회사 {josa(simple(own), '이', '가')} 배당을 합니다." if own else "", f"한 주에 {a:,.0f}원을 나눠 줍니다." if a else "배당을 나눠 줍니다.", f"주가의 {pc(p)}입니다." if p else "", f"{d}까지 주식을 가지고 있어야 받습니다." if d and not own else ""]
        mean = "" if own else "배당을 받을 권리가 사라지는 날에는 보통 그만큼 주가가 낮게 시작합니다."
    elif "실적" in k or "손익구조" in k:
        unit = next((u for c in R[:14] for x in c for w, u in (("백만원", 1e6), ("억원", 1e8), ("천원", 1e3)) if w in x.replace(" ", "") and "단위" in x), 1)
        f = lambda x: float(re.sub(r"[^\d.]", "", x) or 0) * (-1 if x.strip().startswith(("-", "△", "(")) else 1)
        for c in R:
            if re.fullmatch(r"-?\s*(매출액|영업이익)(\(.*\))?", c[0].strip()) and len(c) > 3:
                v = [x for x in c[1:] if "실적" not in x]
                if v and f(v[0]):
                    last = v[4] if len(v) > 4 else ""                     # 지난해 같은 기간
                    g = f" 1년 전 같은 때는 {'-' if f(last) < 0 else ''}{won(abs(f(last)) * unit)}이었습니다." if f(last) and "손익구조" not in k else ""
                    e.append(f"{josa(re.sub(r'[^가-힣]', '', c[0]), '은', '는')} {'-' if f(v[0]) < 0 else ''}{won(abs(f(v[0])) * unit)}입니다.{g}")
        e = list(dict.fromkeys(e))[:3] or ["회사가 발표한 잠정 실적입니다. 자세한 숫자는 원문에서 확인하세요."]
        mean = "나중에 확정되는 숫자와 다를 수 있습니다. 실적이 시장의 예상보다 좋은지 나쁜지가 주가에 더 중요합니다."
    elif re.search(r"매매거래정지", k):
        why = cut(t.get("사유"), 110)
        e += ["거래가 다시 시작됩니다." if re.search("해제|재개", k) else "거래가 멈춥니다.", f"이유는 '{why}'입니다." if why else ""]
        mean = "거래가 다시 시작되는 날에는 가격이 크게 움직일 수 있습니다." if re.search("해제|재개", k) else "멈춰 있는 동안에는 사거나 팔 수 없습니다."
    elif "조회공시요구" in k and "답변" not in k:
        e += ["거래소가 회사에 확인을 요구했습니다.", f"물어본 내용은 '{cut(t.get('내용'), 90)}'입니다." if t.get("내용") else ""]
        mean = "회사의 답이 나온 뒤에 판단하는 것이 안전합니다."
    elif "조회공시" in k:
        e += [cut(t.get("답변내용|내용") or max((c[-1] for c in R), key=len, default=""), 170)]
    elif "풍문" in k:
        e += [f"'{cut(t.get('내용'), 80)}' 보도에 대한 회사의 답입니다.", cut(next((c[0].lstrip("- ") for q, c in enumerate(R) if q and "해명내용" in re.sub(r"\s", "", R[q - 1][0])), ""), 140)]
    elif "회생절차" in k:
        e += ["법원에 빚을 조정받는 절차를 끝내 달라고 신청했습니다." if "종결" in k else "빚을 갚기 어려워 법원의 도움을 받는 절차에 관한 공시입니다.", re.sub(r"^[0-9]+[.] *", "", cut(t.get("신청사유|사유"), 120))]
        mean = "절차가 끝나면 정상 경영으로 돌아갈 수 있지만, 법원의 결정이 남아 있습니다." if "종결" in k else "주식 가치가 크게 줄거나 거래가 멈출 수 있습니다. " + OUT
    if not [x for x in e if x]:
        head, main = t.get(r"제목", "제목"), t.get(r"주요내용|^2\.내용", "내용")
        if not head and not main and 0 < len(R) <= 4:            # 표 없이 글만 있는 거래소 안내
            main = max((c[0] for c in R), key=len)
            main = re.sub(r"^제목\s*:\s*", "", main)
        rest = [f"{re.sub(r'^[0-9]+[.] *|^- *|[(]원[)]', '', n)}: {won(float(v.replace(',', ''))) if '(원)' in n and re.fullmatch(r'[0-9,]+', v) else cut(v, 70)}" for s, b, n, v in t.a if s and v.strip(" -") and 1 < len(n) < 30 and not re.search("참석|이사회|해당사항", n + v)][:3] if not (head or main) else []
        e += [cut(head, 90), cut(main, 170)] + rest
    text = " ".join([title] + e + [t.get("제목", "제목")])
    if re.search(r"투자판단", k):
        if re.search(GRAVE, text) and not re.search(r"해제|무혐의|기각|취소|효력정지", text):
            z, mean = 1, "주식이 거래되지 못하게 될 수 있는 일입니다. " + OUT
        else:
            mean = mean or LOW
    elif not mean and re.search(r"상장폐지|관리종목", k):
        mean = "거래가 멈추거나 관리종목이 될 수 있다는 뜻입니다. 매매하기 전에 원문을 꼭 확인하세요."
    e = list(dict.fromkeys(x.strip() for x in e if x and x.strip()))[:4]
    return e, mean, [w for w in who if w[0]], z


# ── 원문 받기 ──
def load(nos: list[str], titles: dict[str, str], names: dict[str, str], limit: float | None = None) -> dict[str, dict]:
    """접수번호 목록 → {번호: {e, m, r, z}}. 한 번 읽은 공시는 보관해 다시 받지 않습니다."""
    key = os.getenv("DART_API_KEY")
    try:
        old = json.loads(CACHE.read_text(encoding="utf-8"))
        old = old["d"] if old.get("v") == VERSION else {}
    except (OSError, ValueError, KeyError):
        old = {}
    todo, t0 = [n for n in nos if n not in old][:LIMIT] if key else [], time.time()
    by = sorted(((n, c) for c, n in names.items() if len(n) >= 2), key=lambda x: -len(x[0]))

    def one(no):
        if time.time() - t0 > (limit or BUDGET):
            return None
        try:
            r = requests.get("https://opendart.fss.or.kr/api/document.xml", params=dict(crtfc_key=key, rcept_no=no), timeout=40)
            z = zipfile.ZipFile(io.BytesIO(r.content))
            e, m, who, grave = explain(titles[no], rows(z.read(z.infolist()[0])))
        except zipfile.BadZipFile:                             # 아직 원문 파일이 없는 공시
            return None
        except (requests.RequestException, IndexError, KeyError, ValueError, TypeError) as x:
            print(f"  공시 원문 하나를 읽지 못했습니다: {type(x).__name__}")      # 주소에 키가 있어 내용은 적지 않음
            return None
        return dict(e=e, m=m, r=listed(who, by), **({"z": grave} if grave else {}))

    if todo:
        with ThreadPoolExecutor(6) as ex:
            got = {n: g for n, g in zip(todo, ex.map(one, todo)) if g}
        old.update(got)
        old = dict(sorted(old.items())[-KEEP:])
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps({"v": VERSION, "d": old}, ensure_ascii=False), encoding="utf-8")
        print(f"  공시 원문 {len(got)}/{len(todo)}건을 새로 읽었습니다({time.time() - t0:.0f}초)")
    return {n: old[n] for n in nos if n in old}


def papers(nos: list[str]) -> dict[str, list[list[str]]]:
    """접수번호 목록 → {번호: 원문의 표}. 키가 없거나 읽지 못한 것은 빠집니다."""
    key = os.getenv("DART_API_KEY")

    def one(no):
        try:
            r = requests.get("https://opendart.fss.or.kr/api/document.xml", params=dict(crtfc_key=key, rcept_no=no), timeout=40)
            z = zipfile.ZipFile(io.BytesIO(r.content))
            return rows(z.read(z.infolist()[0]))
        except (requests.RequestException, zipfile.BadZipFile, IndexError, KeyError, ValueError) as x:
            print(f"  계약 공시의 원문을 읽지 못했습니다: {type(x).__name__}")      # 주소에 키가 있어 내용은 적지 않음
            return None
    if not key or not nos:
        return {}
    with ThreadPoolExecutor(4) as ex:
        return {n: g for n, g in zip(nos, ex.map(one, nos)) if g}


def deal(R: list[list[str]]) -> tuple[str, str, list[str]]:
    """계약(또는 해지) 공시의 (계약 이름, 금액, '관련공시'가 가리키는 계약 공시의 날들 YYYYMMDD)."""
    name, money, days = "", "", []
    for c in R:
        k = re.sub(r"\s", "", " ".join(c[:-1]))
        if "관련공시" in k:
            days += [a + b + d for a, b, d, t in re.findall(r"(\d{4})-(\d\d)-(\d\d)\s*([^\d]*)", " ".join(c[1:])) if "공급계약" in t and "해지" not in t]
        elif not name and re.search(r"(계약명|세부물건|세부내용|공급계약(해지)?내용)$", k):
            name = re.sub(r"\s", "", c[-1])
        elif not money and re.search(r"(계약|해지)금액(총액)?\(원\)$", k):
            money = re.sub(r"\D", "", c[-1])
    return name, money, days


def undone(f, since: str, read=papers) -> set[str]:
    """since(YYYYMMDD)부터 맺은 공급계약 가운데 그 뒤에 해지된 것의 접수번호. f: 공시 목록(d, c, t, no).

    해지 공시는 대부분 오래전 계약의 것입니다(새 계약과 한 달 안에 겹친 2018~2026년 133건 가운데 그 새 계약을 해지한 것은 3건).
    그래서 제목만 보고 빼지 않고, 해지 공시의 원문이 가리키는 날의 계약만 고릅니다. 그날 맺은 계약이 여럿이면 계약 이름이나 금액이 같은 것."""
    if "no" not in f:
        return set()
    a = f[(f.d >= since) & f.t.str.contains(r"^(?:\[[^\]]+\]\s*)*단일판매", regex=True) & ~f.t.str.contains("정정")]
    end = a.t.str.contains("해지|철회|취소")
    made = a[~end]
    gone = a[end & a.c.isin(made.c)]
    docs, out = read(list(gone.no)), set()
    for c, no in zip(gone.c, gone.no):
        name, money, days = deal(docs.get(no) or [])
        m = list(made.no[(made.c == c) & made.d.isin(days)])
        if len(m) > 1:                                         # 같은 날 맺은 계약이 여럿: 이름이 같은 것, 없으면 금액이 같은 것
            d = {n: deal(r) for n, r in read(m).items()}
            m = [n for n, x in d.items() if name and x[0] == name] or [n for n, x in d.items() if money and x[1] == money]
        if len(m) == 1:
            out.add(m[0])
    if len(gone):
        print(f"  새 계약과 겹친 해지 공시 {len(docs)}/{len(gone)}건을 읽음, 그 새 계약을 해지한 것 {len(out)}건")
    return out


def listed(who, by) -> list[list[str]]:
    """공시에 적힌 이름이 상장사와 정확히 같을 때만 연결. 'LG'가 'LG전자'에 걸리지 않게 온전한 이름만 봅니다."""
    out = []
    for name, rel in who:
        plain = re.sub(r"\s*외\s*\d+\s*(인|명|개사)?$|\s*\([^)]*\)", "", name)
        for part in re.split(r"[,/·]|\s및\s", plain):
            p = re.sub(r"\s", "", part)
            c = next((c for n, c in by if re.sub(r"\s", "", n) == p), None)
            if c and c not in [x[0] for x in out]:
                out.append([c, rel])
    return out[:4]
