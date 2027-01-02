import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scan
from scanner import backtest, config, data, events, export, hold, kis, kiwoom, longterm, model, pace, risk, strategies, telegram


def raw(days=140, codes=60, seed=1):
    g = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-03-02", periods=days).strftime("%Y-%m-%d")
    out = []
    for j in range(codes):
        c = np.round(20000 * np.exp(np.cumsum(g.normal(.001, .03, days))))
        o = np.round(np.r_[c[0], c[:-1]] * np.exp(g.normal(0, .01, days)))
        h, l = np.maximum(o, c) * 1.012, np.minimum(o, c) * .988
        v = g.integers(200_000, 2_000_000, days)
        out.append(pd.DataFrame(dict(Date=dates, Code=f"{j:05d}0", Name=f"종목{j}", Market="KOSPI" if j % 2 else "KOSDAQ", Dept="",
                                     Changes=np.r_[0, np.diff(c)], Marcap=c * 6e7, Stocks=1e7, Open=o, High=np.round(h), Low=np.round(l),
                                     Close=c, Volume=v, Amount=v * c)))
    return pd.concat(out, ignore_index=True)


@pytest.fixture(scope="module")
def market():
    return data.build(raw(), pd.Series({f"{j:05d}0": f"업종{j % 5}" for j in range(60)}))


def test_tick():
    assert [risk.tick(p) for p in (1999, 2000, 4999, 5000, 20000, 50000, 200000, 500000)] == [1, 5, 5, 10, 50, 100, 500, 1000]
    assert risk.to_tick(20049) == 20000 and risk.to_tick(20001, up=True) == 20050


def test_position_size_never_exceeds_risk():
    n = risk.position_size(10_000_000, .01, 10_000, 9_700)
    assert n * (300 + 10_000 * config.ROUND_TRIP) <= 100_000
    assert risk.position_size(10_000_000, .01, 10_000, 9_990) * 10_000 <= 3_000_000
    assert risk.position_size(10_000_000, .01, 10_000, 10_100) == 0


def test_split_is_adjusted():
    r = raw(); d = sorted(r.Date.unique())[100]
    before = data.build(r.copy()).px["Close"]["000000"]
    m = (r.Code == "000000") & (r.Date >= d)
    r.loc[m, ["Open", "High", "Low", "Close", "Changes"]] /= 5
    r.loc[m, "Volume"] *= 5
    after = data.build(r).px["Close"]["000000"]
    assert np.allclose(after.pct_change().dropna(), before.pct_change().dropna(), atol=.002)


def test_bad_files_removed():
    r = raw(); ds = sorted(r.Date.unique())
    def copy(src, dst):
        nonlocal r
        x = r[r.Date == src].assign(Date=dst); r = pd.concat([r[r.Date != dst], x], ignore_index=True)
    copy(ds[60], ds[61])          # 휴장일: 앞날 복사
    copy(ds[92], ds[90])          # 이틀 뒤 파일이 잘못 들어감
    holes = set(); x = data.build(data.drop_copies(r, holes)).dates
    assert ds[90] in holes and ds[61] not in holes
    assert ds[61] not in x and ds[90] not in x and ds[60] in x and ds[92] in x and len(x) == len(ds) - 2


def test_unfinished_day_is_repaired():
    """장중에 저장된 날은 다음 날 기준가로 종가를 바로잡고, 다음 날 파일이 없으면 건드리지 않습니다."""
    r = raw(); ds = sorted(r.Date.unique()); d = ds[80]; m = r.Date == d
    true = r[m].set_index("Code").Close
    r.loc[m, "Changes"] += (r.loc[m, "Close"] * .98).round() - r.loc[m, "Close"]
    r.loc[m, "Close"] = (r.loc[m, "Close"] * .98).round()
    fixed = data.repair(r.copy(), log=lambda s: None)
    assert np.allclose(fixed[fixed.Date == d].set_index("Code").Close, true)
    gone = r[r.Date != ds[81]]
    same = data.repair(gone.copy(), {ds[81]}, log=lambda s: None)
    assert np.allclose(same[same.Date == d].Close, r[m].Close)


def test_no_future_information(market):
    """과거 날짜의 특징·순위·가격은 그 뒤 데이터가 있든 없든 같아야 합니다."""
    cut = 130
    def at(m, i):
        f = strategies.features(m); ok = strategies.allowed(m, f); t = model.features(m)
        g = model.Peers(m, t, strategies.universe(m, f)).at(i)[0]
        return {k: model.score(t, ok[k].iloc[i], k, i, g) for k in ok}, {k: {x: v.iloc[i] for x, v in p.items()} for k, p in strategies.plans(m, f).items()}
    (s1, p1), (s2, p2) = at(market, cut - 1), at(market.upto(cut), -1)
    for k in s1:
        assert len(s1[k]) > 30 and list(s1[k].index) == list(s2[k].index) and np.allclose(s1[k].conf, s2[k].conf)
        assert all(np.allclose(p1[k][x], p2[k][x], equal_nan=True) for x in p1[k])


def test_trees_match_original_library():
    """직접 짠 결정나무 계산이 학습에 쓴 LightGBM의 답과 같은지(빈 값 포함)."""
    g = json.loads((Path(__file__).parent / "golden.json").read_text())
    x = np.array([[np.nan if v is None else v for v in r] for r in g["x"]])
    for kind, parts in model.PARTS.items():
        for name in parts:
            got, part = model.MODELS[name].run(x[:, :len(model.USES[kind])], True)
            assert np.allclose(got, g["y"][name], atol=1e-9) and np.isfinite(part).all()


def test_every_feature_has_words():
    assert all(f.removeprefix("r_") in model.SAY for f in model.FEATURES)


def sim(kind, bars, entry, stop, target, **kw):
    idx = [str(i) for i in range(len(bars))]
    px = {n: pd.DataFrame({"A": [float(b[i]) for b in bars]}, idx) for i, n in enumerate(["Open", "High", "Low", "Close"])}
    plan = {k: pd.DataFrame({"A": [float(v)] * len(bars)}, idx) for k, v in dict(entry=entry, stop=stop, target=target).items()}
    return backtest.simulate(data.Market(px, None), kind, [(0, "A", 80)], plan, **kw)


def test_simulation_rules():
    d0 = (100, 100, 100, 100)
    t = sim("overnight", [d0, (103, 110, 90, 95)], 100, 98, 102)
    assert t.ret[0] == pytest.approx(.03 - config.ROUND_TRIP)
    flat = (100, 101, 99, 100)
    t = sim("swing", [d0, (100, 106, 94, 100)] + [flat] * 9, 100, 95, 105)
    assert t.why[0] == "손절" and t.sell[0] == 95                                       # 둘 다 닿은 날은 불리하게
    t = sim("swing", [d0, flat, (90, 92, 89, 91)] + [(91, 92, 90, 91)] * 8, 100, 95, 110)
    assert t.sell[0] == 90                                                             # 갭하락은 시가로 손절
    t = sim("swing", [d0] + [flat] * 5 + [(103, 104, 102, 103)] + [flat] * 4, 100, 90, 120)
    assert t.sell[0] == 103 and t.why[0] == "기간"                                      # 5거래일을 채운 다음 날 시가
    assert sim("swing", [d0, (101, 106, 94, 100)] + [flat] * 9, 100, 95, 105).empty              # 시가가 지정가보다 높으면 사지 않음
    assert sim("swing", [d0] + [flat] * 4, 100, 90, 120).empty                         # 아직 끝나지 않은 매매는 제외


def test_groups_follow_moves_and_never_peek():
    from scanner import peers
    rng = np.random.default_rng(0)
    theme = rng.normal(0, .02, (140, 6)); r = np.repeat(theme, 10, axis=1) + rng.normal(0, .006, (140, 60))
    c = 100 * np.cumprod(1 + r, axis=0); a = np.ones(60)
    f, top = peers.day(c, a, 130, np.arange(60))
    assert (top // 10 == (np.arange(60) // 10)[:, None]).all()                         # 같은 테마끼리 묶임
    later = c.copy(); later[131:] *= 3
    assert np.allclose(peers.day(later, a, 130, np.arange(60))[0], f)                   # 나중 시세는 보지 않음


def test_leaders_come_only_from_strong_groups():
    t = pd.DataFrame(dict(s=[5, 4, 3, 2, 1], prob=.6, conf=1., gate=False), index=list("ABCDE"))
    g = pd.DataFrame(dict(p_rank20=[.5, .95, .9, .99, .85], p_rank5=[.9, .9, .2, .8, .7]), index=list("ABCDE"))
    x = model.leaders(t, g)
    assert list(x.index) == ["B", "D", "E"] and x.gate.all() and not t.gate.any()


def test_theme_file_is_parsed():
    from scanner import themes
    raw = "143로봇                  277810    \n143로봇                  454910    \n짧은 줄\n".encode("cp949")
    assert themes.parse(raw).values.tolist() == [["143", "로봇", "277810"], ["143", "로봇", "454910"]]


def test_close_type_needs_strength_and_calm_market():
    def t(hi, r, c, mk):
        f = lambda v: pd.DataFrame({"A": [v]})
        return bool(strategies.close_type(dict(hi60=f(hi), ret1=f(r), clv=f(c), m_ret1=f(mk)))["A"])
    assert t(-.01, 0, .1, .0) and t(-.3, .03, .9, .0)                                  # 신고가 근처, 강한 양봉 마감
    assert not t(-.3, .03, .5, .0) and not t(-.3, -.05, .9, .0)
    assert not t(-.01, .03, .9, -.015)                                                 # 시장 급락일에는 종가 매수 없음


def test_rules_match_the_validated_ones():
    """검증한 숫자와 앱이 실제로 쓰는 숫자가 어긋나지 않게."""
    assert (config.SWING_STOP, config.SWING_STOP_MAX, list(config.SWING_STEPS)) == tuple(model.CAL["exit"][k] for k in ("stop", "cap", "steps"))
    assert config.SWING_ZONE == model.CAL["zone"] and len(config.SWING_STEPS) == config.SWING_HOLD and list(config.SWING_STEPS) == sorted(config.SWING_STEPS, reverse=True)
    assert config.SWING_LIMIT == model.CAL["limit_atr"]


def test_plans_are_ordered(market):
    r = export.scan(market)
    assert len(r["stocks"]) == 60 and r["detail"]
    for d in r["detail"].values():
        for x in (v for k, v in d.items() if k != "mates"):
            e, s, t = x["p"]
            assert s < e < t and all(p % risk.tick(p) == 0 for p in (s, t))
    json.dumps(r, allow_nan=False)


def test_warned_stock_is_never_picked(market):
    code = next(c for k in model.PARTS for c in export.scan(market)["picks"][k])
    r = export.scan(market, warnings={code: "투자경고"})
    assert all(code not in p for p in r["picks"].values())


def test_live_overlay_matches_close_data(market):
    """장 마감 값으로 장중 스캔을 하면 종가 스캔과 같은 결과가 나와야 합니다."""
    n = len(market.dates)
    live = pd.DataFrame({k: market.px[k].iloc[-1] for k in data.FIELDS}); live["base"] = market.px["Close"].iloc[-2]
    a, b = export.scan(market), export.scan(data.overlay_live(market.upto(n - 1), live, market.dates[-1]), "live", partial=False)
    assert a["picks"] == b["picks"] and a["detail"] == b["detail"]
    assert all(len(a["picks"][k]) == config.RESERVE_N for k in model.PARTS) and a["picks"]["day"] == []
    assert all(set(a["gate"][k]) <= set(a["picks"][k]) for k in a["gate"])


def test_partial_volume_is_scaled_to_a_full_day(market):
    """장중에 하루의 일부만 거래된 값을 넣어도, 비율을 알려 주면 종가 스캔과 같은 추천이 나오고 화면에는 실제 거래량이 남아야 합니다."""
    n = len(market.dates)
    live = pd.DataFrame({k: market.px[k].iloc[-1] for k in data.FIELDS}); live["base"] = market.px["Close"].iloc[-2]
    live[["Volume", "Amount"]] *= .8
    m = data.overlay_live(market.upto(n - 1), live, market.dates[-1], .8)
    a, b = export.scan(market), export.scan(m, "live", partial=False)
    assert a["picks"] == b["picks"]
    x, y = ({s[0]: s[8] for s in r["stocks"]} for r in (a, b))
    c = a["picks"]["swing"][0]
    assert y[c] == pytest.approx(x[c] * .8, rel=.02)
    v = lambda m: export.charts(m, [c])["d"][c][5][-1] * export.charts(m, [c])["d"][c][0]
    assert v(m) == pytest.approx(v(market) * .8, rel=.05)


def test_pace_learns_from_real_days(tmp_path, monkeypatch):
    monkeypatch.setattr(pace, "FILE", tmp_path / "p.json"); monkeypatch.setattr(pace, "SNAP", tmp_path / "s")
    q = [pace.share(t) for t in ("09:10", "10:00", "13:30", "14:47", "15:20")]
    assert q == sorted(q) and .78 < q[3] < .9
    codes = [f"{i:06d}" for i in range(400)]
    full = pd.DataFrame(5e9, index=["2026-12-17", "2026-12-18"], columns=codes)
    pace.keep("2026-12-17", "14:47", pd.Series(4.75e9, codes)); pace.keep("2026-12-18", "14:47", pd.Series(1e9, codes))
    pace.learn(dict(Amount=full))
    assert json.loads(pace.FILE.read_text()) == {"2026-12-17": {"14:47": .95}} and len(list(pace.SNAP.glob("*"))) == 1
    assert q[3] < pace.share("14:47") < .95


class Fake:
    """키움 공식 명세의 응답 예시 모양을 흉내 낸 가짜 서버."""
    def __init__(self): self.calls = []
    def post(self, url, json=None, headers=None, timeout=None):
        api = (headers or {}).get("api-id", "token"); self.calls.append((api, json))
        body, head = dict(return_code=0), {}
        if api == "token": body["token"] = "T"
        if api == "ka10099":
            more = json["mrkt_tp"] == "0" and headers["cont-yn"] == "N"
            body["list"] = [dict(code="000010", orderWarning="0"), dict(code="000020", orderWarning="5")] if more else [dict(code="000030", orderWarning="4")]
            head = {"cont-yn": "Y", "next-key": "k"} if more else {}
        if api == "ka10095":
            body["atn_stk_infr"] = [dict(stk_cd=c, open_pric="121700", high_pric="+158200", low_pric="-85200", cur_prc="-78900", trde_qty="10",
                                         trde_prica="14889", base_pric="121700", cntr_str="172.01") for c in json["stk_cd"].split("|")]
        if api == "ka10059":
            body["stk_invsr_orgn"] = [dict(frgnr_invsr="+1200", orgn="--28837"), dict(frgnr_invsr="300", orgn="37"), dict(frgnr_invsr="-100", orgn="0")]
        class R:
            ok, status_code = True, 200
            def __init__(s): s.headers = head
            def json(s): return body
        return R()


def test_kiwoom_parsing(monkeypatch):
    monkeypatch.setattr(kiwoom.Kiwoom, "DELAY", 0)
    s = Fake(); k = kiwoom.Kiwoom("a", "b", False, s)
    assert k.warnings() == {"000020": "투자경고", "000030": "투자위험"}
    q = k.quotes([f"{i:06d}" for i in range(45)])
    assert len(q) == 45 and q.iloc[0].Close == 78900 and q.iloc[0].Amount == 14889e6
    assert sum(a == "ka10095" for a, _ in s.calls) == 3
    assert k.flow("005930", "2026-12-14") == dict(foreign=14.0, inst=-288.0, streak=2)
    assert not any("ord" in json_key for _, b in s.calls for json_key in b)      # 주문 요청 없음


def test_telegram_escapes_names(market):
    r = export.scan(market)
    r["stocks"][0][1] = "A&B<전자>"
    code = r["stocks"][0][0]; assert code in r["detail"]
    for k in model.PARTS: r["picks"][k] = r["gate"][k] = [code]
    text = telegram.message(r)
    assert "A&amp;B&lt;전자&gt;" in text and len(text) < 4000


# ── 소식 ─────────────────────────────────────────
from datetime import date, datetime, timedelta

from scanner import news

NOW = datetime(2026, 12, 15, 21, 0, tzinfo=news.KST)
news.RETRY_WAIT = 0
FEED = """<?xml version="1.0" encoding="utf-8"?><rss><channel>
<item><title><![CDATA[[속보] 샌즈랩, 500억 규모 유상증자 결정]]></title><link>https://x.kr/1</link><pubDate>Tue, 15 Dec 2026 18:00:00 +0900</pubDate></item>
<item><title>LG전자, 사상 최대 수주</title><link>https://x.kr/2</link><pubDate>Tue, 15 Dec 2026 10:00:00 +0900</pubDate></item>
<item><title>코스피 2% 급락…외국인 매도</title><link>https://x.kr/3</link><pubDate>Tue, 15 Dec 2026 16:00:00 +0900</pubDate></item>
<item><title>샌즈랩 옛날 기사</title><link>https://x.kr/4</link><pubDate>Tue, 01 Dec 2026 16:00:00 +0900</pubDate></item>
<item><title>나쁜 주소</title><link>javascript:alert(1)</link><pubDate>Tue, 15 Dec 2026 16:00:00 +0900</pubDate></item>
</channel></rss>""".encode()


def test_judge():
    assert news.judge("A사 유상증자 결정") == (-1, 2)
    assert news.judge("A사 유상증자 철회")[0] == 0 and news.judge("거래정지 해제")[0] == 0
    assert news.judge("대규모 공급계약 체결")[0] == 1 and news.judge("정기 주주총회 소집")[0] == 0


def test_news_matches_right_stock(monkeypatch):
    class R:
        content = FEED
        def raise_for_status(self): pass
    monkeypatch.setattr(news.requests, "get", lambda *a, **k: R())
    monkeypatch.setattr(news, "FEEDS", {"테스트": "https://x.kr"})
    monkeypatch.delenv("DART_API_KEY", raising=False)
    n = news.gather({"411080": "샌즈랩", "003550": "LG", "066570": "LG전자"}, NOW)
    assert [(x["c"], x["d"], x["s"]) for x in n["stocks"]] == [("411080", -1, 2), ("066570", 1, 1)]      # 'LG'는 걸리지 않음
    assert [x["u"] for x in n["market"]] == ["https://x.kr/3"]
    assert news.alerts(dict(stocks=[]), n, {"411080"})[0]["t"].startswith("샌즈랩") and not news.alerts(n, n, {"411080"})


def test_news_failure_is_harmless(monkeypatch):
    def boom(*a, **k): raise news.requests.ConnectionError
    monkeypatch.setattr(news.requests, "get", boom)
    monkeypatch.setenv("DART_API_KEY", "x")
    assert news.gather({"005930": "삼성전자"}, NOW)["ok"] is False


def test_dart(monkeypatch):
    class R:
        def json(self): return dict(status="000", total_page=1, list=[
            dict(stock_code="411080", report_nm="주요사항보고서(유상증자결정)", rcept_no="20261215000001", rcept_dt="20261215"),
            dict(stock_code="411080", report_nm="분기보고서 (2026.09)", rcept_no="2", rcept_dt="20261215")])
    monkeypatch.setattr(news.requests, "get", lambda *a, **k: R()); monkeypatch.setenv("DART_API_KEY", "x")
    d = news.dart(NOW)["411080"]
    assert {x["s"] for x in d} == {2} and all("20261215000001" in x["u"] for x in d)


def test_filing_explained_in_plain_words():
    from scanner import filing as f
    doc = lambda R: "".join("<tr>" + "".join(f"<td><span>{c}</span></td>" for c in r) + "</tr>" for r in R).encode()
    sale = [["1. 판매ㆍ공급계약 구분", "공사수주"], ["- 체결계약명", "고속도로 공사"], ["2. 계약내역", "계약금액(원)", "320,802,286,410"], ["최근매출액(원)", "2,887,440,609,690"], ["매출액대비(%)", "11.11"],
            ["3. 계약상대", "LG전자 주식회사"], ["5. 계약기간", "시작일", "2026-12-15"], ["종료일", "2030-11-30"]]
    e, m, who, z = f.explain("단일판매ㆍ공급계약체결", f.rows(doc(sale)))
    assert e[0] == "LG전자와 3,208억 원 규모의 계약을 맺었습니다." and "11%" in e[2] and f.FLAT in m and not z
    by = sorted([("LG", "003550"), ("LG전자", "066570")], key=lambda x: -len(x[0]))
    assert f.listed(who, by) == [["066570", "계약 상대"]] and f.listed([("LG화학", "x")], by) == []
    # 정정 공시는 고친 뒤의 본문 값을 씀
    fix = [["정정일자", "2026-12-16"], ["4. 정정사항"], ["1. 소각할 주식의 종류와 수", "100", "200"], ["-"], ["1. 소각할 주식의 종류와 수", "보통주식 (주)", "200"], ["2. 발행주식 총수", "보통주식 (주)", "10,000"], ["4. 소각예정금액(원)", "5,000,000,000"]]
    assert f.explain("[기재정정]주식소각결정", f.rows(doc(fix)))[0][:2] == ["회사가 가진 주식 200주, 50억 원어치를 없앱니다.", "전체 주식의 2%입니다."]
    tiny = [["1. 소각할 주식의 종류와 수", "보통주식 (주)", "8"], ["2. 발행주식 총수", "보통주식 (주)", "10,000,000"], ["4. 소각예정금액(원)", "60,000"]]
    assert f.explain("주식소각결정", f.rows(doc(tiny)))[3] == -1
    # 제목만으로는 모르는 상장폐지 결정
    bad = [["1. 제목", "상장공시위원회 심의 결과(상장폐지 결정) 통지 수령"], ["2. 주요내용", "통지받았습니다."]]
    assert f.explain("투자판단관련주요경영사항", f.rows(doc(bad)))[3] == 1
    assert f.explain("알 수 없는 공시", [])[0] == [] and f.won(1.25e12) == "1조 2,500억 원" and f.josa("서울", "과", "와") == "서울과"


def test_filings_attached_to_news(monkeypatch):
    from scanner import filing as f
    X = lambda t, d, s, a, n: dict(t="공시: " + t, d=d, s=s, a=a, w="2026-12-16", u="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=" + n, c="005930")
    S = [X("투자판단관련주요경영사항", -1, 1, -5, "1"), X("[기재정정]최대주주변경", 0, 1, 0, "2"), X("최대주주변경", -1, 1, -5, "3")]
    monkeypatch.setattr(f, "load", lambda nos, t, n, limit=None: {"1": dict(e=["가"], m=f.OUT, r=[], z=1), "2": dict(e=["나"], m=f.LOW, r=[]), "3": dict(e=["다"], m=f.LOW, r=[])})
    news.read_filings(S, {})
    assert (S[0]["d"], S[0]["s"], S[0]["a"], S[0]["f"]["m"]) == (-1, 2, 0, f.OUT)
    assert "5%p" not in S[1]["f"]["m"] and "5%p" in S[2]["f"]["m"] and "r" not in S[2]["f"]
    assert news.filed("회생절차종결신청")[0] == 0 and news.filed("유상증자결정(종속회사의주요경영사항)") == (-1, 1, 0) and news.filed("유상증자결정")[1] == 2
    monkeypatch.setattr(f, "load", lambda *a: 1 / 0)
    news.read_filings(S, {})


def test_firm_profile():
    from scanner import firms as f
    row = lambda *c: "<TR>" + "".join(x if x.startswith("<") else f"<TD>{x}</TD>" for x in c) + "</TR>"
    table = "<TABLE>" + row("사업부문", "품목", "매출액", "비율") + row('<TD ROWSPAN="2">반도체</TD>', "메모리", "600", "60.0%") + row("파운드리", "100", "10.0%") + row("가전", "TV", "300", "30.0%") + row("합계", "-", "1,000", "100.0%") + "</TABLE>"
    doc = "<TITLE>II. 사업의 내용</TITLE><TITLE>1. 사업의 개요</TITLE><P>당사는 2002년 설립되었습니다. 당사는 반도체(Semi Conductor)와 가전제품의 제조 및 판매를 주된 사업으로 영위하고 있습니다. 반도체 시장은 경쟁이 심합니다.</P><TITLE>2. 주요 제품 및 서비스</TITLE>" + table + "<SECTION-1><TITLE>III. 재무</TITLE>"
    r = f.read(doc)
    assert r["d"] == ["이 회사는 반도체와 가전제품의 제조 및 판매를 주로 하고 있습니다."]
    assert r["s"] == [["반도체", 70.0, "메모리, 파운드리"], ["가전", 30.0, "TV"]]
    assert f.sales(table.replace("반도체", "장기차입금")) == [] and f.sales(table.replace("60.0%", "10.0%")) == [] and f.read("<P>없음</P>") == {}
    assert f.basics(dict(Products="-", HomePage="http://https://www.a.co.kr/kr", ListingDate="2000-10-25")) == dict(h="www.a.co.kr/kr", l="2000-10-25")
    assert 0 <= f.shard("005930") < 16 and f.share("△3.2%") == -3.2 and f.share("1,234(45.6%)") == 45.6


def test_telegram_includes_news(market):
    r = export.scan(market); code = r["picks"]["swing"][0]
    r["gate"]["swing"], r["gate"]["overnight"], r["gate"]["lead"] = r["picks"]["swing"][:3], [], []
    r["news"] = dict(market=[dict(t="환율 <급등>")], stocks=[dict(c=code, d=-1, s=2, t="유상증자 결정")])
    text = telegram.message(r); name = next(s[1] for s in r["stocks"] if s[0] == code)
    assert "환율 &lt;급등&gt;" in text and f"🚫 <b>{name}</b> 제외\n유상증자 결정" in text and f"【 {name} 】" not in text
    assert "단타" not in text and text.count("🟢 살 가격") >= 2 and text.count("<b>") == text.count("</b>") and "%</b>" not in text and "확률" not in text and text.count("<blockquote>") == text.count("</blockquote>") >= 2


def test_market_hours_and_live(market, monkeypatch, tmp_path):
    at = lambda s: datetime.fromisoformat(s).replace(tzinfo=news.KST)
    assert scan.market_open(at("2026-12-15T10:00")) and not scan.market_open(at("2026-12-15T16:00")) and not scan.market_open(at("2026-12-19T10:00"))
    r = export.scan(market)
    monkeypatch.setattr(export, "SITE", tmp_path); (tmp_path / "version.json").write_text('{"v":"1"}')
    monkeypatch.delenv("KIWOOM_APP_KEY", raising=False)
    calls = []
    monkeypatch.setattr(scan.news, "gather", lambda n: calls.append(1) or dict(ok=True, market=[], stocks=[]))
    live = scan.Live(r); live.snapshot(); live.snapshot()
    assert len(calls) == 1                                                             # 2분 안에는 다시 수집하지 않음
    monkeypatch.setattr(kiwoom.Kiwoom, "DELAY", 0); live.kw = kiwoom.Kiwoom("a", "b", False, Fake()); live._quote()
    assert set(live.snapshot()["quotes"]) == scan.top_codes(r)


def test_feed_retries_after_one_failure(monkeypatch):
    n = []
    class R:
        content = FEED
        def raise_for_status(self): pass
    def get(*a, **k):
        n.append(1)
        if len(n) == 1: raise news.requests.ConnectionError
        return R()
    monkeypatch.setattr(news.requests, "get", get); monkeypatch.setattr(news, "FEEDS", {"테스트": "https://x.kr"})
    assert len(news.rss(NOW, 72)) == 3 and len(n) == 2


# ── 한국투자증권 ──────────────────────────────────
class FakeKis:
    def __init__(self, over=0): self.calls, self.over = [], over
    def _r(self, body):
        class R:
            status_code = 200
            def json(s): return body
        return R()
    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url)); return self._r(dict(access_token="T"))
    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(("GET", url))
        if self.over: self.over -= 1; return self._r(dict(rt_cd="1", msg_cd="EGW00201"))
        if "multprice" in url:
            cs = [v for k, v in params.items() if "ISCD" in k]
            return self._r(dict(rt_cd="0", output=[dict(inter_shrn_iscd=c, inter2_oprc="100", inter2_hgpr="110", inter2_lwpr="95", inter2_prpr="105", acml_vol="10", acml_tr_pbmn="1050", inter2_sdpr="100") for c in cs]))
        if "investor" in url:
            return self._r(dict(rt_cd="0", output=[dict(frgn_ntby_tr_pbmn="", orgn_ntby_tr_pbmn=""), dict(frgn_ntby_tr_pbmn="1200", orgn_ntby_tr_pbmn="-300"), dict(frgn_ntby_tr_pbmn="-200", orgn_ntby_tr_pbmn="0")]))
        return self._r(dict(rt_cd="0", output=dict(mrkt_warn_cls_code="02", temp_stop_yn="N", sltr_yn="N", short_over_yn="N")))


def test_kis_is_read_only_and_parses(monkeypatch):
    monkeypatch.setattr(kis.time, "sleep", lambda s: None)
    h = FakeKis(over=2); k = kis.Kis("a", "b", False, h)
    q = k.quotes([f"{i:06d}" for i in range(65)])
    assert len(q) == 65 and q.iloc[0].to_dict() == dict(Open=100, High=110, Low=95, Close=105, Volume=10, Amount=1050, base=100, Name="")
    assert k.warning("005930") == "투자경고" and k.flow("005930") == dict(foreign=10.0, inst=-3.0, streak=1, days=[["", 12.0, -3.0], ["", -2.0, 0.0]])
    with pytest.raises(kis.KisError): k.get("/uapi/domestic-stock/v1/trading/order-cash", {})
    assert [u for m, u in h.calls if m == "POST"] == [k.host + "/oauth2/tokenP"]      # POST는 로그인뿐
    assert not any("trading" in u or "order" in u for _, u in h.calls)


def test_us_index():
    class H(FakeKis):
        def get(self, url, **k): return self._r(dict(rt_cd="0", output1=dict(ovrs_nmix_prpr="103", ovrs_nmix_prdy_clpr="100"), output2=[dict(stck_bsop_date="20261216")] if "COMP" in str(k) else []))
    k = kis.Kis("a", "b", False, H())
    assert k.us_index("COMP") == ("2026-12-16", 3.0) and k.us_index("SOX") is None


def test_kis_errors_never_show_keys(monkeypatch):
    class Bad:
        def post(self, *a, **k): raise kis.requests.ConnectionError("appkey=SECRETKEY")
    with pytest.raises(kis.KisError) as e: kis.Kis("SECRETKEY", "S2", False, Bad())._login()
    assert "SECRETKEY" not in str(e.value) and e.value.__cause__ is None


@pytest.fixture(autouse=True)
def _no_real_token(monkeypatch, tmp_path):
    """시험이 실제 보관 폴더를 건드리지 않게."""
    monkeypatch.setattr(kis, "TOKEN", tmp_path / "kis_token.bin")


def test_intraday_flow(market, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "CACHE", tmp_path); monkeypatch.setattr(scan, "run", lambda live: export.scan(market))
    sent = []; monkeypatch.setattr(telegram, "send", lambda t: sent.append(t) or True)
    class At(datetime):
        t = "11:40"
        @classmethod
        def now(cls, tz=None): return datetime.fromisoformat(f"2026-12-16T{cls.t}").replace(tzinfo=news.KST)
    monkeypatch.setattr(scan, "datetime", At)
    monkeypatch.delenv("KIS_APP_KEY", raising=False); assert scan.intraday() is False
    monkeypatch.setenv("KIS_APP_KEY", "a"); monkeypatch.setenv("KIS_APP_SECRET", "b")
    assert scan.intraday() and not sent                       # 장중 실행은 시세만 새로 만듦
    naps = []; monkeypatch.setattr(scan.time, "sleep", lambda s: naps.append(s)); monkeypatch.setattr(scan, "config", type("C", (), dict(HOLIDAYS=set(), clock=staticmethod(config.clock))))
    hi = []; monkeypatch.setattr(scan, "Kis", lambda: type("K", (), dict(hello=lambda self: hi.append(1)))())
    At.t = "14:02"; assert scan.overnight() and naps == [45 * 60] and len(sent) == 1 and "<b>오버나잇</b>" in sent[0] and "<b>스윙</b>" in sent[0] and "<b>주도 테마</b>" not in sent[0]
    assert scan.overnight() is False and len(sent) == 1        # 하루 한 번
    At.t = "15:30"; (tmp_path / "marks" / "overnight.json").unlink(); assert scan.overnight() is False
    At.t = "16:00"; assert scan.intraday() is False
    # 장 마감 뒤 확정 추천
    monkeypatch.setattr(scan, "run", lambda live=False, final=False: export.scan(market)); sent.clear(); naps.clear()
    At.t = "13:00"; assert scan.closing() is False
    At.t = "15:12"; assert scan.closing() and naps == [30 * 60] and len(sent) == 1 and "<b>스윙</b>" in sent[0] and "<b>오버나잇</b>" not in sent[0]
    assert len(hi) == 2                                       # 기다리기 전에 증권사에 닿는지 확인
    assert scan.closing() is False and scan.mark("close")["swing"] == export.scan(market)["gate"]["swing"][:config.PICK_N]


def test_evening_keeps_the_picks_already_sent(market):
    r = export.scan(market)
    a = r["picks"]["swing"][3]
    scan.pin(r, dict(day="2000-01-01", lead=[], swing=[a])); assert r["picks"]["swing"][3] == a
    scan.pin(r, dict(day=r["asof"], lead=[], swing=[a, "999999"]))
    assert r["gate"]["swing"] == [a] and r["picks"]["swing"][0] == a and len(r["picks"]["swing"]) == config.RESERVE_N == len(set(r["picks"]["swing"]))
    pins = dict(lead=[], swing=[a], cut=[])
    r["news"] = dict(stocks=[dict(c=a, d=-1, s=2, a=-1, t="<유상증자>", u="u")])
    text, gone = telegram.late_news(r, pins); assert gone == [a] and "&lt;유상증자&gt;" in text
    assert telegram.late_news(r, pins | dict(cut=gone)) == ("", [])


def test_record_scores_the_overnight_list_people_got(market):
    r = export.scan(market); rec = dict(days=[], rows=[]); c = r["picks"]["overnight"][2]
    late = dict(day=r["asof"], at="2026-12-17 14:53", rows=[[c, 55.0, 1, 2]])
    day = datetime.strptime(r["asof"], "%Y-%m-%d").replace(hour=16)
    assert record.add(rec, r, day, late) and [x["c"] for x in rec["rows"] if x["k"] == "overnight"] == [c]
    assert rec["late"][r["asof"]]["close"] == r["gate"]["overnight"] and any(x["k"] == "swing" for x in rec["rows"])
    assert record.add(rec, r, day, late | dict(rows=[])) and not [x for x in rec["rows"] if x["k"] == "overnight"]      # 쉬라고 알린 날은 채점할 것이 없음
    assert record.add(rec, r, day, late | dict(day="2000-01-01")) and [x["c"] for x in rec["rows"] if x["k"] == "nightc"] == r["gate"]["overnight"]      # 알림을 못 보낸 날은 성적에 넣지 않음
    assert not [x for x in rec["rows"] if x["k"] == "overnight"]


def test_overnight_screen_shows_the_alerted_list(market):
    r = export.scan(market); day = datetime.strptime(r["asof"], "%Y-%m-%d").replace(hour=16); c, other = r["picks"]["overnight"][2], r["picks"]["overnight"][0]
    r["gate"]["overnight"] = [other]; rec = dict(days=[], rows=[]); q = record.SCORED.index("overnight")
    record.add(rec, r, day, dict(day=r["asof"], at=r["asof"] + " 14:47", rows=[[c, 55.0, 1, 2]])); record.alerted(rec, r)
    assert r["gate"]["overnight"] == [c] and r["picks"]["overnight"][0] == c and other in r["picks"]["overnight"] and r["sent"] == dict(at="14:47", c=[c])
    assert r["detail"][c]["overnight"]["p"][1:] == [1, 2] and next(s for s in r["stocks"] if s[0] == c)[12][q] == 55.0
    r["gate"]["overnight"] = [other]; rec = dict(days=[], rows=[]); record.add(rec, r, day, dict(day=r["asof"], at="", rows=[])); record.alerted(rec, r); assert r["gate"]["overnight"] == [] and r["sent"]["c"] == []      # 쉬라고 알린 날은 쉼
    r["gate"]["overnight"] = [other]; rec = dict(days=[], rows=[]); record.add(rec, r, day); record.alerted(rec, r); assert r["gate"]["overnight"] == [other] and r["sent"] is None


def test_late_open_day():
    """해마다 첫 거래일은 10시에 엽니다."""
    from scanner import pace, quotes, preopen
    d = "2027-01-04"; at = lambda t, day=d: datetime.fromisoformat(f"{day}T{t}").replace(tzinfo=news.KST)
    assert config.late(d) == 60 and config.late("2027-01-05") == 0 and config.clock("08:50", d) == "09:50" and config.clock("09:00", "2027-01-05") == "09:00"
    for f in (quotes.market_open, scan.market_open):
        assert not f(at("09:30")) and f(at("10:01")) and f(at("09:30", "2027-01-05"))
    assert pace.share("10:07", d) < .1 < pace.share("10:07", "2027-01-05") and abs(pace.share("15:30", d) - pace.share("15:30")) < 1e-9
    assert longterm.slot(at("10:05"))[1] == "장 시작" and longterm.slot(at("09:10")) is None and longterm.slot(at("09:10", "2027-01-05"))[1] == "장 시작"
    assert telegram._auction(d) == "9:30~10:00" and telegram._open(d) == "10시" and telegram._auction("2027-01-05") == "8:30~9:00" and telegram._slow("2027-01-05") == []
    html = (Path(__file__).parents[1] / "site" / "index.html").read_text(encoding="utf-8")
    assert json.loads(re.search(r"const LATE=(\{.*?\})", html).group(1).replace("'", '"')) == config.OPENS      # 화면과 계산이 같은 날을 봄


def test_live_scoring_follows_what_people_can_do():
    row = lambda k="swing", **a: dict(d="2026-12-16", at="", k=k, r=1, c="A", n="A", px=33000, e=32800, s=26000, t=36000, st="대기", w=list(config.SWING_STEPS)) | a
    # 나스닥이 크게 빠진 아침에는 살 가격보다 높게 시작해도 시가에 삼(스윙만)
    for v, k, st in ((-2., "swing", "보유"), (-1., "swing", "미체결"), (-2., "lead", "미체결")):
        rec = dict(days=["2026-12-16"], rows=[row(k)], us={"2026-12-16": v}); record.score(rec, zone_market([33000, 34000])); assert rec["rows"][0]["st"] == st and rec["rows"][0].get("mo") == (1 if st == "보유" else None)
    late = dict(days=["2026-12-16"], rows=[row()]); record.score(late, zone_market([33000, 34000])); assert late["rows"][0]["st"] == "미체결"
    late["us"] = {"2026-12-16": -2.}; record.score(late, zone_market([33000, 34000])); assert late["rows"][0]["st"] == "보유" and late["rows"][0]["b"] == 34000 and "z" not in late["rows"][0]      # 나스닥 값이 늦게 와도 다시 채점
    rec = dict(days=["2026-12-24", "2026-12-28"], rows=[]); C = [["2026-12-23", 100.], ["2026-12-24", 98.]]
    record.nasdaq(rec, C, None); assert rec["us"] == {}                                    # 28일 아침 전 값이 다 나왔는지 모르면 기다림
    record.nasdaq(rec, C + [["2026-12-28", 99.]], dict(d="2026-12-28", us="2026-12-28", v=1.02)); assert rec["us"] == {"2026-12-24": -2., "2026-12-28": 1.02}
    # 판 값은 실제로 낼 수 있는 호가. 예전에 적은 것도 한 번에 바로잡음
    rec = dict(days=["2026-12-16"], rows=[row()]); record.score(rec, zone_market([33000, 31550, 31550], [33000, 31560, 34700])); x = rec["rows"][0]; assert x["st"] == "목표" and risk.to_tick(x["x"]) == x["x"] and x["ret"] == pytest.approx(x["x"] / x["b"] - 1 - config.ROUND_TRIP, abs=1e-4)
    old = dict(rows=[dict(st="목표", b=31550, x=33284, ret=.0506), dict(st="시가", b=100, x=101, ret=0.)]); assert record.tidy(old) == 1 and old["rows"][0]["x"] == 33250 and record.tidy(old) == 0
    # 거래가 멈추면 다시 열린 첫 시가에
    nan = np.nan; m = zone_market([33000, nan, nan, 30000]); rec = dict(days=["2026-12-16"], rows=[row("overnight", e=33000)])
    record.score(rec, zone_market([33000, nan, nan])); assert rec["rows"][0]["st"] == "보유"
    record.score(rec, m); assert rec["rows"][0]["st"] == "시가" and rec["rows"][0]["x"] == 30000 and rec["rows"][0]["xd"] == "2026-12-19"
    O = np.array([[100.], [100.], [100.], [100.], [100.], [100.], [nan], [nan], [90.]]); assert backtest.swing_exit(O, O + 1, O - 1, 0, 1, 8, 50, 150) == (90., "기간", 8) and backtest.swing_exit(O, O + 1, O - 1, 0, 1, 7, 50, 150) is None
    from scanner import surge
    O[5] = nan; assert surge.result(O, O + 1, O - 1, O, 0, 1, 8, (.15, .11, 5)) == (-.10, "기간", 8) or surge.result(O, O + 1, O - 1, O, 0, 1, 8, (.15, .11, 5))[2] == 8


def test_picks_told_not_to_buy_are_not_scored():
    """추천한 뒤 아침까지 악재가 나와 사지 말라고 알린 종목은 취소로 적고 성적에 넣지 않습니다."""
    N = [dict(c="A", d=-1, s=1, a=-5, t="최대주주 변경"), dict(c="B", d=-1, s=2, a=0, t="유상증자결정"), dict(c="C", d=1, s=2, a=0, t="공급계약")]
    g = telegram.barred(N); assert set(g["lim"]) == {"A", "B"} and set(g["big"]) == {"B"}
    row = lambda k, c, st="대기": dict(d="2026-12-16", at="", k=k, r=1, c=c, n=c, px=1000, e=1000, s=800, t=1100, st=st)
    rec = dict(days=["2026-12-16"], rows=[row("lead", "A"), row("surge", "A"), row("surge", "B"), row("swing", "C"), row("overnight", "B"), row("swing", "B", "보유"), row("lead0", "B")])
    assert record.cancel(rec, "2026-12-15", g) == 0 and record.cancel(rec, "2026-12-16", g) == 3
    assert [x["st"] for x in rec["rows"]] == ["취소", "대기", "취소", "대기", "대기", "보유", "취소"] and rec["rows"][0]["no"] == "최대주주 변경"
    record.score(rec, zone_market([1000, 990])); assert rec["rows"][0]["st"] == "취소" and "b" not in rec["rows"][0]
    v = record.view(rec); assert v["sum"]["lead"]["cut"] == 1 and v["sum"]["lead"]["miss"] == 0 and v["sum"]["surge"]["cut"] == 1 and not [x for x in v["deals"] if x[1] == "lead"]


def test_one_account_for_all_methods():
    m = zone_market([10000, 10000, 10500, 11000]); base = dict(at="", c="A", n="A", px=10000, r=1, s=8000, t=11000, e=10000)
    rec = dict(days=["2026-12-16"], rows=[base | dict(d="2026-12-16", k="lead", b=10000, x=11000, xd="2026-12-18", ret=.0957, st="목표"), base | dict(d="2026-12-16", k="swing", b=10000, x=11000, xd="2026-12-18", ret=.0957, st="목표")])
    a = record.account(rec, m); q = int(100000 / (2000 * config.SWING_SIZE + 10000 * config.ROUND_TRIP))
    assert a["n"] == 1 and a["same"] == 1 and a["now"] == round(1e7 + q * 10000 * .0957) and a["hold"] == 0 and len(a["curve"]) == 3      # 같은 종목은 한 번만
    many = dict(days=[], rows=[base | dict(d="2026-12-16", k="overnight", c=str(k), r=k, s=9900, b=10000, ret=0., st="보유") for k in range(5)]); a = record.account(many, m)
    assert a["n"] == 4 and a["short"] >= 1 and a["cash"] >= 0 and a["hold"] == 4                      # 한 종목 30%까지, 현금이 떨어지면 못 삼
    assert record.account(dict(days=[], rows=[]), m)["now"] == 10_000_000


def test_one_account_uses_the_new_shares_and_keeps_holding():
    """2027-01-04부터 산 것은 방식마다 정한 몫으로 사고, 팔기로 한 아침에 또 고른 급등은 팔지 않고 이어 듭니다(주식 수 그대로, 비용 한 번)."""
    from types import SimpleNamespace
    days = ["2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07"]; C = pd.DataFrame({c: [10000., 10000., 12000., 13000.] for c in "ABCD"}, days); m = SimpleNamespace(dates=days, px=dict(Close=C))
    R, base = list(surge_rule()), dict(at="", px=10000, r=1, st="보유", ret=0.)
    one = lambda k, c, d, **z: base | dict(d=d, k=k, c=c, n=c, b=10000) | (dict(e=10000, s=7500, t=11000) if k != "surge" else dict(ru=R)) | z
    a = record.account(dict(days=[], rows=[one("surge", "A", days[0]), one("lead", "B", days[0]), one("swing", "C", days[0]), one("overnight", "D", days[0])]), m)
    assert a["cash"] == 1e7 - 1e4 * (80 + 100 + 100 + 300) and a["n"] == 4 and a["roll"] == 0
    old = one("surge", "A", "2026-12-28", st="기간", x=12000, xd=days[2], ret=round(.2 - config.ROUND_TRIP, 4), b=10000); new = one("surge", "A", days[1], b=12000, ret=round(13000 / 12000 - 1 - config.ROUND_TRIP, 4))
    a = record.account(dict(days=[], rows=[old, new]), m); q = int(100000 / (1200 + 10000 * config.ROUND_TRIP))      # 12월 29일에 산 것은 예전 수량(한 번에 잃을 돈 1%)
    assert a["roll"] == 1 and a["same"] == 0 and a["n"] == 1 and a["cash"] == int(1e7 - q * 1e4) and a["curve"][-1][1] == round(1e7 - q * 1e4 + q * (13000 - 12000 * config.ROUND_TRIP))
    v = record.view(dict(days=[], rows=[old, new]))["deals"]; assert v[1][9].get("cn") == 1 and v[0][9].get("cp") == 1 and "cp" not in v[1][9]
    assert record.account(dict(days=[], rows=[old, new | dict(d="2027-01-04")]), m)["roll"] == 0 and not record.rolled(old | dict(st="목표"), new, days[2]) and record.rolled(old | dict(st="손절", hw="종가"), new, days[2])      # 목표에 닿아 판 것, 다른 날 아침은 이어 드는 것이 아님


def surge_rule():
    from scanner import surge
    return surge.RULE


def test_shield_turns_on_below_and_off_above(tmp_path, monkeypatch):
    """시장이 20일 평균보다 1% 넘게 낮게 끝나면 켜고 1% 넘게 높으면 끔. 그 사이에서는 그대로."""
    from datetime import datetime as dt
    from scanner import shield
    d = [str(x)[:10] for x in pd.bdate_range("2026-06-01", periods=90)]; up = pd.Series(100. * 1.002 ** np.arange(90), d)
    v = shield.walk(up, up); assert v["on"] == 0 and v["d"] == d[-1] and .015 < v["gap"] < .025
    c = up.copy(); c.iloc[-2:] *= .93; v = shield.walk(c, c); assert v["on"] == 1 and v["since"] == d[-2] and v["gap"] < -.01
    c = up.copy(); c.iloc[-5] *= .93; c.iloc[-4:] = c.rolling(20).mean().iloc[-4:] * 1.003; assert shield.walk(c, c)["on"] == 1                # 살짝 올라온 것만으로는 끄지 않음
    assert shield.walk(up[:40], up[:40]) is None
    monkeypatch.setattr(shield, "FILE", tmp_path / "s.json"); now = dt(2026, 10, 2, 19); calls = []
    day = d[-1]; load = lambda code: calls.append(code) or c[c.index <= day]
    assert shield.today(day, dt.fromisoformat(day + " 15:45"), load) is None and not calls                                                       # 장이 막 끝난 때의 값은 쓰지 않음
    assert shield.today(day, dt.fromisoformat(day + " 19:10"), load)["on"] == 1 and shield.read(day)["d"] == day and len(calls) == 2 and shield.today(day, now, load)["on"] == 1 and len(calls) == 2
    assert shield.read("2030-01-01") is None
    r = dict(asof=day, shield=dict(d=day, since=day, on=1, gap=-.02)); assert "30%만큼" in "\n".join(telegram.shielded(r)) and telegram.shielded(dict(r, shield=dict(r["shield"], since=d[0]))) == [] and "모두 팝니다" in "\n".join(telegram.shielded(dict(r, shield=dict(r["shield"], on=0)))) and telegram.shielded(dict(asof=day)) == []


def test_index_additions_show_only_between_notice_and_change(monkeypatch, tmp_path):
    from datetime import datetime as dt
    from types import SimpleNamespace
    from scanner import joins
    days = ["2026-11-18", "2026-11-19", "2026-12-09", "2026-12-10", "2026-12-11"]; ev = [{"told": "2026-11-18", "in": "2026-12-11", "K": ["A", "Z"], "Q": ["B"]}]
    at = lambda n: SimpleNamespace(dates=days[:n], px={k: pd.DataFrame(dict(A=v, B=[x * 2 for x in v])[c][:n] for c in "AB").T.set_axis(list("AB"), axis=1).set_axis(days[:n]) for k, v in dict(Open=[100., 110., 120., 121., 90.], Close=[105., 115., 121., 132., 80.]).items()})
    see = lambda n: joins.view(days[n - 1], at(n), dict(A="에이", B="비"), ev)
    j = see(1); assert (j["buy"], j["sell"], j["on"]) == ("2026-11-19", "2026-12-10", "2026-12-11") and [x["c"] for x in j["rows"]] == ["A", "B"] and "b" not in j["rows"][0]
    j = see(4); assert j["rows"][0]["b"] == 110 and j["rows"][0]["r"] == .2 and see(5) is None and joins.view("2026-11-17", at(1), dict(A="에이"), ev) is None
    assert joins.events()[0]["told"] == "2026-11-18" and len(joins.events()[0]["Q"]) == 16
    r = dict(asof="2026-11-18", joins=see(1)); t = telegram.joined(r); assert "11/19(목) 아침 시가" in t and "12/10(목) 종가" in t and "에이" in t and "5번은 손실" in t
    sent = []; box = {}; monkeypatch.setattr(scan.telegram, "send", lambda t, **k: sent.append(t) or True); monkeypatch.setattr(scan, "mark", lambda n, v=None: box.__setitem__(n, v) if v is not None else box.get(n, {}))
    scan.send_joins(r, dt(2026, 11, 18, 19, 30)); scan.send_joins(r, dt(2026, 11, 18, 22)); assert len(sent) == 1 and box["joins_sent"]["told"] == "2026-11-18"; box.clear(); scan.send_joins(r, dt(2026, 11, 19, 9, 1)); scan.send_joins(dict(asof="x"), dt(2026, 11, 18, 19)); assert len(sent) == 1


def test_holding_alerts(monkeypatch, tmp_path):
    monkeypatch.setattr(hold, "FILE", tmp_path / "h" / "hold.bin"); monkeypatch.setenv("TELEGRAM_TOKEN", "T"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "7")
    msg = lambda i, t, who=7: dict(update_id=i, message=dict(chat=dict(id=who), text=t)); box = []
    monkeypatch.setattr(telegram, "updates", lambda off: [m for m in box if m["update_id"] >= off])
    out = []; say = lambda t: out.append(t) or True; till = f"{datetime.now() + timedelta(days=9):%y%m%d}"      # 날짜를 박아 두면 그날부터 실패함
    box += [msg(1, f"/start h_005930_100_90_110_{till}", who=8), msg(2, f"/start h_005930_100_90_110_{till}"), msg(3, f"/start h_000660_100_110_90_{till}"), msg(4, "안녕")]
    b = hold.load(); hold.listen(b, say)
    assert list(b["items"]) == ["005930"] and b["off"] == 5 and "가격이 맞지" in out[0] and "목록" in out[1]
    hold.save(b); assert hold.load() == b and b"005930" not in hold.FILE.read_bytes()
    on = b["items"]["005930"]["on"]; Q = lambda hi, lo, p: lambda codes: pd.DataFrame(dict(Name=["삼성전자"], High=[hi], Low=[lo], Close=[p]), index=["005930"])
    out.clear(); hold.check(b, Q(120, 80, 100), on, say); assert len(out) == 1 and "켰습니다" in out[0]         # 등록 전에 찍힌 고가·저가로는 알리지 않음
    hold.check(b, Q(120, 80, 100), on, say); assert len(out) == 1
    b2 = json.loads(json.dumps(b)); hold.check(b2, Q(121, 80, 105), on, say); assert "팔 가격에 닿았습니다" in out[-1] and not b2["items"]
    b2 = json.loads(json.dumps(b)); hold.check(b2, Q(105, 89, 95), "2099-01-02", say); assert "손절가에 닿았습니다" in out[-1] and "-5.0%" in out[-1] and not b2["items"]
    hold.check(b, Q(105, 95, 99), "2099-01-02", say); assert "정리하는 날" in out[-1]; n = len(out)
    hold.check(b, Q(105, 95, 99), "2099-01-02", say); assert len(out) == n
    box.append(msg(9, "목록")); box.append(msg(10, "끄기 삼성전자")); hold.listen(b, say); assert "삼성전자" in out[-2] and not b["items"] and "껐습니다" in out[-1]


def test_holding_alerts_wait_for_the_close(monkeypatch, tmp_path):
    """손절을 종가로 확인하는 종목(급등): 장중에는 바로 파는 값(-12%)에서만, 장이 끝난 뒤 종가가 손절가 이하면 다음 거래일 아침에 팔라고 알립니다. 정리할 종목도 전날 저녁에 미리."""
    monkeypatch.setattr(hold, "FILE", tmp_path / "h" / "hold.bin"); monkeypatch.setenv("TELEGRAM_TOKEN", "T"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "7")
    box = [dict(update_id=1, message=dict(chat=dict(id=7), text="/start h_005930_10000_9000_11500_270112_c8800"))]; monkeypatch.setattr(telegram, "updates", lambda off: [m for m in box if m["update_id"] >= off])
    out = []; say = lambda t: out.append(t) or True; Q = lambda hi, lo, p: lambda codes: pd.DataFrame(dict(Name=["삼성전자"], High=[hi], Low=[lo], Close=[p]), index=["005930"])
    b = dict(off=0, items={}); hold.listen(b, say); x = b["items"]["005930"]; assert x["c"] == 8800 and x["s"] == 9000 and "w" not in x and "f" not in x
    x["on"] = "2027-01-05"; hold.check(b, Q(10100, 9900, 10000), "2027-01-06", say); assert "9,000원(종가로 확인), 장중 8,800원이면 바로" in out[-1]; n = len(out)
    hold.check(b, Q(10100, 8900, 9500), "2027-01-06", say); assert len(out) == n and b["items"]                                       # 장중 -11%였다가 돌아온 날은 알리지 않음
    c = json.loads(json.dumps(b)); hold.check(c, Q(10100, 8800, 9500), "2027-01-06", say); assert "바로 파는 값까지 밀렸습니다" in out[-1] and "장중 손절선 8,800원" in out[-1] and not c["items"]
    c = json.loads(json.dumps(b)); hold.check(c, Q(11500, 9900, 11400), "2027-01-06", say); assert "팔 가격에 닿았습니다" in out[-1] and not c["items"]; n = len(out)
    c = json.loads(json.dumps(b)); hold.check(c, Q(10100, 8900, 9000), "2027-01-08", say, True, True); assert "종가가 손절가 이하로 끝났습니다" in out[-1] and "1/11(월) 아침 시가" in out[-1] and not c["items"]; n = len(out)
    c = json.loads(json.dumps(b)); hold.check(c, Q(10100, 8900, 9010), "2027-01-06", say, False, True); hold.check(c, Q(10100, 8900, 9000), "2027-01-06", say, False, True); assert len(out) == n and c["items"]      # 하루 한 번만 봄
    hold.check(b, Q(10100, 9900, 10000), "2027-01-11", say, False, True); assert "다음 거래일 아침에 정리하는 종목" in out[-1] and "1/12(화) 아침 시가" in out[-1] and b["items"]; n = len(out)
    hold.check(b, Q(10100, 9900, 10000), "2027-01-11", say, True, True); assert len(out) == n; hold.check(b, Q(10100, 9900, 10000), "2027-01-12", say); assert "정리하는 날입니다" in out[-1]
    old = dict(off=0, items={"005930": dict(n="", e=10000, s=9000, t=12000, out="2027-01-14", on="2026-12-31")}); n = len(out); hold.check(old, Q(10100, 9900, 10000), "2027-01-13", say, True, True); assert len(out) == n      # 예전 규칙(마지막 날 종가)은 그대로


def test_live_holiday_is_detected(market, monkeypatch):
    n = len(market.dates)
    class B:
        def quotes(self, codes, log=None):
            q = pd.DataFrame({k: market.px[k].iloc[-1] for k in data.FIELDS}); q["base"] = q.Close; return q
    monkeypatch.setattr(scan, "broker", lambda: B()); monkeypatch.setattr(data, "update", lambda: None); monkeypatch.setattr(data, "load", lambda: market)
    with pytest.raises(scan.Closed): scan.run(live=True)


# ── 실전 채점 ─────────────────────────────────────
from scanner import record


def rec_result(asof="2026-12-16"):
    d = dict(p=[100, 90, 105])
    return dict(mode="close", asof=asof, cfg=dict(pick=5, lead=3), stocks=[[c, n, "Q", 102] + [0] * 8 + [[75., 51., 40.]] for c, n in (("A", "가"), ("B", "나"))], gate=dict(lead=[], swing=["A", "B"], overnight=["A"]),
                detail=dict(A=dict(swing=d, overnight=dict(p=[102, 98, 106])), B=dict(swing=d)))


def test_record_is_written_once_and_only_before_open():
    r, rec = rec_result(), dict(days=[], rows=[])
    at = lambda s: datetime.fromisoformat(s)
    assert not record.add(rec, r, at("2026-12-17T08:30")) and not rec["rows"]           # 동시호가가 시작된 뒤에는 적지 않음
    assert record.add(rec, r, at("2026-12-16T22:00")) and len(rec["rows"]) == 3
    r["detail"]["A"]["swing"]["p"] = [1, 1, 1]
    assert record.add(rec, r, at("2026-12-17T01:00")) and len(rec["rows"]) == 3 and rec["days"] == ["2026-12-16"]      # 장 시작 전에는 확정 종가로 다시 계산한 목록으로 바꿈
    old = [dict(x) for x in rec["rows"]]
    assert not record.add(rec, r, at("2026-12-17T08:31")) and rec["rows"] == old                # 장이 열리면 고치지 않음
    assert record.deadline("2026-12-18") == datetime(2026, 12, 21, 8, 30)                # 금요일 목록은 월요일 아침까지
    assert not record.add(rec, dict(r, mode="live", asof="2026-12-17"), at("2026-12-17T15:00"))


def test_record_scores_with_real_prices():
    days = ["2026-12-16", "2026-12-17", "2026-12-18"]
    P = {"Open": [[101, 101], [98, 101], [103, 100]], "High": [[103, 103], [101, 102], [104, 101]], "Low": [[100, 100], [97, 100], [101, 99]], "Close": [[102, 102], [100, 101], [103, 100]]}
    m = lambda n, f=1.: data.Market({k: pd.DataFrame(np.array(v[:n], float) * f, days[:n], ["A", "B"]) for k, v in P.items()}, None)
    rec = dict(days=[], rows=[]); record.add(rec, rec_result(), datetime(2026, 12, 16, 22)); frozen = [(x["e"], x["s"], x["t"], x["at"]) for x in rec["rows"]]
    record.score(rec, m(1)); assert {x["st"] for x in rec["rows"]} == {"대기"}
    record.score(rec, m(2)); a, b, o = rec["rows"]
    assert (a["st"], a["b"]) == ("보유", 98) and b["st"] == "미체결" and o["st"] == "시가" and o["ret"] == pytest.approx(98 / 102 - 1 - config.ROUND_TRIP, abs=1e-4)
    record.score(rec, m(3)); assert a["st"] == "목표" and a["ret"] == pytest.approx(103 / 98 - 1 - config.ROUND_TRIP, abs=1e-4) and a["xd"] == days[2]
    assert frozen == [(x["e"], x["s"], x["t"], x["at"]) for x in rec["rows"]]             # 추천 내용은 그대로
    v = record.view(rec)["sum"]["swing"]; assert (v["n"], v["win"], v["miss"]) == (1, 1.0, 1)
    again = dict(days=[], rows=[]); record.add(again, rec_result(), datetime(2026, 12, 16, 22)); record.score(again, m(3, .2))
    assert again["rows"][0]["st"] == "목표" and again["rows"][0]["b"] == 98                # 액면분할이 있어도 같은 결과


def test_us_index_file_skips_holidays():
    from scanner import us
    assert us.parse("observation_date,NASDAQCOM\n2026-12-11,23587.960\n2026-12-12,\n2026-12-14,23308.750\n") == [["2026-12-11", 23587.96], ["2026-12-14", 23308.75]]


def test_filed_titles():
    f = news.filed
    assert f("주요사항보고서(유상증자결정)")[:2] == (-1, 2) and f("주권매매거래정지 (투자자 보호)")[:2] == (-1, 2)
    assert f("[기재정정]주요사항보고서(유상증자결정)") == (0, 1, 0)
    assert f("주요사항보고서(자기주식취득신탁계약해지결정)") == (0, 1, 0)       # 예전에는 큰 악재로 잘못 나눔
    assert f("주요사항보고서(자기전환사채만기전취득결정)") == (0, 1, 0)
    assert f("주요사항보고서(자기주식취득결정)") == (1, 1, 0) and f("단일판매ㆍ공급계약체결") == (1, 1, 0)
    assert f("최대주주변경") == f("타법인주식및출자증권취득결정") == f("투자판단관련주요경영사항 (임상시험 결과)") == (-1, 1, -5)
    assert f("단일판매ㆍ공급계약해지") == (-1, 1, 0)
    assert f("기타경영사항(자율공시) (배당기준일 안내)") is None and f("유상증자또는주식관련사채등의발행결과(자율공시)") is None


def test_bad_filing_is_never_crowded_out(monkeypatch):
    bad = {"900001": [dict(t="공시: 유상증자결정", d=-1, s=2, w="2026-12-13", n="DART 공시", v=1, u="u")]}
    dull = {f"{c:06d}": [dict(t="공시: 조회공시", d=0, s=1, w="2026-12-15", n="DART 공시", v=1, u=f"u{c}")] for c in range(500)}
    monkeypatch.setattr(news, "dart", lambda now: {**dull, **bad}); monkeypatch.setattr(news, "rss", lambda *a: [])
    n = news.gather({c: "가나" for c in [*dull, *bad]}, NOW)
    assert sum(x["c"] == "900001" for x in n["stocks"]) == 1 and len(n["stocks"]) == 101


def test_pack_round_trip():
    o, h, l, c, v = (np.array(a, float) for a in ([10, np.nan, 12], [13, np.nan, 14], [9, np.nan, 11], [11, np.nan, 13], [5000, np.nan, 12345]))
    unit, po, ph, pl, pc, pv = export.pack(o, h, l, c, v)
    assert pc == [11, None, 2] and po == [-1, None, -1] and ph == [2, None, 1] and pl == [-2, None, -2] and pv[2] * unit == 12340 or pv[2] * unit == 12345


def test_yearly_adjusts_splits():
    from scanner import years
    row = lambda d, o, h, l, c, chg, v: dict(Date=d, Code="A", Open=o, High=h, Low=l, Close=c, Changes=chg, Volume=v)
    raw = pd.DataFrame([row("2026-01-02", 1000, 1100, 900, 1000, 0, 10), row("2026-06-01", 200, 260, 190, 250, 50, 100)])     # 5대 1 액면분할
    t, last = years.yearly(raw, pd.Series({"A": 1000.0}))
    assert list(t.loc["A", ["o", "h", "l", "c", "v"]]) == [200, 260, 180, 250, 150] and abs(t.loc["A", "link"] - .2) < 1e-9 and last["A"] == 250


def test_minutes_to_five(monkeypatch):
    monkeypatch.setattr(kis.time, "sleep", lambda s: None)
    k = kis.Kis("a", "b", False, object()); calls = []
    every = [f"{t // 60:02d}{t % 60:02d}00" for t in range(540, 931)]
    def get(path, q):
        calls.append(q["FID_INPUT_HOUR_1"]); assert path in kis.ALLOWED
        ts = [t for t in every if t <= q["FID_INPUT_HOUR_1"]][-120:]
        return dict(output2=[dict(stck_bsop_date="20261215", stck_cntg_hour=t, stck_oprc="10", stck_hgpr="12", stck_lwpr="9", stck_prpr="11", cntg_vol="1") for t in ts[::-1]])
    monkeypatch.setattr(k, "get", get)
    b = k.minutes("005930", "20261215")
    assert len(b) == 79 and b[0] == ["0900", 10, 12, 9, 11, 5] and b[-1][0] == "1530" and sum(x[5] for x in b) == 391 and len(calls) == 4


def test_live_results_only_lower_the_odds():
    from scanner import record
    def case(wins, n):
        rec = dict(days=["d"], rows=[dict(k="swing", st="목표", pr=75., ret=.02 if q < wins else -.05) for q in range(n)])
        r = dict(stocks=[["000001"] + [0] * 11 + [[75., 51., 40.]]], detail={"000001": dict(lead=dict(pr=70.))})
        return record.adjust(rec, r), r
    cut, r = case(20, 40)                                       # 실전 50% < 예상 75% → 25%p 차이의 40%
    assert cut["swing"] == -10. and r["stocks"][0][12] == [65., 51., 40.] and r["detail"]["000001"]["lead"]["pr"] == 70.
    assert case(40, 40)[0]["swing"] == 0 and case(0, config.LIVE_MIN - 1)[0]["swing"] == 0


def test_deadline_skips_holidays():
    from scanner import record
    assert str(record.deadline("2026-12-30"))[:16] == "2027-01-04 09:30" and str(record.deadline("2026-12-24"))[:10] == "2026-12-28"


def test_finance_trailing_year_and_dates():
    from scanner import finance as F
    row = lambda acc, cur, cum=None, prev=None, pcum=None, no="20261114000001", fs="CFS": dict(stock_code="A", rcept_no=no, fs_div=fs, account_nm=acc, thstrm_amount=cur, thstrm_add_amount=cum, frmtrm_amount=prev, frmtrm_add_amount=pcum)
    E8 = 10 ** 8
    q3 = F.parse([row("영업이익", f"{-5 * E8:,}", f"{-20 * E8:,}", "0", f"{10 * E8:,}"), row("영업이익", "1", "1", "1", "1", fs="OFS"), row("부채총계", f"{30 * E8:,}"), row("자본총계", f"{60 * E8:,}")])
    an = F.parse([row("영업이익", f"{15 * E8:,}", no="20260315000001")])
    got = F.build({(2026, "11014", 3): q3, (2025, "11011", 4): an})["A"]
    assert got == [["2026-03-15", 15, None, None], ["2026-11-14", -15, None, 50]]             # -20 + 15 - 10
    assert F.losses({"A": got}, "2026-11-13") == set() and F.losses({"A": got}, "2026-11-14") == {"A"}
    assert [p[2] for p in F.periods(date(2026, 12, 16))] == [3, 2, 1, 4] and F.periods(date(2026, 12, 16))[-1][0] == 2025


def test_loss_makers_leave_leading_theme_only(market):
    a = export.scan(market)
    if not a["picks"]["lead"]:
        pytest.skip("강한 무리가 없는 시험 자료")
    c = a["picks"]["lead"][0]
    b = export.scan(market, fin={c: [["2000-01-01", -1, 1, 1]]})
    assert c not in b["picks"]["lead"] and b["picks"]["swing"] == a["picks"]["swing"] and b["detail"][c]["fin"][1] == -1


def test_insider_summary_skips_first_reports():
    from scanner import finance as F
    r = lambda d, have, ch: dict(rcept_dt=d, sp_stock_lmp_cnt=have, sp_stock_lmp_irds_cnt=ch)
    rows = [r("2026-12-01", "1,500", "500"), r("2026-12-03", "900", "-100"), r("2026-12-05", "7,000", "7,000"), r("2026-01-01", "10", "5"), r("2026-12-06", "10", "0")]
    assert F.holdings(rows, "2026-10-17") == [1, 1, 400, "2026-12-03"] and F.holdings(rows[2:], "2026-10-17") is None


def test_there_is_always_a_pick():
    from scanner import model
    codes = [f"{q:06d}" for q in range(20)]
    t = pd.DataFrame(dict(s=range(20, 0, -1), prob=.6, conf=.1, gate=False), index=codes)
    g = model.daily(t, "swing", {"000000", "000003"})
    assert list(g.index[g.gate]) == ["000001", "000002"] and g.prob["000001"] == model.CAL["swing"]["rest"]["win"] and g.prob["000000"] == .6
    assert not model.daily(t, "overnight").gate.any()                          # 오버나잇은 확신 종목이 없으면 쉼
    t.loc["000003", "gate"] = t.loc["000009", "gate"] = True                 # 5위 안에 확신 높은 종목이 있으면 그 종목만
    assert list(model.daily(t, "swing", {"000000"}).query("gate").index) == ["000003"]
    t.loc[["000000", "000001", "000002"], "gate"] = True; t.loc["000002", "conf"] = .9; t.loc["000000", "conf"] = .5   # 넘은 종목이 많으면 확신 높은 2종목만
    assert list(model.daily(t, "swing").query("gate").index) == ["000000", "000002"]


def test_scan_never_leaves_a_day_empty(market):
    r = export.scan(market)
    assert r["gate"]["swing"] and set(r["gate"]["overnight"]) <= set(r["picks"]["overnight"]) and set(r["gate"]["swing"]) <= set(r["picks"]["swing"])


def test_unfinished_day_is_not_used_as_close(monkeypatch, tmp_path):
    import os, time as tm
    from datetime import timezone
    K, day = data.KST, date(2026, 12, 16)
    monkeypatch.setattr(data, "CACHE", tmp_path)
    f = tmp_path / f"{day}.csv.gz"; f.write_bytes(b"x")
    at = lambda *a: datetime(*a, tzinfo=K)
    os.utime(f, (at(2026, 12, 16, 16, 30).timestamp(),) * 2); assert not data._final(f, day)          # 그날 받은 파일은 다시 받음
    os.utime(f, (at(2026, 12, 17, 9, 0).timestamp(),) * 2); assert data._final(f, day)
    stamp = {}
    class P:
        def __init__(s, out): s.stdout = out
    monkeypatch.setattr(data.subprocess, "run", lambda cmd, **k: P(str(int(stamp["t"].timestamp()))))
    stamp["t"] = at(2026, 12, 16, 3, 16); assert not data._closed(day, at(2026, 12, 16, 21, 47))      # 새벽에 만든 빈 파일
    stamp["t"] = at(2026, 12, 16, 15, 4); assert not data._closed(day, at(2026, 12, 16, 21, 47))      # 장중 파일
    stamp["t"] = at(2026, 12, 16, 21, 26); assert data._closed(day, at(2026, 12, 16, 21, 47)) and not data._closed(day, at(2026, 12, 16, 15, 0))
    def broken(*a, **k): raise OSError
    monkeypatch.setattr(data.subprocess, "run", broken)
    assert not data._closed(day, at(2026, 12, 16, 21, 47)) and data._closed(day, at(2026, 12, 17, 1, 0))


def test_broker_close_fills_a_late_file(monkeypatch, tmp_path):
    """공개 종가 파일이 멈춘 날은 증권사 종가로 채우고, 파일이 올라오면 그쪽을 씁니다."""
    from datetime import datetime
    from types import SimpleNamespace
    K = data.KST
    at = lambda *a: datetime(*a, tzinfo=K)
    assert data.session(at(2026, 12, 24, 15, 0)) == "" and data.session(at(2026, 12, 24, 15, 50)) == "2026-12-24"
    assert data.session(at(2026, 12, 25, 10, 0)) == data.session(at(2026, 12, 28, 6, 0)) == "2026-12-24" and data.session(at(2026, 12, 28, 8, 0)) == ""
    monkeypatch.setattr(data, "CACHE", tmp_path)
    m = SimpleNamespace(info=pd.DataFrame(dict(Name=["가", "나"], Market="KOSPI", Dept="", Marcap=[10., 20.]), index=["000010", "000020"]))
    q = pd.DataFrame(dict(Open=1., High=3., Low=1., Close=[2., 0.], Volume=5., Amount=9., base=[1., 1.]), index=["000010", "000020"])
    data.keep_broker(m, q, "2026-12-24")
    r, _ = data._raw("2026-01-01")
    assert len(r) == 1 and r.iloc[0][["Date", "Code", "Close", "Changes", "Marcap", "Stocks"]].tolist() == ["2026-12-24", "000010", 2, 1, 20, 10]
    asked = []
    monkeypatch.setattr(data, "_official", lambda *a: None)
    monkeypatch.setattr(data, "_closed", lambda d, now=None: False)
    monkeypatch.setattr(data, "_download", lambda d: asked.append(d) or "ok")
    monkeypatch.setattr(data.config, "HISTORY_DAYS", 20)
    (tmp_path / "2026-12-24.csv.gz").write_bytes(b"x")                               # 장중에 만들어진 덜 끝난 파일
    os.utime(tmp_path / "2026-12-24.csv.gz", (at(2026, 12, 24, 15, 51).timestamp(),) * 2)      # 시험을 돌리는 날과 상관없게 받은 시각을 고정
    class T(datetime):
        @classmethod
        def now(cls, tz=None): return at(2026, 12, 25, 19, 7)
    monkeypatch.setattr(data, "datetime", T)
    data.update(date(2026, 12, 25), lambda s: None)
    assert date(2026, 12, 24) not in asked and not (tmp_path / "2026-12-24.csv.gz").exists() and data._broker("2026-12-24").exists()
    r["Close"] = 7
    r.drop(columns="Date").to_csv(tmp_path / "2026-12-24.csv.gz", index=False)      # 나중에 올라온 확정 파일
    assert data._raw("2026-01-01")[0].Close.tolist() == [7]


def test_empty_file_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "CACHE", tmp_path)
    class Rsp:
        status_code, content = 200, "Code,Name,Market,Dept,Close,Changes,Open,High,Low,Volume,Amount,Marcap,Stocks\n060310,3S,KOSDAQ,,-,,,,,,,,1\n".encode()
        def raise_for_status(s): pass
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: Rsp())
    assert data._download(date(2026, 12, 16)) == "none" and not list(tmp_path.iterdir())


def test_telegram_setup_and_timing(monkeypatch, capsys):
    from datetime import datetime
    K = news.KST
    assert telegram.due_day(datetime(2026, 12, 17, 22, 0, tzinfo=K)) == "2026-12-17"
    assert telegram.due_day(datetime(2026, 12, 18, 0, 20, tzinfo=K)) == "2026-12-17"          # 자정을 넘겨도 전날 목록
    assert telegram.due_day(datetime(2026, 12, 21, 9, 0, tzinfo=K)) == "2026-12-18"           # 월요일 아침이면 금요일
    assert telegram.clip("가" * 10) == "가" * 10
    t = telegram.clip("\n".join("<b>줄</b>" for _ in range(900))); assert len(t) <= 4000 and t.count("<b>") == t.count("</b>")
    sent = []
    monkeypatch.setattr(telegram, "send", lambda x, token=None, chat=None: sent.append((chat, x)) or True)
    monkeypatch.setattr(telegram, "find_chat", lambda token=None, wait=0: [("123456", "Chris")])
    monkeypatch.delenv("TELEGRAM_TOKEN", raising=False); monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert telegram.welcome() is False
    monkeypatch.setenv("TELEGRAM_TOKEN", "t"); assert telegram.welcome() is True
    assert sent[0][0] == "123456" and "123456" in sent[0][1] and "123456" not in capsys.readouterr().out    # 공개 기록에 남기지 않음
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1"); assert telegram.welcome() is False
    monkeypatch.undo()
    class Bad:
        def json(self): return dict(ok=False, error_code=401)
    monkeypatch.setattr(telegram.requests, "get", lambda *a, **k: Bad())
    with pytest.raises(RuntimeError, match="토큰"):
        telegram.find_chat("비밀")
    class Reply:
        def __init__(self, x): self.x = x
        def json(self): return dict(ok=True, result=self.x)
    late = [[], [dict(update_id=1, message=dict(chat=dict(id=77, type="private", first_name="C"))), dict(update_id=2, message=dict(chat=dict(id=-5, type="group")))]]
    monkeypatch.setattr(telegram.requests, "get", lambda url, **k: Reply(dict(url="", pending_update_count=0) if "Webhook" in url else late.pop(0)))
    assert telegram.find_chat("t", wait=30) == [("77", "C")]


def test_telegram_channel(monkeypatch, capsys):
    posts = []
    class Reply:
        def __init__(self, ok=True, x=None): self.ok, self.status_code, self.x = ok, 200 if ok else 403, x
        def json(self): return dict(ok=True, result=self.x, description="이유")
    bad = set()
    monkeypatch.setattr(telegram.requests, "post", lambda url, timeout, json: posts.append((json["chat_id"], json["text"])) or Reply(json["chat_id"] not in bad))
    monkeypatch.setenv("TELEGRAM_TOKEN", "t"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "77"); monkeypatch.delenv("TELEGRAM_CHANNEL_ID", raising=False)
    assert telegram.send("가") and [p[0] for p in posts] == ["77"]
    monkeypatch.setenv("TELEGRAM_CHANNEL_ID", " 1001234567890 "); posts.clear()
    assert telegram.send("나") and [p[0] for p in posts] == ["77", "-1001234567890"]
    bad.add("-1001234567890"); assert telegram.send("다") and "채널 403" in capsys.readouterr().out          # 채널이 안 돼도 톡방에는 감
    bad.add("77")
    with pytest.raises(RuntimeError): telegram.send("라")
    bad.clear(); posts.clear()
    monkeypatch.setattr(telegram.requests, "get", lambda url, **k: Reply(x=[dict(update_id=1, channel_post=dict(chat=dict(id=-100999, type="channel", title="내 <방>")))]))
    assert telegram.find_channel() and posts[0][0] == "77" and "-100999" in posts[0][1] and "&lt;방&gt;" in posts[0][1] and len(posts) == 1
    out = capsys.readouterr().out; assert "-100999" not in out and "방>" not in out
    assert telegram.channel_id("–1001234567890") == telegram.channel_id("1234567890") == "-1001234567890" and telegram.channel_id("@abc") == "@abc" and telegram.channel_id(None) == ""


def test_kis_token_kept_locked(monkeypatch, tmp_path):
    monkeypatch.setattr(kis, "TOKEN", tmp_path / "t.bin"); monkeypatch.setattr(kis.time, "sleep", lambda s: None)
    class H:
        n, replies = 0, []
        def post(self, *a, **k):
            H.n += 1
            r = H.replies.pop(0) if H.replies else dict(access_token="TOKEN-SECRET", expires_in=86400)
            return type("R", (), dict(json=lambda s: r, status_code=200))()
        def get(self, *a, **k):
            return type("R", (), dict(json=lambda s: H.gets.pop(0)))()
    kis.Kis("k", "s", False, H())._login(); k = kis.Kis("k", "s", False, H()); k._login()
    assert H.n == 1 and k.token == "TOKEN-SECRET" and b"TOKEN-SECRET" not in (tmp_path / "t.bin").read_bytes()      # 다시 쓰고, 잠겨 있음
    kis.Kis("k", "other", False, H())._login(); assert H.n == 2                                                  # 키가 다르면 못 엶
    H.replies = [dict(error_code="EGW00133")]; kis.Kis("k", "s3", False, H())._login(); assert H.n == 4            # 1분 제한이면 기다렸다 다시
    H.gets = [dict(rt_cd="1", msg_cd="EGW00123"), dict(rt_cd="0", output={})]; k.get(kis.QUOTE + "inquire-price", {}); assert H.n == 5



def test_events_before_the_next_open(tmp_path):
    f = tmp_path / "e.json"; f.write_text(json.dumps(dict(events=[dict(at="2026-12-18 06:00", n="마이크론 실적", g="semi", w=2), dict(at="2026-12-18 12:00", n="나중", g="all", w=1), dict(at="2026-12-17 09:00", n="지남", g="all", w=1)])))
    r = dict(gate=dict(overnight=["111111", "222222"], swing=["111111"]), themes=[["HBM", ["111111"]], ["화장품", ["222222"]]])
    e = events.upcoming(r, datetime(2026, 12, 17, 14, 50), f)
    assert [(x["n"], x["c"]) for x in e] == [("마이크론 실적", ["111111"])]
    assert events.next_open(datetime(2027, 1, 1, 16)) == events.next_open(datetime(2027, 1, 4, 9, 30)) == datetime(2027, 1, 4, 10) and events.next_open(datetime(2027, 1, 4, 10)) == datetime(2027, 1, 5, 9)      # 10시에 여는 날
    assert events.next_open(datetime(2026, 12, 18, 16)) == datetime(2026, 12, 21, 9)
    assert events.upcoming(r, datetime(2026, 12, 17, 14, 50), tmp_path / "x") == []
    f.write_text(json.dumps(dict(events=[dict(at=a, n=a, g="semi", w=w) for a, w in (("2026-12-18 06:00", 2), ("2026-12-22 06:00", 2), ("2026-12-22 07:00", 1), ("2027-01-20 06:00", 2))])))
    assert [x["at"] for x in events.upcoming(r, datetime(2026, 12, 17, 14, 50), f, days=5)] == ["2026-12-22 06:00"]


def test_morning_alert(market, monkeypatch, tmp_path):
    r = export.scan(market); d = datetime.strptime(r["asof"], "%Y-%m-%d"); a, b = r["picks"]["swing"][:2]
    r["gate"]["swing"] = [a, b]; n = {s[0]: s[1] for s in r["stocks"]}
    (tmp_path / "data.json").write_text(json.dumps(r, default=int))
    monkeypatch.setattr(data, "CACHE", tmp_path / "c"); monkeypatch.setattr(export, "SITE", tmp_path); monkeypatch.setenv("KIS_APP_KEY", "a"); monkeypatch.setenv("KIS_APP_SECRET", "b")
    sent, naps = [], []; monkeypatch.setattr(telegram, "send", lambda t: sent.append(t) or True); monkeypatch.setattr(scan.time, "sleep", lambda s: naps.append(s))
    monkeypatch.setattr(scan, "Kis", lambda: type("K", (), dict(us_index=lambda s, c: (r["asof"], -2.0)))())
    monkeypatch.setattr(events, "upcoming", lambda *x, **k: [dict(at="2000-01-01 06:00", n="마이크론 실적 발표", s="MU", w=2, c=[b])]); monkeypatch.setattr(scan.us, "after_hours", lambda s, k=None: -7.5)
    monkeypatch.setattr(news, "gather", lambda names, limit=None: dict(stocks=[dict(c=a, d=-1, s=2, t="대규모 유상증자", u="")], market=[]))
    nxt = d + timedelta(1)
    while nxt.weekday() > 4 or nxt.strftime("%Y-%m-%d") in config.HOLIDAYS: nxt += timedelta(1)
    monkeypatch.setattr(scan, "now_", lambda: nxt.replace(hour=7, minute=26))
    scan.mark("overnight", dict(day=r["asof"], rows=[[b, 50, 1, 2]]))
    scan.morning(); t = sent[0]
    assert naps == [30 * 60] and "나스닥 <b>-2.0%</b>" in t and f"🚫 <b>【 {n[a]} 】</b>" in t and f"⚠️ <b>【 {n[b]} 】</b>" in t and "-7.5%" in t and "어제 오버나잇" in t and "시장가로 사세요" in t and "장 시작 동시호가에 시장가" in t
    assert json.loads((export.SITE / "us.json").read_text())["v"] == -2.0
    scan.morning(); assert len(sent) == 1
    monkeypatch.setattr(scan, "now_", lambda: nxt.replace(hour=9, minute=5)); scan.mark("morning", {"day": ""}); scan.morning(); assert len(sent) == 1


def test_morning_alert_checks_surge_picks():
    """아침 8시 알림의 급등 칸: 오늘 살 것만, 밤사이 큰 악재는 빼고, 가벼운 악재와 실적 충격은 주의 표시."""
    from datetime import datetime as dt
    row = lambda c, n: dict(c=c, n=n, px=10000)
    r = dict(asof="2026-12-28", stocks=[[c, n, "P", 10000, 0., 0., 0., 0.] for c, n in (("000010", "가&나"), ("000020", "다라"), ("000030", "마바"))], gate=dict(lead=[], swing=[]), picks=dict(lead=[], swing=[]), cfg=dict(pick=5), detail={},
             news=dict(stocks=[dict(c="000030", d=-1, s=2, a=0, t="<유상증자결정>", u=""), dict(c="000020", d=-1, s=1, a=None, t="실적 부진 우려", u=""), dict(c="000010", d=-1, s=1, a=-5, t="최대주주 변경", u="")], market=[]), surge=dict(day="2026-12-28", buy="2026-12-29", rows=[row("000010", "가&나"), row("000020", "다라"), row("000030", "마바")]))
    say = lambda x, day=29, moved=(): telegram.morning(x, {}, list(moved), [], dt(2026, 12, day, 7, 57))
    t = say(r); assert "🚀 <b>급등</b> 아침 주문" in t and "✅ <b>【 가&amp;나 】</b>" in t and "⚠️ <b>【 다라 】</b>" in t and "⚠️ 다라: 실적 부진 우려" in t and "최대주주" not in t and "🚫 <b>【 마바 】</b> 사지 마세요" in t and "&lt;유상증자결정&gt;" in t and "1/13(수) 종가" in t and t.count("시장가") == 1
    assert "마이크론 실적 뒤 시간외 -7.5%" in say(r, moved=[dict(n="마이크론 실적", c=["000010"], v=-7.5)]) and "급등" not in say(r, 30) and "급등" not in say(dict(r, surge=None))      # 산 날이 지났거나 고르지 못한 날에는 싣지 않음
    every = dict(r, news=dict(stocks=[dict(c=c, d=-1, s=2, a=0, t="거래정지", u="") for c in ("000010", "000020", "000030")], market=[])); assert say(every).count("🚫") == 3 and "시장가" not in say(every)


def test_event_calendar_parsing():
    assert events.kst("2026-12-17", "16:00") == "2026-12-18 06:00" and events.kst("2026-07-22", "16:00") == "2026-07-23 05:00"
    e = events.earnings([dict(symbol="MU", time="time-after-hours"), dict(symbol="TSM", time="time-pre-market"), dict(symbol="ZZZ")], "2026-12-17")
    assert [(x["n"], x["at"]) for x in e] == [("마이크론 실적 발표", "2026-12-18 06:00"), ("TSMC 실적 발표", "2026-12-17 21:00")]
    p = "<h4>2027 FOMC Meetings</h4><b>January</b> <i>26-27</i> <b>March</b> 16-17* <b>April</b> 27-28 released May 5, 2027 January 25-26, 2028 <h4>2026 FOMC Meetings</h4> January 27-28 Statement: (Released February 18, 2026) April/May 30-1"
    assert [x["at"] for x in events.fomc(p)] == ["2027-01-28 04:00", "2027-03-18 03:00", "2027-04-29 03:00", "2026-01-29 04:00", "2026-05-02 03:00"]
    assert all(x["g"] == "all" or x["g"] in events.GROUPS for x in events.known()) and {f[1] for f in events.FIRMS.values()} <= set(events.GROUPS)


def long_world(tmp_path, monkeypatch, n_=80, extra=60):
    """장기 칸 시험용 시장: 종목 80개, 앞의 40개가 대형(시가총액 순). 점수는 each로 직접 줌."""
    from types import SimpleNamespace
    monkeypatch.setattr(longterm, "FILE", tmp_path / "long.json")
    monkeypatch.setattr(longterm, "earn_next", lambda codes, day: {})
    days = [d for d in pd.bdate_range("2026-01-05", periods=200 + extra).strftime("%Y-%m-%d") if d not in config.HOLIDAYS]
    g, codes = np.random.default_rng(3), [f"{j + 1:05d}0" for j in range(n_)]
    c = pd.DataFrame(20000 * np.exp(np.cumsum(g.normal(0, .004, (len(days), n_)), 0)), days, codes)
    o = c.shift().fillna(20000.) * 1.01                                  # 시가는 전날 종가보다 1% 위
    info = pd.DataFrame(dict(Name=[f"종목{j}" for j in range(n_)], Marcap=np.geomspace(2e13, 3.2e11, n_), Halted=False, Industry=[f"업종{j // 2}" for j in range(n_)]), index=codes)
    fin = {x: [["2025-01-01", 100.0, 1000.0, 50.0]] for x in codes}
    k2 = pd.Series(np.linspace(1, 2, len(days)), days)
    W = SimpleNamespace(c=c, o=o, info=info, fin=fin, codes=codes, days=days, score=pd.Series(np.arange(n_, 0, -1.), codes), themes=[["로봇(산업용)", codes[60:66]], ["반도체 장비", codes[:6]]], seen=[])

    def run(n, score="same", **kw):
        s = W.score if isinstance(score, str) else score
        rank = None if s is None else dict(each=pd.DataFrame(dict(a=s.rank(pct=True), b=s.rank(pct=True))), why=lambda cs: {x: [["한 달 동안 외국인이 샀다", .31], ["거래가 줄었다", -.1]] for x in cs})
        m = SimpleNamespace(dates=days[:n], info=info, px={"Close": c.iloc[:n], "Open": o.iloc[:n]})
        return longterm.update(m, fin, W.themes, hist=c.iloc[:n], log=lambda *a: None, etfs={"069500": k2, "153130": k2 * 0 + 1}, rank=rank)
    W.run = run
    monkeypatch.setattr(longterm, "play", lambda day: None)
    monkeypatch.setattr(longterm, "issues", lambda day, news: {})
    return W


def test_long_term_repicks_every_four_weeks(monkeypatch, tmp_path):
    """대형 2(15%)·테마 4(17.5%)를 점수 순서로. 4주 동안은 순위가 바뀌어도 그대로 들고 가고, 다시 고르는 날 또 뽑힌 종목은 팔지 않습니다."""
    w = long_world(tmp_path, monkeypatch); c, codes = w.c, w.codes
    v = w.run(200); names = lambda v: [x["c"] for x in v["pos"]]
    big, mid = [x for x in v["pos"] if x["g"] == "big"], [x for x in v["pos"] if x["g"] == "mid"]
    assert [x["c"] for x in big] == codes[:2] and [x["c"] for x in mid] == [codes[31], codes[32], codes[34], codes[36]]       # 테마는 32위부터, 같은 업종(둘씩)은 하나만
    assert all(abs(x["w"] - .15) < .002 for x in big) and all(abs(x["w"] - .175) < .002 for x in mid) and v["etf"][2] < .01 and all(x["new"] for x in v["pos"])
    assert v["new"] and v["next"] == longterm.after(w.days[199], 20) and v["left"] == 20 and v["pos"][0]["ws"] == [["한 달 동안 외국인이 샀다", .31]] and not any(x["ln"] for x in v["pos"])
    t = longterm.message(v, "https://x"); assert t.count("🎯") == 6 and "아침 시가" in t and "📊 비중 : 17.5%" in t and "다시 고르는 날" in t and "정리선" not in t
    assert names(w.run(200)) == names(v)                                  # 같은 날 다시 돌면 그대로
    x = w.run(201); p = x["pos"][0]                                       # 다음 거래일 시가에 산 것으로
    assert p["d"] == w.days[200] and p["e"] == round(w.o[p["c"]].iloc[200]) and not p["new"] and abs(p["r"] - (c[p["c"]].iloc[200] / w.o[p["c"]].iloc[200] - 1)) < 2e-3 and not x["new"]
    f = lambda q, k: float(w.c[q].iloc[k] / w.o[q].iloc[200]); want = sum(z * (1 - longterm.COST) * f(q, 200) for q, z in zip(names(v), [.15] * 2 + [.175] * 4))
    assert abs(x["live"]["ret"] - (want - 1)) < 2e-3 and x["live"]["now"]["start"] == w.days[199]
    flip = pd.Series(np.arange(1., 81.), codes)                           # 순위가 뒤집혀도 4주 안에는 그대로
    c.loc[w.days[205]:, codes[31]] *= .7                                  # 크게 빠져도 값으로는 팔지 않고 알리기만
    y = w.run(210, flip); q = next(z for z in y["pos"] if z["c"] == codes[31])
    assert names(y) == names(v) and not y["new"] and q["st"] == 1 and "다시 고르는 날까지" in q["one"] and [z["c"] for z in y["wait"]][:2] == [codes[30], codes[29]]
    assert names(w.run(219, None)) == names(v)                            # 점수를 못 만든 날은 그대로
    half = flip.copy(); half[codes[32]] = 99.; z = w.run(220, half)       # 20거래일째: 다시 고름. 또 뽑힌 종목은 그대로
    k = next(a for a in z["pos"] if a["c"] == codes[32]); assert not k["new"] and k["d"] == w.days[200] and z["next"] == longterm.after(w.days[219], 20)
    assert len(z["pos"]) == 6 and len(z["out"]) == 5 and all(a[1] == "4주마다 다시 고르기" for a in z["out"]) and abs(sum(a["w"] for a in z["pos"]) + z["etf"][2] - 1) < 1e-3
    assert "매도" in longterm.message(z) and "산 뒤 -3" in longterm.message(z)
    s = w.run(221, half); assert s["sold"][0][3] == w.days[220] and len(s["sold"]) == 5 and any(abs(a[4] - (w.o[a[0]].iloc[220] / w.o[a[0]].iloc[200] - 1)) < 1e-3 for a in s["sold"])


def test_long_term_pool_and_missing_scores(monkeypatch, tmp_path):
    """삼성전자·SK하이닉스, 우선주, 영업적자, 2천 원 미만, 거래정지는 뽑지 않고, 점수가 없는 날 처음 시작하면 아무것도 사지 않습니다."""
    w = long_world(tmp_path, monkeypatch); a = w.codes
    w.info.loc[a[0], "Halted"] = True; w.fin[a[1]] = [["2025-01-01", -5., 1000., 50.]]; w.c[a[31]] = 1500.; w.fin.pop(a[2])      # 재무를 모르는 회사는 넣음(배울 때와 같음)
    assert not w.run(200, None)["pos"]; v = w.run(200); assert [x["c"] for x in v["pos"]][:3] == [a[2], a[3], a[32]]
    assert {"005930", "000660"} == longterm.EXCLUDE


def test_long_term_issue_slot(monkeypatch, tmp_path):
    """확인된 행사가 있으면 그 테마의 가장 큰 종목을 행사까지만, -10%면 정리하고 그 자리를 채웁니다. 행사가 없으면 뉴스가 몰린 테마에서 점수 순서로."""
    w = long_world(tmp_path, monkeypatch); a = w.codes
    monkeypatch.setattr(longterm, "play", lambda day: dict(name="CES", keys=["로봇"], out=w.days[208], why="CES(1/6) 앞두고") if day < w.days[208] else None)
    v = w.run(200); x = next(p for p in v["pos"] if p["ev"]); assert x["c"] == a[60] and x["ln"][0][0].startswith("산 값에서 10%") and len(v["pos"]) == 6 and "정리 예정" in longterm.message(v)
    w.run(201); w.c.loc[w.days[203]:, a[60]] *= .85; z = w.run(204); assert [o[0] for o in z["out"]] == ["종목60"] and "10%" in z["out"][0][1] and len(z["pos"]) == 6 and len(z["bought"]) == 1
    monkeypatch.setattr(longterm, "FILE", tmp_path / "b.json"); w.run(200); w.run(201); e = w.run(209); assert e["out"] and "CES 끝나 정리" in e["out"][0][1] or "10%" in e["out"][0][1]
    monkeypatch.setattr(longterm, "FILE", tmp_path / "c.json"); monkeypatch.setattr(longterm, "play", lambda day: None); monkeypatch.setattr(longterm, "issues", lambda day, news: {"로봇": "최근 5일 관련 뉴스 4건"})
    h = next(p for p in w.run(200)["pos"] if p["iss"]); assert h["c"] in a[60:66] and h["why"].startswith("최근 5일") and not h["ln"]


def test_long_term_moves_from_the_old_method(monkeypatch, tmp_path):
    """예전 방식(ver 6)으로 들고 있던 것: 행사 종목과 또 뽑힌 종목은 산 날 그대로 두고 나머지만 바꿉니다. 실전 기록은 이어 갑니다."""
    w = long_world(tmp_path, monkeypatch); a, d = w.codes, w.days
    pos = {q: dict({"in": d[195]}, pkd=d[195], e=20000., k=k, g=g, dip=True, w=ww, **x) for q, k, g, ww, x in ((a[0], "flead", "big", .15, {}), (a[9], "flead", "big", .15, {}), (a[60], "issue", "mid", .175, dict(ev="CES", out="2099-01-08", why="CES")), (a[50], "flead", "mid", .175, {}))}
    longterm.FILE.write_text(json.dumps(dict(ver=6, day=d[199], up=True, pos=pos, book=dict(cash=.35, hold={a[0]: .15, a[9]: .15, a[60]: .175, a[50]: .175}, etf="153130"), nav=[[d[195], 1., 1.], [d[199], 1.0, 1.02]], left={a[7]: d[190]}, trades=[[a[7], "종목7", d[180], d[190], .1, "x"]])))
    v = w.run(200); got = {x["c"]: x for x in v["pos"]}
    assert v["by"] == 7 and len(got) == 6 and got[a[0]]["d"] == d[195] and got[a[60]]["ev"] == "CES" and not got[a[60]]["new"] and {x[0] for x in v["out"]} == {"종목9", "종목50"} and v["out"][0][1] == "새 방식으로 다시 고름"
    assert [x[0] for x in v["live"]["pts"]] == [d[195], d[199]] and v["live"]["now"]["start"] == d[199]
    x = w.run(201); assert len(x["live"]["pts"]) == 3 and {q[0] for q in x["sold"]} == {a[9], a[50], a[7]}


def test_long_term_never_counts_a_day_twice(monkeypatch, tmp_path):
    """저녁 자료가 어제 것으로 되돌아가면 그대로 두고, 예전 판이 두 번 센 기록은 산 값부터 한 번씩만 다시 굴립니다."""
    w = long_world(tmp_path, monkeypatch); a, d = w.codes, w.days
    w.run(200); x = w.run(201); y = w.run(200); assert y["day"] == x["day"] == d[200] and len(w.run(201)["live"]["pts"]) == 2       # 하루 되돌아갔다 와도 그대로
    monkeypatch.setattr(longterm, "FILE", tmp_path / "old.json"); six = [a[0], a[9], a[60], a[50], a[40], a[45]]; W_ = [.15, .15, .175, .175, .175, .175]
    pos = {q: dict({"in": d[196]}, e=20000., k="flead", g="big" if k < 2 else "mid", w=W_[k]) for k, q in enumerate(six)}
    nav = [[d[196], .998, 1.], [d[196], .996, 1.], [d[197], 1.03, 1.], [d[196], 1.03, 9.], [d[197], 1.06, 1.], [d[199], 1.1, 1.]]
    longterm.FILE.write_text(json.dumps(dict(ver=6, day=d[199], up=True, pos=pos, trades=[], book=dict(cash=.02, hold=dict.fromkeys(six, .18), etf="153130"), nav=nav)))
    v = w.run(200); g = lambda n: sum(.996 * z * float(w.c[q].loc[n] / w.c[q].loc[d[196]]) for q, z in zip(six, W_))
    assert [p[0] for p in v["live"]["pts"]] == [d[196], d[197], d[199]] and abs(v["live"]["ret"] - (g(d[199]) / .996 - 1)) < 1e-3


def test_long_term_trims_over_twenty_percent(monkeypatch, tmp_path):
    """한 종목이 20%를 넘으면 20%로 덜어내라고 알리고, 다음 날 시가에 덜어낸 것으로 적습니다."""
    w = long_world(tmp_path, monkeypatch); a = w.codes; w.run(200); w.run(201)
    w.c.loc[w.days[202]:, a[31]] *= 1.25; w.o.loc[w.days[203]:, a[31]] *= 1.25; v = w.run(203); assert v["trim"][0][0] == "종목31" and v["trim"][0][1] > .2 and "덜어내기" in longterm.message(v) and max(x["w"] for x in v["pos"]) <= .201
    z = w.run(204); assert not z["trim"] or z["trim"][0][1] < .21; assert max(x["w"] for x in z["pos"]) < .21 and z["etf"][2] > .005


def test_long_term_words_and_dates(monkeypatch, tmp_path):
    from datetime import date
    ev = longterm.play("2026-12-21"); assert ev["name"] == "CES" and ev["out"] == "2027-01-08" and longterm.play("2026-12-01") is None   # CES 15거래일쯤 전부터 끝날 때까지
    assert longterm.play("2027-01-08") is None and longterm.play("2027-01-04")["name"] in ("CES", "JP모건 헬스케어")
    iss = longterm.issues("2026-12-18", dict(market=[dict(t=f"대형 해킹 사고 {i}", w="2026-12-17 09:00") for i in range(3)], stocks=[]))
    assert iss["로봇"].startswith("CES(1/6)") and iss["보안"].startswith("최근 5일") and "방산" not in iss
    th = [["로봇(산업용)", ["a"]], ["보안(정보)", ["b"]], ["반도체 장비", ["c"]]]
    hot = longterm.issue_map(th, iss); assert hot["b"].startswith("최근 5일") and "c" not in hot
    assert longterm.black_friday(2027) == date(2027, 11, 26) and longterm.issues("2027-02-01", None)["반도체"] == "세미콘코리아(2/17) 앞두고"
    assert "서울 ADEX" not in [e[2] for e in longterm.events(2028)] and longterm.issues("2028-05-20", None)["반도체"].endswith("쯤) 앞두고")
    assert longterm.issue_map([("방위산업", ["x"]), ("반도체/반도체장비", ["y"])], {"방산": "뉴스", "반도체": "행사"}) == {"x": "뉴스 방위산업", "y": "행사 반도체/반도체장비"}
    assert longterm.short("2차전지(LEP,리튬인산철)") == "2차전지" and longterm.after("2026-12-24") == "2026-12-28" and longterm.after("2026-12-24", 20) == "2027-01-26" and longterm.day_gap("2026-12-24", "2027-01-26") == 20
    assert longterm.guess_earn(["2025-10-29", "2026-01-28", "2026-10-28"], "2026-12-19") == ("2027-01-27", True)
    assert longterm.guess_earn([], "2026-12-19") == ("2027-03-31", False); monkeypatch.setattr(data, "CACHE", tmp_path / "c"); monkeypatch.setattr(longterm, "EARN_FILE", tmp_path / "e.json"); assert longterm.earn_next(["005380"], "2026-12-19") == {}   # 키 없으면 비움


def test_long_term_alerts_go_out_once(monkeypatch, tmp_path):
    w = long_world(tmp_path, monkeypatch); v = w.run(200)
    monkeypatch.setattr(data, "CACHE", tmp_path / "c"); sent = []; monkeypatch.setattr(telegram, "send", lambda t, chat=None: sent.append(t) or True)
    scan.send_long(dict(long=v)); scan.send_long(dict(long=v)); assert len(sent) == 1
    e2 = dict(v, pos=[dict(v["pos"][0], ed=["2026-12-21", True]), dict(v["pos"][1], ed=["2026-12-21", False])], day="2026-12-18", new=False)
    assert [x["c"] for x in longterm.earn_soon(e2, "2026-12-18")] == [v["pos"][0]["c"]] and "내일 실적 발표" in longterm.earn_alert(longterm.earn_soon(e2, "2026-12-18"))
    scan.send_long(dict(long=e2)); scan.send_long(dict(long=e2)); assert sum("내일 실적" in x for x in sent) == 1
    monkeypatch.setattr(telegram, "send", lambda t, chat=None: sent.append((chat, t)) or True); monkeypatch.setenv("TELEGRAM_LONG_ID", "-1001234567890")
    monkeypatch.setenv("TELEGRAM_TOKEN", "x"); sent.clear(); (tmp_path / "c" / "marks" / "long3_sent.json").unlink(); scan.send_long(dict(long=v)); assert sent[0][0] == "-1001234567890"      # 장기 추천방이 있으면 그곳으로


def test_long_room_brief(monkeypatch, tmp_path):
    from datetime import datetime as dt
    r = dict(mode="live", asof="2026-12-18", market=dict(up=900, down=1500), us=[["2026-12-16", 100], ["2026-12-17", 102]],
             stocks=[["000010", "가", "P", 10000, .02], ["000020", "나", "P", 8000, -.01], *[[f"1{j:05d}", f"x{j}", "Q", 5000, .03] for j in range(5)]],
             themes=[["반도체(메모리,파운드리,장비)", [f"1{j:05d}" for j in range(5)]]],
             long=dict(up=False, gap=-.2, next="2027-01-26", pos=[dict(c="000010", n="가", e=9500, ln=[]), dict(c="000020", n="나", e=9000, ev="CES", out="2027-01-08", ln=[["산 값에서 10% 빠지면", 8100, -.06]])],
                       wait=[dict(c="000010", n="가", cond="대형")]))
    q = lambda s: (2500.0, -.01)
    t = longterm.brief(r, ("15:00", "3시"), dt(2026, 12, 18, 15, 5), quotes=q)
    assert "코스피 2,500.00 (-1.00%)" in t and "⚠️ <b>나</b>" in t and "정리선(8,100원) 아래" in t and "반도체" in t and "오늘 밤 예상" in t and "빈 자리는 다음 날 아침에 채웁니다" in t and "산 뒤 +5.3%" in t and "다시 고르는 날은 01/26" in t
    assert "나스닥" not in t and "나스닥 +2.00%" in longterm.brief(r, ("09:00", "장 시작"), dt(2026, 12, 18, 9, 25), quotes=q)
    assert longterm.slot(dt(2026, 12, 18, 10, 52)) == ("10:30", "10시 반") and longterm.slot(dt(2026, 12, 18, 11, 25)) is None
    (tmp_path / "data.json").write_text(json.dumps(r)); monkeypatch.setattr(export, "SITE", tmp_path); monkeypatch.setattr(scan, "BRIEF", tmp_path / "b" / "s.json")
    monkeypatch.setattr(longterm, "quote", q); monkeypatch.setenv("TELEGRAM_TOKEN", "x"); monkeypatch.setenv("TELEGRAM_LONG_ID", "-1001234567890")
    sent = []; monkeypatch.setattr(telegram, "send", lambda t, chat=None: sent.append(chat) or True)
    now = dt(2026, 12, 18, 13, 40)
    assert scan.long_brief(now) and not scan.long_brief(now) and sent == ["-1001234567890"] * 2      # 정리선 알림 1번(나) + 시황 1번, 같은 시각은 한 번만
    assert not scan.long_brief(dt(2026, 12, 18, 14, 0)) and len(sent) == 2                           # 정리선 알림도 그날 한 번만
    b_ = longterm.breaks(r); assert [x[0]["n"] for x in b_] == ["나"] and "정리선 아래" in longterm.break_alert(*b_[0], -.01)
    monkeypatch.delenv("TELEGRAM_LONG_ID"); assert not scan.long_brief(dt(2026, 12, 18, 15, 5)) and len(sent) == 2   # 장기 추천방이 없으면 시황은 보내지 않음
    (tmp_path / "b" / "s.json").unlink(); assert not scan.long_brief(dt(2026, 12, 18, 15, 5)) and sent[-1] is None     # 정리선 알림은 내 톡방으로


def test_earnings_beat_moves_up_a_little(market):
    d, codes = market.dates, list(market.info.index)
    fin = {codes[0]: [["2026-01-01", 10.0, 100, 50], [d[-3], 12.0, 110, 50]], codes[1]: [["2026-01-01", 10.0, 100, 50], [d[-3], 8.0, 90, 50]],
           codes[2]: [["2026-01-01", 10.0, 100, 50], [d[-3], 12.0, 110, 50]]}
    earn = {codes[0]: d[-2], codes[1]: d[-2], codes[2]: d[-30]}
    assert export.improved(earn, fin, d) == {codes[0]}
    f = export.features(market); tech, ok = model.features(market), export.allowed(market, f)["swing"].iloc[-1]
    group = model.Peers(market, tech, export.universe(market, f)).at(-1)[0]
    a, z = model.score(tech, ok, "swing", -1, group), model.score(tech, ok, "swing", -1, group, {codes[0]})
    assert abs(z.s[codes[0]] - a.s[codes[0]] - model.EARN_BOOST) < 1e-9 and (z.s.drop(codes[0]) == a.s.drop(codes[0])).all()
    r = export.scan(market, fin=fin, earn=earn); assert r["picks"]["swing"]


def test_installed_app_learns_new_page(tmp_path, monkeypatch):
    f = tmp_path / "index.html"; f.write_text("<script>const APPV='';let x=1</script>", encoding="utf-8")
    assert export.stamp(tmp_path) == "" and "APPV=''" in f.read_text(encoding="utf-8")       # 내 PC에서는 손대지 않음
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    a = export.stamp(tmp_path); assert len(a) == 12 and f"APPV='{a}'" in f.read_text(encoding="utf-8") and export.stamp(tmp_path) == a
    f.write_text(f.read_text(encoding="utf-8").replace("x=1", "x=2"), encoding="utf-8"); assert export.stamp(tmp_path) not in ("", a)
    src = (Path(__file__).parents[1] / "site" / "index.html").read_text(encoding="utf-8"); assert src.count("const APPV='';") == 1


def test_access_locks_data_and_blocks_people(monkeypatch, tmp_path):
    import gzip as gz
    from scanner import access
    monkeypatch.setattr(access, "MEMBERS", tmp_path / "access" / "members.bin")
    monkeypatch.setattr(access, "ENABLED", True)
    tok = "123:abc"
    site = tmp_path / "site"; site.mkdir()
    (site / "data.json").write_text(json.dumps(dict(stocks=[[1]], asof="2026-12-18")))
    (site / "charts.json").write_text("{}"); (site / "version.json").write_text(json.dumps(dict(v="v1", a="x")))
    (site / "index.html").write_text("<html>")
    assert not access.pack(site, tmp_path / "pub", tok) and (tmp_path / "pub" / "data.json").exists()   # 설정 전에는 그대로
    said = []
    assert access.command("/추가 철수", said.append, tok) is True and "관리자 링크" in said[0] and "#k=" in said[1]
    m = access.load(tok); code = m["people"][0]["code"]
    assert access.command("/추가 철수", said.append, tok) is False and "이미" in said[-1]
    assert access.command("안녕", said.append, tok) is None and access.command("/추가", said.append, tok) is False
    assert access.pack(site, tmp_path / "pub", tok)
    pub = tmp_path / "pub"
    assert not (pub / "data.json").exists() and (pub / "x" / "data.bin").exists() and (pub / "index.html").exists()
    keys = json.loads((pub / "keys.json").read_text())
    assert keys["v"] == "v1" and access.slot(code) in keys["k"] and access.slot(m["owner"]) in keys["k"] and code not in json.dumps(keys)
    k = access.content_key(keys, code=code)
    assert json.loads(gz.decompress(access.unseal(k, (pub / "x" / "data.bin").read_bytes())))["asof"] == "2026-12-18"
    out = tmp_path / "out"; access.branch(pub, out); assert (out / "keys.json").exists() and (out / "x" / "charts.bin").exists() and not (out / "data.json").exists()
    plain = tmp_path / "plain"; assert access.unpack(out, plain, tok) and json.loads((plain / "data.json").read_text())["stocks"] == [[1]]
    assert access.command("/차단 철수", said.append, tok) is True and "차단했습니다" in said[-1]
    assert access.rekey(out, site, tmp_path / "pub2", tok)
    k2 = json.loads((tmp_path / "pub2" / "keys.json").read_text())["k"]
    assert access.slot(code) not in k2 and access.slot(m["owner"]) in k2 and not (tmp_path / "pub2" / "data.json").exists() and (tmp_path / "pub2" / "x" / "data.bin").exists()
    assert access.content_key(dict(k=k2), code=m["owner"]) == k                    # 자료는 그대로, 열쇠만 다시
    (site / "index.html").write_text("<script>const APPV='';</script>"); access.rekey(out, site, tmp_path / "pub3", tok)
    monkeypatch.setenv("GITHUB_ACTIONS", "1"); s3 = tmp_path / "s3"; s3.mkdir(); (s3 / "index.html").write_text("<script>const APPV='';</script>")
    h = json.loads((tmp_path / "pub3" / "version.json").read_text())["a"]; assert h == export.stamp(s3) and f"APPV='{h}'" in (tmp_path / "pub3" / "index.html").read_text()
    assert access.command("/해제 철수", said.append, tok) and access.command("/새링크 철수", said.append, tok)
    assert access.load(tok)["people"][0]["code"] != code and access.command("/사람들", said.append, tok) is False and "철수" in said[-1]
    assert access.command("/차단 영희", said.append, tok) is False and "없습니다" in said[-1]
    with pytest.raises(Exception):
        access.load("다른 토큰")                                                  # 토큰이 바뀌면 열지 않음


def test_access_switch_off_keeps_site_open(monkeypatch, tmp_path):
    from scanner import access
    monkeypatch.setattr(access, "ENABLED", False); monkeypatch.setattr(access, "MEMBERS", tmp_path / "m.bin")
    site = tmp_path / "s"; site.mkdir(); (site / "data.json").write_text("{}")
    access.start("1:x")                                                          # 사람 목록이 있어도 꺼져 있으면 잠그지 않음
    assert not access.pack(site, tmp_path / "p", "1:x") and (tmp_path / "p" / "data.json").exists() and not (tmp_path / "p" / "keys.json").exists()


def test_holdings_bot_handles_admin_commands(monkeypatch, tmp_path):
    from scanner import access
    monkeypatch.setattr(access, "MEMBERS", tmp_path / "access" / "members.bin")
    monkeypatch.setattr(access, "ENABLED", True)
    monkeypatch.setattr(hold, "FILE", tmp_path / "hold.bin")
    monkeypatch.setenv("TELEGRAM_TOKEN", "1:x"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "77"); monkeypatch.delenv("KIS_APP_KEY", raising=False)
    out = tmp_path / "gh"; monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    msgs = [dict(update_id=1, message=dict(chat=dict(id=77), text="/추가 민수")), dict(update_id=2, message=dict(chat=dict(id=99), text="/추가 해커")),
            dict(update_id=3, message=dict(chat=dict(id=77), text="목록"))]
    monkeypatch.setattr(telegram, "updates", lambda off: [u for u in msgs if u["update_id"] >= off])
    sent = []; monkeypatch.setattr(telegram, "send", lambda t, chat=None: sent.append(t) or True)
    scan.holdings()
    m = access.load()
    assert [p["name"] for p in m["people"]] == ["민수"] and "members=changed" in out.read_text()
    assert any("관리자 링크" in t for t in sent) and any("민수" in t and "#k=" in t for t in sent) and any("지켜보는 종목" in t for t in sent)


def test_feedback_from_friends_reaches_me(monkeypatch, tmp_path):
    monkeypatch.setattr(hold, "FILE", tmp_path / "hold.bin")
    monkeypatch.setenv("TELEGRAM_TOKEN", "1:x"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "77"); monkeypatch.delenv("KIS_APP_KEY", raising=False)
    msgs = [dict(update_id=1, message=dict(message_id=5, chat=dict(id=99, type="private"), **{"from": dict(first_name="철수", username="cs")}, text="/start fb_v1_1")),
            dict(update_id=2, message=dict(message_id=6, chat=dict(id=99, type="private"), **{"from": dict(first_name="철수")}, text="차트가 작아요")),
            dict(update_id=3, message=dict(message_id=7, chat=dict(id=-100, type="group"), text="스팸"))]
    monkeypatch.setattr(telegram, "updates", lambda off: [u for u in msgs if u["update_id"] >= off])
    sent, fw = [], []
    monkeypatch.setattr(telegram, "send", lambda t, chat=None: sent.append((chat, t)) or True)
    monkeypatch.setattr(telegram, "forward", lambda to, frm, mid: fw.append((to, frm, mid)) or True)
    scan.holdings()
    assert any(c == "77" and "의견함을 열었습니다 · v1.1" in t for c, t in sent) and fw == [("77", 99, 6)]
    assert any(c == 99 and "의견함" in t for c, t in sent) and any(c == 99 and "고맙습니다" in t for c, t in sent) and not any("스팸" in t for _, t in sent)


def test_quotes_build(tmp_path, monkeypatch):
    import pandas as pd
    from datetime import datetime
    from scanner import quotes
    monkeypatch.setenv("GITHUB_ACTIONS", "1")
    site, data, pub = tmp_path / "site", tmp_path / "d", tmp_path / "pub"
    site.mkdir(); data.mkdir()
    (site / "index.html").write_text("<script>const APPV='';</script>", encoding="utf-8")
    (data / "data.json").write_text(json.dumps({"stocks": [["005930"], ["000660"]]}), encoding="utf-8")
    (data / "version.json").write_text(json.dumps({"v": "x", "a": "old"}), encoding="utf-8")
    assert quotes.codes_of(data) == ["005930", "000660"]
    q = pd.DataFrame({"Close": [71000.0, 0.0], "base": [70000.0, 1.0]}, index=["005930", "000660"])
    t = quotes.table(q, datetime(2026, 12, 21, 10, 2, 3, tzinfo=quotes.KST))
    assert t["t"] == "2026-12-21 10:02:03" and t["q"] == {"005930": [71000, round(71000 / 70000 - 1, 5)]}
    h = quotes.build(site, data, pub, t)
    v = json.loads((pub / "version.json").read_text())
    assert v["v"] == "x" and v["a"] == h and f"APPV='{h}'" in (pub / "index.html").read_text()
    assert json.loads((pub / "quotes.json").read_text())["q"]["005930"][0] == 71000 and (pub / "data.json").exists()
    assert "APPV=''" in (site / "index.html").read_text()          # 저장소 화면은 그대로
    k = quotes.KST
    assert quotes.market_open(datetime(2026, 12, 21, 10, 0, tzinfo=k)) and not quotes.market_open(datetime(2026, 12, 20, 10, 0, tzinfo=k))
    assert not quotes.market_open(datetime(2026, 12, 21, 15, 40, tzinfo=k)) and not quotes.market_open(datetime(2026, 12, 25, 10, 0, tzinfo=k))


def test_digest(tmp_path, monkeypatch):
    from scanner import digest
    from datetime import datetime
    monkeypatch.setattr(digest, "STORE", tmp_path / "dg.json")
    assert digest.body('<div id="articletxt">로봇 <b>계약</b> 체결<script>x()</script></div><!-- end -->') == "로봇 계약 체결"
    news_ = dict(market=[dict(t="CES 앞두고 로봇", u="https://a/1", w="2026-12-20 10:00", d=0)],
                 stocks=[dict(t="두산로보틱스 계약", u="https://a/2", w="2026-12-20 11:00", d=1, c="454910"), dict(t="공시: 유상증자", u="https://dart/3", a=0, c="000001", d=-1)])
    stocks = [["454910", "두산로보틱스"], ["277810", "레인보우로보틱스"]]
    asked = []
    def call(p, k):
        asked.append(p); return dict(one="계약을 맺었습니다", sum=["요약 하나"], mean="기대", rel=[dict(n="레인보우 로보틱스", w="같은 시장", d=1), dict(n="없는회사", w="x", d=1), dict(n="두산로보틱스", w="자기", d=1)], th=["로봇", "없는테마"])
    out = digest.run(news_, stocks, ["로봇", "반도체"], datetime(2026, 12, 20, 12), key="k", fetch=lambda u: "본문", call=call)
    assert set(out) == {"https://a/1", "https://a/2"} and len(asked) == 2 and "공시" not in "".join(asked)       # 공시는 원문 표로 따로 요약
    assert out["https://a/2"]["rel"] == [dict(c="277810", w="같은 시장", d=1)] and out["https://a/2"]["th"] == ["로봇"]
    again = digest.run(news_, stocks, ["로봇"], datetime(2026, 12, 20, 13), key="k", fetch=lambda u: "", call=call)
    assert len(asked) == 2 and again == out                                                   # 한 번 만든 기사는 다시 묻지 않음
    assert digest.run(news_, stocks, ["로봇"], datetime(2026, 12, 21), key="") == out        # 키가 없으면 쌓인 것만


def test_flows_paging():
    """수급 자료: 날짜를 당겨 가며 이어 받고, 시작일에서 멈추며, 세 자료를 날짜로 합침."""
    from datetime import datetime, timedelta
    from scanner import flows
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2025-01-02", "2025-06-30")]

    class F:
        calls = 0

        def get(self, path, q):
            F.calls += 1
            if path == flows.SHORT:
                got = [d for d in days if q["FID_INPUT_DATE_1"] <= d <= q["FID_INPUT_DATE_2"]][-100:]
                return dict(output2=[dict(stck_bsop_date=d, ssts_tr_pbmn="5", ssts_tr_pbmn_rlim="1.5") for d in got[::-1]])
            got = [d for d in days if d <= q["FID_INPUT_DATE_1"]][-30:]
            if path == flows.INV:
                return dict(output2=[{"stck_bsop_date": d, **{f: "1" for f in flows.IFIELDS.values()}} for d in got[::-1]])
            return dict(output=[dict(stck_bsop_date=d, whol_smtn_ntby_tr_pbmn="7") for d in got[::-1]])
    rows = flows.one(F(), "005930", "20250630", "20250301")
    ds = [r["d"] for r in rows]
    assert ds == [d for d in days if "20250301" <= d <= "20250630"]
    assert rows[0]["fr"] == 1 and rows[0]["prog"] == 7 and rows[0]["ss"] == 5 and rows[-1]["ssr"] == 1.5
    assert F.calls < 20
    assert flows.quiet(datetime(2026, 12, 22, 9, 0)) and not flows.quiet(datetime(2026, 12, 22, 23, 0)) and not flows.quiet(datetime(2026, 12, 26, 12, 0)) and not flows.quiet(datetime(2026, 12, 25, 12, 0))


def test_flows_auto(tmp_path, monkeypatch):
    """과거치 이어 채우기: 이미 받은 종목·자료 없는 종목은 건너뛰고, 받은 것은 파일로 남김."""
    from scanner import flows
    monkeypatch.setattr(flows, "quiet", lambda t: False)
    monkeypatch.setattr(flows, "push", lambda fb, msg: True)
    (tmp_path / "hist").mkdir()
    flows.save([dict(d="20250102", c="000010")], tmp_path / "hist" / "part00of08.csv.gz")
    (tmp_path / "hist" / "empty.txt").write_text("000020\n")
    asked = []

    def fake(kis, c, day, start):
        asked.append(c)
        assert start == flows.OLDEST
        return [] if c == "000040" else [dict(d="20250102", c=c, fr=1.0)]
    monkeypatch.setattr(flows, "one", fake)
    codes = ["000010", "000020", "000030", "000040"]
    monkeypatch.setattr(flows.Path, "read_text", lambda self, *a, **k: "\n".join(codes) if self.name == "flow_codes.txt" else open(self).read())

    class K:
        delay = .1
        def _login(self): pass
    flows.auto(K(), tmp_path, chunk=2)
    assert sorted(asked) == ["000030", "000040"]
    assert "000030" in flows.done_codes(tmp_path / "hist")
    assert "000040" in (tmp_path / "hist" / "empty.txt").read_text()


def test_flows_older():
    """5년에서 끊긴 종목만 앞 구간을 더 받음(나중에 상장한 종목·이미 받은 종목은 제외)."""
    from scanner import flows
    cov = {"000010": ("20220124", 1200), "000020": ("20240105", 700), "000030": ("20170102", 2400), "000040": ("20220124", 1200)}
    assert flows.older_todo(cov, {"000040"}) == [("000010", "20220123")]


def test_flows_time_limit(tmp_path, monkeypatch):
    """0시~15:40에는 어제까지만 묻고, 시간 제한 오류를 '자료 없음'으로 적지 않음."""
    from datetime import datetime
    from scanner import flows
    assert flows.last_day(datetime(2026, 12, 26, 10, 7)) == "20261225" and flows.last_day(datetime(2026, 12, 23, 21, 7)) == "20261223"
    monkeypatch.setattr(flows, "quiet", lambda t: False)
    monkeypatch.setattr(flows, "push", lambda fb, msg: True)

    def limited(*a):
        raise flows.KisError("조회 실패(OPSQ2001): TIME LIMIT 00:00 ~ 15:40")
    monkeypatch.setattr(flows, "one", limited)

    class K:
        delay = .1
        def _login(self): pass
    flows.auto(K(), tmp_path, chunk=5)
    assert not (tmp_path / "hist" / "empty.txt").exists()


def test_overnight_rest_message(market):
    """오버나잇 추천이 없는 날에는 다른 종목으로 채우지 않고 쉬라고 알림."""
    r = export.scan(market); r["gate"]["overnight"] = []
    x = telegram.message(r, "", ["overnight"])
    assert "오늘은 쉬기" in x and "【" not in x and "사서 다음 거래일" not in x
    assert model.CAL["overnight"]["gate"] == .65 and "rest" not in model.CAL["overnight"]


def test_record_deals_cover_everything():
    """성적 합계용 목록은 최근 60건이 아니라 산 것 전부. 미체결·대기는 빠지고, 보유 중은 매도가가 없음."""
    base = dict(d="2026-01-02", k="swing", c="000010", n="가")
    rows = [dict(base, st="목표", b=100, x=110, ret=.09) for _ in range(60)] + [dict(base, st="미체결"), dict(base, st="대기"), dict(base, st="보유", b=50, ret=-.01)]
    v = record.view(dict(days=["2026-01-02"], rows=rows))
    assert len(v["rows"]) == 60 and len(v["deals"]) == 61 and v["deals"][0][5] is None and v["deals"][-1][4:6] == [100, 110]


def test_filing_hist_resumes(tmp_path, monkeypatch):
    """공시 원문: 받은 것은 건너뛰고, 하루 한도에 걸리면 멈추며 못 받은 것을 받은 것으로 적지 않음."""
    from scanner import filing_hist as h
    monkeypatch.setenv("DART_API_KEY", "x"); monkeypatch.setattr(h, "push", lambda *a: True); monkeypatch.setattr(h, "CHUNK", 2)
    asked = []
    monkeypatch.setattr(h, "fetch", lambda key, no: asked.append(no) or ("limit" if len(asked) > 3 else [["1. 계약", "값"]]))
    h.run(tmp_path, 10)
    assert len(asked) == 4 and len(h.have(tmp_path / "filing")) == 3


def test_shadow_filed_windows():
    """숨은 기록의 공시 변수: f_*는 전날까지, d_*는 그날까지. 쉬는 날 공시는 다음 거래일, 정정은 뺌."""
    from scanner import shadow
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2026-09-01", "2026-12-18")]
    f = pd.DataFrame([("20261218", "000010", "단일판매ㆍ공급계약체결"), ("20261217", "000010", "무상증자결정"), ("20261213", "000020", "[유가증권]단일판매ㆍ공급계약체결"),
                      ("20261218", "000020", "[기재정정]단일판매ㆍ공급계약체결"), ("20261221", "000020", "유상증자결정")], columns=["d", "c", "t"])
    F = shadow.filed(f, dates, ["000010", "000020"])
    assert F["d_con"].tolist() == [1, 0] and F["d_con60"].tolist() == [1, 1]
    assert F["f_contract5"].tolist() == [0, 1] and F["f_buyback5"].tolist() == [1, 0] and F["d_bad"].tolist() == [0, 0]


def test_shadow_quarters():
    """분기 재무: 종목마다 가장 새 보고서로 자본·부채비율·이익 증가·매출 증가를 계산."""
    from scanner import shadow
    v = lambda c, p=None: dict(cur=c, prev=p, cum=None, pcum=None)
    new = {"000010": dict(d="20261114", op=v(30., 10.), rev=v(200., 100.), eq=v(500.), debt=v(250.))}
    old = {"000010": dict(d="20260814", op=v(1., 1.), rev=v(1., 1.)), "000020": dict(d="20260814", op=v(-5., 5.), rev=v(50., 0.), eq=v(0.), debt=v(9.))}
    q = shadow.quarters([new, old])
    assert q["000010"] == ["20261114", 500., .5, .1, 1.] and q["000020"] == ["20260814", 0., None, -.2, None]
    m = shadow.money({"000010": [["2026-11-14", 40, 400, 50]]}, ["000010", "000020"], np.array([1e10, 1e10]), "2026-12-18", q)
    assert abs(m["마진"][0] - .1) < 1e-6 and abs(m["이익성장"][0] - .1) < 1e-6 and np.isnan(m["마진"][1]) and np.isnan(shadow.money({}, ["000010"], np.array([1.]), "2026-11-01", q)["이익성장"][0])


def test_shadow_models_match_columns():
    """모델 파일이 요구하는 변수를 매일 계산이 모두 만들어 내는지."""
    import json
    from scanner import shadow
    meta = json.loads((shadow.HERE / "meta.json").read_text(encoding="utf-8"))
    n, m = 300, 4
    r = np.random.default_rng(0)
    c = np.cumprod(1 + r.normal(0, .02, (n, m)), 0) * 10000
    px = dict(Open=c, High=c * 1.01, Low=c * .99, Close=c, Volume=np.full((n, m), 1e6), Amount=c * 1e6)
    F = shadow.technical(px, [[0, 1, 2]])
    F.update(shadow.filed(pd.DataFrame(columns=["d", "c", "t"], dtype=str), ["20260101"] * n, list("abcd")))
    F.update(shadow.money({}, list("abcd"), np.ones(m) * 1e12, "2026-12-18", {}))
    F.update(has_dart=np.ones(m), dow=np.ones(m), crank=np.ones(m))       # crank는 급락 점수의 순위로 build에서 넣음
    from scanner import model
    assert set(meta) == {"crash", "surge", "good", "target", "read", "trade", "safe", "risk", "outcome"}
    for k, v in meta.items():
        have = set(model.FEATURES if k == "trade" else F)
        if k == "outcome":                                               # 차트(이름 그대로) + 공시·재무(p_) + 수급(s_)
            have = set(model.FEATURES) | {"p_" + c for c in F} | {"s_" + w + d for w in shadow.WHO for d in ("1", "5", "20")} | {"s_" + x for x in ("fo5", "fo20", "both5", "both20", "acc", "ss5", "ssd")}
            assert v["lag"] == 1                                         # 15시 43분에도 아는 전날까지의 수급만
        assert set(v["cols"]) <= have and all((shadow.HERE / f).exists() for fs in v["files"].values() for f in fs)


def test_shadow_filings_ranges(tmp_path, monkeypatch):
    """공시 목록: 30일씩 나눠 받고, 다음 날에는 마지막 날 하루 전부터만 이어 받으며 겹치는 것은 한 번만."""
    from datetime import datetime
    from scanner import shadow
    asked = []

    class R:
        def __init__(self, q): self.q = q
        def json(self):
            a, b = self.q["bgn_de"], self.q["end_de"]
            asked.append((a, b))
            assert (datetime.strptime(b, "%Y%m%d") - datetime.strptime(a, "%Y%m%d")).days < 31
            if self.q["corp_cls"] + self.q["pblntf_ty"] != "YI":
                return dict(status="013")
            return dict(status="000", total_page=1, list=[dict(rcept_dt=b, stock_code="000010", report_nm="단일판매ㆍ공급계약체결 ", rcept_no=b + "1")])
    monkeypatch.setattr(shadow.requests, "get", lambda url, params, timeout: R(params))
    f = shadow.filings(tmp_path / "f.csv", datetime(2026, 12, 23, 22, 0))
    assert min(a for a, _ in asked) == "20260914" and max(b for _, b in asked) == "20261223" and len(f) == 4
    asked.clear()
    f = shadow.filings(tmp_path / "f.csv", datetime(2026, 12, 24, 22, 0))
    assert {a for a, _ in asked} == {"20261222"} and len(f) == 5 and f.no.is_unique


def test_keep_newer_data(tmp_path):
    """어제 기준으로 다시 계산한 자료가 오늘 확정 자료를 덮어쓰지 못함. 같은 날이나 더 새 날이면 새로 계산한 것을 씀."""
    import json
    from scanner import quotes
    s, l = tmp_path / "site", tmp_path / "live"

    def put(d, day, a):
        d.mkdir(exist_ok=True)
        (d / "data.json").write_text(json.dumps(dict(asof=day)))
        (d / "version.json").write_text(json.dumps(dict(v=day, a=a)))
    put(s, "2026-12-22", "new"); put(l, "2026-12-23", "old")
    assert quotes.keep_newer(s, l) and json.loads((s / "data.json").read_text())["asof"] == "2026-12-23"
    assert json.loads((s / "version.json").read_text()) == dict(v="2026-12-23", a="new")
    put(s, "2026-12-22", "new")                              # 매매 이유만 빠진 자료는 채우고, 손익은 새 시세 것을 그대로 둠
    (s / "data.json").write_text(json.dumps(dict(asof="2026-12-22", record=dict(deals=[["d", "swing", "1", "가", 10, None, .01, None, "보유", {"y": 1}]]))))
    (l / "data.json").write_text(json.dumps(dict(asof="2026-12-23", record=dict(deals=[["d", "swing", "1", "가", 10, None, -.05], ["e", "lead", "2", "나", 5, 6, .2]]))))
    assert quotes.keep_newer(s, l) and json.loads((s / "version.json").read_text())["v"] == "2026-12-23"
    assert json.loads((s / "data.json").read_text())["record"]["deals"] == [["d", "swing", "1", "가", 10, None, -.05, None, "보유", {"y": 1}], ["e", "lead", "2", "나", 5, 6, .2]]
    put(l, "2026-12-23", "old"); put(s, "2026-12-23", "new")
    assert not quotes.keep_newer(s, l) and not quotes.keep_newer(s, tmp_path / "none")


def test_page_ids_are_unique():
    """화면 요소 이름표가 겹치지 않음. v3.0에서 아래 메뉴와 큰 차트의 다음 단추가 같은 이름표를 써서 단추가 눌리지 않았음."""
    import re
    from collections import Counter
    s = (Path(__file__).resolve().parents[1] / "site" / "index.html").read_text(encoding="utf-8")
    assert not {k: v for k, v in Counter(re.findall(r'\bid="([\w-]+)"', s)).items() if v > 1}


def test_swing_spare_candidates():
    """스윙 예비 후보: 추천(2개)과 겹치지 않는 다음 순위 2개. 오버나잇에는 없음."""
    from scanner import config, model
    t = pd.DataFrame(dict(s=np.arange(12, 0, -1.), prob=.7, conf=[.61, .7, .65, .8, .62, .9] + [.1] * 6), index=[f"{q:06d}" for q in range(12)])
    t["gate"] = t.conf >= .6
    d = model.daily(t, "swing")
    assert list(d.index[d.gate]) == ["000001", "000003"] and d.spare["000002"] == 1 and d.spare["000004"] == 2 and (d.spare > 0).sum() == 2
    t["gate"] = False                                        # 확신 기준을 넘은 종목이 없는 날: 영업적자 기업을 뺀 다음 순위
    d = model.daily(t, "swing", loss={"000000", "000003"})
    assert list(d.index[d.gate]) == ["000001", "000002"] and list(d.index[d.spare > 0]) == ["000004", "000005"]
    assert not (model.daily(t, "overnight").spare > 0).any()
    assert not (d.gate & (d.spare > 0)).any()


def test_spare_is_recorded_apart():
    """예비 후보는 따로 적고, 앱 성적(매매 목록·최근 줄)에는 섞이지 않음."""
    from scanner import record
    rec = dict(days=["2026-12-22"], rows=[dict(d="2026-12-22", k="spare", c="1", n="가", st="목표", b=100, x=110, ret=.09, pr=70),
                                          dict(d="2026-12-22", k="swing", c="2", n="나", st="손절", b=100, x=90, ret=-.1, pr=70)])
    v = record.view(rec)
    assert [x[3] for x in v["deals"]] == ["나"] and [x["k"] for x in v["rows"]] == ["swing"]
    assert v["sum"]["swing"]["picks"] == 1 and v["sum"]["spare"]["picks"] == 1


def test_flows_push_when_others_pushed_first(tmp_path):
    """두 작업이 번갈아 올려도 자료가 하나도 빠지지 않음(2026-12-23에 실제로 빠졌던 경우)."""
    import subprocess
    from scanner.flows import push
    sh = lambda c: subprocess.run(c, shell=True, cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    who = "-c user.name=x -c user.email=x@x"
    sh(f"git init -q --bare o.git && git init -q -b flows s && cd s && echo 1 > a && git add a && git {who} commit -qm 1 && git push -q ../o.git flows")
    for n in "AB":
        sh(f"git clone -q --depth 1 -b flows file://{tmp_path}/o.git {n}")

    def put(n, f, t="x"):
        p = tmp_path / n / f
        p.parent.mkdir(exist_ok=True)
        p.write_text(t)
        return push(tmp_path / n, f)
    for k in range(3):
        assert put("A", f"hist/{k}") and put("B", f"min/{k}")
    (tmp_path / "A" / "hist/0").unlink()
    assert put("A", "hist/9") and put("B", "a", "2")
    got = sh("git clone -q -b flows o.git C && cd C && git ls-files && cat a").split()
    assert got == ["a", "hist/1", "hist/2", "hist/9", "min/0", "min/1", "min/2", "2"]


def test_expectation_from_price():
    from scanner import finance
    c = [f"{k:05d}0" for k in range(12)]
    fin = {x: [["2026-08-14", 100, 1000, 50], ["2026-11-14", 80 if k == 11 else 120, 1000, 50]] for k, x in enumerate(c)}
    fin["000000"], fin["000010"] = [["2026-11-14", -5, 100, 50]], [["2026-08-14", None, None, 50]]
    cap = pd.Series({x: (k + 1) * 1e11 for k, x in enumerate(c)}); amt = pd.Series({x: 5e9 for x in c}); amt["000100"] = 1e8
    e = finance.expect(fin, cap, amt, "2026-12-23")
    assert np.isnan(e.pv["000000"]) and "000010" not in e.index                                # 적자는 비율을 내지 않고, 이익을 모르면 뺌
    assert abs(e.pv["000110"] - (1 - 80e8 * .78 / .09 / 1.2e12)) < 1e-9 and abs(e.gq["000110"] + .08) < 1e-9 and abs(e.gq["000050"] - .08) < 1e-9
    assert e.rk["000110"] == 1 and np.isnan(e.rk["000100"])                                    # 거래가 적은 종목은 순위에서 뺌
    assert finance.expect(fin, cap, amt, "2026-09-01").gq.isna().all()                         # 그날까지 접수된 보고서만
    assert not len(finance.expect({}, cap, amt, "2026-12-23"))


def test_shadow_tries_are_recorded_apart():
    from scanner import shadow
    D = dict(gate=dict(swing=["000010", "000020"], lead=["000050"], overnight=[]), spare=dict(swing=["000030", "000040"]), picks=dict(lead=["000050", "000060"]), exp={"000040": [80, 85, -3.0], "000010": [80, 85, 2.0], "000020": [None, None, -5.0], "000030": [10, 40, None]})
    x = shadow.tries(D, dict(rows={"000060": ["2026-12-23", 2], "000040": ["2026-12-23", 0], "000020": ["2026-12-22", 1]}))
    assert x["order"] == dict(now=["000010", "000020"], new=["000040", "000010"], hot=["000040"]) and set(x["read"]) == {"000060", "000020"}
    assert D["gate"]["swing"] == ["000010", "000020"] and shadow.tries(dict(gate={}, picks={}), {}) == dict(order=dict(now=[], new=[], hot=[]), read={})


def test_flow_table_matches_research(tmp_path):
    """수급 변수는 연구 코드(fl6.py)와 같은 식이어야 하고, lag=1이면 하루 전에 알던 값과 같아야 합니다."""
    from types import SimpleNamespace
    from scanner import shadow
    g = np.random.default_rng(1)
    days = pd.bdate_range("2026-07-01", periods=70).strftime("%Y-%m-%d")
    codes = ["000010", "000020", "000030"]
    A = pd.DataFrame(g.uniform(1e9, 9e9, (70, 3)), days, codes)
    t = pd.DataFrame([(d.replace("-", ""), c, *g.integers(-900, 900, 7), g.normal() * 1e8, 1., g.uniform(0, 9)) for d in days for c in codes],
                     columns=["d", "c", "fr", "org", "ind", "tr", "pe", "pen", "corp", "prog", "ss", "ssr"])
    t = t[~((t.c == codes[1]) & (t.d >= days[-3].replace("-", "")))]                    # 두 번째 종목은 마지막 사흘 자료가 없음
    t.loc[t.c == codes[2], ["fr", "org", "ind"]] = np.where(np.arange((t.c == codes[2]).sum())[:, None] == 68, 0, t.loc[t.c == codes[2], ["fr", "org", "ind"]])     # 거래가 없던 날
    (tmp_path / "d").mkdir(); (tmp_path / "hist").mkdir()
    old = days[30].replace("-", "")
    t[t.d < old].to_csv(tmp_path / "hist" / "b1.csv.gz", index=False)
    for d, x in t[t.d >= old].groupby("d"):
        x.to_csv(tmp_path / "d" / f"{d}.csv.gz", index=False)
    m = SimpleNamespace(px=dict(Close=A, Amount=A), dates=list(days))
    G = {k: t.pivot(index="d", columns="c", values=k).reindex([d.replace("-", "") for d in days]).values * (1 if k in ("prog", "ssr") else 1e6) for k in ("fr", "org", "ind", "pen", "prog", "ssr")}
    dead = (G["fr"] == 0) & (G["org"] == 0) & (G["ind"] == 0)
    for v in G.values(): v[dead] = np.nan
    R = lambda a, w: pd.DataFrame(a).rolling(w, min_periods=max(3, w * 3 // 5)).sum().values
    for lag in (0, 1):
        S, k = shadow.flow_table(tmp_path, m, lag), -1 - lag
        for w in (5, 20):
            for who in ("fr", "pen", "prog"):
                np.testing.assert_allclose(S[f"{who}{w}"], (R(G[who], w) / R(A.values, w))[k], rtol=1e-9)
        np.testing.assert_allclose(S["org1"], (G["org"] / A.values)[k])
        np.testing.assert_allclose(S["acc"], (R(G["fr"] + G["org"], 5) / R(A.values, 5) - R(G["fr"] + G["org"], 20) / R(A.values, 20))[k], rtol=1e-9)
        both = np.where(np.isfinite(G["fr"]), (G["fr"] > 0) & (G["org"] > 0), np.nan)
        np.testing.assert_allclose(S["both20"], R(both, 20)[k])
        q = pd.DataFrame(G["ssr"])
        np.testing.assert_allclose(S["ssd"], (q.rolling(5, min_periods=3).mean() - q.rolling(60, min_periods=30).mean()).values[k], rtol=1e-9)
    assert np.isnan(shadow.flow_table(tmp_path, m)["fr1"][1]) and np.isnan(shadow.flow_table(tmp_path, m)["fr5"][1])


def test_calm_label_only_for_low_risk_leads(monkeypatch, tmp_path):
    """'급락 위험 낮음'은 그날 볼 만한 종목 중 위험이 낮은 3분의 1에 든 주도 테마 추천에만 붙고, 날짜가 다르면 붙지 않습니다."""
    from types import SimpleNamespace
    from scanner import shadow
    codes = [f"{k:06d}" for k in range(10, 100, 10)]
    m = SimpleNamespace(dates=["2026-12-23", "2026-12-24"], px=dict(Close=pd.DataFrame([[1.] * 9] * 2, columns=codes)), info=pd.DataFrame(dict(Marcap=1e12), codes))
    n = np.arange(9.)
    F = dict(lam=np.full(9, 10.), d_bad=np.where(n == 8, 1, 0), ret1=np.zeros(9), a=n)                     # a가 클수록 위험. 끝 종목은 악재 공시
    monkeypatch.setattr(shadow.data, "load", lambda d: m)
    monkeypatch.setattr(shadow.data, "CACHE", tmp_path)
    monkeypatch.setattr(shadow, "today", lambda *a: (F, np.ones(9, bool), np.ones(9, bool)))
    monkeypatch.setattr(shadow, "models", lambda only: dict(risk=dict(cols=["a"], m=dict(p=[SimpleNamespace(predict=lambda x: x[:, 0])] * 5))))
    monkeypatch.delenv("DART_API_KEY", raising=False)
    monkeypatch.setattr(shadow.requests, "get", lambda u, timeout: SimpleNamespace(content=b"d,c,t,no\n20261224,000010,x,1\n" if u.endswith("csv") else b'{"rows": {}}', status_code=200, raise_for_status=lambda: None))
    D = dict(asof="2026-12-24", gate=dict(lead=[codes[0], codes[5]]), picks=dict(lead=[codes[0], codes[2], codes[3], codes[8]]))
    assert shadow.calm(D) == [codes[0], codes[2]]
    assert shadow.calm(D | dict(asof="2026-12-23")) == []
    # 오늘 공시를 받지 못하면(오늘 악재를 모름) 표시하지 않음. 변수 자체는 어젯밤 목록으로 만들어짐
    monkeypatch.setenv("DART_API_KEY", "x")
    def fail(*a): raise RuntimeError("공시 목록 800")
    monkeypatch.setattr(shadow, "filings", fail)
    K = shadow.known(m, {}); assert K["day"] == "2026-12-24" and K["fresh"] is False
    assert K["late"]["d_con"].sum() == 0 and set(K["late"]) >= {"d_con", "d_con60", "마진", "이익성장"} and "시총" not in K["late"]      # 새 모델용: 하루 늦게 안 셈 친 공시와 재무
    with pytest.raises(RuntimeError):
        shadow.calm(D, K)


def test_research_files_are_checked_before_saving(monkeypatch, tmp_path):
    """받다가 깨진 파일은 저장하지 않고, 없는 파일은 False, 받아 둔 것은 다시 받지 않습니다."""
    import gzip
    from types import SimpleNamespace
    from scanner import shadow
    asked = []
    def get(u, timeout):
        asked.append(u); return SimpleNamespace(status_code=404 if "none" in u else 200, content=gzip.compress(b"d,c") if "good" in u else b"broken", raise_for_status=lambda: None)
    monkeypatch.setattr(shadow.requests, "get", get); naps = []; monkeypatch.setattr(shadow.time, "sleep", naps.append)
    assert shadow.pull("d/good.csv.gz", tmp_path / "a" / "g.gz") and (tmp_path / "a" / "g.gz").exists()
    assert shadow.pull("d/good.csv.gz", tmp_path / "a" / "g.gz", keep=True) and len(asked) == 1
    assert shadow.pull("d/none.csv.gz", tmp_path / "n.gz") is False
    with pytest.raises(OSError):
        shadow.pull("d/bad.csv.gz", tmp_path / "b.gz")
    assert not (tmp_path / "b.gz").exists() and len(asked) == 5 and naps == [4, 15]
    (tmp_path / "b.gz").write_bytes(b"old"); assert shadow.pull("d/bad.csv.gz", tmp_path / "b.gz") and (tmp_path / "b.gz").read_bytes() == b"old"      # 끝내 못 받으면 지난번 것


def fake_more(market, names=("ret5", "p_ret5", "s_fr5")):
    """주도 테마 새 순서용 가짜 자료: 모델은 수급 칸이 클수록 좋게 봄."""
    from types import SimpleNamespace
    codes = list(market.px["Close"].columns); x = pd.DataFrame(dict(p_ret5=np.nan, s_fr5=np.arange(len(codes))[::-1] / 100.), codes)
    def predict(X, pred_contrib=False):
        X = np.nan_to_num(X); return np.column_stack([X * [0, 0, 1], np.zeros(len(X))]) if pred_contrib else X[:, 2]
    return dict(v=dict(cols=list(names), m=dict(p=[SimpleNamespace(predict=predict)] * 5)), x=x)


def test_new_theme_order_mixes_both_ranks(market, monkeypatch):
    """새 순서는 스윙 순위와 새 모델 순위를 반씩 더하고, 후보 조건과 3종목은 그대로이며, 경고 종목은 먼저 빼고 채웁니다."""
    from scanner import lead
    monkeypatch.setitem(model.CAL["lead"], "rank20", .3); monkeypatch.setitem(model.CAL["lead"], "rank5", .2)
    old, new = export.scan(market), export.scan(market, more=fake_more(market), past={})
    assert old["by"] == 1 and new["by"] == 2 and old["lead0"] == [] and new["lead0"] == old["gate"]["lead"] and len(old["gate"]["lead"]) == 3
    f, tech = export.features(market), model.features(market); group, _ = model.Peers(market, tech, export.universe(market, f)).at(-1)
    t = model.score(tech, export.allowed(market, f)["swing"].iloc[-1], "swing", -1, group); s = t.s.rank(pct=True) + fake_more(market)["x"].s_fr5.reindex(t.index).rank(pct=True)
    want = [c for c in s.sort_values(ascending=False).index if group.p_rank20[c] > .3 and group.p_rank5[c] > .2]
    assert new["picks"]["lead"] == want[:config.RESERVE_N] and new["gate"]["lead"] == want[:3] and new["gate"]["swing"] == old["gate"]["swing"] and new["gate"]["overnight"] == old["gate"]["overnight"]
    assert [new["detail"][c]["lead"]["pr"] for c in want[:4]] == [round(100 * model.CAL["lead2"]["win"][k], 1) for k in (0, 0, 0, 1)]
    assert new["valid"]["lead"] == model.CAL["valid"]["lead2"] and old["valid"]["lead"] == model.CAL["valid"]["lead"] and "lead2" not in new["valid"] and "lead2" not in old["valid"]
    warned = export.scan(market, warnings={want[1]: "투자경고"}, more=fake_more(market), past={})
    assert warned["gate"]["lead"] == [want[0], want[2], want[3]]
    why = new["detail"][want[0]]["lead"]["why"]; assert 0 < len(why) <= 6 and all(isinstance(a, str) and isinstance(b, float) for a, b in why)
    assert any("외국인이" in a for a, _ in why)                 # 수급 칸도 이유에 나옴
    day = str(market.dates[-20])[:10]; past = {day: [want[0]]}      # 지난 성적은 그날 고른 종목 그대로 채점
    n = export.scan(market, more=fake_more(market), past=past)["perf"]["lead"]; assert n["n"] <= 1 and all(r[0] == day and r[1] == want[0] for r in n["recent"])
    json.dumps(new, allow_nan=False)
    assert not lead.due("2026-12-24") and lead.due("2026-12-28") and lead.due("2027-01-04")


def test_every_model_column_has_a_plain_reason():
    from scanner import lead
    cols = json.loads((Path(model.__file__).parent / "assets" / "shadow" / "meta.json").read_text(encoding="utf-8"))["outcome"]["cols"]
    assert not [k for k in cols if not (k in lead.SAME or k in lead.GROUP or k in lead.SAY or k.removeprefix("r_") in model.SAY)]
    assert all(k in model.SAY for k in lead.SAME.values()) and all(ks[1] in cols for ks in lead.FILED)


def test_flows_for_the_new_order(monkeypatch, tmp_path):
    """하루 수급은 어제까지만 보고, 최근 자료가 많이 비면 예전 순서로 돌아가도록 오류를 냅니다."""
    from types import SimpleNamespace
    from scanner import lead
    days = [str(d)[:10] for d in pd.bdate_range("2026-10-01", "2027-01-08")]; m, asked, lost = SimpleNamespace(dates=days), [], set()
    monkeypatch.setattr(lead.data, "CACHE", tmp_path); monkeypatch.setattr(lead.shadow, "flow_raw", lambda root, mm, lag: ("G", "A", lag)[:2]); monkeypatch.setattr(lead.shadow, "flow_table", lambda root, mm, lag, raw: dict(lag=lag, raw=raw))
    monkeypatch.setattr(lead.shadow, "pull", lambda n, to, keep=False: (asked.append((n, keep)), n not in lost)[1])
    assert lead.flows(m) == ("G", "A", dict(lag=1, raw=("G", "A")))
    names = [n for n, _ in asked]; assert "shadow/flow_base.csv.gz" in names and "d/20270107.csv.gz" in names and "d/20270108.csv.gz" not in names and "d/20261210.csv.gz" not in names
    assert not dict(asked)["d/20270107.csv.gz"] and dict(asked)["d/20261214.csv.gz"]                         # 최근 이틀 것만 다시 받음
    lost |= {"d/20270107.csv.gz", "d/20270106.csv.gz"}; assert lead.flows(m)
    lost |= {"d/20270105.csv.gz"}
    with pytest.raises(RuntimeError):
        lead.flows(m)


def test_old_theme_order_is_kept_beside_the_new_one(market, monkeypatch):
    """새 순서로 고른 날은 예전 순서의 3종목도 적어 채점하되, 앱 성적과 화면에는 넣지 않습니다. 밤에 다시 계산해도 보낸 때의 것을 지킵니다."""
    monkeypatch.setitem(model.CAL["lead"], "rank20", .3); monkeypatch.setitem(model.CAL["lead"], "rank5", .2)
    r = export.scan(market, more=fake_more(market), past={}); rec = dict(days=[], rows=[]); day = datetime.strptime(r["asof"], "%Y-%m-%d").replace(hour=16)
    keep = r["picks"]["lead"][3:6]; scan.pin(r, dict(day=r["asof"], lead=keep, swing=[], lead0=keep[:1], by=2))
    assert r["gate"]["lead"] == keep and r["lead0"] == keep[:1] and r["by"] == 2
    q = export.scan(market, more=fake_more(market), past={}); q["detail"][keep[1]].pop("lead"); q["picks"]["lead"].remove(keep[1])      # 밤 계산에서 무리 순위가 밀려 빠진 종목도 보낸 그대로
    scan.pin(q, dict(day=q["asof"], lead=keep, swing=[], lead0=[], by=2)); assert q["gate"]["lead"] == keep and q["detail"][keep[1]]["lead"]["p"] == q["detail"][keep[1]]["swing"]["p"] and q["detail"][keep[1]]["lead"]["pr"] == 73.0
    q["detail"][keep[1]] = {}; scan.pin(q, dict(day=q["asof"], lead=keep, swing=[], by=2)); assert keep[1] not in q["gate"]["lead"]                                    # 투자경고가 붙으면 빠짐
    assert record.add(rec, r, day)
    a, b = ([x for x in rec["rows"] if x["k"] == k] for k in ("lead", "lead0"))
    assert [x["c"] for x in a] == keep and all(x["by"] == 2 for x in a) and [x["c"] for x in b] == keep[:1] and (b[0]["e"], b[0]["s"], b[0]["t"]) == (a[0]["e"], a[0]["s"], a[0]["t"])
    b[0].update(st="목표", ret=.5, b=100); v = record.view(rec)
    assert not [x for x in v["rows"] if x["k"] == "lead0"] and "lead0" not in v["sum"] and not v["deals"] and v["zone"]["n"] == 0
    record.explain(rec, r, lambda *a: dict(w=[["x", 1.]])); assert "y" not in b[0] and all("y" in x for x in a)
    assert record.adjust(rec, r)["lead"] == 0
    from scanner import lead
    monkeypatch.setattr(config, "LEAD_FROM", r["asof"]); assert lead.past(rec)[r["asof"]] == keep
    scan.pin(r, dict(day=r["asof"], lead=keep, swing=[], by=1)); rec = dict(days=[], rows=[]); record.add(rec, r, day)      # 예전 순서로 보낸 날은 나란히 적지 않음
    assert not [x for x in rec["rows"] if x["k"] == "lead0"] and not any("by" in x for x in rec["rows"])


def fake_night(market, gate=-9.):
    """오버나잇 새 순서용 가짜 자료: 모델 둘. 하나는 밤사이 버릇(n_on60), 하나는 무리 강도(g_p_ret1)가 클수록 좋게 봄."""
    from types import SimpleNamespace
    codes = list(market.px["Close"].columns); W = pd.DataFrame(dict(n_on60=np.arange(len(codes)) / 1000., n_cgo=np.nan), codes)
    def one(k, unit):
        def predict(X, pred_contrib=False):
            X = np.nan_to_num(X); return np.column_stack([X * .01, np.zeros(len(X))]) if pred_contrib else X[:, 0] * .01
        return dict(cols=[k, "n_cgo"], unit=unit, mid=1., sd=.5, m=[SimpleNamespace(predict=predict)] * 2)
    e = np.linspace(-.5, .5, 253)
    return dict(v=dict(models=dict(a=one("n_on60", "ret"), b=one("g_p_ret1", "win")), edges=dict(n_on60=np.linspace(0, len(codes) / 1000., 253), g_p_ret1=e, n_cgo=e), gate=gate, gate_win=.6, pct=[0., 1.], win=[.2, .5]), W=W)


def test_new_overnight_order(market, monkeypatch):
    """오버나잇 새 순서: 두 모델 순위의 합으로 하루 최대 2종목, 확신이 모자라면 쉬고, 경고 종목은 먼저 뺍니다. 다른 매매의 추천은 그대로입니다."""
    from scanner import night
    old, new = export.scan(market), export.scan(market, nite=fake_night(market), npast={})
    assert old["nby"] == 1 and old["night0"] == [] and new["nby"] == 2 and new["night0"] == old["gate"]["overnight"]
    f, tech = export.features(market), model.features(market); group, _ = model.Peers(market, tech, export.universe(market, f)).at(-1); ok = export.allowed(market, f)["overnight"].iloc[-1]
    more = fake_night(market); t, (X, E) = night.order(more, tech, ok, group)
    assert list(t.index[:2]) == new["gate"]["overnight"] and list(t.index[:5]) == new["picks"]["overnight"][:5] and new["gate"]["swing"] == old["gate"]["swing"] and new["gate"]["lead"] == old["gate"]["lead"]
    want = E.n_on60.rank(pct=True) + E.g_p_ret1.fillna(0).rank(pct=True); assert t.s.reindex(want.index).corr(want) > .999 and E.max().max() <= 254 and set(E) == {"n_on60", "g_p_ret1", "n_cgo"}
    assert export.scan(market, nite=fake_night(market, 1e9), npast={})["gate"]["overnight"] == []                       # 확신이 모자라면 쉼
    warned = export.scan(market, warnings={t.index[0]: "투자경고"}, nite=fake_night(market), npast={}); assert warned["gate"]["overnight"] == list(t.index[1:3])
    why = new["detail"][t.index[0]]["overnight"]["why"]; assert why and all("밤사이" in a or "무리" in a for a, _ in why)      # 이유는 수익률을 맞히도록 배운 모델에서만
    day = str(market.dates[-5])[:10]; n = export.scan(market, nite=fake_night(market), npast={day: [t.index[0]]})["perf"]["overnight"]; assert n["n"] == 1 and n["recent"][0][0] == day
    json.dumps(new, allow_nan=False); assert not night.due("2026-12-24") and night.due(config.NIGHT_FROM); monkeypatch.setattr(config, "NIGHT_FROM", ""); assert not night.due("2027-01-04")


def test_old_overnight_order_is_kept_beside(market, monkeypatch):
    """알림을 보낸 날은 보낸 목록과 그때의 예전 순서 목록을 적고, 예전 것은 채점만 하고 앱 성적에는 넣지 않습니다."""
    from scanner import night
    r = export.scan(market, nite=fake_night(market), npast={}); day = datetime.strptime(r["asof"], "%Y-%m-%d").replace(hour=16); a, b = r["picks"]["overnight"][:2]; x = r["picks"]["overnight"][2]
    late = dict(day=r["asof"], at=r["asof"] + " 14:50", by=2, night0=[x], rows=[[a, 60., 1, 2]]); rec = dict(days=[], rows=[]); assert record.add(rec, r, day, late)
    L, Z = ([y for y in rec["rows"] if y["k"] == k] for k in ("overnight", "night0")); assert [y["c"] for y in L] == [a] and L[0]["by"] == 2 and [y["c"] for y in Z] == [x]
    rec["rows"] = L + Z; m2 = market; rec["rows"][0]["d"] = rec["rows"][1]["d"] = str(m2.dates[-3])[:10]
    for y in rec["rows"]: y["px"] = float(m2.px["Close"][y["c"]].iloc[-3])
    record.score(rec, m2); assert all(y["st"] == "시가" for y in rec["rows"]) and record.view(rec)["sum"]["overnight"]["n"] == 1 and "night0" not in record.view(rec)["sum"] and record.view(rec)["zone"]["n"] == 0
    monkeypatch.setattr(config, "NIGHT_FROM", "2020-01-01"); d = rec["rows"][0]["d"]; p = night.past(dict(days=[d, "2020-01-02"], rows=rec["rows"])); assert p[d] == [a] and p["2020-01-02"] == []      # 쉰 날은 빈 목록
    rec = dict(days=[], rows=[]); record.add(rec, r, day, late | dict(by=1)); assert not [y for y in rec["rows"] if y["k"] == "night0" or y.get("by") and y["k"] == "overnight"]


def fake_odds(market, low):
    """스윙 유리함용 가짜 자료: 지난 값이 모두 오늘보다 높거나(쉬는 날) 낮음."""
    v = fake_night(market)["v"]; v["models"] = dict(a=dict(v["models"]["a"], sd=.01))
    return dict(v=v, W=fake_night(market)["W"], old={f"2020-{m:02d}-{d:02d}": (9999. if low else -9999.) for m in range(1, 5) for d in range(1, 21)})


def test_swing_rests_on_low_edge_days(market, monkeypatch):
    """유리함이 최근 1년의 아래쪽 3분의 1이면 스윙만 쉬고, 쉬지 않았다면 골랐을 종목을 남깁니다. 비교할 날이 모자라면 쉬지 않습니다."""
    from scanner import odds, telegram
    old, a, b = export.scan(market), export.scan(market, odd=fake_odds(market, True)), export.scan(market, odd=fake_odds(market, False))
    assert old["luck"] is None and a["luck"]["low"] == 1 and a["luck"]["p"] == 0 and b["luck"]["low"] == 0 and b["luck"]["p"] == 1
    assert a["gate"]["swing"] == [] and a["spare"]["swing"] == [] and a["swing0"] == old["gate"]["swing"] and a["gate"]["lead"] == old["gate"]["lead"] and a["gate"]["overnight"] == old["gate"]["overnight"]
    assert b["gate"]["swing"] == old["gate"]["swing"] and b["swing0"] == [] and a["valid"]["swing"]["seal"]["low"]["avg"] < a["valid"]["swing"]["seal"]["pick"]["avg"] and "low" not in old["valid"]["swing"]["seal"]
    few = fake_odds(market, True); few["old"] = dict(list(few["old"].items())[:30]); assert export.scan(market, odd=few)["luck"]["low"] == 0
    raw = pd.DataFrame(dict(a=[.05, .04, .03, .02, .01, -9.]), list("abcdef")); assert abs(odds.edge(raw, dict(a=dict(sd=.01))) - 3) < 1e-9 and abs(odds.edge(raw, dict(a=dict(sd=.01)), {"a", "f"}) - 2.5) < 1e-9
    assert odds.place(1., "2026-01-02", {"2026-01-05": 0.}) is None and odds.low_days({f"2025-{m:02d}-{d:02d}": float(m) for m in range(1, 9) for d in range(1, 11)}) == set()
    assert "오늘은 스윙 쉬기" in telegram.message(a, "", ["swing"]) and "오늘은 스윙 쉬기" not in telegram.message(b, "", ["swing"])
    # 적어 두기: 쉰 날의 종목은 채점만 하고 성적에는 넣지 않음
    rec, day = dict(days=[], rows=[]), datetime.strptime(a["asof"], "%Y-%m-%d").replace(hour=16); assert record.add(rec, a, day)
    assert [x["c"] for x in rec["rows"] if x["k"] == "swing0"] == a["swing0"] and not [x for x in rec["rows"] if x["k"] == "swing"] and rec["odds"][a["asof"]] == a["luck"]["e"] and "swing0" not in record.view(rec)["sum"]
    # 보낸 뒤 밤에 다시 계산해도 쉬는 날은 쉬는 날, 아닌 날은 아닌 날
    pins = dict(day=b["asof"], lead=[], swing=[], spare=[], luck=a["luck"], swing0=a["swing0"]); scan.pin(b, pins); assert b["gate"]["swing"] == [] and b["luck"]["low"] == 1 and b["swing0"] == a["swing0"] and b["spare"]["swing"] == []
    c = export.scan(market, odd=fake_odds(market, True)); scan.pin(c, dict(day=c["asof"], lead=[], swing=old["gate"]["swing"], spare=[], luck=dict(e=1., p=.5, low=0))); assert c["gate"]["swing"] == old["gate"]["swing"] and c["luck"]["low"] == 0 and c["swing0"] == []
    assert not odds.due("2026-12-24") and odds.due(config.ODDS_FROM)
    day = str(market.dates[-8])[:10]; late = fake_odds(market, False); late["old"] |= {day: -99999.}; p0, p1 = export.scan(market)["perf"]["swing"], export.scan(market, odd=late)["perf"]["swing"]      # 지난 성적도 쉬었을 날은 빼고 셈
    assert not [x for x in p1.get("recent", []) if x[0] == day] and p1["n"] <= p0["n"]


def fake_surge(market):
    """급등 후보용 가짜 자료: 호재는 n_on60이 클수록, 한꺼번에 보는 모델(모두)은 무리 강도와 n_cgo가 클수록 좋게 봄. 뒤쪽 30종목에만 호재 공시."""
    a = fake_night(market); v = a["v"]; codes = list(a["W"].index); W = a["W"].assign(n_cgo=np.linspace(-.4, .4, len(codes))[::-1])
    m = v["models"]; m["c"] = dict(m["a"], cols=["n_cgo", "n_on60"])
    v = dict(models=m, edges=v["edges"], parts={"호재": dict(w=.15, use=["a"]), "모두": dict(w=.85, use=["b", "c"])})
    old = dict(v, parts={"호재": dict(w=.5, use=["a"]), "차트": dict(w=.3, use=["b"]), "수급": dict(w=.2, use=["c"])})
    gate = pd.Series([k >= 30 for k in range(len(codes))], codes)
    said = {c: [["ear", "20261220", "20261220000001", "잠정실적"], ["con", "20261222", "20261222000001", "단일판매ㆍ공급계약체결"]] for c in codes}
    side = dict(surge0=dict(models=dict(a=m["a"]), edges=v["edges"]), surge1=dict(v, parts={"호재": dict(w=.5, use=["b"]), "모두": dict(w=.5, use=["c"])}), surge2=old, surge3=dict(v, parts={"호재": dict(w=.9, use=["a"]), "모두": dict(w=.1, use=["b"])}))
    return dict(v=v, side=side, W=W, gate=gate, said=said)


def test_surge_candidates_need_good_news_and_are_kept(market):
    """급등 후보: 호재 공시가 있는 종목만 3종목. 저녁에 한 번 정하면 다시 계산해도 그대로이고, 예전 방식들이 골랐을 종목도 따로 적습니다."""
    from scanner import surge
    up = fake_surge(market); codes = list(up["W"].index); r = export.scan(market, up20=up); got = [x["c"] for x in r["surge"]]
    assert len(got) == 3 and all(codes.index(c) >= 30 for c in got) and r["gate"]["surge"] == got and r["picks"]["surge"][:3] == got and len(r["surge0"]) == 3 and export.scan(market)["surge"] == []
    assert all(set(x["mix"]) == {"호재", "차트", "수급"} and 98 <= sum(x["mix"].values()) <= 102 and x["mix"]["차트"] > 50 for x in r["surge"]) and got[0] not in [x["c"] for x in export.scan(market, up20=fake_surge(market), warnings={got[0]: "투자경고"})["surge"]]
    names = {s[0]: s[1] for s in r["stocks"]}; read = lambda nos, titles, nm: {no: dict(e=["가나와 3,690억 원 규모의 계약을 맺었습니다."]) for no in nos if titles[no].startswith("단일")}
    surge.news(r["surge"], names, read); assert r["surge"][0]["nw"] == [["공급계약 3,690억", "2026-12-22", "가나와 3,690억 원 규모의 계약을 맺었습니다.", "20261222000001"], ["실적 발표", "2026-12-20", "", "20261220000001"]]      # 뚜렷한 호재를 먼저
    rec, day = dict(days=[], rows=[]), datetime.strptime(r["asof"], "%Y-%m-%d").replace(hour=19); record.add(rec, r, day); assert [x["c"] for x in record.last(rec)] == got and [x["c"] for x in record.last(rec, "surge0")] == r["surge0"]
    # 나란히 적는 방식(surge1~3)은 같은 호재 조건 안에서 따로 골라 적기만 하고, 성적과 화면에는 넣지 않음. 준비하지 못한 것이 있어도 추천은 그대로
    for k in surge.SIDE[1:]:
        side = r[k]; assert len(side) == 3 and all(codes.index(c) >= 30 for c in side) and [x["c"] for x in record.last(rec, k)] == side and k not in record.view(rec)["sum"]
    assert all("ru" not in x for k in surge.SIDE for x in record.last(rec, k)) and all(x["ru"] == list(surge.RULE) for x in record.last(rec))      # 화면 추천에만 새 규칙, 나란히 적는 것은 옛 규칙
    for bad in ({}, dict(up["side"], surge1=dict(up["side"]["surge1"], parts={"호재": dict(w=1., use=["없음"])}))): z = export.scan(market, up20=dict(fake_surge(market), side=bad)); assert [x["c"] for x in z["surge"]] == got and z["surge1"] == [] and len(z["surge2"]) == (3 if bad else 0)
    later = export.scan(market); record.add(rec, later, day.replace(hour=23)); assert [x["c"] for x in record.last(rec)] == got and record.view(rec)["sum"]["surge"]["wait"] == 3
    v = surge.view(record.last(rec), market); assert v["day"] == r["asof"] and v["buy"] == surge.next_open(r["asof"]) and [x["c"] for x in v["rows"]] == got and len(v["rows"][0]["k"]) == surge.BARS and "b" not in v["rows"][0] and v["ru"] == list(surge.RULE) and surge.view([], market) is None
    assert surge.ready("2026-12-24", datetime(2026, 12, 25, 9)) and not surge.ready("2026-12-24", datetime(2026, 12, 24, 15, 43)) and surge.ready("2026-12-24", datetime(2026, 12, 24, 19, 7)) and surge.next_open("2026-12-24") == "2026-12-28"


def test_surge_reason_bar_follows_what_the_model_saw():
    """'고른 이유' 막대: 한꺼번에 보는 모델의 몫은 실제로 본 변수의 갈래로 나누고, 시장 전체를 보는 칸은 뺍니다."""
    from scanner import surge
    G = surge.group_of; assert [G(c) for c in ("t_hi60", "g_p_rank5", "n_cgo", "p_ret5", "s_fo5", "l_fr60", "q_d_con", "q_이익성장", "p_f_contract5", "h_con20", "hn_age", "t_m_ret", "t_dow")] == ["차트"] * 4 + ["수급"] * 2 + ["호재"] * 5 + [None] * 2
    class M:      # 변수마다 기여가 정해진 모델
        def predict(self, x, pred_contrib=False): return np.array([[3., -1., 0., 9., .5]])
    v = dict(models=dict(a=dict(cols=["h_age"], m=[M()]), b=dict(cols=["t_hi60", "s_fo5", "q_d_con", "t_dow"], m=[M()])), parts={"호재": dict(w=.15, use=["a"]), "모두": dict(w=.85, use=["b"])}); E = pd.DataFrame(1., ["A"], ["h_age", "t_hi60", "s_fo5", "q_d_con", "t_dow"])
    assert surge.shares(v, E, {"호재": pd.Series(dict(A=1.)), "모두": pd.Series(dict(A=1.))}, "A") == {"호재": 15, "차트": 64, "수급": 21} and surge.shares(v, E, {"호재": pd.Series(dict(A=.2)), "모두": pd.Series(dict(A=1.))}, "A") == {"호재": 0, "차트": 75, "수급": 25}


def test_surge_rule_change_keeps_old_picks_on_their_rule(market):
    """규칙이 바뀌어도 이미 알린 추천은 처음 규칙(+20%/-10%/10거래일)으로, 새 추천은 적어 둔 규칙으로 채점하고 보여 줍니다."""
    from scanner import surge
    one = np.ones((15, 1)) * 100.; O, H, L, C = one.copy(), one * 1.05, one * .95, one.copy(); new = (.15, .10, 5)
    assert surge.result(O, H, L, C, 0, 1, 14, new) == (0., "기간", 5) and surge.result(O, H, L, C, 0, 1, 4, new) is None and surge.result(O, H, L, C, 0, 1, 14)[2] == 10
    H[4] = 116; assert surge.result(O, H, L, C, 0, 1, 14, new) == (.15, "목표", 4) and surge.result(O, H, L, C, 0, 1, 14) == (0., "기간", 10)
    k = market.px["Close"].iloc[-12:].notna().all().idxmax(); d = str(market.dates[-12])[:10]; x = dict(d=d, at="", k="surge", r=1, c=k, n="", px=float(market.px["Close"][k].iloc[-12]), st="대기", y={})
    rec = dict(days=[d], rows=[dict(x), dict(x, ru=[.15, .10, 5])]); record.score(rec, market); a, b = rec["rows"]; assert a["st"] in record.DONE and b["st"] in record.DONE and b["xd"] <= a["xd"] and b["xd"] <= str(market.dates[-7])[:10]
    v = record.view(rec)["deals"]; assert v[0][9]["ru"] == [.15, .10, 5] and "ru" not in v[1][9]
    assert surge.view([a], market)["ru"] == [.20, .10, 10] and surge.view([b], market)["ru"] == [.15, .10, 5] and surge.till("2026-12-30", 10) == "2027-01-14" and surge.till("2027-01-05", 5) == "2027-01-11"
    row = dict(c="A", n="A", px=10000, mix={}, w=[], k=[], nw=[]); r = dict(asof="2027-01-04", themes=[], detail={}, news=dict(stocks=[]), stocks=[["A", "A", "P", 10000, 0., 0., .2, 0.]], surge=dict(day="2027-01-04", buy="2027-01-05", ru=[.15, .10, 5], rows=[row]))
    t = telegram.evening(r); assert "11,500" in t and "(+15%)" in t and "9,000" in t and "1/11(월) 종가" in t and "5거래일째" in t


def test_surge_stop_waits_for_the_close(monkeypatch):
    """지금 파는 법: 손절은 종가로 확인해 다음 날 시가에, 장중 -12%면 바로, 5거래일을 채우면 다음 날 시가에. 성적과 알림에도 그대로 나갑니다."""
    from datetime import datetime as dt
    from types import SimpleNamespace
    from scanner import surge
    R, nan = surge.RULE, float("nan"); assert R == (.15, .10, 5, .12) and surge.OLD == (.15, .10, 5)
    O = H = L = C = None
    def flat():
        nonlocal O, H, L, C
        one = np.ones((15, 1)) * 100.; O, H, L, C = one.copy(), one * 1.05, one * .95, one.copy()
    res, due = lambda last=14, ru=R: surge.result(O, H, L, C, 0, 1, last, ru), lambda last: surge.due(O, H, L, C, 0, 1, last, R)
    flat(); assert res() == (0., "기간", 6) and res(5) is None and due(5) == "기간" and due(4) == "" and res(14, surge.OLD) == (0., "기간", 5)
    L[3] = 89; assert res() == (0., "기간", 6) and res(14, surge.OLD) == (-.10, "손절", 3)                                                # 장중 -11%까지 갔다가 종가에 돌아온 날
    C[3] = 90; O[4] = 92; assert due(3) == "손절" and res(3) is None and res()[1:] == ("손절", 4) and abs(res()[0] + .08) < 1e-9          # 종가가 -10%면 다음 날 시가에
    O[4] = nan; assert due(4) == "손절" and res()[1:] == ("손절", 5)                                                                       # 그날 거래가 멈췄으면 다시 열린 첫 시가에
    L[3] = 88; assert res() == (-.12, "손절", 3)                                                                                          # 장중 -12%면 바로
    flat(); O[2] = 85; assert res()[1:] == ("손절", 2) and abs(res()[0] + .15) < 1e-9                                                     # 크게 낮게 시작하면 그 시가에
    flat(); H[4] = 116; assert res() == (.15, "목표", 4)
    flat(); O[6] = nan; assert due(6) == "기간" and res()[1:] == ("기간", 7)
    assert surge.last_day("2027-01-05", R) == ("2027-01-12", "아침 시가") and surge.last_day("2027-01-05", surge.OLD) == ("2027-01-11", "종가") and surge.last_day("2026-12-30", surge.PREV) == ("2027-01-14", "종가")
    # 성적: 다음 날 아침에 팔기로 정해지면 go, 어떻게 손절했는지 hw, 같은 추천을 예전 파는 법으로도 채점(o)
    days = ["2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07", "2027-01-08", "2027-01-11", "2027-01-12"]; flat(); O, H, L, C = (np.tile(x[:7] * 100, 4) for x in (O, H, L, C))
    L[2, 0], C[2, 0], O[3, 0] = 8800 + 50, 8900, 9100; L[2, 1] = 8700; O[3, 2], L[3, 2] = 8500, 8400
    def scored(n):
        m = SimpleNamespace(dates=days[:n], px={k: pd.DataFrame(v[:n], days[:n], list("ABCD")) for k, v in dict(Open=O, High=H, Low=L, Close=C).items()})
        rec = dict(days=[days[0]], rows=[dict(d=days[0], at="", k="surge", r=q, c=c, n=c + c, px=10000., st="대기", ru=list(R)) for q, c in enumerate("ABCD", 1)]); record.score(rec, m); return rec, m
    rec, m = scored(3); a, b, c, d = rec["rows"]; assert a["st"] == "보유" and a["go"] == "손절" and a["o"][:2] == [round(-.10 - config.ROUND_TRIP, 4), "손절"] and (b["st"], b["hw"], b["x"]) == ("손절", "장중", 8800) and "go" not in c and "o" not in d
    v = record.view(rec); assert [x[9].get("go") for x in v["deals"]] == [None, None, None, "손절"] and v["deals"][2][9]["hw"] == "장중" and all("o" not in x for x in v["rows"])
    z = surge.view(rec["rows"], m)["rows"]; assert z[0]["go"] == "손절" and "go" not in z[2] and "go" not in surge.view(rec["rows"], m, None, False)["rows"][0]
    row = dict(c="E", n="E", px=10000, mix={}, w=[], k=[], nw=[]); r = dict(asof=days[2], themes=[], detail={}, news=dict(stocks=[]), stocks=[["E", "E", "P", 10000, 0., 0., .2, 0.]], surge=dict(day=days[2], buy=days[3], ru=list(R), rows=[row]), record=v, gate=dict(lead=[], swing=[]), cfg=dict(pick=2))
    t = telegram.evening(r); assert "(종가 -10%)" in t and "다음 날 아침 시가" in t and "-12%까지 밀리면 바로" in t and "1/14(목) 아침 시가" in t and "1/7(목) 아침 시가에 팔 종목" in t and "AA</b> (1/5에 산 것): 종가가 손절가 이하로 끝남" in t and "BB" not in t
    t = telegram.morning(r, {}, [], [], dt(2027, 1, 7, 8)); assert "급등을 들고 있다면" in t and "AA</b> (1/5에 산 것)" in t and "종가가 산 값 -10% 이하면 다음 날 아침에, 장중 -12%면 바로" in t and "1/14(목) 아침 시가에 팔기" in t
    assert "이어 들 종목" not in t and "투자금의 8%" in telegram.evening(r)
    two = dict(r, stocks=[["A", "AA", "P", 10000, 0., 0., .2, 0.]], surge=dict(r["surge"], rows=[dict(row, c="A", n="AA", px=8900)])); t = telegram.evening(two)      # 팔기로 한 저녁에 또 고르면 팔지 않고 이어 듦
    assert "시가에 팔 종목" not in t and "팔지 말고 이어 들 종목" in t and "🎯 약 10,230원 · 🛑 약 8,010원" in t and "새로 산 값으로 보고" in t
    t = telegram.morning(two, {}, [], [], dt(2027, 1, 7, 8)); assert "급등을 들고 있다면" not in t and "이어 들 종목" in t
    hurt = dict(two, news=dict(stocks=[dict(c="A", d=-1, s=2, a=0, t="유상증자결정", u="u")])); assert telegram.leaving(hurt, days[3])[1] == [] and len(telegram.leaving(hurt, days[3])[0]) == 1      # 큰 악재가 나오면 그대로 팖
    monkeypatch.setattr(config, "ROLL_FROM", days[3]); assert telegram.leaving(two, days[3])[1] == [] and len(telegram.leaving(two, days[3])[0]) == 1; monkeypatch.undo()
    assert telegram.leaving(r, "2027-01-08") == ([], []) and "들고 있다면" not in telegram.evening(dict(r, record=dict(deals=[]))) and "들고 있다면" not in telegram.morning(dict(r, record={}), {}, [], [], dt(2027, 1, 7, 8))
    rec, m = scored(7); a, b, c, d = rec["rows"]; assert (a["st"], a["hw"], a["x"], a["xd"], a.get("go")) == ("손절", "종가", 9100, days[3], None) and (c["st"], c["hw"], c["x"]) == ("손절", "시가", 8500) and (d["st"], d["xd"], d["o"][1:]) == ("기간", days[6], ["기간", days[5]])
    assert record.account(rec, m)["n"] == 4 and abs(record.account(rec, m)["curve"][0][1] - 1e7) < 1e5


def test_surge_skips_stocks_with_fresh_big_bad_filings(monkeypatch):
    """고르는 날까지 사흘 안에 큰 악재 공시가 나온 종목은 처음부터 뺍니다. 오래된 것, 정정, 가벼운 악재, 다음 거래일 공시는 그대로 둡니다."""
    from types import SimpleNamespace
    from scanner import surge
    f = pd.DataFrame([["20261224", "A", "주요사항보고서(유상증자결정)", "1"], ["20261221", "B", "주요사항보고서(전환사채권발행결정)", "2"], ["20261220", "C", "주요사항보고서(유상증자결정)", "3"], ["20261224", "D", "[기재정정]주요사항보고서(유상증자결정)", "4"],
                      ["20261223", "E", "최대주주변경", "5"], ["20261223", "F", "단일판매ㆍ공급계약체결", "6"], ["20261225", "G", "횡령ㆍ배임혐의발생", "7"], ["20261228", "H", "주요사항보고서(유상증자결정)", "8"]], columns=["d", "c", "t", "no"])
    codes = list("ABCDEFGH"); days = pd.bdate_range("2026-05-01", "2026-12-24")
    monkeypatch.setattr(surge.cells, "load", lambda n: dict(models={})); seen = []; monkeypatch.setattr(surge.good, "features", lambda f, d, c, x, void=(): seen.append(void) or (pd.DataFrame(index=c), pd.Series(True, c), {}))
    monkeypatch.setattr(surge.filing, "undone", lambda f, since: {"6"} if since == f"{days[-20]:%Y%m%d}" else set())      # 맺었다가 해지한 계약은 최근 20거래일 안의 것만 찾아 넘김
    g = surge.prepare(pd.DataFrame(index=codes), f, SimpleNamespace(dates=[f"{d:%Y-%m-%d}" for d in days], px=dict(Close=pd.DataFrame(1., days, codes))))["gate"]
    assert list(g.index[g]) == list("CDEFH") and surge.hurt(f, "2026-12-24") >= {"A", "B", "G"} and seen == [{"6"}]


def test_evening_surge_message_goes_out_once(monkeypatch, tmp_path):
    """저녁 급등 후보 알림: 새로 고른 저녁에 한 번만, 살 시간이 지나면 안 보내고, 그 뒤 큰 악재가 나온 종목만 다시 알립니다."""
    from datetime import datetime as dt
    row = lambda c, n, px: dict(c=c, n=n, px=px, mix={}, w=[], k=[], nw=[["공급계약 39억", "2026-12-21", "", "1"]])
    r = dict(asof="2026-12-28", mode="close", themes=[["수소", ["000010", "000020", "000030"]]], detail={"000010": dict(fin=[1, 5]), "000020": dict(fin=[1, -5])}, news=dict(stocks=[]),
             stocks=[[c, n, "P", px, 0., 0., .2, 0.] for c, n, px in (("000010", "가&나", 735000), ("000020", "다라", 16600), ("000030", "마바", 16070))],
             surge=dict(day="2026-12-28", buy="2026-12-29", rows=[row("000010", "가&나", 735000), row("000020", "다라", 16600), row("000030", "마바", 16070)]))
    t = telegram.evening(r, "https://x"); assert "12/29(화) 아침 시가" in t and "가&amp;나" in t and "882,000" in t and "661,000" in t and "1/13(수) 종가" in t and "공급계약 39억 (12/21 공시)" in t and t.count("🎯 팔 가격") == 3 and "💪 영업흑자" in t and "⚠️ 영업적자" in t
    assert all(t.count(f"<{x}>") == t.count(f"</{x}>") for x in ("b", "blockquote")) and "%가 " not in t
    monkeypatch.setattr(data, "CACHE", tmp_path / "c"); sent = []; monkeypatch.setattr(telegram, "send", lambda x, chat=None, quiet=False: sent.append((x, quiet)) or True); at = lambda d, h, m=0: dt(2026, 12, d, h, m)
    scan.send_surge(dict(r, asof="2026-12-29"), at(29, 19)); scan.send_surge(r, at(29, 9)); scan.send_surge(dict(r, surge=None), at(28, 19)); assert not sent          # 어제 고른 것, 살 시간이 지난 것, 고르지 못한 날
    scan.send_surge(dict(r, asof="2026-12-24", surge=dict(r["surge"], day="2026-12-24", buy="2026-12-28")), at(26, 1)); assert not sent                              # 시작하기로 한 날보다 앞선 목록
    scan.send_surge(r, at(28, 19, 25)); scan.send_surge(r, at(28, 22, 45)); assert len(sent) == 1 and sent[0][1] is False
    soft = dict(c="000020", d=-1, s=1, a=None, t="나쁜 기사", u="u"); r["news"] = dict(stocks=[soft]); scan.send_surge(r, at(28, 23, 20)); assert len(sent) == 1 and "나쁜 기사" in telegram.evening(r) and telegram.evening(r).count("🎯 팔 가격") == 3
    r["news"] = dict(stocks=[soft, dict(c="000030", d=-1, s=2, a=0, t="<유상증자>", u="u")]); scan.send_surge(r, at(28, 23, 20)); scan.send_surge(r, at(29, 0, 25)); assert len(sent) == 2 and "마바" in sent[1][0] and "&lt;유상증자&gt;" in sent[1][0] and sent[1][1] is True      # 한밤중이면 소리 없이
    (tmp_path / "c" / "marks" / "surge_sent.json").unlink(); scan.send_surge(r, at(29, 0, 25)); scan.send_surge(r, at(29, 6)); assert len(sent) == 3 and "사지 마세요" in sent[2][0] and sent[2][0].count("🎯 팔 가격") == 2
    r["news"] = dict(stocks=[dict(c=c, d=-1, s=2, a=0, t="거래정지", u="u") for c in ("000010", "000020", "000030")]); assert "이번에는 쉽니다" in telegram.evening(r) and "파는 방법" not in telegram.evening(r)


def test_repeated_surge_picks_are_marked(market):
    """이어서 고른 급등 후보: 처음 고른 날과 며칠째인지(빠진 날이 있으면 몇 번째). 이미 판 것은 세지 않고 새로 고른 것으로 봅니다."""
    from scanner import surge
    x = lambda d, c, st="대기", k="surge": dict(d=d, k=k, r=1, c=c, n=c, px=100., st=st)
    R = [x("2026-12-22", "A", "보유"), x("2026-12-22", "B", "보유"), x("2026-12-22", "C", "손절"), x("2026-12-23", "A"), x("2026-12-23", "D"), x("2026-12-23", "E", k="surge0"), x("2026-12-24", "A"), x("2026-12-24", "B"), x("2026-12-24", "C"), x("2026-12-24", "E")]
    z = record.again(dict(rows=R)); assert z == {"A": dict(d="2026-12-22", n=3, s=1), "B": dict(d="2026-12-22", n=2, s=0)} and record.again(dict(rows=[])) == {}      # C는 이미 팔았고 E는 다른 방법이 고른 것
    R[0]["st"] = "목표"; assert record.again(dict(rows=R))["A"] == dict(d="2026-12-23", n=2, s=1)
    k = market.px["Close"].columns[0]; v = surge.view([x(str(market.dates[-1])[:10], k)], market, {k: z["A"]}); assert v["rows"][0]["rep"]["n"] == 3 and "rep" not in surge.view([x(str(market.dates[-1])[:10], k)], market)["rows"][0]
    row = lambda c, **q: dict(dict(c=c, n=c, px=10000, mix={}, w=[], k=[], nw=[]), **q); r = dict(asof="2026-12-24", themes=[], detail={}, news=dict(stocks=[]), stocks=[[c, c, "P", 10000, 0., 0., .2, 0.] for c in "ABF"], surge=dict(day="2026-12-24", buy="2026-12-28", rows=[row("A", rep=z["A"]), row("B", rep=z["B"]), row("F")]))
    t = telegram.evening(r); assert "🔁 12/22부터 3일째" in t and "🔁 12/22부터 2번째" in t and t.count("🆕 새로 고름") == 1 and "이미 샀다면" in t
    r["surge"]["rows"] = [row("F")]; assert "이미 샀다면" not in telegram.evening(r)


def test_surge_deals_are_judged_by_the_first_touch(market):
    """시가에 사서 +20% 또는 -10%에 먼저 닿는 쪽, 열흘째까지면 그날 종가. 성적에도 들어갑니다."""
    from scanner import surge
    one = np.ones((15, 1)) * 100.; O, H, L, C = one.copy(), one * 1.05, one * .95, one.copy()
    assert surge.result(O, H, L, C, 0, 1, 14) == (0., "기간", 10) and surge.result(O, H, L, C, 0, 6, 14) is None                      # 열흘째 종가 / 아직
    H[4] = 121; assert surge.result(O, H, L, C, 0, 1, 14) == (.20, "목표", 4)
    L[4] = 89; assert surge.result(O, H, L, C, 0, 1, 14) == (-.10, "손절", 4)                                                          # 같은 날 둘 다 닿으면 손절로
    O[3] = 125; assert surge.result(O, H, L, C, 0, 1, 14) == (.25, "목표", 3)                                                          # 갭으로 넘으면 시가에
    d = market.dates[-12]; k = market.px["Close"].iloc[-12:].notna().all().idxmax(); y = dict(mix={"호재": 60, "차트": 30, "수급": 10}, nw=[["특허", "2026-12-01", "", ""]], w=[])
    x = dict(d=str(d)[:10], at="", k="surge", r=1, c=k, n="", px=float(market.px["Close"][k].iloc[-12]), st="대기", y=y); rec = dict(days=[x["d"]], rows=[x, dict(x, k="surge0")]); record.score(rec, market); buy = round(market.px["Open"][k].iloc[-11])
    assert x["st"] in ("목표", "손절", "기간") and abs(x["b"] - buy) <= 1 and rec["rows"][1]["st"] == x["st"]
    v = record.view(rec); assert len(v["deals"]) == 1 and v["deals"][0][1] == "surge" and v["deals"][0][9]["y"] == y and v["sum"]["surge"]["n"] == 1
    z = surge.view([x], market)["rows"][0]; assert abs(z["b"] - buy) <= 1 and z["st"] == x["st"] and z["mix"] == y["mix"]


def test_good_news_features():
    """호재 변수: 정정 공시는 빼고, 쉬는 날 공시는 앞 거래일 것으로, 좁은 호재가 20거래일 안에 있어야 후보가 됩니다."""
    from scanner import good
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2026-06-01", periods=100)]; codes = ["000010", "000020", "000030", "000040"]
    c = np.full((100, 4), 1000.); c[95:, 0] *= 1.1
    f = pd.DataFrame([[days[95], codes[0], "단일판매ㆍ공급계약체결", "1"], [days[60], codes[1], "주요사항보고서(자기주식취득결정)", "2"], [days[98], codes[2], "[기재정정]단일판매ㆍ공급계약체결", "3"], [days[99], codes[3], "연결재무제표기준영업(잠정)실적(공정공시)", "4"]], columns=["d", "c", "t", "no"])
    X, gate, said = good.features(f, days, codes, c)
    assert list(gate) == [True, False, False, False] and X.loc[codes[0], "h_con5"] == 1 and X.loc[codes[0], "h_con1"] == 0 and X.loc[codes[0], "hn_age"] == 4 and abs(X.loc[codes[0], "hn_react"] - .1) < 1e-9 and X.loc[codes[1], "hn_age"] == 39
    assert X.loc[codes[2], "h_con20"] == 0 and np.isnan(X.loc[codes[2], "hn_age"]) and X.loc[codes[3], "h_age"] == 0 and np.isnan(X.loc[codes[3], "hn_age"]) and said[codes[0]] == [["con", days[95], "1", "단일판매ㆍ공급계약체결"]]
    sat = pd.DataFrame([["20261017", codes[0], "무상증자결정", "9"]], columns=list("dct") + ["no"]); last = [d for d in days if d <= "20261016"]
    X, gate, _ = good.features(sat, last, codes, c[:len(last)]); assert gate[codes[0]] and X.loc[codes[0], "h_free1"] == 1      # 토요일 공시는 금요일 저녁 것으로
    off = pd.DataFrame([[days[95], codes[0], "단일판매ㆍ공급계약해지", "1"], [days[95], codes[1], "주요사항보고서(자기주식취득신탁계약해지결정)", "2"], [days[95], codes[2], "단일판매ㆍ공급계약체결", "3"], [days[97], codes[2], "단일판매ㆍ공급계약해지", "4"]], columns=["d", "c", "t", "no"])
    X, gate, said = good.features(off, days, codes, c)            # 해지 공시는 호재 조건과 화면에서 빼되, 모델이 보는 변수는 배울 때처럼 셈
    assert list(gate) == [False, False, True, False] and [x[2] for x in said[codes[2]]] == ["3"] and codes[0] not in said and codes[1] not in said and X.loc[codes[0], "h_con5"] == 1 and X.loc[codes[2], "hn_n20"] == 2


def test_cancelled_contract_is_not_good_news(monkeypatch):
    """한 달 안에 맺었다가 해지한 공급계약은 호재로 세지 않되, 오래전 계약을 해지한 회사의 새 계약은 그대로 셉니다."""
    from types import SimpleNamespace
    import requests
    from scanner import filing, good, shadow
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2026-06-01", periods=100)]; codes = ["000010", "000020", "000030", "000040"]
    made, end = "단일판매ㆍ공급계약체결", "단일판매ㆍ공급계약해지"
    f = pd.DataFrame([[days[95], codes[0], made + "(자율공시)", "1"], [days[98], codes[0], end, "2"], [days[95], codes[1], made, "3"], [days[98], codes[1], end, "4"],
                      [days[94], codes[2], made, "5"], [days[94], codes[2], made, "6"], [days[97], codes[2], end, "7"], [days[97], codes[3], end, "8"], [days[96], codes[3], "특허권취득(자율공시)", "9"]], columns=["d", "c", "t", "no"])
    iso = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"; asked = []
    off = lambda name, won, d: [["1. 판매ㆍ공급계약 해지 구분", "공사수주"], ["- 해지계약명", name], ["2. 해지내역", "해지금액(원)", won], ["7. 공시유보 관련내용", "유보사유", "-"], ["※ 관련공시", f"{iso(d)} 기타 경영사항(자율공시) {iso(d)} {made}"]]
    on = lambda name, won: [["1. 판매ㆍ공급계약 구분", "공사수주"], ["- 체결계약명", name], ["2. 계약내역", "계약금액(원)", won]]
    docs = {"2": off("발전소", "1,000", days[95]), "4": off("옛 공사", "9,000", "20240105"), "7": off("컨테이너선 2척", "700", days[94]), "5": on("LNG선 1척", "700"), "6": on("컨테이너선  2척", "700")}
    read = lambda nos: asked.extend(nos) or {n: docs[n] for n in nos if n in docs}
    assert filing.deal(docs["7"]) == ("컨테이너선2척", "700", [days[94]]) and filing.deal([["1. 판매ㆍ공급계약 내용", "공유기 구매"], ["계약금액 총액(원)", "12,586"], ["관련공시", "-"]]) == ("공유기구매", "12586", [])
    void = filing.undone(f, days[-good.SPAN], read); assert void == {"1", "6"} and sorted(asked) == ["2", "4", "5", "6", "7"]      # 맺은 것이 없는 회사의 해지 공시는 읽지 않음
    docs["5"], docs["6"] = on("가", "1"), on("나", "700"); assert filing.undone(f, days[-good.SPAN], read) == {"1", "6"}             # 이름이 다르면 금액으로
    assert filing.undone(f, days[-good.SPAN], lambda nos: {}) == set() == filing.undone(f[["d", "c", "t"]], days[0], read)             # 원문을 못 읽으면 빼지 않음
    c = np.full((100, 4), 1000.); X, gate, said = good.features(f, days, codes, c, void)
    assert list(gate) == [False, True, True, True] and codes[0] not in said and [x[2] for x in said[codes[2]]] == ["5"] and X.loc[codes[0], "h_con5"] == 2 and X.loc[codes[0], "hn_age"] == 1      # 모델이 보는 변수는 배울 때처럼
    monkeypatch.delenv("DART_API_KEY", raising=False); monkeypatch.setattr(requests, "get", lambda *a, **k: 1 / 0); assert filing.papers(["2"]) == {}
    # 호재 반영 표시도 지움
    n = 260; rng = np.random.default_rng(3); D = pd.bdate_range("2025-12-29", periods=n); C = 10000 * np.exp(np.cumsum(rng.normal(0, .02, (n, 4)), 0)); T = lambda x: pd.DataFrame(x, index=D, columns=codes)
    m = SimpleNamespace(dates=[f"{d:%Y-%m-%d}" for d in D], px=dict(Open=T(C), High=T(C * 1.02), Low=T(C * .98), Close=T(C), Volume=T(np.full((n, 4), 1e6)), Amount=T(np.full((n, 4), 1e10))))
    d = lambda k: f"{D[k]:%Y%m%d}"; f = pd.DataFrame([[d(-4), codes[0], made, "1"], [d(-4), codes[1], made, "3"], [d(-1), codes[0], end, "2"]], columns=["d", "c", "t", "no"]); meta = shadow.models(); kw = dict(themes=[["가", codes]])
    monkeypatch.setattr(filing, "undone", lambda f, since: set()); r = shadow.reflected(m, kw, f, meta); assert {codes[0], codes[1]} <= set(r["rows"])
    monkeypatch.setattr(filing, "undone", lambda f, since: {"1"}); assert codes[0] not in shadow.reflected(m, kw, f, meta)["rows"] and set(shadow.reflected(m, kw, f, meta, r)["rows"]) == {codes[1]}      # 지난밤에 붙인 표시도


def test_locked_limit_up_cannot_be_bought(market):
    """상한가로 마감한 종목은 살 수 없어 뺍니다. 하루 종일 한 값이었던 날(고가=저가)도 같습니다."""
    from scanner import strategies
    m = data.Market({k: v.copy() for k, v in market.px.items()}, market.info, 1.); c = strategies.allowed(m, export.features(m))["swing"].iloc[-1]; c = c.index[c][0]; p = m.px["Close"][c].iloc[-2]
    for k in ("Open", "High", "Low", "Close"): m.px[k].loc[m.px[k].index[-1], c] = p * 1.299
    assert not strategies.allowed(m, export.features(m))["swing"].iloc[-1][c]
    m.px["High"].loc[m.px["High"].index[-1], c] = p * 1.3; m.px["Low"].loc[m.px["Low"].index[-1], c] = p; m.px["Close"].loc[m.px["Close"].index[-1], c] = p * 1.29      # 상한가에서 밀린 채 마감하면 살 수 있음
    f = export.features(m); assert strategies.allowed(m, f)["swing"].iloc[-1][c] == bool(strategies.universe(m, f).iloc[-1][c])


def test_new_feature_table_is_on_the_right_day(market):
    """새 시세 변수는 마지막 날까지만, 수급은 하루 전까지만 보고, 자료가 없으면 그 칸이 없습니다."""
    from scanner import cells, plus
    n, m_ = market.px["Close"].shape; W = cells.base(market); assert {c[0] for c in W} == {"n"} and len(W) == m_
    r = np.random.default_rng(1); G = {k: r.normal(0, 1e8, (60, m_)) for k in ("fr", "org", "ind", "pen", "tr", "pe", "prog")}; A = market.px["Amount"].to_numpy()[-61:-1]; W = cells.base(market, None, (G, A, dict(fr1=np.arange(m_))))
    x = np.nansum(G["fr"][-20:], 0) / market.px["Marcap"].to_numpy(np.float32)[-2]; assert np.allclose(W["l_frmc20"], x, rtol=1e-4, equal_nan=True) and list(W["s_fr1"]) == list(range(m_))
    e = dict(a=np.array([1., 2., 3.])); assert list(cells.encode(pd.DataFrame(dict(a=[.5, 1., 1.5, 9., np.nan])), e)["a"].fillna(-1)) == [0, 0, 1, 3, -1]
    a = np.clip(r.standard_t(4, (300, 6)) * .03, -.3, .3).astype(np.float32); assert np.allclose(plus.skew(a, 60, 45)[80:], pd.DataFrame(a).rolling(60, min_periods=45).skew().to_numpy()[80:] / (60 * 59) ** .5 * 58, atol=.02)


def test_every_new_model_column_has_a_plain_reason():
    from scanner import cells, lead
    f = cells.HERE / "meta.json"
    if not f.exists():
        pytest.skip("새 모델 파일이 아직 없음")
    cols = {c for v in json.loads(f.read_text(encoding="utf-8")).values() for x in v["models"].values() for c in x["cols"]}
    lost = [c for c in cols if not isinstance(cells.key(c), int) and not (cells.key(c) in cells.SAY or cells.key(c) in lead.SAY or cells.key(c) in model.SAY)]
    assert set(lost) <= {f"t_{k}" for k in ("m_b20", "m_b60", "m_ret1", "m_ret5", "m_ret20", "m_vol", "m_adv", "m_limit", "dow", "long_gap")}, lost      # 시장 상태는 그날 모든 종목이 같아 이유로 말하지 않음


def test_trade_outcome_order_is_only_recorded(monkeypatch):
    """매매 결과로 배운 순위는 적자·경고 종목을 빼고 남기고, 실제 추천은 건드리지 않습니다."""
    from types import SimpleNamespace
    from scanner import export, model, shadow
    codes = [f"{k:06d}" for k in range(10, 90, 10)]
    ok = pd.DataFrame([[True] * 8], columns=codes)
    monkeypatch.setattr(export, "features", lambda m: {})
    monkeypatch.setattr(export, "universe", lambda m, f: None)
    monkeypatch.setattr(export, "allowed", lambda m, f: dict(swing=ok))
    monkeypatch.setattr(model, "features", lambda m: {})
    monkeypatch.setattr(model, "Peers", lambda *a: SimpleNamespace(at=lambda d: (pd.DataFrame(dict(p_rank20=1., p_rank5=1.), index=codes), {})))
    monkeypatch.setattr(model, "score", lambda *a: pd.DataFrame(dict(s=np.arange(8, 0, -1.)), index=codes))
    monkeypatch.setattr(model, "matrix", lambda tech, idx, day, names: np.zeros((len(idx), 1)))
    D = dict(asof="2026-12-24", gate=dict(swing=codes[:2], lead=codes[2:5]), spare=dict(swing=codes[5:7]), stocks=[[c, *[None] * 14, "투자경고" if c == codes[7] else ""] for c in codes])
    up = SimpleNamespace(predict=lambda x: np.arange(len(x)) * 1.)                 # 앱 순위와 정반대로 보는 모델
    fin = {codes[0]: [["2026-11-14", -5, 100, 50]]}
    r = shadow.traded(None, D, fin, dict(trade=dict(cols=["a"], m=dict(p=[up]))))
    assert codes[0] not in r["swing"] + r["lead"] and codes[7] not in r["swing"] and len(r["swing"]) == 4 and len(r["lead"]) == 3
    assert r["now"] == dict(swing=codes[:2] + codes[5:7], lead=codes[2:5]) and D["gate"]["swing"] == codes[:2] and shadow.traded(None, D, fin, {}) == {}
    # 매매 결과로 배운 순위 2: 지금 순위(now), 반씩 더한 것(new), 새 모델만(only)을 나란히 남김
    m = SimpleNamespace(px=dict(Close=pd.DataFrame([[1.] * 8], columns=codes)), dates=["2026-12-24"])
    pick = SimpleNamespace(predict=lambda x: x[:, 1])
    v = dict(outcome=dict(cols=["a", "p_x"], m=dict(p=[pick, pick])))
    r = shadow.outcome(m, D, dict(x=np.array([0, 9, 1, 2, 3, 4, 5, 8.])), None, fin, v)
    assert r["now"]["swing"] == codes[1:7] and r["only"]["swing"] == [codes[1], *codes[6:1:-1]] and r["new"]["swing"][0] == codes[1]
    assert set(r["new"]["swing"]) == set(codes[1:7]) and len(r["new"]["lead"]) == 6 and shadow.outcome(m, D, {}, None, fin, {}) == {}
    s = pd.DataFrame(dict(c=codes[:6], safe=[9., 1, 2, 5, 4, 3]))                   # 급락 위험이 낮은 스윙: 점수가 없는 종목은 0점, 적자·경고는 뺌
    r = shadow.safest(None, D, fin, s)
    assert r["pick"] == [codes[3], codes[4]] and dict(r["pool"])[codes[6]] == 0 and codes[0] not in dict(r["pool"]) and codes[7] not in dict(r["pool"]) and shadow.safest(None, D, fin, s[["c"]]) == {}


def test_news_reflection_labels():
    from types import SimpleNamespace
    from scanner import shadow
    n, codes = 260, ["000010", "000020", "000030"]; rng = np.random.default_rng(3); days = pd.bdate_range("2025-12-29", periods=n)
    C = 10000 * np.exp(np.cumsum(rng.normal(0, .02, (n, 3)), 0)); T = lambda x: pd.DataFrame(x, index=days, columns=codes)
    m = SimpleNamespace(dates=[f"{d:%Y-%m-%d}" for d in days], px=dict(Open=T(C), High=T(C * 1.02), Low=T(C * .98), Close=T(C), Volume=T(np.full((n, 3), 1e6)), Amount=T(np.full((n, 3), 1e10))))
    d = lambda k: f"{days[k]:%Y%m%d}"
    f = pd.DataFrame([[d(-1), "000010", "단일판매ㆍ공급계약체결", "1"], [d(-3), "000020", "[기재정정]단일판매ㆍ공급계약체결", "2"], [d(-12), "000030", "무상증자결정", "3"], [d(-2), "000020", "임원ㆍ주요주주특정증권등소유상황보고서", "4"]], columns=["d", "c", "t", "no"])
    D, meta = dict(themes=[["가", codes]]), shadow.models()
    r = shadow.reflected(m, D, f, meta)
    assert list(r["rows"]) == ["000010"] and r["rows"]["000010"][0] == m.dates[-1] and r["rows"]["000010"][1] in (0, 1, 2) and len(r["days"]) == shadow.KEEP
    again = shadow.reflected(m, D, f, meta, dict(days=r["days"], rows={**r["rows"], "000030": [m.dates[-12], 1], "000020": [m.dates[-5], 2]}))
    assert set(again["rows"]) == {"000010", "000020"} and again["rows"]["000020"] == [m.dates[-5], 2]      # 열흘 지난 것은 지우고, 이미 계산한 날은 그대로


def test_reads_are_optional(monkeypatch, tmp_path):
    import requests
    from types import SimpleNamespace
    import scan
    from scanner import shadow
    monkeypatch.setattr(data, "CACHE", tmp_path); monkeypatch.setattr(shadow.time, "sleep", lambda s: None)
    R = dict(asof="2026-12-23", stocks=[["000010"]]); got = {}
    monkeypatch.setattr(requests, "get", lambda *a, **k: SimpleNamespace(status_code=200, raise_for_status=lambda: None, content=json.dumps(got).encode()))
    got.update(asof="2026-12-22", rows={"000010": ["2026-12-22", 2], "999990": ["2026-12-22", 0]}); assert scan.reads(R) == {"000010": ["2026-12-22", 2]}
    good = dict(got); got["asof"] = "2026-12-01"; assert scan.reads(R) == {}
    got.clear(); assert scan.reads(R) == {}; got.update(good); scan.reads(R)

    def down(*a, **k):
        raise requests.ConnectionError
    monkeypatch.setattr(requests, "get", down); assert scan.reads(R) == {"000010": ["2026-12-22", 2]}         # 잠깐 막혀도 지난번에 받아 둔 것으로
    (tmp_path / "reads" / "read.json").unlink(); assert scan.reads(R) == {}


def test_target_steps_down_each_day():
    """팔 가격은 1일째 110 → 107 → 105 → 103 → 102(산 값 100, 하루 움직임 10)."""
    from scanner import risk
    d0, low = (100, 100, 100, 100), (100, 101, 99, 100)
    t = sim("swing", [d0, (100, 109, 99, 100), (100, 106.9, 99, 100), (100, 105, 99, 100)] + [low] * 6, 100, 60, 110)
    assert t.why[0] == "목표" and t.sell[0] == pytest.approx(105)                              # 3일째 값에 닿음. 109와 106.9는 그날 값에 못 미침
    t = sim("swing", [d0, low, (108, 109, 107, 108)] + [low] * 7, 100, 60, 110); assert t.sell[0] == 108      # 시가가 이미 그날 값 위면 시가에
    t = sim("swing", [d0, (98, 107.7, 98, 100)] + [low] * 8, 100, 60, 110); assert t.why[0] == "목표" and t.sell[0] == pytest.approx(98 + 9.8 * .3)      # 산 값 기준으로 같은 비율. 4일째 값에 닿음
    assert risk.steps([10000, 8000, 11000]) == [11000, 10700, 10500, 10300, 10200]


def zone_market(opens, highs=None, lows=None):
    from types import SimpleNamespace
    days = [f"2026-12-{16 + k:02d}" for k in range(len(opens))]
    T = lambda v: pd.DataFrame({"A": v}, index=days, dtype=float)
    return SimpleNamespace(dates=days, px=dict(Open=T(opens), High=T(highs or [x + 1 for x in opens]), Low=T(lows or [x - 1 for x in opens]), Close=T(opens)))


def test_record_zone_is_scored_apart():
    """살 가격 1000: 1005에 시작하면 추천 성적은 미체결, 변동 구간 채점만. 1011은 구간 밖."""
    row = lambda **k: dict(d="2026-12-16", at="", k="swing", r=1, c="A", n="가", px=1010, e=1000, s=800, t=1100, pr=70., st="대기", w=list(config.SWING_STEPS), **k)
    rec = dict(days=["2026-12-16"], rows=[row()])
    record.score(rec, zone_market([1010, 1005, 1005], [1011, 1006, 1080])); x = rec["rows"][0]
    assert x["st"] == "미체결" and "b" not in x and x["z"]["b"] == 1005 and x["z"]["st"] == "목표"
    assert x["z"]["x"] == round(1005 + 100.5 * .7) and x["z"]["ret"] == pytest.approx(70.35 / 1005 - config.ROUND_TRIP, abs=1e-3)      # 2일째 팔 가격
    v = record.view(rec); assert v["sum"]["swing"]["n"] == 0 and v["sum"]["swing"]["miss"] == 1 and v["zone"]["n"] == 1 and v["zone"]["win"] == 1 and v["deals"] == []
    held = dict(days=["2026-12-16"], rows=[row()]); record.score(held, zone_market([1010, 1005])); assert held["rows"][0]["z"]["st"] == "보유" and record.view(held)["zone"]["hold"] == 1
    record.score(held, zone_market([1010, 1005, 1005], [1011, 1006, 1080])); assert held["rows"][0]["z"]["st"] == "목표"      # 이어서 채점
    far = dict(days=["2026-12-16"], rows=[row()]); record.score(far, zone_market([1010, 1011, 1011])); assert far["rows"][0]["z"] == 0 and record.view(far)["zone"]["rows"] == []
    old = dict(days=["2026-12-16"], rows=[{k: v for k, v in row().items() if k != "w"} | dict(e=1010, s=900, t=1060)])
    record.score(old, zone_market([1010, 1000, 1000, 1000], [1011, 1001, 1040, 1048])); assert old["rows"][0]["st"] == "보유"      # 예전 추천은 그때의 고정 목표로


def test_hold_alert_follows_steps(monkeypatch, tmp_path):
    import json
    from scanner import hold, telegram
    monkeypatch.setattr(hold, "FILE", tmp_path / "hold.bin"); monkeypatch.setenv("TELEGRAM_TOKEN", "T"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "7")
    box = [dict(update_id=1, message=dict(chat=dict(id=7, type="private"), text="/start h_005930_10000_8000_11000_270105_261228"))]
    monkeypatch.setattr(telegram, "updates", lambda off: box); out = []; say = lambda t: out.append(t) or True
    b = dict(off=0, items={}); hold.listen(b, say); x = b["items"]["005930"]
    assert x["f"] == "2026-12-28" and x["w"] == list(config.SWING_STEPS)
    assert [hold.goal(x, d) for d in ("2026-12-28", "2026-12-29", "2026-12-30", "2027-01-04", "2027-01-05", "2027-01-20")] == [(11000, 1), (10700, 2), (10500, 3), (10300, 4), (10200, 5), (10200, 5)]      # 12/31·1/1·주말은 쉼
    q = lambda hi, lo, c: (lambda codes: pd.DataFrame([dict(Name="삼성전자", High=hi, Low=lo, Close=c)], index=codes))
    hold.check(b, q(10100, 9900, 10000), "2026-12-28", say); assert "오늘 팔 가격 11,000원" in out[-1]
    hold.check(b, q(10100, 9900, 10000), "2026-12-29", say); assert "바뀌는 날" in out[-1] and "10,700원" in out[-1] and "2일째" in out[-1]; n = len(out)
    hold.check(b, q(10100, 9900, 10000), "2026-12-29", say); assert len(out) == n                                           # 하루 한 번만
    c = json.loads(json.dumps(b)); hold.check(c, q(10710, 9900, 10650), "2026-12-29", say); assert "팔 가격에 닿았습니다" in out[-1] and not c["items"]
    assert hold.goal(dict(t=500), "2026-12-29") == (500, 0)                                                                  # 예전 방식으로 등록한 것은 고정 가격


def test_kis_gives_up_when_nothing_answers(monkeypatch):
    """증권사에 닿지 않는 컴퓨터: 45초 안팎에 포기하고, 남은 조회도 기다리지 않음. 답이 오가는 중이면 한두 번 끊겨도 계속."""
    from scanner import kis
    now = [0.]; monkeypatch.setattr(kis.time, "monotonic", lambda: now[0]); monkeypatch.setattr(kis.time, "sleep", lambda s: now.__setitem__(0, now[0] + max(0, s)))

    class Down:
        n = 0

        def get(self, *a, **k):
            Down.n += 1; now[0] += 8
            raise kis.requests.ConnectTimeout("x")
    k = kis.Kis("a", "b", False, Down()); k.token = "t"
    with pytest.raises(kis.KisError, match="아무 답이 없어"): k.get(kis.QUOTE + "inquire-price", {})
    assert now[0] < 70 and Down.n < 8
    n, at = Down.n, now[0]
    with pytest.raises(kis.KisError): k.get(kis.QUOTE + "inquire-price", {})
    assert Down.n == n and now[0] - at < 2                                                    # 남은 조회는 바로 끝냄

    class Flaky:
        n = 0

        def get(self, *a, **k):
            Flaky.n += 1; now[0] += 8
            if Flaky.n % 3:
                raise kis.requests.ConnectTimeout("x")
            return type("R", (), dict(json=lambda s: dict(rt_cd="0", output={})))()
    k = kis.Kis("a", "b", False, Flaky()); k.token = "t"
    assert all(k.get(kis.QUOTE + "inquire-price", {}) for _ in range(12)) and not k.dead


def test_preopen_expected_and_judge(monkeypatch, tmp_path):
    """예상 체결가: 내림은 부호로, 예상 수량이 없으면 빈칸. 시장보다 0.2배 넘게 낮을 스윙 후보만 낮은 순으로 두 종목."""
    import json
    from datetime import timezone
    from scanner import kis, preopen
    row = lambda c, r, sign, v: dict(inter_shrn_iscd=c, intr_antc_cntg_prdy_ctrt=r, intr_antc_cntg_vrss_sign=sign, intr_antc_vol=v)
    k = kis.Kis("a", "b", False, object()); k.token = "t"; seen = []
    monkeypatch.setattr(k, "get", lambda path, q: seen.append(q) or dict(output=[row("A", "1.20", "2", "10"), row("B", "0.80", "5", "5"), row("C", "-0.50", "5", "5"), row("D", "0.00", "3", "0")]))
    e = k.expected(["A", "B", "C", "D"]); assert list(e.chg.round(4))[:3] == [.012, -.008, -.005] and np.isnan(e.chg["D"]) and len(seen) == 1
    codes = [f"{i:06d}" for i in range(400)]; s = pd.Series(.01, index=codes); s[codes[1]], s[codes[2]], s[codes[3]], s[codes[4]] = -.02, .003, .001, np.nan
    D = dict(asof="2026-12-24", stocks=[[c, "가", "Q", 1000, 0, 0, 0, .05] for c in codes], picks=dict(swing=codes[:5], lead=codes[1:2]))
    r = preopen.judge(D, {"08:50": s, "08:55": s.iloc[:100]})
    assert r["mid"] == {"08:50": .01} and r["pick"] == {"08:50": [codes[1]]}                              # .003은 -0.14배, .001은 -0.18배라 아님. 300종목이 안 되는 때는 뺌
    s[codes[3]] = -.001; assert preopen.judge(D, {"08:50": s})["pick"]["08:50"] == [codes[1], codes[3]]
    assert [x["rel"] for x in r["rows"] if x["c"] == codes[4]] == [{}]

    class Now(datetime):
        at = datetime(2026, 12, 25, 8, 40)

        @classmethod
        def now(cls, tz=None): return cls.at.replace(tzinfo=tz)
    monkeypatch.setattr(preopen, "datetime", Now); assert preopen.run(tmp_path, tmp_path) is False           # 쉬는 날
    Now.at = datetime(2026, 12, 28, 9, 5); assert preopen.run(tmp_path, tmp_path) is False                   # 이미 시작한 뒤
    Now.at = datetime(2026, 12, 28, 8, 50); (tmp_path / "data.json").write_text(json.dumps(D)); monkeypatch.setattr(preopen.time, "sleep", lambda x: None)
    monkeypatch.setattr(preopen, "Kis", lambda: type("K", (), dict(hello=lambda self: True, expected=lambda self, c: pd.DataFrame(dict(chg=s, vol=1., ask=2., bid=3.)), quotes=lambda self, c, market: pd.DataFrame(dict(Close=110., base=100., Volume=5.), index=codes)))()); monkeypatch.setattr(preopen, "push", lambda f, m: True)
    assert preopen.run(tmp_path, tmp_path) and set(json.loads((tmp_path / "pre" / "20261228.json").read_text())["pick"]) == {"08:50", "08:55", "08:58"}
    assert len(pd.read_csv(tmp_path / "pre" / "20261228.csv.gz")) == 400 and preopen.run(tmp_path, tmp_path) is False      # 하루 한 번
    import gzip
    from scanner import extra
    b = gzip.decompress(extra.unseal((tmp_path / "pre" / "20261228_book.box").read_bytes())).decode().split()
    assert b[0] == "c,nx,nxv,vol50,ask50,bid50,vol55,ask55,bid55,vol58,ask58,bid58" and b[1].startswith("000000,0.1,5,1,2,3")


def test_book_before_the_close_is_kept_sealed(monkeypatch, tmp_path):
    """장 마감 직전 잔량: 남은 시각만 받아 잠가 두고, 한 번 막힌 시각은 건너뛰며, 하루 한 번만 적습니다."""
    import gzip
    import json
    from scanner import extra, kis, preopen
    k = kis.Kis("a", "b", False, object()); k.token = "t"
    x = dict(inter_shrn_iscd="A", inter2_prpr="1000", acml_vol="50", inter2_askp="1005", inter2_bidp="1000", seln_rsqn="7", shnu_rsqn="9", total_askp_rsqn="100", total_bidp_rsqn="300", intr_antc_vol="0", intr_antc_cntg_prdy_ctrt="0.00")
    monkeypatch.setattr(k, "get", lambda path, q: dict(output=[x, x | dict(inter_shrn_iscd="B", intr_antc_vol="5", intr_antc_cntg_prdy_ctrt="1.50", intr_antc_cntg_vrss_sign="5")]))
    b = k.book(["A", "B"]); assert b.at["A", "as"] == 7 and b.at["A", "bt"] == 300 and np.isnan(b.xr["A"]) and abs(b.xr["B"] + .015) < 1e-9

    class Now(datetime):
        at = datetime(2026, 12, 28, 15, 10)

        @classmethod
        def now(cls, tz=None): return cls.at.replace(tzinfo=tz)
    n = []; monkeypatch.setattr(preopen, "datetime", Now); monkeypatch.setattr(preopen.time, "sleep", lambda s: None); monkeypatch.setattr(preopen, "push", lambda fb, msg: True); monkeypatch.setattr(extra, "seal", lambda d: d)
    (tmp_path / "data.json").write_text(json.dumps(dict(stocks=[["A"], ["B"]])))
    monkeypatch.setattr(preopen, "Kis", lambda: type("K", (), dict(hello=lambda self: True, book=lambda self, c: n.append(1) or (b if len(n) != 2 else 1 / 0)))())
    assert preopen.closing(tmp_path, tmp_path); d = pd.read_csv(__import__("io").BytesIO(gzip.decompress((tmp_path / "post" / "20261228.box").read_bytes())), index_col="c")
    assert len(n) == 4 and {c[-4:] for c in d.columns} == {"1519", "1527", "1529"} and d.at["A", "bt_1519"] == 300 and preopen.closing(tmp_path, tmp_path) is False      # 14:44, 15:06은 지났고 15:23은 막힘
    Now.at = datetime(2026, 12, 25, 15, 0); assert preopen.closing(tmp_path, tmp_path) is False                                                                               # 쉬는 날


def test_insider_reports_are_read_without_names():
    """임원이 사고판 보고: 까닭·날짜·늘고 준 수·단가만 읽고, 이름은 남기지 않습니다."""
    import json
    from scanner import insider
    R = [["성명(명칭)", "한글", "홍길동", "생년월일", "700101"], ["임원(등기여부)", "비등기임원", "직위명", "부사장"], ["주요주주", "-"], ["보고사유*", "변동일*", "특정증권등의 종류*", "소유주식수(주)", "취득/처분 단가(원)**", "비고"],
         ["장내매수(+)", "2024년 03월 05일", "보통주", "1,000", "500", "1,500", "12,300", "-"], ["장내매도(-)", "2024.03.06", "보통주", "1,500", "-200", "1,300", "-", "-"], ["합 계", "", "", "1,000", "300", "1,300", "-", "-"]]
    x = insider.read(R); assert x == dict(reg="비등기임원", top=0, main="-", r=[["장내매수(+)", "20240305", "보통주", 500., 1500., 12300.], ["장내매도(-)", "20240306", "보통주", -200., 1300., None]]) and "홍길동" not in json.dumps(x, ensure_ascii=False)
    assert insider.read([["직위명", "대표이사"]])["top"] == 1 and insider._num("△1,200") == -1200 and insider._num("-") is None


def test_business_reports_keep_one_per_year_and_only_words(monkeypatch, tmp_path):
    """사업보고서: 회사·사업연도마다 처음 낸 것 하나, 문장은 남기지 않고 낱말과 횟수만. 임원 보고가 쓰고 남은 몫만 씀."""
    import io, zipfile
    from types import SimpleNamespace as N
    from scanner import bizrep, insider
    a = pd.DataFrame([("20240320000001", "20240320", "000001", "사업보고서 (2023.12)"), ("20240501000002", "20240501", "000001", "[기재정정]사업보고서 (2023.12)"), ("20230310000003", "20230310", "000001", "사업보고서 (2022.12)"),
                      ("20240410000004", "20240410", "000002", "[첨부정정]사업보고서 (2023.12)"), ("20240401000005", "20240401", "000002", "사업보고서제출기한연장신고서")], columns=["no", "d", "c", "t"])
    assert bizrep.choose(a).no.tolist() == ["20230310000003", "20240320000001", "20240410000004"] and bizrep.choose(a).y.tolist() == ["202212", "202312", "202312"]
    doc = "<SECTION-1><TITLE>I. 회사의 개요</TITLE><P>앞</P></SECTION-1><SECTION-1><TITLE>II. 사업의 내용</TITLE><P>반도체 장비를 만듭니다.</P></SECTION-1><SECTION-1><TITLE>III. 재무</TITLE><P>뒤</P></SECTION-1>"
    b = io.BytesIO(); z = zipfile.ZipFile(b, "w"); z.writestr("20240320000001_00760.xml", "<P>감사</P>" * 90); z.writestr("20240320000001.xml", doc); z.close(); got = {"c": b.getvalue()}
    monkeypatch.setattr(bizrep.requests, "get", lambda *a, **k: N(content=got["c"]))
    x = bizrep.fetch("k", "20240320000001"); assert "반도체 장비" in x and "앞" not in x and "뒤" not in x
    got["c"] = b"<status>020</status>"; assert bizrep.fetch("k", "1") == "limit"; got["c"] = b"<status>014</status>"; assert bizrep.fetch("k", "1") is None
    split = lambda L: [[N(form=w, tag={"HBM": "SL", "것": "NNB", "를": "JKO"}.get(w, "NNG")) for w in x.split()] for x in L]
    assert bizrep.words(["반도체 HBM 것 를 반도체", "", "장비 " * 200], split) == [{"반도체": 2, "hbm": 1}, {}, {"장비": 200}]
    monkeypatch.delenv("DART_API_KEY", raising=False); assert bizrep.run(tmp_path, 100) == 0
    assert insider.room(datetime(2026, 12, 28)) == 15000 and insider.room(datetime(2026, 12, 27)) == insider.room(datetime(2026, 12, 31)) == 16500
    assert insider.busy(datetime(2026, 12, 28, 7, 50)) and not insider.busy(datetime(2026, 12, 28, 3, 0)) and not insider.busy(datetime(2026, 12, 27, 7, 50))


def test_search_volume_is_read_by_name(monkeypatch, tmp_path):
    """검색량: 다섯씩 묻고, 검색이 없던 날은 0. 키가 맞지 않으면 다시 하지 않고 바로 멈춤. 오류 글에 키가 남지 않음."""
    from types import SimpleNamespace as N
    from scanner import naver
    seen = []

    def post(u, headers, json, timeout):
        seen.append(json); g = json["keywordGroups"]
        return N(ok=True, status_code=200, text="", json=lambda: dict(results=[dict(title=x["groupName"], data=[dict(period="2016-01-02", ratio=q + .123456)]) for q, x in enumerate(g)]))
    monkeypatch.setattr(naver.requests, "post", post)
    V, days = naver.table([naver.KINDS["s"](f"회사{q}") for q in range(7)], "2016-01-03", ages=["3", "4"]); assert all(x["ages"] == ["3", "4"] for x in seen) and V.shape == (3, 7) and days[1] == "2016-01-02" and V[0].sum() == 0 and np.allclose(V[1], [.1235, 1.123, 2.123, 3.123, 4.123, .1235, 1.123])
    assert sorted(len(x["keywordGroups"]) for x in seen) == [2, 5] and all(len(g["keywords"]) <= 5 for x in seen for g in x["keywordGroups"]) and seen[0]["timeUnit"] == "date"
    J = json.loads(naver.WORDS.read_text("utf-8")); assert all(1 <= len(set(w)) == len(w) <= 5 for g in J.values() for w in g.values()) and not set(sum(J["mood"].values(), [])) & set(J["fake"]) and set(J["theme"]) == set(J["rel"])
    got = []; monkeypatch.setattr(naver, "day2", lambda: "2016-01-03"); monkeypatch.setattr(naver, "save", lambda fb, name, note, **D: got.append((name, D)))
    naver.mood(tmp_path); D = got[0][1]; assert D["mood"].shape == (3, len(J["mood"])) and D["split_a2"].shape == D["split_f"].shape == (3, len(J["split"])) and json.loads(str(D["names"]))["fake"][0] == list(J["fake"])[0]
    monkeypatch.setattr(naver, "NAMES", tmp_path / "n.csv"); pd.DataFrame(dict(c=["000001"], n=["가"])).to_csv(tmp_path / "n.csv", index=False); seen.clear(); naver.who(tmp_path, "f,pc")
    assert [x[0] for x in got[1:]] == ["who_f", "who_pc"] and seen[0]["gender"] == "f" and seen[1]["device"] == "pc" and got[1][1]["V"].shape == (3, 1)
    monkeypatch.setenv("NAVER_CLIENT_ID", "비밀아이디"); n = []
    monkeypatch.setattr(naver.requests, "post", lambda *a, **k: n.append(1) or N(ok=False, status_code=401, text="Unauthorized"))
    with pytest.raises(naver.Stop) as e: naver.ask([("가", ["가"])], "2026-01-01", "2026-01-02")
    assert len(n) == 1 and "비밀" not in str(e.value)


def test_silent_machine_is_not_retried_in_place(market, monkeypatch, tmp_path):
    """닿지 않는 컴퓨터에서는 그 자리에서 다시 하지 않고 바로 실패로 끝냄(워크플로가 새 컴퓨터를 켬)."""
    from scanner.kis import KisError, KisSilent
    monkeypatch.setattr(data, "CACHE", tmp_path); monkeypatch.setenv("KIS_APP_KEY", "a"); monkeypatch.setenv("KIS_APP_SECRET", "b"); monkeypatch.setattr(scan.time, "sleep", lambda s: None)

    class At(datetime):
        @classmethod
        def now(cls, tz=None): return datetime(2026, 12, 16, 14, 50, tzinfo=news.KST)
    monkeypatch.setattr(scan, "datetime", At); monkeypatch.setattr(telegram, "send", lambda t: True); n = []

    def bad(kind):
        def go(live=False, final=False):
            n.append(1)
            if len(n) == 1: raise kind("x")
            return export.scan(market)
        return go
    monkeypatch.setattr(scan, "run", bad(KisSilent))
    with pytest.raises(KisSilent): scan.overnight()
    assert len(n) == 1; n.clear(); monkeypatch.setattr(scan, "run", bad(KisError)); assert scan.overnight() and len(n) == 2      # 잠깐 끊긴 것은 한 번 더


def test_reasons_are_kept_with_the_trades(market):
    """추천한 날의 이유를 그날 자료로 적고, 그 뒤에는 고치지 않음. 오늘 이유는 화면의 것과 같음."""
    r = export.scan(market); day, k = r["asof"], "swing"; c = r["picks"][k][0]
    w = export.why_at(day, c, k); assert w["w"] == [[a, b] for a, b in r["detail"][c][k]["why"]] and 0 <= w["g"] <= 1
    old = market.dates[-6]; assert export.why_at(old, c, k)["w"] and export.why_at("2000-01-01", c, k) is None and export.why_at(day, "999999", k) is None
    row = lambda d, k, **a: dict(d=d, k=k, r=1, c=c, n="가", px=100, e=100, s=80, t=110, pr=70., st="시가", b=100, x=101, xd=day, ret=.006, **a)
    rec = dict(days=[old, day], rows=[row(day, k), row(old, "overnight"), row(old, "spare"), row(old, "lead", y=dict(w=[["적어 둔 것", 1.]]))])
    assert record.explain(rec, r, export.why_at) == 2 and record.explain(rec, r, export.why_at) == 0
    assert all(v > 0 for x in rec["rows"][:2] for _, v in x["y"]["w"]) and len(rec["rows"][0]["y"]["w"]) <= 4 and "y" not in rec["rows"][2] and rec["rows"][3]["y"]["w"] == [["적어 둔 것", 1.]]
    r["news"] = dict(stocks=[dict(c=c, d=1, t="공급계약", w=day + " 10:00"), dict(c=c, d=-1, t="악재", w=day), dict(c=c, d=1, t="옛날", w="2000-01-01")])
    record.noted(rec, r); assert rec["rows"][0]["y"]["nw"] == ["공급계약"] and "nw" not in rec["rows"][1]["y"]
    up = dict(days=[day], rows=[row(day, "surge", y=dict(nw=[["공급계약", day, "", "1"]])), row(old, "surge", y={})]); r["news"]["stocks"] += [dict(c=c, d=1, t="공시: 공급계약", w=day, a=5), dict(c=c, d=1, t="수주 기사", w=day, a=None)]
    record.noted(up, r); assert up["rows"][0]["y"] == dict(nw=[["공급계약", day, "", "1"]], nm=3) and up["rows"][1]["y"] == {}      # 급등: 화면에 쓰는 공시 목록은 그대로 두고, 기사 수만 따로
    v = record.view(rec); assert len(v["deals"]) == 3 and v["deals"][-1][7:9] == [day, "시가"] and v["deals"][-1][9]["y"]["nw"] == ["공급계약"] and "y" not in v["rows"][0]


def test_extra_box_and_paging(tmp_path, monkeypatch):
    """잠근 파일은 앱시크릿으로만 열리고, 거꾸로 이어 받기는 겹치거나 끝없이 돌지 않습니다."""
    from scanner import extra
    monkeypatch.setenv("KIS_APP_SECRET", "x")
    b = extra.seal("자료".encode())
    assert "자료".encode() not in b and extra.unseal(b).decode() == "자료"
    monkeypatch.setenv("KIS_APP_SECRET", "y")
    with pytest.raises(Exception):
        extra.unseal(b)
    days = [f"{d:%Y%m%d}" for d in pd.bdate_range("2026-01-01", "2026-12-23")]
    asked = []

    class K:
        def get(self, path, p):
            asked.append(p["END_DATE"])
            L = [d for d in days if d <= p["END_DATE"]][::-1][:100]
            return dict(output1=[dict(bsop_date=d, new_stcn="1", rdmp_stcn="2", rmnd_stcn=" 3 ") for d in L])
    r = extra.loan(K(), "000010")
    assert [x[0] for x in r] == days[::-1] and r[0] == ("20261223", "000010", 1, 2, 3) and len(asked) <= 5
    done = {}
    monkeypatch.setattr(extra, "push", lambda *a: True)
    monkeypatch.setattr(extra, "quiet", lambda t: False)
    monkeypatch.setattr(extra, "wanted", lambda k: ["000010", "000020"])
    monkeypatch.setitem(extra.KIND, "loan", (lambda k, c: [("20261223", c, 1, 2, 3)] if c == "000010" else [], ["d", "c", "new", "rep", "bal"], 1))
    assert extra.gather(type("Q", (), dict(delay=.1))(), tmp_path, "loan", 60) and (tmp_path / "done_loan.txt").read_text().split() == ["000010", "000020"]
    import gzip
    f = next((tmp_path / "loan").glob("*.box"))
    assert gzip.decompress(extra.unseal(f.read_bytes())).decode().split() == ["d,c,new,rep,bal", "20261223,000010,1,2,3"]


# ── 미장 테마 ──
def _us(days=200, seed=3):
    from scanner import usmarket as U
    g = np.random.default_rng(seed)
    d = pd.bdate_range("2026-03-02", periods=days).strftime("%Y-%m-%d")
    syms = [*U.INDEX, *dict.fromkeys(s for _, _, m in U.THEMES.values() for s in m)]
    return U, pd.DataFrame({s: 100 * np.exp(np.cumsum(g.normal(0, .02, days))) for s in syms}, index=d)


def test_us_unfinished_session_is_dropped():
    """미국 장중에 돌면 오늘 값은 종가가 아니므로 빼고, 끝난 뒤에는 넣습니다."""
    from datetime import datetime, timezone
    from scanner import usmarket as U
    t = [int(datetime(2026, 12, d, 14, 30, tzinfo=timezone.utc).timestamp()) for d in (22, 23, 24)]
    x = dict(meta=dict(gmtoffset=-18000, currentTradingPeriod=dict(regular=dict(start=t[2], end=t[2] + 12600))), timestamp=t, indicators=dict(quote=[dict(close=[1., None, 3.])]))
    assert U.parse(x, t[2] + 60) == {"2026-12-22": 1.} and U.parse(x, t[2] + 12600) == {"2026-12-22": 1., "2026-12-24": 3.}


def test_us_day_counts_once():
    """국장이 하루 쉬면 미장 이틀 중 마지막만, 미장이 쉬면 앞의 미장을 두 번 세지 않습니다."""
    from scanner import usmarket as U
    s = pd.Series({"2026-12-21": 1., "2026-12-22": 2., "2026-12-23": 3., "2026-12-28": 4.})
    assert U.align(s, ["2026-12-21", "2026-12-22", "2026-12-24", "2026-12-28"]) == {"2026-12-22": 1., "2026-12-24": 3.}
    g = pd.Series([1., -1., 1.] * 10, index=range(30))
    assert U.count(g, -g, range(30), 1) == dict(n=30, o=20, a=10) and U.count(g, g, range(10), 1) is None


def test_us_themes_use_middle_stock_and_past_record():
    U, P = _us()
    P.loc[P.index[-1]] = P.iloc[-2]
    for s, v in dict(RKLB=1.02, LUNR=1.03, ASTS=1.2, TSLA=.99, GM=1.05, F=1.04).items():
        P.loc[P.index[-1], s] *= v
    names = dict.fromkeys(n.lstrip("-") for L in U.LINK.values() for n, _ in L)
    stocks = [[f"{q:06d}", n] for q, n in enumerate(names)]
    dates, g = list(P.index[20:]), np.random.default_rng(1)
    z = {c: [1000, *[[int(v) for v in g.integers(-50, 50, len(dates))] for _ in range(3)], [10000] + [int(v) for v in g.integers(-300, 300, len(dates) - 1)], [1] * len(dates)] for c, _ in stocks}
    data = dict(stocks=stocks, themes=[["우주(위성,발사체)", [c for c, _ in stocks][:5]]])
    j = U.make(P, data, dict(dates=dates, d=z), datetime_(2026, 12, 7))
    T = {t["id"]: t for t in j["th"]}
    assert j["d"] == P.index[-1] and U.good(j) and T["우주"]["v"] == 3. and T["우주"]["sk"] == 1 and T["우주"]["s"][0] == ["AST", 20.0]
    assert "sk" not in T["자동차"] and [t["v"] for t in j["th"]] == sorted((t["v"] for t in j["th"]), reverse=True)
    assert T["우주"]["k"]["t"] == "우주" and T["우주"]["k"]["o"] <= T["우주"]["k"]["n"]
    assert all(x["k"][1] >= x["k"][0] / 2 for t in j["th"] for x in t["r"] if "k" in x)           # 절반도 맞지 않은 종목은 없음
    P.loc[P.index[-1], list(P.columns[3:60])] = np.nan
    with pytest.raises(ValueError):                                                                   # 시세를 못 받은 날은 올리지 않음
        U.make(P, data, None, datetime_(2026, 12, 7))


def datetime_(*a):
    from datetime import datetime
    from scanner import usmarket as U
    return datetime(*a, tzinfo=U.KST)


def test_us_background_only_from_real_headlines():
    from scanner import usmarket as U
    item = lambda t, w: f"<item><title>{t}</title><link>https://n/{hash(t) % 99}</link><pubDate>{w}</pubDate><source>한경</source></item>"
    ok, early = "Mon, 21 Dec 2026 21:30:00 GMT", "Mon, 21 Dec 2026 09:00:00 GMT"
    xml = "<rss><channel>" + item("GM 나스닥100 편입에 급등 - 한경", ok) + item("GM 급등 예고 - 한경", early) + item("오늘의 추천주 GM 급등 - 한경", ok) + item("금리 동결 - 한경", ok) + item("GM, 뉴욕증시서 7.44% 상승 마감 - 한경", ok) + "</channel></rss>"
    T = lambda: [dict(id="자동차", v=4.5, s=[["GM", 7.4], ["포드", 5.4]], r=[dict(c="1", n="기아", w="가", d=1, k=[30, 20]), dict(c="2", n="현대차", w="나", d=1, k=[30, 19])])]
    now = datetime_(2026, 12, 22, 7)
    H = U.headlines(T()[0], "2026-12-21", now, lambda q: xml)
    assert [h["t"] for h in H] == ["GM 나스닥100 편입에 급등", "GM, 뉴욕증시서 7.44% 상승 마감"] and H[1]["g"] < 3          # 등락만 알리는 제목은 배경으로 쓰지 않음
    a = T(); U.explain(a, "2026-12-21", now, get=lambda q: xml)
    assert a[0]["y"]["t"] == "GM 나스닥100 편입에 급등" and "ai" not in a[0]["y"]
    b = T(); U.explain(b, "2026-12-21", now, "키", lambda q: xml, lambda p, k: dict(why="GM이 지수에 새로 들어갔습니다.", i=0, rel=[dict(n="기아", w="경쟁", d=-1), dict(n="없는회사", w="x", d=1)]))
    assert b[0]["y"]["ai"] == 1 and b[0]["r"][0] == dict(c="1", n="기아", w="경쟁", d=-1) and b[0]["r"][1]["k"] == [30, 19] and len(b[0]["r"]) == 2
    c = T(); U.explain(c, "2026-12-21", now, "키", lambda q: "<rss/>", lambda p, k: 1 / 0)                # 기사가 없으면 지어내지 않음
    assert "y" not in c[0]


def test_us_file_travels_with_app(tmp_path, monkeypatch):
    """앱을 올리는 두 길(pack, build) 모두 미장 자료를 넣고, 받지 못해도 멈추지 않습니다."""
    from scanner import access, quotes, usmarket as U
    j = dict(v=1, d="2026-12-24", at="2026-12-25 06:30", ix=[], th=[dict(id="자동차", v=4.5, s=[], r=[]), dict(id="방산", v=-1.2, s=[], r=[])])
    site, d = tmp_path / "s", tmp_path / "d"
    for x in (site, d):
        x.mkdir(); (x / "version.json").write_text('{"v":"1"}'); (x / "index.html").write_text("const APPV='';")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(U, "latest", lambda: j)
    access.pack(site, tmp_path / "p"); quotes.build(site, d, tmp_path / "q", None)
    assert all(json.loads((tmp_path / x / U.FILE).read_text(encoding="utf-8")) == j for x in "pq")
    access.branch(tmp_path / "p", tmp_path / "b")
    assert (tmp_path / "b" / U.FILE).exists()
    monkeypatch.setattr(U, "latest", lambda: None)
    access.pack(site, tmp_path / "p2"); quotes.build(site, d, tmp_path / "q2", None)
    assert not (tmp_path / "p2" / U.FILE).exists() and not (tmp_path / "q2" / U.FILE).exists()
    assert U.line(j, "2026-12-24") == ["🔥 <b>자동차</b> +4.5%", "🧊 <b>방산</b> -1.2%"] and U.line(j, "2026-12-28") == [] and U.line(None, "") == []


def test_us_tables_match():
    from scanner import usmarket as U
    assert set(U.LINK) == set(U.THEMES) and all(len(m) >= 3 for _, _, m in U.THEMES.values())
    html = (Path(__file__).resolve().parent.parent / "site" / "index.html").read_text(encoding="utf-8")
    assert all(f"{ic}:'" in html for ic, _, _ in U.THEMES.values())                                      # 그림이 앱에 있음


def test_us_fill_checks_what_claude_found():
    """아침 예약 작업이 찾은 배경은 날짜·주소·종목 이름·지난 기록을 확인한 것만 들어갑니다."""
    from scanner import usmarket as U
    J = lambda: dict(v=1, d="2026-12-24", at="2026-12-25 06:30", ix=[["나스닥", .6]], th=[
        dict(id="자동차", v=4.5, s=[["GM", 7.4]], r=[dict(c="1", n="기아", w="미국이 가장 큰 시장", d=1, k=[30, 20]), dict(c="2", n="현대차", w="미국이 가장 큰 시장", d=1, k=[30, 16])]),
        dict(id="방산", v=.2, s=[], r=[]), dict(id="광통신", v=-1.8, s=[], r=[])])
    rec = dict(n={"기아": "1", "현대차": "2", "만도": "3", "부품": "4", "나쁨": "5"}, r={"자동차": {"3": [30, 21, 9], "5": [30, 10, 20]}})
    ok = dict(why="GM이 나스닥100에 들어가며 함께 올랐습니다.", u="https://n.com/a", n="한경", w="2026-12-25")
    j = J(); say = U.fill(j, rec, dict(d="2026-12-24", th={
        "자동차": dict(ok, rel=[dict(n="만도", w="GM에 부품 공급", d=1), dict(n="기아", w="경쟁 심화", d=-1), dict(n="부품", w="부품 규제 확인", d=0), dict(n="나쁨", w="부품 공급", d=1), dict(n="없는회사", w="아무 이유", d=1)]),
        "방산": dict(ok, u="javascript:alert(1)"), "광통신": dict(ok, w="2026-12-20"), "없는테마": ok}), datetime_(2026, 12, 25, 7, 20))
    a = j["th"][0]
    assert a["y"]["ai"] == 1 and [(x["n"], x["d"], x.get("k")) for x in a["r"]] == [("만도", 1, [30, 21]), ("기아", -1, None), ("부품", 0, None), ("현대차", 1, [30, 16])]
    assert "y" not in j["th"][1] and "y" not in j["th"][2] and len(say) == 5 and j["at"] == "2026-12-25 07:20"          # 앱은 at이 바뀌어야 새로 읽음
    with pytest.raises(ValueError):
        U.fill(J(), rec, dict(d="2026-12-23", th={}), datetime_(2026, 12, 25))
    U.explain(j["th"], j["d"], datetime_(2026, 12, 25), get=lambda q: "<rss/>")
    assert a["y"]["t"] == ok["why"] and "찾음" in U.todo(j) and "찾아야 함" in U.todo(j)


# ── 미국 종목 추천 ──
def _up(days, prices, div=None):
    """prices: {기호: [(시가, 종가), ...]}"""
    from scanner import uspick as P
    f = lambda L: pd.DataFrame(dict(d=days, o=[x[0] for x in L], c=[x[1] for x in L]))
    return P, P.Px({s: (f(L), dict(div=(div or {}).get(s, []))) for s, L in prices.items()}, pd.DataFrame(dict(d=days, a=np.linspace(100, 110, len(days)))))


def test_uspick_calendar():
    from datetime import date
    from scanner import uspick as P
    assert P.sessions(20261224, 2) == [date(2026, 12, 28), date(2026, 12, 29)]                          # 성탄절과 주말을 건너뜀
    assert P.sessions(20261231, 1) == [date(2027, 1, 4)] and date(2026, 4, 3) in P.holidays(2026) and date(2026, 11, 26) in P.holidays(2026)
    assert P.opening(date(2026, 12, 28)).astimezone(P.KST).strftime("%d %H:%M") == "28 23:30" and P.opening(date(2026, 7, 6)).astimezone(P.KST).strftime("%H:%M") == "22:30"
    assert P.last_session(datetime_(2026, 12, 26, 9)) == 20261224 and P.last_session(datetime_(2026, 12, 29, 6)) == 20261224 and P.last_session(datetime_(2026, 12, 29, 6, 40)) == 20261228


def test_uspick_trades_at_open_and_keeps_rules():
    """주문은 다음 장 시작 가격에, 같은 업종 3종목까지, 100위 밖과 손절이면 다음 장에 팜"""
    days = [20261221, 20261222, 20261223, 20261224]
    P, px = _up(days, {**{f"S{q}": [(10, 10), (10, 11), (11, 12), (12, 12)] for q in range(12)}, "S1": [(10, 10), (10, 8), (7.5, 7), (7, 7)]})
    B, a = P.BOOK["sw"], P.empty(days[0])
    rank, sec, seen = {f"S{q}": q + 1 for q in range(12)}, {f"S{q}": 0 if q < 5 else q for q in range(12)}, {f"S{q}" for q in range(12)}
    a["q"] = P.order(a, B, rank, sec, days[0], seen)
    assert a["q"]["buy"] == ["S0", "S1", "S2", *(f"S{q}" for q in range(5, 12))]                         # 같은 업종은 3종목까지
    P.step(a, B, px, days[1])
    assert len(a["pos"]) == 10 and a["pos"]["S0"]["p"] == 10 and abs(a["pos"]["S0"]["n"] * 10 - .1) < .002 and a["pos"]["S1"]["f"] == 1
    a["q"] = P.order(a, B, rank | {"S5": 101}, sec, days[1], seen)
    assert sorted(a["q"]["sell"]) == [["S1", 2], ["S5", 3]] and "S1" not in a["q"]["buy"]                 # 손절한 종목은 바로 다시 사지 않음
    P.step(a, B, px, days[2])
    t = {x["s"]: x for x in a["tr"]}
    assert t["S1"]["o"] == 7.5 and t["S1"]["r"] < -.25 and t["S5"]["r"] > .09 and "S1" in a["ban"] and len(a["nav"]) == 3
    assert "S7" not in {s for s, _ in P.order(a, B, {k: v for k, v in rank.items() if k != "S7"}, sec, days[2], seen - {"S7"})["sell"]}   # 자료만 빠진 종목은 팔지 않음


def test_uspick_dividend_and_split_keep_value():
    days = [20261221, 20261222, 20261223]
    P, px = _up(days, {"A": [(10, 10), (10, 10), (10, 10)]}, {"A": [(20261223, .5)]})
    a = P.empty(days[0]); a["q"] = dict(sell=[], cand=[["A", 1]])
    P.step(a, P.BOOK["sw"], px, days[1]); v = P.value(a)
    P.step(a, P.BOOK["sw"], px, days[2])
    assert abs(P.value(a) - v - a["pos"]["A"]["n"] * .5) < 1e-9
    _, p2 = _up([*days, 20261224], {"A": [(5, 5)] * 4})                                                      # 2대 1 분할 뒤에는 지난 값도 절반으로 옴
    v = P.value(a); P.step(a, P.BOOK["sw"], p2, 20261224)
    assert abs(P.value(a) - v) < 1e-9 and a["pos"]["A"]["p"] == 5


def _upj(**k):
    row = lambda s, r, **z: dict(s=s, n="이름" + s, g="은행", r=r, p=r, c=100., ch=1., **z)
    b = dict(hold=[], out=[], new=[row("AAA", 1)], rv=1, left=20, rec=dict(start="2026-12-24", nav=[["2026-12-24", 0., 0.]], n=0, win=0), cash=100., mix=[])
    return dict(v=1, d="2026-12-24", sig="2026-12-24", at="2026-12-26 09:00", nx=dict(d="2026-12-28", t="2026-12-28 23:30"), n=1300, ix=[], fresh=1, weak=0, lg=dict(rv="2026-12-28", keep=b, trend=b),
                sw=dict(buy=[row("AEE", 2, k=[], sl=85.)], sell=[row("MTD", 189, b="2026-12-04", bp=99., v=1., w=3)], hold=[row("C", 9, b="2026-12-04", bp=99., v=1.)], sold=[], rec=b["rec"])) | k


def test_uspick_message_only_when_there_is_work(tmp_path):
    from scanner import uspick as P
    m = P.message(_upj(), "https://x/")
    assert "이름AEE" in m and "이름MTD" in m and "12/28(월) 밤 11:30" in m and "미장" not in m and "국장" not in m
    assert P.message(_upj(fresh=0)) == "" and P.message(_upj(sw=dict(_upj()["sw"], buy=[], sell=[]))) == ""
    (tmp_path / P.FILES[0]).write_text(json.dumps(_upj()), encoding="utf-8")
    assert [P.tonight(tmp_path, datetime_(2026, 12, d, h)) for d, h in ((26, 20), (28, 17), (28, 19))] == [False, False, True]       # 그날 저녁에만
    due = lambda k8, d, h: ((tmp_path / "state.json").write_text(json.dumps(dict(see=dict(d=20261224, k8=k8)))), P.due(tmp_path, datetime_(2026, 12, d, h))["ok"])[1]
    assert [due("2026-12-24 02:49", 28, 19), due("2026-12-25 02:30", 28, 19), due("2026-12-24 02:49", 26, 20), due("2026-12-25 02:30", 29, 19)] == [1, 0, 0, 1]
    (tmp_path / "sent.txt").write_text("2026-12-28")
    assert due("2026-12-24 02:49", 28, 20) == 0                                                          # 알린 뒤에는 주문을 바꾸지 않음
    assert not P.tonight(tmp_path, datetime_(2026, 12, 28, 21))


def test_uspick_files_travel_with_app(tmp_path):
    from scanner import uspick as P
    r, p = tmp_path / "r", tmp_path / "p"
    r.mkdir(); p.mkdir()
    assert not P.attach(p, r)
    for f, j in zip(P.FILES, (_upj(), dict(d=[], s=dict(A={})), dict(d="2026-12-24", q={}, n={}))):
        (r / f).write_text(json.dumps(j), encoding="utf-8")
    assert P.attach(p, r) and all((p / f).exists() for f in P.FILES)


def test_app_says_korea_and_us():
    """화면 글은 국장·미장 대신 한국·미국으로"""
    from scanner import usmarket as U
    html = (Path(__file__).resolve().parent.parent / "site" / "index.html").read_text(encoding="utf-8")
    assert len(re.findall("국장|미장", html)) == 2 and "국장·미장이라고 쓰던 말을 한국·미국으로 바꿈" in html             # 업데이트 내역 한 줄만
    assert U.plain('미장 보안주 강세, 미장은 쉼, 페미장터') == '미국 보안주 강세, 미국 증시는 쉼, 페미장터'


def test_us_holding_alerts(monkeypatch, tmp_path):
    """미국 보유 종목: 저녁에 새 순위가 나온 뒤 하루 한 번, 손절선 아래나 100위 밖이면 알림"""
    monkeypatch.setattr(hold, "FILE", tmp_path / "hold.bin"); monkeypatch.setenv("TELEGRAM_TOKEN", "T"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "7")
    msg = lambda i, t, who=7: dict(update_id=i, message=dict(message_id=i, chat=dict(id=who, type="private"), text=t)); box, out = [], []
    monkeypatch.setattr(telegram, "updates", lambda off: [m for m in box if m["update_id"] >= off])
    say = lambda t: out.append(t) or True
    box += [msg(1, "/start u_AEE_10973_261228"), msg(2, "/start u_BRK-B_50000_261215"), msg(3, "/start u_SPY_60000_261228"), msg(4, "/start u_NVDA_100000_261201"), msg(5, "/start u_AEE_1_261228", who=8)]
    b = dict(off=0, items={}); hold.listen(b, say)
    assert list(b["us"]) == ["AEE", "BRK-B", "SPY", "NVDA"] and b["us"]["AEE"] == dict(n="", e=109.73, on="2026-12-28", new=1) and not out
    j = lambda **k: _upj(d="2026-12-28", at="2026-12-29 19:25", nx=dict(d="2026-12-29", t="2026-12-29 23:30")) | k
    px = lambda a=(112., 1., 3), k=(498., 0., 40): dict(d="2026-12-28", q={"AEE": list(a), "BRK.B": list(k), "NVDA": [180., 1., 20]}, n={"AEE": "아메렌", "BRK.B": "버크셔", "NVDA": "엔비디아"}, sp={"NVDA": [["2026-12-20", 5.]]})
    t = lambda d, h, m=30: datetime_(2026, 12, d, h, m)
    hold.us_check(b, None, None, t(29, 9), say); assert b["us"]["AEE"]["new"] and not out                          # 자료를 못 받으면 다음에 다시
    hold.us_check(b, j(fresh=0), px(), t(29, 9), say)
    assert len(out) == 4 and "켰습니다" in out[0] and "$93.27" in out[0] and "3위" in out[0] and "버크셔" in out[1] and "SPY" in out[2] and "못했습니다" in out[2] and "$200.00" in out[3]      # 5대 1로 나뉘면 산 값도 200달러
    assert set(b["us"]) == {"AEE", "BRK-B", "NVDA"} and all("이미 팔 때" not in x for x in out)
    out.clear(); hold.us_check(b, j(), px(), t(29, 19), say); assert not out                                       # 규칙 안이면 조용함
    c = json.loads(json.dumps(b)); hold.us_check(c, j(), px(k=(420., -3., 60)), t(29, 19), say)
    assert len(out) == 1 and "버크셔" in out[0] and "손절선 아래" in out[0] and "-16.0%" in out[0] and "12/29(화) 밤 11:30" in out[0] and "미장" not in out[0]
    hold.us_check(c, j(), px(k=(420., -3., 60)), t(29, 21), say); assert len(out) == 1                              # 하루 한 번
    hold.us_check(c, j(nx=dict(d="2026-12-30", t="2026-12-30 23:30"), at="2026-12-30 19:25"), px(k=(430., 2., 60)), t(30, 20), say); assert len(out) == 1       # 되돌아오면 알리지 않음
    hold.us_check(c, j(nx=dict(d="2026-12-30", t="2026-12-30 23:30"), at="2026-12-30 19:25"), px(a=(110., 0., 132)), t(30, 21), say); assert "132위" in out[-1] and "아메렌" in out[-1]
    out.clear()
    for k, w in ((dict(fresh=0), t(29, 19)), (dict(), t(29, 17)), (dict(), t(29, 23, 40)), (dict(), t(28, 20)), (dict(at="2026-12-26 09:30"), t(29, 19))):      # 새 순위 전, 저녁 전, 장 시작 뒤, 다른 날, 다시 계산하기 전
        hold.us_check(json.loads(json.dumps(b)), j(**k), px(a=(80., -9., 300)), w, say)
    assert not out
    hold.us_check(json.loads(json.dumps(b)), j(at="2026-12-26 09:30"), px(a=(80., -9., 300)), t(29, 21), say); assert len(out) == 1       # 다시 계산되지 않아도 9시에는 알림
    new = dict(off=0, items={}, us={"AEE": dict(n="", e=109.73, on="2026-12-29", new=1)}); out.clear()
    hold.us_check(new, j(), px(a=(80., -9., 300)), t(29, 20), say); assert len(out) == 1 and "켰습니다" in out[0]      # 산 날보다 앞선 종가로는 팔라고 하지 않음
    box += [msg(6, "목록"), msg(7, "끄기 brk-b"), msg(8, "/start x_AEE"), msg(9, "끄기 엔비디아")]; out.clear(); hold.listen(b, say)
    assert "아메렌" in out[0] and "손절 $93.27" in out[0] and b["us"] == {} and sum("껐습니다" in x for x in out) == 3
    hold.save(b); assert hold.load() == b


def test_holding_link_from_others_is_not_feedback(monkeypatch):
    sent, mine = [], []
    monkeypatch.setattr(telegram, "send", lambda t, chat=None: sent.append((chat, t)) or True)
    hold.feedback(dict(chat=dict(id=8), message_id=1, text="/start u_AEE_10973_261228"), "7", mine.append)
    assert sent[0][0] == 8 and "만든 사람의 톡방" in sent[0][1] and not mine


def test_uspick_prices_cover_every_stock_and_splits():
    from scanner import uspick as P
    j = P.prices(["A", "B", "C"], [10., np.nan, 30.], [9., 1., np.nan], {"A": 3}, {"A": "가"}, 20261224, {"A": [[20261201, 4, 1], [20250101, 2, 1]], "C": [], "Z": [[20261201, 2, 1]]})
    assert j == dict(d="2026-12-24", q={"A": [10., 11.1, 3], "C": [30., None, 0]}, n={"A": "가", "C": "C"}, sp={"A": [["2026-12-01", 4.]]})


def test_mood_scale_and_frozen_forecast(monkeypatch, tmp_path):
    """투심: 눈금은 지난 1년과 견준 자리, 예보는 얼린 무게 그대로. 하루 한 번만 묻고, 못 받으면 지난 것, 열흘 넘으면 숨김. 처음 적은 예보는 고치지 않음."""
    import hashlib
    from lab import mood_fc
    from scanner import mood, naver
    assert hashlib.sha256((Path(mood_fc.__file__).parent / "mood_fc.json").read_bytes()).hexdigest()[:16] == "cd3a557d1156a79d"      # 채점이 끝날 때까지 손대지 않는 파일
    W = json.loads(naver.WORDS.read_text("utf-8"))["mood"]; want = mood.names(); assert len(want) == 57 and set(want) <= set(W) and "탐욕_상승장" not in want
    up = np.arange(1., 801); V = np.stack([up, up[::-1], np.r_[np.ones(700), np.zeros(100)]], 1); L = mood.level(V); assert L[0] == 1 and L[1] == pytest.approx(1 / 365) and np.isnan(L[2])
    cal = pd.date_range(end="2026-12-27", periods=mood.BACK + 1); r = np.random.default_rng(3); X = r.uniform(5, 9, (len(cal), 57))
    for last, day in ((X[-1] * 0, "2026-12-26"), (X[-1] * .1, "2026-12-26"), (X[-1] * .4, "2026-12-27")): assert str(mood.trim(np.vstack([X[:-1], last]), cal)[1][-1].date()) == day
    with pytest.raises(naver.Stop): mood.trim(X * 0, cal)
    days = [str(d.date()) for d in pd.bdate_range("2026-12-02", "2026-12-28")]; a = mood.make(X, cal, want, days); assert a["to"] == "2026-12-27" and 0 < a["f"] < 1 and a["rank"]["2026-12-28"] == a["p"] and a["low"] == (a["p"] <= .3)
    q = X * r.uniform(.2, 5, 57); assert mood.make(q, cal, want, days)["p"] == a["p"]                                       # 네이버 값은 받을 때마다 크기가 달라짐 → 배수는 상관없어야 함
    f = mood_fc.forecast(X, cal, want, pd.DatetimeIndex([*mood.HIST, *days])); assert a["p"] == round(float(f["rank"].iloc[-1]), 3)
    n = []; monkeypatch.setattr(mood, "FILE", tmp_path / "m" / "mood.json"); monkeypatch.setattr(mood, "fetch", lambda w, to: n.append(to) or (X, cal)); now = datetime(2026, 12, 28, 19, 20, tzinfo=mood.KST); close = {d: 800. + q for q, d in enumerate([*mood.HIST[-70:], *days])}
    monkeypatch.delenv("NAVER_CLIENT_ID", raising=False); assert mood.today(days, close, now) is None and not n
    monkeypatch.setenv("NAVER_CLIENT_ID", "k"); v = mood.today(days, close, now); assert set(v) == {"to", "f", "g", "low", "p", "line", "etf"} and len(v["line"]) == 60 and v["line"][-1][0] == "2026-12-28" and v["etf"] == 0 and n == ["2026-12-27"]
    keep = json.loads(mood.FILE.read_text("utf-8")); assert keep["log"] == {"2026-12-27": [a["p"], a["f"], a["g"], "2026-12-28 19:20"]} and keep["days"] == days
    mood.today(days, close, now); assert len(n) == 1                                                                          # 같은 날 저녁에 다시 돌아도 묻지 않음
    monkeypatch.setattr(mood, "fetch", lambda w, to: (_ for _ in ()).throw(naver.Stop("응답 없음")))
    monkeypatch.setattr("scanner.longterm.etf_close", lambda c: pd.Series(close)); w = mood.today(days, None, now + timedelta(1)); assert w["to"] == "2026-12-27" and w["etf"] == 1 and w["line"] == v["line"]
    assert mood.read(now + timedelta(9)) and mood.read(now + timedelta(10)) is None


def test_filing_record_caution(tmp_path):
    """공시 기록: 열두 가지만 세고 고친 공시는 뺌. 작은 보통주 가운데 위 10%에만 붙고, 지정과 예고를 나눠 적음."""
    from scanner import trust
    T = [("불성실공시법인지정(공시번복)", 0), ("불성실공시법인지정예고(공시번복)", 12), ("불성실공시법인미지정", None), ("[기재정정]주요사항보고서(유상증자결정)", None), ("주요사항보고서(유상증자결정)", 6), ("주요사항보고서(전환사채권발행결정)", 6),
         ("전환가액의조정(제5회차)", 7), ("전환가액ㆍ신주인수권행사가액ㆍ교환가액의 조정(안내공시)", 7), ("단일판매ㆍ공급계약해지", 1), ("대표이사변경", 2), ("최대주주변경을수반하는주식담보제공계약체결", 10), ("최대주주변경", 3), ("횡령ㆍ배임혐의발생", 4),
         ("소송등의제기ㆍ신청(경영권분쟁소송)", 5), ("주권매매거래정지(상장폐지사유발생)", 8), ("주권매매거래정지(주식분할)", None), ("주권매매거래정지해제(상장적격성실질심사)", None), ("풍문또는보도에대한해명(미확정)", 9), ("타인에대한채무보증결정", 11), ("단일판매ㆍ공급계약체결", None)]
    f = pd.DataFrame([dict(d="20260601", c="000010", t=t, no=str(q)) for q, (t, _) in enumerate(T)]); E = trust.events(f)
    assert {int(x.no): int(x.k) for x in E.itertuples()} == {q: k for q, (_, k) in enumerate(T) if k is not None} and list(E.columns) == ["d", "c", "k", "no"]
    assert trust.since("2026-12-24") == "20231224" and trust.since("2028-02-29") == "20250228"
    S = [[f"{q:05d}0", f"회사{q}", "", 0, 0, 0, 0, 0, 0, 0, 100 + q] for q in range(1, 91)]; S += [["900005", "우선주", "", 0, 0, 0, 0, 0, 0, 0, 1], ["900010", "가나스팩3호", "", 0, 0, 0, 0, 0, 0, 0, 1]]
    row = lambda c, k, n, d="20260601": [dict(d=d, c=c, k=str(k), no=f"{c}{k}{d}{q}") for q in range(n)]
    E = pd.DataFrame([*row("000010", 0, 1), *row("000010", 12, 3), *row("000010", 7, 9), *row("000010", 6, 2), *row("000020", 12, 2), *row("000020", 8, 3), *row("000030", 2, 1), *row("000040", 7, 5, "20231201"), *row("000600", 7, 9), *row("900010", 7, 9), *row("000050", 9, 3), *row("000050", 8, 3)])
    r = trust.mark(S, E, "2026-12-24"); assert set(r) == {"000010", "000020", "000050"} and r["000010"] == [[0, 1], [7, 9], [6, 2]] and r["000020"] == [[12, 2], [8, 3]] and r["000050"] == [[8, 3], [9, 3]]
    live = {x[0] for x in S} - {"000050"}; r = trust.mark(S, E, "2026-12-24", live); assert "000050" in r and set(r) >= {"000010", "000020"}      # 거래정지 종목은 순위에서 빼고 같은 점수를 넘으면 붙임
    p = tmp_path / trust.NAME; E.to_csv(p, index=False); assert trust.keep(tmp_path, f, "2026-12-24") == len(E) - 5 + len(trust.events(f)) and trust.keep(tmp_path, f, "2026-12-24") == len(pd.read_csv(p))
    page = (Path(trust.__file__).parent.parent / "site" / "index.html").read_text("utf-8"); names = re.search(r"const CAUN=\[(.*?)\];", page)[1].split("','"); assert len(names) == trust.SOON + 1 and sorted(trust.FIRST) == list(range(trust.SOON)) and "전환가액" in names[7] and "예고" in names[12]


def test_side_notes_never_stop_the_scan(monkeypatch, tmp_path):
    """투심과 공시 기록은 실패해도 스캔이 이어지고, 적어 둔 것이 있으면 그것을 씀. 장중에는 새로 만들지 않음."""
    import scan
    from scanner import kis, mood, trust
    m = type("M", (), dict(dates=["2026-12-24"], px=dict(Volume=pd.DataFrame([[1., 0.]], columns=["000010", "000020"]))))
    boom = lambda *a, **k: (_ for _ in ()).throw(ValueError("망가짐")); monkeypatch.setattr(mood, "today", boom); monkeypatch.setattr(trust, "today", boom)
    monkeypatch.setattr(mood, "FILE", tmp_path / "a.json"); monkeypatch.setattr(trust, "FILE", tmp_path / "b.json"); R = dict(asof="2026-12-24", stocks=[], picks={}, detail={})
    assert scan.side_notes(R, m, dict(filed=None), None, True) == (None, None) and scan.side_notes(R, m, None, None, False) == (None, None)
    (tmp_path / "b.json").write_text(json.dumps(dict(day="2026-12-23", rows={"000010": [[7, 5]]}))); assert scan.side_notes(R, m, None, None, True)[1]["rows"] == {"000010": [[7, 5]]} and trust.read("2027-01-05") is None
    k = kis.Kis("a", "b"); D = [str(d.date()).replace("-", "") for d in pd.bdate_range("2026-06-01", "2026-12-24")][::-1]
    def get(path, q): assert path in kis.ALLOWED; L = [d for d in D if q["FID_INPUT_DATE_1"] <= d <= q["FID_INPUT_DATE_2"]][:50]; return dict(output2=[dict(stck_bsop_date=d, bstp_nmix_prpr=str(float(d[4:]))) for d in L])
    monkeypatch.setattr(k, "get", get); g = k.kospi200("2026-12-24"); assert len(g) == 100 and max(g) == "2026-12-24" and g["2026-12-24"] == 1224. and list(g) == [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in D[:100]]


def test_hidden_ledger_without_issue_slot(monkeypatch, tmp_path):
    """이슈 자리를 뺀 장부: 장기 칸의 장부를 물려받아 이슈 자리만 점수 1위로 바꾸고, 그 뒤로는 이슈 없이 같은 규칙으로. 장기 칸의 상태는 건드리지 않습니다."""
    from types import SimpleNamespace
    from scanner import pine
    w = long_world(tmp_path, monkeypatch); a, d = w.codes, w.days
    monkeypatch.setattr(pine, "FILE", tmp_path / "pine.json"); monkeypatch.setattr(config, "PINE_FROM", d[200])
    monkeypatch.setattr(longterm, "play", lambda day: dict(name="CES", keys=["로봇"], out=d[208], why="CES(1/6) 앞두고") if day < d[208] else None)
    m = lambda n: SimpleNamespace(dates=d[:n], info=w.info, px={"Close": w.c.iloc[:n], "Open": w.o.iloc[:n]})
    quiet = lambda *x: None
    w.run(200); assert pine.update(m(200), quiet) is None and not pine.FILE.exists()                    # 시작하는 날 전
    w.run(201); before = longterm.FILE.read_text(); s = pine.update(m(201), quiet); assert longterm.FILE.read_text() == before
    main = json.loads(before); rest = {c for c in main["pos"] if c != a[60]}
    assert s["swap"][0] == a[60] and s["swap"][1] not in main["pos"] and set(s["pos"]) == rest | {s["swap"][1]} and s["nav"] == [[d[200], 1., 1.]]
    assert abs(s["book"]["hold"][s["swap"][1]] - main["book"]["hold"][a[60]]) < 1e-12 and s["picked"] == main["picked"]
    assert w.info.Industry[s["swap"][1]] not in {w.info.Industry[c] for c, p in main["pos"].items() if p["g"] == "mid" and c != a[60]}      # 업종 제한도 그대로
    x = longterm.LAST; got = longterm.choose(x["b"], x["hot"], x["ev"], x["mem"]); one = s["rows"][0]; assert one[1] == a[60] and one[3] == "행사" and one[2] not in [y["c"] for y in got]
    w.c.loc[d[203]:, a[60]] *= .85; w.o.loc[d[204]:, a[60]] *= .85                                      # 이슈 종목만 15% 빠지면 장기 칸만 나빠짐
    w.run(202); pine.update(m(202), quiet); w.run(204); s = pine.update(m(204), quiet); n = [x[0] for x in s["nav"]]; assert n == [d[200], d[201], d[203]]
    assert s["nav"][-1][1] - s["nav"][-1][2] > .02 and len(s["rows"]) == 3 and pine.update(m(204), quiet)["nav"] == s["nav"]      # 같은 날 다시 불러도 한 번만
    w.run(221); s = pine.update(m(221), quiet); assert s["picked"] == d[220] and not any(p.get("why") or p.get("ev") for p in s["pos"].values()) and len(s["pos"]) == 6
    w.run(222, None); assert pine.update(m(222), quiet) is None                                          # 점수를 못 만든 날


def test_last_two_hours_of_bars_and_rebuilt_quotes():
    """1분봉 꾸러미를 풀면 그대로이고, 그 시각까지의 고가·저가·거래대금만 되살립니다(뒤에 나온 고가를 미리 보지 않음)."""
    from types import SimpleNamespace
    from scanner import last10, tail
    def bar(t, c, h, l, v, am):
        return dict(stck_bsop_date="20270105", stck_cntg_hour=tail.clock(t), stck_prpr=str(c), stck_hgpr=str(h), stck_lwpr=str(l), cntg_vol=str(v), acml_tr_pbmn=str(am))
    T = range(tail.FIRST, tail.LAST + 1)
    flat = {t: bar(t, 1000, 1000, 1000, 10, (t - 540) * 10000) for t in range(540, tail.LAST + 1)}
    late = {t: bar(t, 1000 if t < 900 else 1200, 1000 if t < 900 else 1250, 1000, 10, (t - 540) * 10000) for t in flat}      # 15:00 뒤에 고가를 새로 씀
    asked = []
    class K:
        def __init__(self, bars): self.b = bars
        def get(self, path, q):
            end = tail.minute(q["FID_INPUT_HOUR_1"]); asked.append(end); return dict(output2=[self.b[t] for t in range(end, max(539, end - 120), -1) if t in self.b])
    x = tail.one(K(flat), "1", "20270105", 1100., 1000.); assert asked == [930] and x["mh"] == 0 and (x["c"] == 1000).all() and x["am"][-1] == 3900000      # 고가가 1시 반 전에 나온 종목은 한 번만 물음
    asked.clear(); late[600] = bar(600, 1000, 1080, 990, 10, 600000); y = tail.one(K(late), "2", "20270105", 1250., 1200.); assert len(asked) > 1 and y["mh"] == 1080 and y["ml"] == 990
    gap = {t: b for t, b in flat.items() if t % 2}; z = tail.one(K(gap), "3", "20270105", 1000., 1000.)
    u = tail.unpack(tail.pack("20270105", ["1", "2", "3"], [x, y, z])); assert u["codes"] == ["1", "2", "3"] and (u["c"][1] == y["c"]).all() and (u["h"][1] == y["h"]).all() and (u["l"][1] == y["l"]).all() and (u["v"][2] == z["v"]).all()
    assert (u["c"][2] == 1000).all() and len(list(T)) == u["c"].shape[1]                                 # 거래가 없던 1분은 앞 값
    days = ["2027-01-04", "2027-01-05"]; f = lambda *v: pd.DataFrame([[990.] * 4, list(v)], days, ["1", "2", "3", "4"])
    m = SimpleNamespace(dates=days, px=dict(Open=f(1000, 1000, 1000, 50), High=f(1100, 1250, 1000, 60), Low=f(1000, 990, 1000, 40), Close=f(1000, 1200, 1000, 55), Volume=f(4e3, 4e3, 4e3, 100), Amount=f(4e6, 4e6, 4e6, 5000)))
    q = last10.quotes(m, u, "2027-01-05", "14:47", .8); assert q.High["1"] == 1100 and q.High["2"] == 1080 and q.Low["2"] == 990 and q.Close["2"] == 1000 and q.base["2"] == 990
    assert q.Amount["1"] == (14 * 60 + 46 - 540) * 10000 and abs(q.Volume["1"] - q.Amount["1"] / 1000) < 1e-6 and q.Close["4"] == 55 and q.Amount["4"] == 4000
    r = lambda *v: [[c, s] for c, s in zip(v, (.9, .8, .7, .1, .1, .1, .1))]
    new = {"14:37": r("c", "a", "x", "y", "z", "b"), "14:42": r("a", "c", "b"), "14:47": r("a", "b", "c")}; assert last10.steady(new, .6163) == (["a", "c"], 1)
    assert last10.steady(new | {"14:37": r("c", "a", "b")}, .6163) == (["a", "b"], 0) and last10.steady(new | {"14:42": r("a", "b", "x", "c")}, .6163)[1] == 0
    assert last10.steady(new, .75) == (["a", "b"], 0) and last10.steady(new, .85) == (["a"], 0)          # 3위가 기준을 못 넘으면 그대로, 추천이 하나면 그대로


def test_codes_say_what_each_method_does(tmp_path, monkeypatch):
    """코드 세 마디(칸, 하는 일, 거래일)에 모두 뜻이 있고, 코드와 이름이 겹치지 않으며, 앱에 나갈 때 설명까지 붙습니다."""
    from scanner import names, shadow, versus
    codes, called = [v[0] for v in names.ALL.values()], [v[1] for v in names.ALL.values()]
    assert max(map(len, called)) <= 3   # 이름은 세 글자 안
    assert len(set(codes)) == len(codes) == len(set(called)) == 34 and all(re.fullmatch(r"[A-Z]{2}-[A-Z0-9]{4}-\d\d", c) for c in codes)
    assert {c[:2] for c in codes} == set(names.BOX) and {c[3:7] for c in codes} == set(names.WORD) and names.spell("surge") == [["SG", "급등"], ["NEWS", "호재 나온 종목"], ["05", "5거래일"]] and names.spell("mood")[2] == ["00", "지금 상태"]
    assert {x[0] for x in versus.ARENA} == set(names.DOES) and {x[3] for x in versus.ARENA} - {""} <= set(names.ALL)
    row = dict(k="last10", code="옛 코드", name="옛 이름", kind="오버나잇", foe="overnight", judge=versus.HALF, days=3, same=1, a=.01, b=.0, diff=.01, lo=None, hi=None, p=1., q=1., now="모으는 중", made=3)
    monkeypatch.setattr(data, "CACHE", tmp_path)
    def pull(name, to):
        to.parent.mkdir(parents=True, exist_ok=True); to.write_text(json.dumps(dict(asof="2027-01-08", rows=[row, row | dict(k="모르는 것")])), encoding="utf-8"); return True
    monkeypatch.setattr(shadow, "pull", pull); x = versus.view("2027-01-11")
    assert len(x["rows"]) == 1 and (x["rows"][0]["c"], x["rows"][0]["n"], x["rows"][0]["foe"], x["rows"][0]["fc"]) == ("ON-STAY-01", "북신", "엔디", "ON-SURE-01") and "p" not in x["rows"][0]
    assert versus.view("2027-01-25") == {}                                                               # 열흘 넘게 새로 세지 못했으면 칸을 숨김
    monkeypatch.setattr(shadow, "pull", lambda *a: False); assert versus.view("2027-01-11") == {}


def test_hidden_methods_are_compared_fairly():
    """같은 날, 같은 수, 같은 파는 규칙으로만 견주고, 여러 방식을 한꺼번에 볼 때는 더 엄하게, 정해 둔 날에만 판정합니다."""
    from types import SimpleNamespace
    from scanner import versus
    days = [d for d in pd.bdate_range("2026-12-21", periods=180).strftime("%Y-%m-%d") if d not in config.HOLIDAYS]; n = len(days)
    up = lambda r: 10000 * np.cumprod(np.full(n, 1 + r)); px = pd.DataFrame({"g1": up(.004), "g2": up(.004), "b1": up(.001), "b2": up(.001)}, days)
    m = SimpleNamespace(dates=days, px=dict(Open=px, High=px, Low=px, Close=px)); P = versus.Prices(m)
    assert abs(P.gain(days[3], "g1", "five") - (1.004 ** 4 - 1)) < 1e-9 and abs(P.gain(days[3], "b1", "night") - .001) < 1e-9 and np.isnan(P.gain(days[-5], "g1", "five")) and not np.isnan(P.gain(days[-6], "g1", "five"))
    new, old = {d: ["g1", "b2", "zz"] for d in days[10:150]}, {d: ["b1", "b2"] for d in days[20:160]}
    r = versus.duel(P, new, old, "five", 10); assert r["days"] == 130 and r["same"] == 0 and abs(r["diff"] - ((1.004 ** 4 - 1) - (1.001 ** 4 - 1)) / 2) < 1e-5 and r["p"] < .01 and r["lo"] > 0      # 겹친 날만, 둘씩
    z = versus.duel(P, old, old, "five", 10); assert z["same"] == z["days"] and z["diff"] == 0 and z["p"] == 1
    assert versus.duel(P, {days[30]: ["g1"]}, None, "five", 10)["diff"] == round(1.004 ** 4 - 1 - config.ROUND_TRIP, 5)      # 쉬기와 견줄 때는 비용을 뺌
    v = np.array([.05] * 30); assert versus.chance(v, np.arange(30), 10) == .25                           # 묶음이 셋이면 아무리 좋아도 우연일 수 있음
    assert versus.holm([.01, .04, .03]) == [.03, .06, .06] and versus.holm([.5, .9]) == [1., 1.]
    rows = [dict(d=d, k=k, r=i, c=c, by=2) for d in days if d >= versus.FIRST for k, cs in (("lead", ["b1", "b2"]), ("lead0", ["g1", "g2"])) for i, c in enumerate(cs, 1)]
    t = {x["k"]: x for x in versus.table(m, dict(rows=rows), {}, {}, {}, {})["rows"]}; assert days[-1] >= versus.HALF and t["lead0"]["now"] == "앞섬" and t["lead0"]["q"] > t["lead0"]["p"] and t["surge0"]["now"] == "날이 모자람" and t["pine"]["now"] == "모으는 중"
    early = SimpleNamespace(dates=days[:100], px={k: v.iloc[:100] for k, v in m.px.items()}); assert all(x["now"] == "모으는 중" for x in versus.table(early, dict(rows=rows), {}, {}, {}, {})["rows"])
    v, at = np.r_[np.zeros(10), np.full(10, .01), np.full(10, .02)], np.arange(30)
    assert versus.span(v[:10], at[:10], 10) == [None, None] and np.allclose(versus.span(v, at, 10), [.01 - 2.920 * .01 / 3 ** .5, .01 + 2.920 * .01 / 3 ** .5], atol=2e-5)      # 묶음 하나로는 폭을 잴 수 없고, 적을수록 넓게
    last = {days[30]: dict(pick=["g1"], now=["b1", "b2"])}; assert versus.lists("l:last10", {}, {}, {}, last, {}) == {days[30]: ["g1"]} and versus.lists("l:now", {}, {}, {}, last, {})[days[30]] == ["b1", "b2"]
    assert versus.lists("t:alt", {}, {}, {}, {}, dict(rows=[["d", "이슈", "점수", "뉴스", ""]])) == {"d": ["점수"]} and versus.lists("s:try.safe.pick", {}, {days[30]: {"try": {"safe": {"pick": ["a"]}}}}, {}, {}, {}) == {days[30]: ["a"]}


def test_overnight_alert_tells_when_to_buy_and_sell(market):
    """오버나잇 알림: 3시 5분쯤 사서 다음 거래일 시가에 팔기. 늦게 알린 날은 지금. 늦게 여는 날 앞에서는 8시 30분 안내를 뺌."""
    r = export.scan(market); r |= dict(mode="live", asof="2027-01-05", generated="2027-01-05 14:51"); r["gate"]["overnight"] = r["picks"]["overnight"][:1]
    x = telegram.message(r, "", ["overnight"]); assert "오늘 3시 5분쯤 사서 다음 거래일 9시에 팔기" in x and "마감 동시호가(15:20~15:30)에 사기" in x and "8시 30분에 1% 넘게" in x
    assert "지금 사서 다음 거래일" in telegram.message(r | dict(generated="2027-01-05 15:09"), "", ["overnight"])
    y = telegram.message(r | dict(asof="2026-12-30"), "", ["overnight"]); assert "10시에 팔기" in y and "8시 30분" not in y      # 1월 4일은 10시에 열어 프리마켓이 없음
    say = lambda asof, now: telegram.morning(r | dict(asof=asof), {}, [], [["1", "가"]], now)
    assert "따로 알려 드립니다" in say("2027-01-05", datetime(2027, 1, 6, 7, 56)) and "따로 알려 드립니다" not in say("2026-12-30", datetime(2027, 1, 4, 7, 56))


class DawnKis:
    """넥스트레이드 현재가와 1분봉을 흉내 냄. bars: {종목: [(시각, 시, 종, 거래량)]}"""
    def __init__(self, px, bars, base=1000., broken=()):
        self.px, self.b, self.base, self.broken, self.asked = px, bars, base, broken, []

    def hello(self): return True

    def quotes(self, codes, log=None, market="J"):
        assert market == "NX"
        return pd.DataFrame({c: dict(Close=self.px[c], Volume=10. if self.px[c] else 0., base=self.base) for c in codes if c in self.px}).T

    def get(self, path, q):
        from scanner.kis import KisError
        c, at, d = q["FID_INPUT_ISCD"], q["FID_INPUT_HOUR_1"], q["FID_INPUT_DATE_1"]
        self.asked.append((c, at, q["FID_COND_MRKT_DIV_CODE"]))
        if c in self.broken:
            raise KisError("조회 실패")
        return dict(output2=[dict(stck_bsop_date=d, stck_cntg_hour=t + "00", stck_oprc=str(o), stck_prpr=str(p), cntg_vol=str(v)) for t, o, p, v in self.b.get(c, [])][::-1])

    def expected(self, codes): return pd.DataFrame(dict(chg=pd.Series(.01, codes), vol=1., ask=2., bid=3.))


def test_dawn_look_and_later():
    """8시 30분 확인: 앞 10분 안에 전날 종가보다 1% 넘게 오른 값에 거래된 것만. 알린 뒤 첫 거래 값을 적음."""
    from scanner import dawn
    b = dict(A=[("0812", 1000, 1000, 5), ("0828", 1008, 1010, 3), ("0830", 1010, 1012, 1), ("0831", 0, 0, 0), ("0833", 1009, 1011, 2), ("0841", 1030, 1030, 1)], B=[("0829", 1009, 1009, 2)], C=[("0815", 1050, 1050, 9)], D=[])
    k = DawnKis(dict(A=1012., B=1009., C=1050., D=1020., E=0.), b, broken=("E",)); rows = [dict(c=c, n=c, px=1000) for c in "ABCDE"]
    L = {x["c"]: x for x in dawn.look(k, rows, "2027-01-06")}
    assert [L[c]["go"] for c in "ABCDE"] == [1, 0, 0, 1, 0] and L["A"]["p"] == 1012 and L["A"]["up"] == .012 and L["B"]["up"] == .009 and L["C"]["p"] is None and L["D"]["p"] == 1020      # C는 15분 전 거래뿐, D는 분봉을 못 받아 현재가로
    assert dawn.look(DawnKis(dict(A=520.), dict(A=[("0830", 520, 520, 1)]), base=500.), [dict(c="A", n="A", px=1000)], "2027-01-06")[0] | dict(n="") == dict(c="A", n="", px=1000, p=520, up=.04, go=1, f=.5)       # 기준 값이 바뀐 날
    M = list(L.values()); dawn.later(k, M, "2027-01-06"); assert L["A"]["s"] == 1009 and L["A"]["st"] == "08:33" and not any("s" in L[c] for c in "BCD") and [c for c in "ABCDE" if "v" in L[c]] == ["D"]
    k2 = DawnKis(dict(D=1018.), {}); k2.quotes = lambda c, log=None, market="J": pd.DataFrame(dict(D=dict(Close=1018., Volume=25., base=1000.))).T; dawn.later(k2, M, "2027-01-06"); assert L["D"]["s"] == 1018 and L["D"]["st"] == "08:40" and "s" not in L["B"]      # 분봉을 안 주면 8시 40분 현재가
    x = telegram.dawn_note([L["A"], L["B"]], "2027-01-06"); assert "【 A 】" in x and "+1.2%" in x and "<b>B</b>: 그대로 9시 시가에 팔기" in x


def test_dawn_record_and_score(tmp_path, monkeypatch):
    """새 안내로 산 오버나잇: 3시 5분 값에 사서, 8시 30분에 알린 것은 그 뒤 첫 거래 값에, 나머지는 시가에 판 것으로. 예전 방식도 뒤에서 함께 채점."""
    from scanner import dawn, record
    from types import SimpleNamespace
    days = ["2027-01-05", "2027-01-06", "2027-01-07", "2027-01-08", "2027-01-11"]; T = lambda v: pd.DataFrame(v, index=days[:len(v["A"])], dtype=float)
    mk = lambda n: SimpleNamespace(dates=days[:n], px={k: T(dict(A=[1000, 1030, 1, 1, 1][:n], B=[1000, 990, 1, 1, 1][:n])) for k in ("Open", "High", "Low", "Close")})
    new = lambda: dict(days=[days[0]], rows=[dict(d=days[0], k="overnight", r=q, c=c, n=c, px=1000, e=1000, s=960, t=1040, pr=55., st="대기", nt=1, by=2) for q, c in enumerate("AB", 1)])
    k = DawnKis({}, dict(A=[("1459", 990, 990, 1), ("1505", 991, 995, 2)], B=[("1504", 1002, 1002, 1)]))
    rec = new(); assert dawn.fill(rec, k, days[0]) == 2 and [x["b5"] for x in rec["rows"]] == [995, 1002] and k.asked[0][1:] == ("150500", "J") and "d8" not in rec["rows"][0]
    file = {days[1]: dict(at="08:30", rows=[dict(c="A", n="A", px=1000, p=1020, up=.02, go=1, f=1., s=1018, st="08:31"), dict(c="B", n="B", px=1000, p=1001, up=.001, go=0, f=1.)])}
    def pull(name, to): to.parent.mkdir(exist_ok=True); to.write_text(json.dumps(file)); return True
    monkeypatch.setattr(dawn, "CACHE", tmp_path / "c")
    record.score(rec, mk(2)); assert {x["st"] for x in rec["rows"]} == {"대기"}                          # 아침 기록을 아직 못 받았으면 기다림
    dawn.fill(rec, None, days[1], lambda *a: False); assert "d8" not in rec["rows"][0]
    dawn.fill(rec, None, days[1], pull); record.score(rec, mk(2)); a, b = rec["rows"]
    assert a["d8"] == 1 and a["e8"] == [1018, "08:31"] and a["b"] == 995 and a["x"] == 1018 and a["ret"] == pytest.approx(1018 / 995 - 1 - config.ROUND_TRIP, abs=1e-4) and a["xd"] == days[1]
    assert a["o"] == [pytest.approx(1030 / 1000 - 1 - config.ROUND_TRIP, abs=1e-4), pytest.approx(1030 / 995 - 1 - config.ROUND_TRIP, abs=1e-4)]
    assert b["d8"] == 0 and b["x"] == 990 and b["ret"] == pytest.approx(990 / 1002 - 1 - config.ROUND_TRIP, abs=1e-4) and b["st"] == "시가"
    v = record.view(rec); assert v["ver"]["overnight"][0][:2] == [1, days[0]] and not {"o", "b5", "d8"} & set(v["rows"][0]) and v["deals"][-1][9].get("e8") and "e8" not in v["deals"][0][9]
    rec = new(); record.score(rec, mk(4)); assert rec["rows"][0]["st"] == "대기"; record.score(rec, mk(5)); x = rec["rows"][0]; assert x["st"] == "시가" and x["b"] == 1000 and x["x"] == 1030      # 끝내 못 받으면 종가에 사서 시가에 판 것으로
    rec = new(); dawn.fill(rec, None, days[1], lambda n, to: (to.write_text("{}"), True)[1]); assert rec["rows"][0]["d8"] == 0      # 아침 작업이 못 돈 날은 알리지 못한 것이라 시가


def test_new_overnight_rows_are_marked(market, monkeypatch):
    """새 안내로 바뀐 날부터의 추천에만 표시가 붙고, 다시 적어도 받아 둔 3시 5분 값이 남음. 장중 화면은 알린 목록 그대로."""
    r = export.scan(market); day = datetime.strptime(r["asof"], "%Y-%m-%d").replace(hour=16); a, b = r["picks"]["overnight"][2:4]; late = dict(day=r["asof"], at=r["asof"] + " 14:50", by=2, rows=[[a, 55., 1, 2]])
    monkeypatch.setattr(config, "TIMING_FROM", "2099-01-01"); rec = dict(days=[], rows=[]); record.add(rec, r, day, late); assert "nt" not in next(x for x in rec["rows"] if x["k"] == "overnight")
    monkeypatch.setattr(config, "TIMING_FROM", "2000-01-01"); rec = dict(days=[], rows=[]); record.add(rec, r, day, late); x = next(x for x in rec["rows"] if x["k"] == "overnight"); assert x["nt"] == 1 and "b5" not in x
    x["b5"] = 777; record.add(rec, r, day, late); assert [(x["nt"], x["b5"]) for x in rec["rows"] if x["k"] == "overnight"] == [(1, 777)]
    live = dict(r, mode="live"); r["gate"]["overnight"] = [b]; record.told(live, late | dict(day="2000-01-01")); assert live["gate"]["overnight"] == [b] and "sent" not in live
    record.told(live, late); assert live["gate"]["overnight"] == [a] and live["picks"]["overnight"][0] == a and live["sent"] == dict(at="14:50", c=[a]) and live["detail"][a]["overnight"]["p"][1:] == [1, 2]
    record.told(live, late | dict(rows=[])); assert live["gate"]["overnight"] == [] and live["sent"]["c"] == []


def test_dawn_alert_runs_once_in_the_morning_job(tmp_path, monkeypatch):
    """아침 작업: 8시 30분에 확인해 오른 것만 한 번 알리고, 새 컴퓨터에서 다시 해도 또 보내지 않음. 늦게 여는 날은 확인하지 않음."""
    from scanner import dawn, flows, preopen
    from scanner.kis import KisError
    D = dict(asof="2027-01-05", stocks=[["A", "가", "Q", 1000, 0, 0, 0, .03]], picks={}, record=dict(rows=[dict(d="2027-01-05", k="overnight", c="A", n="가", px=1000, st="대기", nt=1), dict(d="2026-12-30", k="overnight", c="B", n="나", px=1000, st="대기")]))
    class Now(datetime):
        at = datetime(2027, 1, 6, 8, 30)
        @classmethod
        def now(cls, tz=None): return cls.at.replace(tzinfo=tz)
    sent, k = [], DawnKis(dict(A=1020.), dict(A=[("0829", 1020, 1020, 1), ("0832", 1018, 1018, 1)]))
    monkeypatch.setattr(preopen, "datetime", Now); monkeypatch.setattr(preopen.time, "sleep", lambda s: None); monkeypatch.setattr(preopen, "Kis", lambda: k); monkeypatch.setattr(preopen, "push", lambda *a: True); monkeypatch.setattr(flows, "push", lambda *a: True)
    monkeypatch.setattr(telegram, "send", lambda x: sent.append(x) or True); (tmp_path / "data.json").write_text(json.dumps(D))
    assert dawn.picks(D, "2027-01-06") == [dict(c="A", n="가", px=1000)] and preopen.run(tmp_path, tmp_path)
    x = json.loads((tmp_path / dawn.FILE).read_text())["2027-01-06"]; assert len(sent) == 1 and "【 가 】" in sent[0] and x["rows"][0]["go"] == 1 and x["rows"][0]["s"] == 1018 and x["rows"][0]["st"] == "08:32"
    (tmp_path / "pre" / "20270106.json").unlink(); Now.at = datetime(2027, 1, 6, 8, 33); assert preopen.run(tmp_path, tmp_path) and len(sent) == 1
    f = tmp_path / dawn.FILE; f.unlink(); (tmp_path / "pre" / "20270106.json").unlink(); assert preopen.run(tmp_path, tmp_path) and len(sent) == 2                       # 8시 36분까지는 늦게라도 확인
    f.unlink(); (tmp_path / "pre" / "20270106.json").unlink(); Now.at = datetime(2027, 1, 6, 8, 40); assert preopen.run(tmp_path, tmp_path) and len(sent) == 2 and not f.exists()
    (tmp_path / "pre" / "20270106.json").unlink(); Now.at = datetime(2027, 1, 6, 8, 30); monkeypatch.setattr(telegram, "send", lambda x: False); preopen.run(tmp_path, tmp_path); y = json.loads(f.read_text())["2027-01-06"]["rows"][0]; assert y["go"] == 0 and y["no"]
    f.unlink(); (tmp_path / "pre" / "20270106.json").unlink(); monkeypatch.setattr(dawn, "look", lambda *a: (_ for _ in ()).throw(KisError("조회 실패"))); assert preopen.run(tmp_path, tmp_path) and not f.exists()      # 값을 못 받아도 나머지 기록은 그대로
    D["asof"] = D["record"]["rows"][0]["d"] = "2026-12-30"; (tmp_path / "data.json").write_text(json.dumps(D)); Now.at = datetime(2027, 1, 4, 9, 50); assert preopen.run(tmp_path, tmp_path) and not f.exists()
