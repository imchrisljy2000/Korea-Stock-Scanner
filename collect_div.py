"""연구용: 큰 회사들의 해마다 주당 현금배당금(DART 사업보고서 '배당에 관한 사항'). 장기 칸 검증에 배당을 넣으려고 모읍니다."""
import csv, io, os, re, time, zipfile, xml.etree.ElementTree as ET
import requests
key, API = os.environ["DART_API_KEY"], "https://opendart.fss.or.kr/api/"
z = zipfile.ZipFile(io.BytesIO(requests.get(API + "corpCode.xml", params=dict(crtfc_key=key), timeout=60).content))
corp = {(e.findtext("stock_code") or "").strip(): e.findtext("corp_code").strip() for e in ET.fromstring(z.read(z.namelist()[0])).iter("list")}
codes = [l.strip() for l in open("div_codes.txt") if l.strip()]
done = set()
if os.path.exists("div.csv"):
    done = {(r[0], r[1]) for r in csv.reader(open("div.csv")) if r and r[0] != "code"}
f = open("div.csv", "a", newline="")
w = csv.writer(f)
if not done:
    w.writerow(["code", "year", "dps", "status"])
n, t0 = 0, time.time()
for c in codes:
    cc = corp.get(c)
    for y in range(2017, 2026):
        if (c, str(y)) in done:
            continue
        if not cc:
            w.writerow([c, y, "", "nocorp"]); continue
        for k in range(3):
            try:
                r = requests.get(API + "alotMatter.json", params=dict(crtfc_key=key, corp_code=cc, bsns_year=y, reprt_code="11011"), timeout=30).json(); break
            except (requests.RequestException, ValueError):
                time.sleep(3); r = {}
        st = r.get("status", "err")
        if st == "020":
            print("하루 한도에 닿아 멈춥니다"); f.close(); raise SystemExit(0)
        dps = ""
        for x in r.get("list") or []:
            se = x.get("se", "").replace(" ", "")
            if "주당현금배당금" in se and (x.get("stock_knd") or "보통주").startswith("보통"):
                v = re.sub(r"[^0-9.\-]", "", x.get("thstrm") or "")
                dps = v if v not in ("", "-") else "0"
                break
        w.writerow([c, y, dps, st]); n += 1
        time.sleep(.1)
    f.flush()
print("받은 수", n, "걸린 초", round(time.time() - t0))
