"""미국 기업 실적 발표 시각(SEC 공시)과 금리·물가 발표 날짜 모으기(연구용)."""
import json, re, subprocess, time, requests
S=requests.Session(); S.headers.update({"User-Agent":"KOSCAN research imchrisljy2000@users.noreply.github.com","Accept-Encoding":"gzip"}); OUT={}
def get(u,**k):
    for q in range(3):
        try:
            r=S.get(u,timeout=30,**k); print(r.status_code,len(r.content),u[:110],flush=True)
            if r.ok: return r
        except requests.RequestException as e: print(type(e).__name__,u[:110])
        time.sleep(2)
CIK=dict(MU=723125,NVDA=1045810,TSLA=1318605,AAPL=320193,AMD=2488,AVGO=1730168,MSFT=789019,GOOGL=1652044,META=1326801,AMZN=1018724,INTC=50863,QCOM=804328)
for t,c in CIK.items():
    r=get(f"https://data.sec.gov/submissions/CIK{c:010d}.json")
    if not r: continue
    d=r.json(); F=[d["filings"]["recent"]]+[x.json() for f in d["filings"].get("files",[]) if f["filingTo"]>="2017-06" and (x:=get("https://data.sec.gov/submissions/"+f["name"]))]
    OUT[t]=sorted({a for f in F for a,k,m in zip(f["acceptanceDateTime"],f["form"],f["items"]) if k=="8-K" and "2.02" in m and a>="2017-06"}); print(t,len(OUT[t]),OUT[t][-5:])
r=get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"); OUT["fomc_html"]=sorted(set(re.findall(r"monetary(\d{8})a",r.text))) if r else []
if r: t=re.sub(r"<[^>]+>"," ",r.text); i=t.find("2027 FOMC"); print(re.sub(r"\s+"," ",t[i:i+900]))
for y in range(2017,2021):
    h=get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm"); OUT["fomc_html"]+=sorted(set(re.findall(r"monetary(\d{8})a",h.text))) if h else []
print("FOMC",len(OUT["fomc_html"]),OUT["fomc_html"][-12:])
for n,rid in(("CPI",10),("JOBS",50),("PPI",46),("PCE",54)):
    h=get(f"https://alfred.stlouisfed.org/release/downloaddates?rid={rid}&ff=txt"); D=re.findall(r"\d{4}-\d\d-\d\d",h.text) if h else []; OUT[n]=[x for x in D if x>="2017-06"]; print(n,len(OUT[n]),OUT[n][-6:])
for n,rid in(("CPI",10),):
    h=get(f"https://fred.stlouisfed.org/releases/calendar?rid={rid}&y=2027"); print(re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",h.text))[2000:3200] if h else "")
h=get("https://api.nasdaq.com/api/calendar/earnings?date=2026-12-17",headers={"User-Agent":"Mozilla/5.0","Accept":"application/json"}); print(h.text[:600] if h else "")
h=get("https://www.bls.gov/schedule/news_release/cpi.htm"); print(h and len(h.text))
json.dump(OUT,open("events_raw.json","w")); subprocess.run("git add -A && git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -qm '일정 자료' && git pull -q --rebase origin research && git push -q origin HEAD:research",shell=True)
