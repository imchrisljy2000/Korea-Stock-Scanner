"""과거 미국 기업 실적 발표일(나스닥 달력)과 앞으로의 물가·고용 발표일 모양 확인(연구용)."""
import json, re, subprocess, time, requests
from datetime import date, timedelta
S=requests.Session(); S.headers.update({"User-Agent":"Mozilla/5.0","Accept":"application/json"})
K=set("MU NVDA AVGO AMD TSM ASML AMAT LRCX KLAC INTC QCOM MRVL TSLA AAPL MSFT GOOGL META FB AMZN ORCL WDC STX NFLX PLTR LLY ARM DELL SMCI GEV LMT".split())
R=[]; d=date(2018,1,2); bad=0; t0=time.time(); n=0
while d<date(2026,12,18) and time.time()-t0<2700:
    if d.weekday()<5:
        for k in range(3):
            try:
                r=S.get("https://api.nasdaq.com/api/calendar/earnings",params=dict(date=str(d)),timeout=20); L=((r.json() or {}).get("data") or {}).get("rows") or []; break
            except (requests.RequestException,ValueError): L=None; time.sleep(3)
        n+=1
        if L is None: bad+=1
        else: R+=[[str(d),x["symbol"],x.get("time","")] for x in L if x.get("symbol") in K]
        time.sleep(.25)
        if n%300==0: print(d,len(R),"실패",bad,f"{time.time()-t0:.0f}초",flush=True)
    d+=timedelta(1)
print("끝",d,len(R),bad); print([x for x in R if x[1]=="MU"])
h=S.get("https://fred.stlouisfed.org/releases/calendar?rid=10&y=2027",headers={"Accept":"text/html"},timeout=30).text; t=re.sub(r"\s+"," ",re.sub(r"<script.*?</script>|<[^>]+>"," ",h,flags=re.S)); print(re.findall(r"(?:Monday|Tuesday|Wednesday|Thursday|Friday) \w+ \d+, 20\d\d",t)[:20]); i=t.find("Consumer Price Index",4000); print(t[i-200:i+300])
json.dump(R,open("earn_raw.json","w")); subprocess.run("git add -A && git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -qm '실적 달력' && git pull -q --rebase origin research && git push -q origin HEAD:research",shell=True)
