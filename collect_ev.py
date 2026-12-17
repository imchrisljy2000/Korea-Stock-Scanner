"""적어 둔 마이크론·엔비디아 실적 발표일이 나스닥 달력과 맞는지 확인(연구용)."""
import json, time, requests
from datetime import date, timedelta
S=requests.Session(); S.headers.update({"User-Agent":"Mozilla/5.0","Accept":"application/json"}); D=json.load(open("cand_dates.json"))
def has(t,d):
    for k in range(2):
        try:
            L=((S.get("https://api.nasdaq.com/api/calendar/earnings",params=dict(date=d),timeout=25).json() or {}).get("data") or {}).get("rows") or []
            return next(((x.get("time"),x.get("lastYearRptDt")) for x in L if x["symbol"]==t),None)
        except (requests.RequestException,ValueError): time.sleep(3)
    return "?"
for t in D:
    ok=[]; no=[]
    for d in D[t]:
        r=has(t,d); (ok if r and r!="?" else no).append(d)
    print(t,"맞음",len(ok),"없음",no,flush=True)
