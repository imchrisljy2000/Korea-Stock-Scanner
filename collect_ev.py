"""실적 뒤 시간외 시세 확인(조회만)."""
import requests
for s in("MU","NVDA"):
    d=requests.get(f"https://api.nasdaq.com/api/quote/{s}/info",params=dict(assetclass="stocks"),timeout=30,headers={"User-Agent":"Mozilla/5.0","Accept":"application/json"}).json()["data"]
    print(s,d.get("marketStatus"),d["primaryData"],d.get("secondaryData"))
