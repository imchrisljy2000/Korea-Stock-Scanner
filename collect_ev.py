"""실적 뒤 시간외 시세를 어디서 안정적으로 받을 수 있는지 확인(조회만)."""
import os, time, requests
A={"User-Agent":"Mozilla/5.0","Accept":"application/json"}
def get(n,u,cut=900,t=60,**k):
    a=time.time()
    try: r=requests.get(u,timeout=t,**k); print(n,r.status_code,round(time.time()-a,1),r.text[:cut].replace("\n"," "),flush=True); return r
    except requests.RequestException as e: print(n,type(e).__name__,round(time.time()-a,1),flush=True)
r=get("야후","https://query1.finance.yahoo.com/v8/finance/chart/MU",300,headers=A,params=dict(range="1d",interval="5m",includePrePost="true"))
try:
    x=r.json()["chart"]["result"][0]; c=[v for v in x["indicators"]["quote"][0]["close"] if v]; print("야후 정규장",x["meta"]["regularMarketPrice"],"마지막",c[-1],x["timestamp"][-1],round(c[-1]/x["meta"]["regularMarketPrice"]*100-100,2))
except Exception as e: print("야후 해석",type(e).__name__)
K,X=os.environ["KIS_APP_KEY"],os.environ["KIS_APP_SECRET"]; H="https://openapi.koreainvestment.com:9443"
T=requests.post(H+"/oauth2/tokenP",json=dict(grant_type="client_credentials",appkey=K,appsecret=X),timeout=20).json().get("access_token")
h=lambda tr:{"authorization":"Bearer "+T,"appkey":K,"appsecret":X,"tr_id":tr,"custtype":"P"}
get("한투 현재가",H+"/uapi/overseas-price/v1/quotations/price",headers=h("HHDFS00000300"),params=dict(AUTH="",EXCD="NAS",SYMB="MU")); time.sleep(1.2)
get("한투 분봉",H+"/uapi/overseas-price/v1/quotations/inquire-time-itemchartprice",1100,headers=h("HHDFS76950200"),params=dict(AUTH="",EXCD="NAS",SYMB="MU",NMIN="5",PINC="1",NEXT="",NREC="10",FILL="",KEYB=""))
for k in range(3): get("나스닥","https://api.nasdaq.com/api/quote/MU/info",700,headers=A|{"Accept-Language":"en-US"},params=dict(assetclass="stocks"))
