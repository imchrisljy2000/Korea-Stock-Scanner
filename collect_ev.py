"""아침 알림에 쓸 미국 지수·시간외 시세를 어디서 받을 수 있는지 확인(조회만)."""
import os, time, requests
S=requests.Session(); S.headers.update({"User-Agent":"Mozilla/5.0","Accept":"application/json"})
def get(u,**k):
    t=time.time()
    try: r=S.get(u,timeout=25,**k); print(r.status_code,round(time.time()-t,1),u[:90],'\n   ',r.text[:900].replace("\n"," "),flush=True)
    except requests.RequestException as e: print(type(e).__name__,round(time.time()-t,1),u[:90],flush=True)
for a in("COMP","SOX","SPX","NDX"): get(f"https://api.nasdaq.com/api/quote/{a}/info",params=dict(assetclass="index"))
get("https://api.nasdaq.com/api/quote/MU/info",params=dict(assetclass="stocks"))
get("https://query1.finance.yahoo.com/v8/finance/chart/%5EIXIC",params=dict(range="5d",interval="1d")); get("https://query1.finance.yahoo.com/v8/finance/chart/MU",params=dict(range="1d",interval="5m",includePrePost="true"))
get("https://stooq.com/q/l/?s=^ndq,^spx&f=sd2t2ohlcv&h&e=csv")
K,X=os.environ["KIS_APP_KEY"],os.environ["KIS_APP_SECRET"]; H="https://openapi.koreainvestment.com:9443"
T=S.post(H+"/oauth2/tokenP",json=dict(grant_type="client_credentials",appkey=K,appsecret=X),timeout=20).json().get("access_token"); print("로그인",bool(T))
h=lambda tr:{"authorization":"Bearer "+T,"appkey":K,"appsecret":X,"tr_id":tr,"custtype":"P"}
for c in("COMP","SOX","SPX"): time.sleep(1.2); get(H+"/uapi/overseas-price/v1/quotations/inquire-time-indexchartprice",headers=h("FHKST03030200"),params=dict(FID_COND_MRKT_DIV_CODE="N",FID_INPUT_ISCD=c,FID_HOUR_CLS_CODE="0",FID_PW_DATA_INCU_YN="Y"))
for c in("MU","NVDA"): time.sleep(1.2); get(H+"/uapi/overseas-price/v1/quotations/price",headers=h("HHDFS00000300"),params=dict(AUTH="",EXCD="NAS",SYMB=c))
time.sleep(1.2); get(H+"/uapi/overseas-price/v1/quotations/price-detail",headers=h("HHDFS76200200"),params=dict(AUTH="",EXCD="NAS",SYMB="MU"))
