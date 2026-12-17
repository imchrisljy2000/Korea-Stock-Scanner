"""과거 외국인·기관 순매수 확인(연구용, 조회만). 먼저 응답 모양만 봅니다."""
import os, time, requests
H="https://openapi.koreainvestment.com:9443"; K,S=os.environ["KIS_APP_KEY"],os.environ["KIS_APP_SECRET"]
T=requests.post(H+"/oauth2/tokenP",json=dict(grant_type="client_credentials",appkey=K,appsecret=S),timeout=20).json().get("access_token")
print("로그인", bool(T))
def ask(c,d):
    t=time.time(); r=requests.get(H+"/uapi/domestic-stock/v1/quotations/investor-trade-by-stock-daily",timeout=20,params=dict(FID_COND_MRKT_DIV_CODE="J",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=d,FID_ORG_ADJ_PRC="",FID_ETC_CLS_CODE=""),
        headers={"authorization":"Bearer "+T,"appkey":K,"appsecret":S,"tr_id":"FHPTJ04160001","custtype":"P"}); b=r.json()
    o=b.get("output2") or []; print(c,d,b.get("rt_cd"),b.get("msg_cd"),b.get("msg1"),"줄",len(o),"다음",r.headers.get("tr_cont"),[o[0].get("stck_bsop_date"),o[-1].get("stck_bsop_date")] if o else "",round(time.time()-t,2)); return o
o=ask("005930","20261216"); print(sorted(o[0]) if o else "")
if o: print({k:o[0][k] for k in o[0] if any(z in k for z in("pbmn","vol","date","clpr"))})
for c,d in(("005930","20180305"),("067920","20200302"),("253590","20240304")): time.sleep(1.2); ask(c,d)
