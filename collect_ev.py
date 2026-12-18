"""공매도·신용잔고·프로그램 매매 일별 이력이 얼마나 과거까지 나오는지 확인(조회만)."""
import os, time, requests
K,X=os.environ["KIS_APP_KEY"],os.environ["KIS_APP_SECRET"]; H="https://openapi.koreainvestment.com:9443"
T=requests.post(H+"/oauth2/tokenP",json=dict(grant_type="client_credentials",appkey=K,appsecret=X),timeout=20).json().get("access_token"); print("로그인",bool(T))
Q="/uapi/domestic-stock/v1/quotations/"
def ask(n,path,tr,p):
    time.sleep(1.1); r=requests.get(H+Q+path,timeout=20,params=p,headers={"authorization":"Bearer "+T,"appkey":K,"appsecret":X,"tr_id":tr,"custtype":"P"}); b=r.json()
    o=b.get("output2") or b.get("output") or []; o=o if isinstance(o,list) else [o]
    ds=[str(x.get("stck_bsop_date") or x.get("deal_date") or "") for x in o]; print(n,p.get("FID_INPUT_ISCD"),p.get("FID_INPUT_DATE_1"),b.get("rt_cd"),b.get("msg1"),"줄",len(o),ds[:1],ds[-1:],"다음",r.headers.get("tr_cont")); print("   ",sorted(o[0])[:40] if o else "", flush=True)
for c,d in(("005930","20261217"),("067920","20200302"),("253590","20180305")):
    ask("공매도","daily-short-sale","FHPST04830000",dict(FID_COND_MRKT_DIV_CODE="J",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=str(int(d)-10000),FID_INPUT_DATE_2=d))
    ask("신용","daily-credit-balance","FHPST04760000",dict(FID_COND_MRKT_DIV_CODE="J",FID_COND_SCR_DIV_CODE="20476",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=d))
    ask("프로그램","program-trade-by-stock-daily","FHPPG04650201",dict(FID_COND_MRKT_DIV_CODE="J",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=d))
