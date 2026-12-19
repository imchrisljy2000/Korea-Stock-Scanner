"""장기 칸 후보였던 날의 외국인·기관 순매수 비율과 공매도 비율 모으기(연구용, 조회만). 비율만 남깁니다. 끊기면 이어서 합니다."""
import csv, os, subprocess, threading, time, requests
from concurrent.futures import ThreadPoolExecutor
H="https://openapi.koreainvestment.com:9443"; K,S=os.environ["KIS_APP_KEY"],os.environ["KIS_APP_SECRET"]; Q=H+"/uapi/domestic-stock/v1/quotations/"
OUT,DONE="lt_flow.csv","lt_done.txt"; END=time.time()+5.4*3600
def login():
    for k in range(5):
        try: t=requests.post(H+"/oauth2/tokenP",json=dict(grant_type="client_credentials",appkey=K,appsecret=S),timeout=20).json().get("access_token")
        except (requests.RequestException,ValueError): t=None
        if t: return t
        time.sleep(62)
    raise SystemExit("로그인 실패")
T=login(); L=threading.Lock(); st=dict(at=0.,gap=.3,slow=0.,over=0,bad=0)
API={"s":("daily-short-sale","FHPST04830000",lambda c,d:dict(FID_COND_MRKT_DIV_CODE="J",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=str(int(d)-10000),FID_INPUT_DATE_2=d)),
     "c":("daily-credit-balance","FHPST04760000",lambda c,d:dict(FID_COND_MRKT_DIV_CODE="J",FID_COND_SCR_DIV_CODE="20476",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=d)),
     "f":("investor-trade-by-stock-daily","FHPTJ04160001",lambda c,d:dict(FID_COND_MRKT_DIV_CODE="J",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=d,FID_ORG_ADJ_PRC="",FID_ETC_CLS_CODE="")),
     "p":("program-trade-by-stock-daily","FHPPG04650201",lambda c,d:dict(FID_COND_MRKT_DIV_CODE="J",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=d))}
def ask(q):
    kind,c,d=q; path,tr,par=API[kind]
    for k in range(15):
        with L: a=st["at"]=max(time.monotonic(),st["at"]+st["gap"])
        time.sleep(max(0,a-time.monotonic()))
        try: b=requests.get(Q+path,timeout=20,params=par(c,d.replace("-","")),headers={"authorization":"Bearer "+T,"appkey":K,"appsecret":S,"tr_id":tr,"custtype":"P"}).json()
        except (requests.RequestException,ValueError): time.sleep(1+k); continue
        if b.get("msg_cd")=="EGW00201":
            with L:
                t=time.monotonic(); st["over"]+=1
                if t-st["slow"]>1.2: st.update(gap=min(1.1,st["gap"]*1.15),slow=t,at=max(st["at"],t+1.1))
            continue
        if str(b.get("rt_cd"))=="0":
            o=b.get("output2") or b.get("output") or []; return q,(o if isinstance(o,list) else [o])
        time.sleep(2)
    st["bad"]+=1; return q,None
f=lambda x:float(x) if str(x or "").strip() not in("","-") else float("nan")
def rows(q,o):
    kind=q[0]; R=[]
    if kind=="f": D=sorted((x["stck_bsop_date"],f(x.get("frgn_ntby_tr_pbmn"))*1e6,f(x.get("orgn_ntby_tr_pbmn"))*1e6,f(x.get("acml_tr_pbmn"))) for x in o if x.get("stck_bsop_date"))   # 순매수는 백만 원, 거래대금은 원
    elif kind=="s": D=sorted((x["stck_bsop_date"],f(x.get("ssts_tr_pbmn")),f(x.get("acml_tr_pbmn"))) for x in o if x.get("stck_bsop_date"))
    elif kind=="p": D=sorted((x["stck_bsop_date"],f(x.get("whol_smtn_ntby_tr_pbmn")),f(x.get("acml_tr_pbmn"))) for x in o if x.get("stck_bsop_date"))
    else: D=sorted((x.get("deal_date") or "",f(x.get("whol_loan_rmnd_rate")),f(x.get("whol_stln_rmnd_rate"))) for x in o if x.get("deal_date"))
    P={d[0]:n for n,d in enumerate(D)}
    for d in CAND.get(q[1],()):
        k=d.replace("-",""); n=P.get(k)
        if n is None and kind=="c":                   # 신용은 결제일 기준이라 그날 이전 가장 가까운 날
            m=[i for i,x in enumerate(D) if x[0]<=k]; n=m[-1] if m else None
        if n is None or n<5 or d>q[2]: continue
        if kind=="f":
            v=[]
            for w in(5,10,20):
                z=D[max(0,n-w+1):n+1]; A=sum(x[3] for x in z); v+=[sum(x[1] for x in z)/A,sum(x[2] for x in z)/A] if A else [float("nan")]*2
        elif kind=="c": v=[D[n][1],D[n][2],D[n][1]-D[n-5][1]]
        else:
            v=[]
            for w in(5,20):
                z=D[max(0,n-w+1):n+1]; A=sum(x[2] for x in z); v.append(sum(x[1] for x in z)/A if A else float("nan"))
        R.append([kind,q[1],d,*[f"{x:.5f}" for x in v]])
    return R
CAND={}
for c,d in csv.reader(open("lt_cand.csv")): CAND.setdefault(c,[]).append(d)
want=[(k,*x) for x in list(csv.reader(open("lt_want.csv")))[1:] for k in("f","s")]; done=set(open(DONE).read().split()) if os.path.exists(DONE) else set()
todo=[q for q in want if "_".join(q) not in done]; print("할 일",len(todo),flush=True); t0=time.time(); got=0
def push():
    subprocess.run("git add -A && git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -qm '장기 후보 수급' && git pull -q --rebase && git push -q origin HEAD:research",shell=True)
for z in range(0,len(todo),300):
    if time.time()>END: break
    with ThreadPoolExecutor(4) as ex: A=list(ex.map(ask,todo[z:z+300]))
    with open(OUT,"a",newline="") as g: w=csv.writer(g); [w.writerows(rows(q,o)) for q,o in A if o is not None]
    with open(DONE,"a") as g: g.writelines("_".join(q)+"\n" for q,o in A if o is not None)
    got+=len(A)
    if z%900==0: print(got,f"{time.time()-t0:.0f}초 간격 {st['gap']:.2f} 초과 {st['over']} 실패 {st['bad']}",flush=True); push()
push(); left=len(todo)-got; print("끝",got,"남음",left,st,flush=True)
if left>0: subprocess.run("gh workflow run collect6.yml -R $GITHUB_REPOSITORY --ref research",shell=True)
