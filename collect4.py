"""과거 외국인·기관 순매수 비율 모으기(연구용, 조회만). 원래 값은 저장하지 않고, 후보였던 날의 '순매수 ÷ 거래대금' 비율만 남깁니다.
중간에 끊겨도 다시 실행하면 이어서 합니다."""
import csv, os, subprocess, threading, time, requests
from concurrent.futures import ThreadPoolExecutor
H="https://openapi.koreainvestment.com:9443"; K,S=os.environ["KIS_APP_KEY"],os.environ["KIS_APP_SECRET"]; U=H+"/uapi/domestic-stock/v1/quotations/investor-trade-by-stock-daily"
OUT,DONE="flow.csv","flow_done.txt"; END=time.time()+5.3*3600; N=(1,3,5,10)
def login():
    for k in range(5):
        try: t=requests.post(H+"/oauth2/tokenP",json=dict(grant_type="client_credentials",appkey=K,appsecret=S),timeout=20).json().get("access_token")
        except (requests.RequestException,ValueError): t=None
        if t: return t
        time.sleep(62)
    raise SystemExit("로그인 실패")
T=login(); L=threading.Lock(); st=dict(at=0.,gap=.35,slow=0.,over=0,bad=0)
def ask(q):
    c,d=q
    for k in range(15):
        with L: a=st["at"]=max(time.monotonic(),st["at"]+st["gap"])
        time.sleep(max(0,a-time.monotonic()))
        try: b=requests.get(U,timeout=20,params=dict(FID_COND_MRKT_DIV_CODE="J",FID_INPUT_ISCD=c,FID_INPUT_DATE_1=d.replace("-",""),FID_ORG_ADJ_PRC="",FID_ETC_CLS_CODE=""),headers={"authorization":"Bearer "+T,"appkey":K,"appsecret":S,"tr_id":"FHPTJ04160001","custtype":"P"}).json()
        except (requests.RequestException,ValueError): time.sleep(1+k); continue
        if b.get("msg_cd")=="EGW00201":
            with L:
                t=time.monotonic(); st["over"]+=1
                if t-st["slow"]>1.2: st.update(gap=min(1.1,st["gap"]*1.15),slow=t,at=max(st["at"],t+1.1))
            continue
        if str(b.get("rt_cd"))=="0": return q,b.get("output2") or []
        time.sleep(2)
    st["bad"]+=1; return q,None
f=lambda x:float(x) if str(x or "").strip() else 0.
def rows(q,o):
    D=sorted((x["stck_bsop_date"],f(x["frgn_ntby_tr_pbmn"])*1e6,f(x["orgn_ntby_tr_pbmn"])*1e6,f(x["acml_tr_pbmn"])) for x in o if x.get("stck_bsop_date")); P={d[0]:n for n,d in enumerate(D)}; R=[]
    for d in CAND.get(q[0],()):
        n=P.get(d.replace("-",""))
        if n is None or n<10 or d>q[1]: continue
        v=[]
        for e in(n,n-1):                       # 그날까지, 전날까지
            for w in N: z=D[max(0,e-w+1):e+1]; A=sum(x[3] for x in z); v+=[f"{sum(x[1] for x in z)/A:.4f}",f"{sum(x[2] for x in z)/A:.4f}"] if A else ["",""]
        R.append([q[0],d,*v])
    return R
CAND={}
for c,d in csv.reader(open("flow_cand.csv")): CAND.setdefault(c,[]).append(d)
want=[tuple(x) for x in csv.reader(open("flow_want.csv"))][1:]; done=set(open(DONE).read().split()) if os.path.exists(DONE) else set()
todo=[q for q in want if f"{q[0]}_{q[1]}" not in done]; print("할 일",len(todo),flush=True); t0=time.time(); got=0
def push():
    subprocess.run("git add -A && git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -qm '수급 비율' && git pull -q --rebase && git push -q origin HEAD:research",shell=True)
for z in range(0,len(todo),200):
    if time.time()>END: break
    with ThreadPoolExecutor(8) as ex: A=list(ex.map(ask,todo[z:z+200]))
    with open(OUT,"a",newline="") as g: w=csv.writer(g); [w.writerows(rows(q,o)) for q,o in A if o is not None]
    with open(DONE,"a") as g: g.writelines(f"{q[0]}_{q[1]}\n" for q,o in A if o is not None)
    got+=len(A)
    if z%2000==0: print(got,f"{time.time()-t0:.0f}초 간격 {st['gap']:.2f} 초과 {st['over']} 실패 {st['bad']}",flush=True); push()
push(); print("끝",got,st,flush=True)
