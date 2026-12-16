"""과거 공시 제목 모으기(연구용, 조회만). 하루 한도를 넘지 않도록 호출 수를 제한."""
import csv, gzip, os, re, sys, time, requests
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor
KEY=os.environ["DART_API_KEY"]; LIMIT=11000; calls=0; S=requests.Session()
def get(a,b,ty,page):
    global calls
    for k in range(5):
        calls+=1
        if calls>LIMIT: sys.exit("호출 한도 도달")
        try:
            r=S.get("https://opendart.fss.or.kr/api/list.json",timeout=30,params=dict(crtfc_key=KEY,bgn_de=a,end_de=b,pblntf_ty=ty,page_no=page,page_count=100)).json()
        except (requests.RequestException,ValueError): time.sleep(5*(k+1)); continue
        if r.get("status")=="000": return r
        if r.get("status")=="013": return dict(list=[],total_page=0,total_count=0)
        print("상태",r.get("status"),r.get("message"),flush=True)
        if r.get("status")=="020": sys.exit("사용 한도 초과")
        time.sleep(5)
    sys.exit(f"실패 {a} {ty} {page}")
def months():
    y,m=2018,1
    while (y,m)<=(2026,12):
        n=date(y+m//12,m%12+1,1); yield f"{y}{m:02d}01",(n-timedelta(1)).strftime("%Y%m%d"); y,m=n.year,n.month
tot=0
with gzip.open("dart.csv.gz","wt",encoding="utf-8",newline="") as f, ThreadPoolExecutor(3) as ex:
    w=csv.writer(f)
    for a,b in months():
        line=[a[:6]]
        for ty in "BI":
            r=get(a,b,ty,1); n=int(r["total_page"]); rows=list(r["list"])
            for q in ex.map(lambda p:(time.sleep(.3),get(a,b,ty,p))[1],range(2,n+1)): rows+=q["list"]
            line+=[ty,r["total_count"],len(rows)]
            for x in rows:
                if x["stock_code"].strip(): w.writerow([x["rcept_dt"],x["stock_code"].strip(),ty,x["corp_cls"],re.sub(r"\s+"," ",x["report_nm"]).strip(),x["rcept_no"]]); tot+=1
        print(*line,"호출",calls,flush=True)
print("저장",tot)
