"""임원 소유 보고 이어 모으기: 묶음마다 저장, 멈춰도 이어서."""
import csv, glob, io, os, subprocess, sys, time, zipfile, requests, threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
KEY=os.environ["DART_API_KEY"]; B="https://opendart.fss.or.kr/api/"; LIMIT=3600; calls=0; loc=threading.local(); t0=time.time(); slow=[]
def git(*a): subprocess.run(["git","-c","user.name=github-actions[bot]","-c","user.email=41898282+github-actions[bot]@users.noreply.github.com",*a],check=True)
def get(c):
    global calls
    if not hasattr(loc,"s"): loc.s=requests.Session()
    for k in range(3):
        calls+=1; a=time.time()
        try: r=loc.s.get(B+"elestock.json",timeout=60,params=dict(crtfc_key=KEY,corp_code=c)).json()
        except (requests.RequestException,ValueError): slow.append(time.time()-a); time.sleep(2); continue
        slow.append(time.time()-a); st=r.get("status")
        if st=="000": return r["list"]
        if st=="013": return []
        print("상태",st,r.get("message"),flush=True)
        if st=="020": os._exit(3)
        time.sleep(3)
    return None
z=zipfile.ZipFile(io.BytesIO(requests.get(B+"corpCode.xml",params=dict(crtfc_key=KEY),timeout=120).content)); M={e.findtext("corp_code").strip():(e.findtext("stock_code") or "").strip() for e in ET.fromstring(z.read(z.namelist()[0])).iter("list")}
rank={c:q for q,c in enumerate(open("codes.txt").read().split())}; C=sorted((c for c,s in M.items() if s in rank),key=lambda c:rank[M[c]]); done=len(glob.glob("ele/*.csv"))*200; os.makedirs("ele",exist_ok=True)
for a in range(done,len(C),200):
    if time.time()-t0>75*60 or calls>LIMIT: break
    part=C[a:a+200]
    with ThreadPoolExecutor(12) as ex: R=list(ex.map(get,part))
    with open(f"ele/{a//200:03d}.csv","w",newline="") as f:
        w=csv.writer(f)
        for c,L in zip(part,R):
            for x in L or []: w.writerow([M[c],x["rcept_dt"],x.get("isu_exctv_rgist_at",""),x.get("isu_exctv_ofcps",""),x.get("isu_main_shrholdr",""),x.get("sp_stock_lmp_cnt",""),x.get("sp_stock_lmp_irds_cnt","")])
    print(a,"/",len(C),"못 받음",sum(x is None for x in R),"평균",round(sum(slow)/len(slow),1),"초 호출",calls,round(time.time()-t0),flush=True); git("add","ele"); git("commit","-qm",f"ele {a}"); git("push","-q")
print("끝",calls)
