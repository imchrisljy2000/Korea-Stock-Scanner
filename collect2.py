"""재무·임원 소유·대량보유 과거 자료(연구용, 조회만)."""
import csv, gzip, io, os, re, sys, time, threading, zipfile, requests, subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
KEY=os.environ["DART_API_KEY"]; LIMIT=9500; calls=0; lk=threading.Lock(); loc=threading.local(); stop=False; B="https://opendart.fss.or.kr/api/"
def get(ep,**q):
    global calls,stop
    if not hasattr(loc,"s"): loc.s=requests.Session()
    for k in range(4):
        with lk:
            calls+=1
            if calls>LIMIT: stop=True
        if stop: return None
        try: r=loc.s.get(B+ep,timeout=40,params=dict(crtfc_key=KEY,**q)).json()
        except (requests.RequestException,ValueError): time.sleep(3*(k+1)); continue
        st=r.get("status")
        if st=="000": return r["list"]
        if st=="013": return []
        print("상태",st,r.get("message"),flush=True)
        if st=="020": stop=True; return None
        time.sleep(3)
    return None
def save(name,head,rows):
    with gzip.open(name,"wt",encoding="utf-8",newline="") as f: w=csv.writer(f); w.writerow(head); w.writerows(rows)
    subprocess.run(["git","add",name],check=True); subprocess.run(["git","-c","user.name=github-actions[bot]","-c","user.email=41898282+github-actions[bot]@users.noreply.github.com","commit","-qm",name],check=True); subprocess.run(["git","push","-q"],check=True); print(name,len(rows),"호출",calls,flush=True)
x=requests.get(B+"corpCode.xml",params=dict(crtfc_key=KEY),timeout=120); z=zipfile.ZipFile(io.BytesIO(x.content)); t=ET.fromstring(z.read(z.namelist()[0]))
M={e.findtext("corp_code").strip():e.findtext("stock_code").strip() for e in t.iter("list") if (e.findtext("stock_code") or "").strip()}
want=set(open("codes.txt").read().split()); C=sorted(c for c,s in M.items() if s in want); print("회사",len(M),"대상",len(C),flush=True)
t0=time.time(); rows=[]; J=[(y,r,C[i:i+100]) for y in range(2016,2027) for r in("11013","11012","11014","11011") if not(y==2026 and r=="11011") for i in range(0,len(C),100)]
def fin(a):
    y,r,c=a; return [[x["stock_code"],y,r,x["rcept_no"],x["fs_div"],x["sj_div"],x["account_nm"],x.get("thstrm_amount",""),x.get("thstrm_add_amount",""),x.get("frmtrm_amount",""),x.get("frmtrm_add_amount","")] for x in get("fnlttMultiAcnt.json",corp_code=",".join(c),bsns_year=y,reprt_code=r) or []]
with ThreadPoolExecutor(8) as ex:
    for q in ex.map(fin,J): rows+=q
save("fin.csv.gz",["c","y","r","no","fs","sj","acc","cur","cum","prev","prevcum"],rows); print(round(time.time()-t0),"초",flush=True)
def ele(c): return [[M[c],x["rcept_dt"],x["rcept_no"],x.get("isu_exctv_rgist_at",""),x.get("isu_exctv_ofcps",""),x.get("isu_main_shrholdr",""),x.get("sp_stock_lmp_cnt",""),x.get("sp_stock_lmp_irds_cnt",""),x.get("sp_stock_lmp_rate",""),x.get("sp_stock_lmp_irds_rate","")] for x in get("elestock.json",corp_code=c) or []]
rows=[]
with ThreadPoolExecutor(8) as ex:
    for q in ex.map(ele,C): rows+=q
save("ele.csv.gz",["c","d","no","reg","pos","main","cnt","dcnt","rate","drate"],rows); print(round(time.time()-t0),"초",flush=True)
def maj(c): return [[M[c],x["rcept_dt"],x["rcept_no"],x.get("report_tp",""),x.get("repror",""),x.get("stkqy",""),x.get("stkqy_irds",""),x.get("stkrt",""),x.get("stkrt_irds",""),re.sub(r"\s+"," ",x.get("report_resn","") or "")[:80]] for x in get("majorstock.json",corp_code=c) or []]
rows=[]
with ThreadPoolExecutor(8) as ex:
    for q in ex.map(maj,C): rows+=q
save("maj.csv.gz",["c","d","no","tp","who","cnt","dcnt","rate","drate","why"],rows); print(round(time.time()-t0),"초","중단" if stop else "완료",flush=True)
