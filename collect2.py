"""정기보고서의 '사업의 내용' 견본."""
import io, os, re, subprocess, time, zipfile, requests
from datetime import date, timedelta
KEY=os.environ["DART_API_KEY"]; B="https://opendart.fss.or.kr/api/"; t0=time.time(); os.makedirs("biz",exist_ok=True); last={}
end=date.today(); 
for k in range(3):
    b=end-timedelta(88)
    for cls in "YK":
        page=tot=1
        while page<=tot:
            r=requests.get(B+"list.json",timeout=30,params=dict(crtfc_key=KEY,bgn_de=b.strftime("%Y%m%d"),end_de=end.strftime("%Y%m%d"),corp_cls=cls,pblntf_ty="A",page_no=page,page_count=100)).json()
            if r.get("status")!="000": print(cls,k,r.get("status")); break
            tot=int(r["total_page"])
            for x in r["list"]:
                if re.search("분기보고서|반기보고서|사업보고서",x["report_nm"]) and x["stock_code"].strip(): 
                    o=last.get(x["stock_code"])
                    if not o or x["rcept_no"]>o[0]: last[x["stock_code"]]=(x["rcept_no"],x["report_nm"].strip())
            page+=1
    end=b-timedelta(1); print(k,len(last),flush=True)
open("reports.csv","w").write("\n".join(f"{c},{a},{n}" for c,(a,n) in sorted(last.items())))
for c in open("want.txt").read().split():
    if c not in last: print("없음",c); continue
    a=time.time(); r=requests.get(B+"document.xml",params=dict(crtfc_key=KEY,rcept_no=last[c][0]),timeout=90)
    try: z=zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile: print(c,r.text[:150]); continue
    i=max(z.infolist(),key=lambda i:i.file_size); t=z.read(i)
    for e in("utf-8","cp949"):
        try: t=t.decode(e); break
        except UnicodeDecodeError: pass
    if isinstance(t,bytes): t=t.decode("utf-8","replace")
    m=re.search(r"<TITLE[^>]*>[^<]*사업의\s*내용[^<]*</TITLE>",t); s=t[m.start():m.start()+150000] if m else t[:3000]
    open(f"biz/{c}.xml","w").write(s); print(c,last[c][1],len(r.content),len(t),bool(m),round(time.time()-a,1),flush=True)
print("끝",round(time.time()-t0))
g=lambda *a: subprocess.run(["git","-c","user.name=github-actions[bot]","-c","user.email=41898282+github-actions[bot]@users.noreply.github.com",*a],check=True)
g("add","biz","reports.csv"); g("commit","-qm","사업의 내용 견본"); g("push","-q")
