"""공시 원문 견본: 세부 화면에 쓸 표 모양을 보려고 몇 건만 받음."""
import io, os, subprocess, time, zipfile, requests
KEY=os.environ["DART_API_KEY"]; os.makedirs("docs",exist_ok=True); t0=time.time(); bad=0
for n in open("docids.txt").read().split():
    try: r=requests.get("https://opendart.fss.or.kr/api/document.xml",params=dict(crtfc_key=KEY,rcept_no=n),timeout=40)
    except requests.RequestException as e: print(n,type(e).__name__); bad+=1; continue
    try: z=zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile: print(n,r.text[:200]); bad+=1; continue
    print(n,[(i.filename,i.file_size) for i in z.infolist()],flush=True)
    for i in z.infolist()[:1]: open(f"docs/{n}.xml","wb").write(z.read(i)[:400000])
print("끝",round(time.time()-t0),"초 못 받음",bad)
g=lambda *a: subprocess.run(["git","-c","user.name=github-actions[bot]","-c","user.email=41898282+github-actions[bot]@users.noreply.github.com",*a],check=True)
g("add","docs"); g("commit","-qm","공시 원문 견본"); g("push","-q")
