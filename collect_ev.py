"""패시브 ETF와 지수의 일봉 이력(연구용, 조회만)."""
import json, subprocess, time, requests
T={"069500":"KODEX 200","229200":"KODEX 코스닥150","102110":"TIGER 200","114260":"KODEX 국고채3년","148070":"KOSEF 국고채10년","153130":"KODEX 단기채권","360750":"TIGER 미국S&P500","133690":"TIGER 미국나스닥100","132030":"KODEX 골드선물(H)","^KS11":"코스피","^KQ11":"코스닥"}
OUT={}
for c,n in T.items():
    y=c if c.startswith("^") else c+".KS"
    for k in range(3):
        try:
            x=requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{y}",params=dict(period1=1356998400,period2=int(time.time()),interval="1d",events="div,split"),headers={"User-Agent":"Mozilla/5.0"},timeout=30).json()["chart"]["result"][0]
            q=x["indicators"]; ad=(q.get("adjclose") or [{}])[0].get("adjclose") or q["quote"][0]["close"]
            OUT[c]=dict(n=n,t=x["timestamp"],c=q["quote"][0]["close"],a=ad,v=q["quote"][0]["volume"]); print(c,n,len(x["timestamp"]),time.strftime("%Y-%m-%d",time.gmtime(x["timestamp"][0])),flush=True); break
        except Exception as e: print(c,"실패",type(e).__name__); time.sleep(3)
json.dump(OUT,open("etf.json","w"))
subprocess.run("git add -A && git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -qm 'ETF 이력' && git pull -q --rebase origin research && git push -q origin HEAD:research",shell=True)
