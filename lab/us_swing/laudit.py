"""장기 봉인 결과 검산: 갈래 1을 단순한 코드로 다시 계산, 규칙별 구간 성적"""
import numpy as np,pandas as pd
z=np.load('fin/lev_2024_2026.npz');cal=z['cal'];E=z['E'];S=z['spy'];t,j,v,te=z['t'],z['j'],z['v'],z['te'];b=np.load('vs_idx.npz');PX=np.load('vs_px.npz');O,C=PX['Of'].astype(float),PX['C'].astype(float);A=PX['amt'];row=np.load('fin/idx.npz')['row'][te];M=np.load('vs_mc.npz')['dy'];T=len(cal);yT=cal//10000
Dv=np.full((T,C.shape[1]),np.nan,np.float32);Dv[t,j]=M[row];Dv=np.array(pd.DataFrame(Dv).ffill(limit=60).fillna(0));m=A[t,j]>=5e7;q=pd.DataFrame(dict(t=t[m],j=j[m],v=v[m])).sort_values(['t','v'],ascending=[True,False]);R={k:dict(zip(x.j.to_numpy(),range(1,len(x)+1))) for k,x in q.groupby('t')};L={k:x.j.to_numpy()[:30] for k,x in q.groupby('t')};sj=dict(zip(j,b['sec'][row]));f=np.flatnonzero(yT==2024)[0]
def one(off):
    cash=1.;H={};last={};stop=set();out=[]
    for d in range(f,T):
        s=d-1
        for k in list(H):
            n,e,p=H[k];a=d-e;o=O[d,k] if np.isfinite(O[d,k]) else last[k];r=R.get(s,{}).get(k,9999)
            if k in stop or a>=126 or (not np.isfinite(C[s,k]) and a>5 and not np.isfinite(O[d,k])) or ((s-off)%20==0 and s in R and a>=20 and r>100):cash+=n*o*.9985;del H[k];stop.discard(k)
        if s in R and len(H)<15:
            val=cash+sum(H[k][0]*(O[d,k] if np.isfinite(O[d,k]) else last[k]) for k in H)
            for k in L[s]:
                if len(H)>=15:break
                if k in H or not np.isfinite(O[d,k]) or sum(sj[x]==sj[k] for x in H)>=4:continue
                a=min(cash/(15-len(H)),cash/1.0015) if len(H)<14 else cash/1.0015;a=min(a,val/15*2)
                if a>val/15*.1:H[k]=(a/O[d,k],d,O[d,k]);cash-=a*1.0015;last[k]=O[d,k]
        V=0
        for k,(n,e,p) in H.items():
            if np.isfinite(C[d,k]):last[k]=C[d,k]
            cash+=n*last[k]*Dv[d,k]/252;V+=n*last[k]
            if last[k]/p-1<=-.25:stop.add(k)
        out.append(V+cash)
    return np.array(out)
n=T-f
for w,off in((0,0),(2,8),(4,16)):e=one(off);print('갈래',w+1,'다시 계산 %.2f%%'%((e[-1]**(252/n)-1)*100),'원래 %.2f%%'%(((E[w][-1]/E[w][f-1])**(252/n)-1)*100))
eq=np.mean([e/e[f-1] for e in E],0);r=pd.DataFrame(dict(m=cal[f:]//100,r=eq[f:]/eq[f-1:-1]-1,s=S[f:]/S[f-1:-1]-1)).groupby('m').agg(lambda x:(np.prod(1+x)-1)*100);r['차']=r.r-r.s;print('SPY 이긴 달',int((r['차']>0).sum()),'/',len(r));print(r.sort_values('차').head(6).round(1).T.to_string());print(r.sort_values('차').tail(4).round(1).T.to_string())
