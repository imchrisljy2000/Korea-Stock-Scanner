"""검산: 봉인 구간 매매를 ①다른 출처(defeatbeta 일봉)의 시가와 견줌 ②계좌를 새로 짠 단순한 코드로 다시 계산 ③야후로 이은 2026-04 앞뒤를 나눔 ④신호가 정말 전날까지의 자료인지"""
import numpy as np,pandas as pd
z=np.load('fin/ev_2024_2026.npz');cal=z['cal'];eq=z['eq'];spy=z['spy'];t,j,v=z['t'],z['j'],z['v'];b=np.load('vs_idx.npz');tk=b['tick'].astype(str);PX=np.load('vs_px.npz');O,C=PX['Of'].astype(float),PX['C'].astype(float);Oraw=PX['O'];A=PX['amt'];tr=pd.read_csv('fin/tr_2024_2026.csv');yT=cal//10000
w=pd.read_parquet('dat/wpx.parquet',columns=['s','d','o','c']);w['s']=w.s.astype(str);w=w[(w.d>=20231201)&w.s.isin(set(tr.s))].set_index(['s','d']);a=[]
for r in tr.itertuples():
    try:x,y=w.o.loc[(r.s,r.buy)],w.o.loc[(r.s,r.sell)]
    except KeyError:a.append(np.nan);continue
    a.append(y*(1-.0015)/(x*(1+.0015))-1)
tr['alt']=a;g=tr.alt.notna();print('매매',len(tr),'다른 출처에 있는 것',int(g.sum()),'수익 차이 가운데 %.5f'%np.median(np.abs(tr.r-tr.alt)[g]),'1%p 넘게 다른 것',int((np.abs(tr.r-tr.alt)[g]>.01).sum()),'평균 수익 원래 %.4f 다른 출처 %.4f'%(tr.r[g].mean(),tr.alt[g].mean()));print(tr[g&(np.abs(tr.r-tr.alt)>.01)][['s','buy','sell','r','alt']].head(15).to_string(index=False));print('다른 출처에 없는 종목(없어진 회사 등)',tr[~g].s.unique()[:40],'그 평균 수익',round(tr.r[~g].mean(),4))
# ② 새로 짠 계좌
m=A[t,j]>=5e7;q=pd.DataFrame(dict(t=t[m],j=j[m],v=v[m])).sort_values(['t','v'],ascending=[True,False]);R={k:dict(zip(x.j.to_numpy(),range(1,len(x)+1))) for k,x in q.groupby('t')};L={k:x.j.to_numpy()[:40] for k,x in q.groupby('t')};sec=b['sec'];sj={};
for a_,b_ in zip(b['j'],b['sec']):sj[a_]=b_
sj2=dict(zip(j,b['sec'][np.load('fin/idx.npz')['row'][z['te']]]));cash=1.;H={};ban={};E=[];S=spy;first=np.flatnonzero(yT==2024)[0];stop=set();T=len(cal);last={}
for d in range(first+0,T):
    s=d-1
    if s in R or True:
        rk=R.get(s);c0=cash
        for k in list(H):
            o=O[d,k] if np.isfinite(O[d,k]) else last[k]
            why=2 if k in stop else 3 if rk is not None and rk.get(k,9999)>100 else 0
            if why:cash+=H[k][0]*o*(1-.0015);del H[k];stop.discard(k);(ban.__setitem__(k,d+20) if why==2 else None)
        if rk is not None and yT[s]>=2024 and len(H)<10:
            val=cash+sum(H[k][0]*(O[d,k] if np.isfinite(O[d,k]) else last[k]) for k in H)
            for k in L[s]:
                if len(H)>=10:break
                if k in H or ban.get(k,-1)>d or not np.isfinite(O[d,k]) or sum(sj2[x]==sj2[k] for x in H)>=3:continue
                use=min(val/10,cash/1.0015)
                if use>val/10*.2:H[k]=(use/O[d,k],O[d,k]);cash-=use*1.0015;last[k]=O[d,k]
        cash-=abs(cash-c0)*.0005
    cash*=S[d]/S[d-1];V=cash
    for k,(n,p) in H.items():
        if np.isfinite(C[d,k]):last[k]=C[d,k]
        V+=n*last[k]
        if last[k]/p-1<=-.15:stop.add(k)
    E.append(V)
E=np.array(E);n=len(E);print('다시 계산한 계좌 연수익 %.2f%% / 원래 %.2f%% / SPY %.2f%%'%((E[-1]**(252/n)-1)*100,((eq[-1]/eq[first-1])**(252/n)-1)*100,((S[-1]/S[first-1])**(252/n)-1)*100))
# ③ 이음매 앞뒤
for a0,b0,nm in((20240101,20260331,'분봉 자료 구간(없어진 회사까지 있음)'),(20260401,20261231,'야후로 이은 구간(지금 남은 회사만)')):
    k=np.flatnonzero((cal>=a0)&(cal<=b0));print(nm,'규칙 %+.1f%% SPY %+.1f%%'%((eq[k[-1]]/eq[k[0]-1]-1)*100,(S[k[-1]]/S[k[0]-1]-1)*100))
r=pd.DataFrame(dict(m=cal[first:]//100,r=eq[first:]/eq[first-1:-1]-1,s=S[first:]/S[first-1:-1]-1)).groupby('m').agg(lambda x:(np.prod(1+x)-1)*100);print('달',len(r),'SPY 이긴 달',int((r.r>r.s).sum()),'플러스 달',int((r.r>0).sum()));print(r.round(1).T.to_string())
print('상위 5매매 뺀 평균',round(tr.r.sort_values()[:-5].mean()*100,2),'상위 2% 뺀 평균',round(tr.r.sort_values()[:int(len(tr)*.98)].mean()*100,2),'이유별',tr.groupby('why').r.agg(['count','mean']).round(4).to_dict());print(tr.sort_values('r').tail(8)[['s','buy','sell','r']].to_string(index=False));print(tr.sort_values('r').head(6)[['s','buy','sell','r']].to_string(index=False))
