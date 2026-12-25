"""3단계: 회사×날짜 표 만들기. ETF·우선주·신주인수권 등은 빼고, 분할을 반영. python3 v3c.py [seal]"""
import pandas as pd,numpy as np,sys,time,os,re,gc,warnings;warnings.filterwarnings('ignore')
seal='seal' in sys.argv;OUT='v3s' if seal else 'v3';t0=time.time();say=lambda *a:print(*a,round(time.time()-t0),flush=True)
E=pd.read_parquet(f'{OUT}/ent1.parquet');z=np.load(f'{OUT}/base.npz',allow_pickle=True);cal=z['cal'];T=len(cal);d=pd.read_parquet(f'{OUT}/long.parquet',columns=['t','ent','o','cl','hi','lo','vol','amt']);root=E.root.to_numpy();d['r']=root[d.ent.to_numpy()]
prof=pd.read_parquet('dat/wprof.parquet').drop_duplicates('s').set_index('s');sec=prof.sector.reindex(E.w).fillna('').to_numpy();E['sec']=sec
etf=set(pd.read_csv('ref/fdb2/etfs.bz2',usecols=['symbol'],low_memory=False).symbol.astype(str))
# 기호 모양으로 거르기
suf=E.s.str.extract(r'\.([A-Z]+)$')[0].fillna('');bad=suf.str.startswith(('PR','W','U','RT','R','V'))&(suf!='')&~((suf=='V')&(E.n>120));five=E.s.str.fullmatch(r'[A-Z]{4}[WRUPONM]')&(E.wj<0);E['drop']=(bad&(E.wj<0))|five
E['etf']=E.s.isin(etf);G=E.sort_values('b').groupby('root').agg(a=('a','min'),b=('b','max'),n=('n','sum'),sec=('sec','max'),wj=('wj','max'),w=('w','max'),drop=('drop','all'),s=('s','last'),etf=('etf','any'))
dr=np.zeros(len(E),bool);dr[G.index[G['drop']]]=True;d=d[~dr[d.r.to_numpy()]]
r_,t_,a_=d.r.to_numpy(np.int32),d.t.to_numpy(np.int32),d.amt.to_numpy(np.float32);o=np.lexsort((a_,t_,r_));u=np.r_[(r_[o][1:]!=r_[o][:-1])|(t_[o][1:]!=t_[o][:-1]),True];d=d.iloc[o[u]].reset_index(drop=True);del r_,t_,a_,o,u;say('정렬',len(d))
r_=d.r.to_numpy();n=len(d);cs=np.r_[0,np.cumsum(d.amt.to_numpy(np.float64))];st=np.flatnonzero(np.r_[True,r_[1:]!=r_[:-1]]);s0=np.repeat(st,np.diff(np.r_[st,n]));i=np.arange(n);lo=np.maximum(s0,i-19);am=(cs[i+1]-cs[lo])/(i+1-lo);q=(am>=5e6)&(d.cl.to_numpy()>=5)&(i-s0>=15);cnt=np.bincount(r_[q],minlength=len(E));keep=np.flatnonzero(cnt>=60);kk=np.zeros(len(E),bool);kk[keep]=True;d=d[kk[r_]];say('거래 조건을 넘은 회사',len(keep))
del r_,am,q,cs,i,lo,s0;gc.collect()
cols=np.array(sorted(keep));cj=np.full(len(E),-1);cj[cols]=np.arange(len(cols));G=G.loc[cols];r=cj[d.r.to_numpy()].astype(np.int32);t=d.t.to_numpy(np.int32);A={k:d[c].to_numpy(np.float32) for k,c in(('O','o'),('H','hi'),('L','lo'),('C','cl'),('V','vol'),('A','amt'))};del d;gc.collect();n=len(r);N=len(cols);st=np.r_[np.flatnonzero(np.r_[True,r[1:]!=r[:-1]]),n]
sp=pd.read_parquet(f'{OUT}/split.parquet');sp['r']=cj[root[sp.ent]];sp=sp[sp.r>=0].sort_values(['r','t']);K=np.ones(n,np.float32);m=0;last=None
for c,tt,f in zip(sp.r,sp.t,sp.f):
    if last and last[0]==c and abs(last[1]-tt)<=3:continue
    last=(c,tt);a,b=st[c],st[c+1];K[a:a+np.searchsorted(t[a:b],tt)]*=f;m+=1
say('반영한 분할',m);A['RAW']=A['C'].copy();A['K']=K
for k in 'OHLC':A[k]=A[k]/K
A['V']=A['V']*K
# ETF 비슷한 것 거르기: 대표 ETF 하나와의 상관이 아주 높거나, 거의 움직이지 않는 것
ref='SPY QQQ IWM DIA MDY XLK XLF XLE XLV XLI XLY XLP XLU XLB SMH XBI IBB KRE XHB XRT OIH GDX GDXJ ITB IYR XME EEM EFA EWJ EWZ FXI EWG EWU EWY EWT EWA EWC EWW EPI INDA RSX TUR ILF VWO VGK TLT IEF LQD HYG JNK AGG TIP GLD SLV USO UNG UUP FXE FXY VXX UVXY DBA DBC DBO EMB PFF MUB AMLP TAN URA LIT KWEB ARKK BITO UCO BOIL SOXL TQQQ TNA FAS ERX NUGT LABU YINN'.split()
D=pd.read_parquet(f'{OUT}/long.parquet',columns=['t','ent','cl']);X=[]
for s in ref:
    e=E.index[(E.s==s)];g=D[D.ent.isin(e)].drop_duplicates('t');v=np.full(T,np.nan);v[g.t]=g.cl;x=np.full(T,np.nan);x[1:]=v[1:]/v[:-1]-1;x[np.abs(x)>.45]=np.nan;X.append(x)
X=np.stack(X,1).astype(np.float64);del D;gc.collect();fX=np.isfinite(X);X0=np.nan_to_num(X);mc=np.zeros(N);who=np.zeros(N,int);mad=np.zeros(N)
for c in range(N):
    a,b=st[c],st[c+1];y=np.clip(A['C'][a+1:b].astype(np.float64)/A['C'][a:b-1]-1,-.4,.4);tt=t[a+1:b];g=(tt-t[a:b-1])==1;y=y[g];tt=tt[g];mad[c]=np.median(np.abs(y)) if len(y) else 0
    if len(y)<40:continue
    if len(y)>1500:q=slice(len(y)-1500,None);y=y[q];tt=tt[q]
    f=fX[tt].astype(np.float64);x=X0[tt];m=f.sum(0);ok=m>=max(40,len(y)*.5);sy=f.T@y;sx=x.sum(0);a1=m*(x.T@y)-sy*sx;b1=np.sqrt(np.maximum((m*(f.T@(y*y))-sy**2)*(m*(x*x).sum(0)-sx**2),1e-20));q=np.where(ok,np.abs(a1/b1),0);mc[c]=q.max();who[c]=q.argmax()
G['corr'],G['like'],G['mad']=mc,np.array(ref)[who],mad;G['stock']=((G.sec!='')|((mc<.9)&~(G.etf.to_numpy()&(mc>.75))))&~((G.mad<.0035)&(G.sec==''))&~((G.sec=='')&G.etf.to_numpy()&(mc>.6)&(G.mad<.0125))
say('ETF 비슷해 뺀 것',int((~G.stock).sum()),'남은 회사',int(G.stock.sum()));print('뺀 것 예',G[~G.stock].sort_values('n',ascending=False).s.head(60).tolist());print('남긴 것 중 ETF 명단에 있는 것',G[G.stock&G.etf&(G.sec=='')][['s','corr','like','mad','n']].sort_values('n',ascending=False).head(50).to_string())
nj=np.full(N,-1);nj[np.flatnonzero(G.stock)]=np.arange(int(G.stock.sum()));w=nj[r]>=0;j=nj[r][w];t=t[w];M=int(G.stock.sum());G=G[G.stock].copy();G['j']=np.arange(M);G.to_parquet(f'{OUT}/names.parquet')
for k in list(A):
    o=np.full((T,M),np.nan,np.float32);o[t,j]=A.pop(k)[w];np.save(f'{OUT}/{k}.npy',o);del o;gc.collect()
say('저장',M)
