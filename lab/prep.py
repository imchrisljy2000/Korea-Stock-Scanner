"""딥러닝 학습 자료 만들기(연구용): 공개된 일별 시세(2013~)와 공시 목록만으로 변수와 목표값을 만듭니다."""
import gc, io, json, time, warnings
from datetime import date
import numpy as np, pandas as pd, requests
warnings.filterwarnings('ignore'); t0=time.time()
URL="https://raw.githubusercontent.com/Horororong/quant-marcap-runner/main/data/krx_equities/yearly/marcap-{}.parquet"
cols=['Date','Code','Name','Market','Dept','Open','High','Low','Close','Volume','Amount','Changes','Marcap','Stocks']
def year(y):
    for k in range(5):
        try:
            r=requests.get(URL.format(y),timeout=120); r.raise_for_status(); return pd.read_parquet(io.BytesIO(r.content),columns=cols)
        except Exception as e: print(y,str(e)[:80]); time.sleep(5)
    raise SystemExit(f"{y}년 시세를 받지 못했습니다")
raw=pd.concat([year(y) for y in range(2013,date.today().year+1)]); raw=raw[raw.Market.isin(['KOSPI','KOSDAQ','KOSDAQ GLOBAL'])].drop_duplicates(['Date','Code'])
cd=pd.Categorical(raw.Code); dts=np.sort(raw.Date.unique()); i=np.searchsorted(dts,raw.Date.values); j=cd.codes; S=(len(dts),len(cd.categories)); idx=pd.Index(pd.to_datetime(dts).strftime('%Y-%m-%d')); C=pd.Index(cd.categories)
def P(x):
    z=np.full(S,np.nan); z[i,j]=x; return pd.DataFrame(z,idx,C)
p={k:P(raw[k].astype(float).values) for k in ['Open','High','Low','Close','Volume','Amount','Changes','Marcap']}
print(S, 'neg changes share by yr', (p['Changes']<0).groupby(idx.str[:4]).sum().sum(axis=1).to_dict())
del raw
halt=(p['Volume'].fillna(0)<=0)|(p['Open'].fillna(0)<=0)
base=p['Close']-p['Changes']; prev=p['Close'].ffill().shift(); fac=(base/prev).where(prev>0); mv=(fac-1).abs()>.002
gapday=mv.sum(axis=1)>.3*fac.notna().sum(axis=1); print('gap days',list(idx[gapday])[:20], int(gapday.sum()))
fac=fac.where(mv&((fac-1).abs()<20),1.).fillna(1.); fac[gapday]=1.
adj=fac.shift(-1).fillna(1.)[::-1].cumprod()[::-1]
px={k:(p[k]*adj).mask(halt) for k in ['Open','High','Low','Close']}; px['Volume']=(p['Volume']/adj).mask(halt); px['Amount']=p['Amount'].mask(halt)
d=pd.to_datetime(idx); ng=pd.Series(np.r_[np.diff(d.values).astype('timedelta64[D]').astype(int),1],idx)
import gc
px={k:v.astype('float32') for k,v in px.items()}; del p,halt,base,prev,fac,mv,adj; gc.collect()
X=px; dates=np.array(idx); codes=[str(c) for c in C]; cj={c:q for q,c in enumerate(codes)}
A=lambda k: np.asarray(X[k],dtype=np.float32)
O,H,L,C,V,AM=(A(k) for k in ('Open','High','Low','Close','Volume','Amount')); nd,nc=C.shape
dn=np.array([d.replace('-','') for d in dates])
def sh(a,k):  # 과거로 k칸 밀기 (k>0: k일 전 값)
    o=np.full_like(a,np.nan); 
    if k>0: o[k:]=a[:-k]
    else: o[:k]=a[-k:]
    return o
def rm(a,w): return pd.DataFrame(a).rolling(w,min_periods=int(w*.8)).mean().values.astype(np.float32)
pc=sh(C,1); r1=C/pc-1
F={}
for k in (1,3,5,10,20,60,120): F[f'ret{k}']=C/sh(C,k)-1
for w in (5,20,60,120): F[f'ma{w}']=C/rm(C,w)-1
F['hi250']=C/pd.DataFrame(C).rolling(250,min_periods=200).max().values-1
F['lo60']=C/pd.DataFrame(C).rolling(60,min_periods=50).min().values-1
tr=np.fmax(H-L,np.fmax(abs(H-pc),abs(L-pc)))/C; a14=rm(tr,14); a60=rm(tr,60); F['atr14']=a14; F['atrsq']=a14/a60
sd20=pd.DataFrame(r1).rolling(20,min_periods=16).std().values; sd120=pd.DataFrame(r1).rolling(120,min_periods=90).std().values; F['volsq']=sd20/sd120
v60=sh(rm(V,60),1); F['vr1']=V/v60; F['vr5']=rm(V,5)/v60; F['vr20']=rm(V,20)/v60
am20=sh(rm(AM,20),1); F['lam']=np.log10(np.maximum(am20,1)); F['amtr']=rm(AM,5)/am20
F['clpos']=(C-L)/np.maximum(H-L,1e-6); F['upsh']=(H-np.fmax(O,C))/C; F['body']=(C-O)/O
F['maxr20']=pd.DataFrame(r1).rolling(20,min_periods=16).max().values   # 최근 20일 중 가장 크게 오른 날
F['nup10_60']=pd.DataFrame((r1>=.1).astype(np.float32)).rolling(60,min_periods=40).sum().values  # 최근 60일 10%↑ 횟수
F['lpx']=np.log10(np.maximum(C,1))
mk=np.nanmedian(r1,1); F['mk1']=np.repeat(mk[:,None],nc,1); mk20=pd.Series(mk).rolling(20).sum().values; F['mk20']=np.repeat(mk20[:,None],nc,1)
br=np.nanmean((C>rm(C,20)),1); F['breadth']=np.repeat(br[:,None],nc,1)
F['hot_mk']=np.repeat(np.nansum(r1>=.15,1)[:,None],nc,1).astype(np.float32)   # 그날 시장 전체 급등 종목 수
# 테마(지금 기준 구성: 과거로 보면 약간 유리할 수 있음)
D=json.load(open('data.json')); TH=[(n,[cj[c] for c in cs if c in cj]) for n,cs in D['themes']]; TH=[t for t in TH if len(t[1])>=3]
r5=F['ret5']; thr1=np.stack([np.nanmean(r1[:,cs],1) for _,cs in TH],1); thr5=np.stack([np.nanmean(r5[:,cs],1) for _,cs in TH],1)
thhot=np.stack([np.nansum(r1[:,cs]>=.1,1)/len(cs) for _,cs in TH],1)
best1=np.full((nd,nc),np.nan,np.float32); best5=best1.copy(); bhot=best1.copy(); nth=np.zeros(nc,np.float32)
for q,(_,cs) in enumerate(TH):
    for c in cs:
        best1[:,c]=np.fmax(best1[:,c],thr1[:,q]); best5[:,c]=np.fmax(best5[:,c],thr5[:,q]); bhot[:,c]=np.fmax(bhot[:,c],thhot[:,q]); nth[c]+=1
F['th1']=best1; F['th5']=best5; F['thhot']=bhot; F['thlag']=best5-r5; F['nth']=np.repeat(nth[None,:],nd,0)
# 공시(전날까지 나온 것만)
Fd=pd.read_csv('dart.csv.gz',header=None,names=['d','c','ty','cls','t','no'],dtype=str); Fd=Fd[Fd.c.isin(cj)]
Fd['j']=Fd.c.map(cj); Fd['i']=np.searchsorted(dn,Fd.d.values); Fd=Fd[Fd.i<nd-1]; Fd=Fd[~Fd.t.str.contains('정정')]; Fd['x']=Fd.t.str.replace(r'^(\[[^\]]+\]\s*)+','',regex=True)
def mat(p):
    k=Fd.x.str.contains(p,regex=True); z=np.zeros((nd,nc),np.float32); np.add.at(z,(Fd.i[k].values+1,Fd.j[k].values),1); return z   # 다음 날부터 앎
def cnt(z,w): return pd.DataFrame(z).rolling(w,min_periods=1).sum().values.astype(np.float32)
for nm,p in (('contract',r'^단일판매ㆍ?\S*공급계약\s*체결'),('earn',r'영업\(?잠정\)?실적|잠정.*실적|손익구조'),('buyback',r'자기주식\s*취득\s*결정|무상증자결정'),
             ('dilute',r'유상증자결정|(전환사채|신주인수권부사채|교환사채)권?발행결정'),('risk',r'상장폐지|상장적격성|횡령|배임|불성실공시|회생절차|감사의견|감자결정|매매거래\s*정지|최대주주\s*변경'),
             ('ir',r'기업설명회'),('rumor',r'조회공시|풍문'),('any',r'.')):
    z=mat(p); F[f'f_{nm}5']=cnt(z,5); F[f'f_{nm}20']=cnt(z,20)
F['has_dart']=np.repeat((dn>='20180101').astype(np.float32)[:,None],nc,1)
F['dow']=np.repeat(pd.to_datetime(dates).dayofweek.values[:,None].astype(np.float32),nc,1)
# 목표: 다음 5일 안에 고가가 오늘 종가보다 15%↑
fh=np.full_like(C,np.nan)
for k in range(1,6): fh=np.fmax(fh,sh(H,-k))
Y=fh/C-1; del fh
ok=(am20>=1e9)&(pc>=1000)&np.isfinite(r1)&np.isfinite(F['ret120'])&(F['f_risk5']==0)&np.isfinite(sh(C,-5))
ok[dn<'20140102']=False
ok&=np.isfinite(sh(C,-20))
ii,jj=np.nonzero(ok); print('rows',len(ii),'sec',int(time.time()-t0),flush=True)
cols=list(F); M=np.empty((len(ii),len(cols)),np.float32)
for q,k in enumerate(cols): M[:,q]=F[k][ii,jj]
best1r=np.nan_to_num(np.clip(best1,-.3,.3)); del F,best1,best5,bhot; import gc; gc.collect()
# 수급(2017~, 날마다의 순매수/거래대금). 흐름 칸에는 다섯 가지, 숫자 칸에는 앱 연구(fl6.py)와 같은 스물여덟 가지
import glob
FLOW=sorted(glob.glob('fl/hist/*.csv.gz'))+sorted(glob.glob('fl/d/*.csv.gz')); FX=[]
if FLOW:
    g=pd.concat([pd.read_csv(f,usecols=['d','c','fr','org','ind','pen','tr','pe','prog','ssr'],dtype={'d':str,'c':str}) for f in FLOW]).drop_duplicates(['d','c'],keep='last'); g=g[g.d.isin(set(dn))&g.c.isin(cj)]; I_=np.searchsorted(dn,g.d.values); J_=g.c.map(cj).values; G={}
    for k in ('fr','org','ind','pen','tr','pe','prog','ssr'):
        z=np.full((nd,nc),np.nan,np.float32); z[I_,J_]=g[k].values; G[k]=z*(1e6 if k not in('prog','ssr') else 1)
    del g; dead=(G['fr']==0)&(G['org']==0)&(G['ind']==0)
    for k in G: G[k][dead]=np.nan
    rs=lambda a,w:pd.DataFrame(a).rolling(w,min_periods=max(3,w*3//5)).sum().values.astype(np.float32); A5,A20=rs(AM,5),rs(AM,20); S_={}
    for k in ('fr','org','ind','pen','tr','pe','prog'): S_[k+'1'],S_[k+'5'],S_[k+'20']=G[k]/AM,rs(G[k],5)/A5,rs(G[k],20)/A20
    S_['fo5'],S_['fo20']=S_['fr5']+S_['org5'],S_['fr20']+S_['org20']; bo=np.where(np.isfinite(G['fr']),((G['fr']>0)&(G['org']>0)),np.nan).astype(np.float32); S_['both5'],S_['both20'],S_['acc']=rs(bo,5),rs(bo,20),S_['fo5']-S_['fo20']
    m5=pd.DataFrame(G['ssr']).rolling(5,min_periods=3).mean().values; S_['ss5']=m5; S_['ssd']=m5-pd.DataFrame(G['ssr']).rolling(60,min_periods=30).mean().values; S_['has']=np.isfinite(G['fr']).astype(np.float32)
    M=np.concatenate([M,np.stack([v[ii,jj].astype(np.float32) for v in S_.values()],1)],1); cols+=['s_'+k for k in S_]
    FX=[np.nan_to_num(np.clip(G[k]/AM,-1,1)*3).astype(np.float16) for k in ('fr','org','ind','prog')]+[np.nan_to_num(np.clip(G['ssr'],0,30)/10).astype(np.float16)]
    print('수급',len(FLOW),'파일, 채워진 비율',float(S_['has'][ii,jj].mean().round(3)),flush=True); del G,S_,A5,A20,bo,m5; gc.collect()
o1=sh(O,-1); e1=o1[ii,jj]
def fp(tg,sp,Hd):
    T=e1*(1+tg); S=e1*(1-sp); out=np.full(len(ii),np.nan,np.float32); live=np.isfinite(e1)
    for k in range(1,Hd+1):
        a_=np.minimum(ii+k,nd-1); o,h,l,c=O[a_,jj],H[a_,jj],L[a_,jj],C[a_,jj]; okk=live&np.isfinite(o)
        if k>1:
            q=okk&(o>=T); out[q]=o[q]/e1[q]-1; live&=~q; okk&=~q
            q=okk&(o<=S); out[q]=o[q]/e1[q]-1; live&=~q; okk&=~q
        q=okk&(l<=S); out[q]=-sp; live&=~q; okk&=~q
        q=okk&(h>=T); out[q]=tg; live&=~q; okk&=~q
        q=okk&(k==Hd); out[q]=c[q]/e1[q]-1; live&=~q
    return out
TG={'fp10_5':fp(.10,.07,5),'fp15_5':fp(.15,.08,5),'fp20_10':fp(.20,.10,10)}
for k in (1,5,10,20): TG[f'r{k}o']=C[np.minimum(ii+k,nd-1),jj]/e1-1
mh=np.full(len(ii),np.nan,np.float32)
for k in range(1,11): mh=np.fmax(mh,H[np.minimum(ii+k,nd-1),jj])
TG['up10']=mh/e1-1
ROWS=dict(ii=ii,jj=jj,M=M,cols=np.array(cols),dn=dn,**{k:np.asarray(v,np.float32) for k,v in TG.items()})
# 날마다 쌓을 시계열 특징 [날, 종목, 특징]
lg=lambda a:np.log(np.clip(a,1e-4,1e4))
S3=np.zeros((nd,nc,13+len(FX)),np.float16)
for q_,v_ in enumerate(FX): S3[:,:,13+q_]=v_
S3[:,:,0]=np.nan_to_num(np.clip(lg(C/pc),-.4,.4)).astype(np.float16)
S3[:,:,1]=np.nan_to_num(np.clip(lg(O/pc),-.4,.4)).astype(np.float16)
S3[:,:,2]=np.nan_to_num(np.clip(lg(H/C),0,.4)).astype(np.float16)
S3[:,:,3]=np.nan_to_num(np.clip(lg(L/C),-.4,0)).astype(np.float16)
S3[:,:,4]=np.nan_to_num(np.clip(lg(C/O),-.4,.4)).astype(np.float16)
S3[:,:,5]=np.nan_to_num(np.clip(lg(V/v60),-5,5)/2).astype(np.float16)
S3[:,:,6]=np.nan_to_num(np.clip(np.log10(np.maximum(AM,1))-9,-3,3)).astype(np.float16)
S3[:,:,7]=np.nan_to_num(np.repeat(np.log1p(mk)[:,None],nc,1)*10).astype(np.float16)
S3[:,:,8]=np.nan_to_num(np.clip(lg(C/pc)-np.log1p(mk)[:,None],-.4,.4)).astype(np.float16)
S3[:,:,9]=np.nan_to_num(np.clip(cnt(mat(r'^단일판매ㆍ?\S*공급계약\s*체결|영업\(?잠정\)?실적|잠정.*실적|손익구조|무상증자결정|자기주식\s*취득\s*결정'),1),0,1)).astype(np.float16)
S3[:,:,10]=np.nan_to_num(np.clip(cnt(mat(r'유상증자결정|(전환사채|신주인수권부사채|교환사채)권?발행결정|상장폐지|횡령|배임|최대주주\s*변경'),1),0,1)).astype(np.float16)
S3[:,:,11]=np.nan_to_num(best1r*5).astype(np.float16)
S3[:,:,12]=np.nan_to_num((r1>=.29).astype(np.float32)).astype(np.float16)
np.savez_compressed('seq.npz',S=S3); print('seq',S3.shape,13)

print('done',int(time.time()-t0),'급등 비율(5일 내 +15%)',np.nanmean(Y[ii,jj]>=.15))

Z=ROWS; ii,jj,M=Z['ii'],Z['jj'],Z['M']; cols=[str(c) for c in Z['cols']]
nd,nc=C.shape
pc=np.vstack([np.full(nc,np.nan),C[:-1]]); jump=np.abs(C/pc-1)>.305; bad=np.zeros_like(jump)
for k in range(0,21): bad[:nd-k]|=jump[k:]
T={k:Z[k] for k in ('fp10_5','fp15_5','fp20_10','r5o','r10o','r20o','up10')}
q=np.minimum(ii+1,nd-1); T['on']=O[q,jj]/C[ii,jj]-1
at=np.clip(M[:,cols.index('atr14')],.015,.12)
def sw(g):
    PX=C[ii,jj]*(1-g*at); o1=O[q,jj]; e=np.where(o1<=PX,o1,np.nan); live=np.isfinite(e)&(ii+7<nd); s=e*(1-np.minimum(2.5*at,.17)); t=e*(1+.7*at); out=np.full(len(ii),np.nan,np.float32)
    for d in range(1,7):
        a=np.minimum(ii+d,nd-1); o,h,l=O[a,jj],H[a,jj],L[a,jj]; ok=live&np.isfinite(o)
        if d>1: z=ok&((o<=s)|(o>=t)|(d==6)); out[z]=o[z]; live&=~z; ok&=~z
        z=ok&(l<=s); out[z]=s[z]; live&=~z; ok&=~z
        z=ok&(h>=t); out[z]=t[z]; live&=~z
    return out/e-1
T['swo']=sw(-9); T['swl']=sw(.1)
def rule():      # 앱의 지금 규칙(2026-12-24~): 시가에 사서 손절 4배·최대 25%, 팔 값은 날마다 1→.7→.5→.3→.2배
    e=O[q,jj]; live=np.isfinite(e)&(ii+8<nd); s=e*(1-np.minimum(4*at,.25)); out=np.full(len(ii),np.nan,np.float32); step=[1.,.7,.5,.3,.2,0.]
    for d in range(1,7):
        a=np.minimum(ii+d,nd-1); o,h,l=O[a,jj],H[a,jj],L[a,jj]; ok=live&np.isfinite(o); t=e*(1+step[d-1]*at)
        if d>1: z=ok&((o<=s)|(o>=t)|(d==6)); out[z]=o[z]; live&=~z; ok&=~z
        z=ok&(l<=s); out[z]=s[z]; live&=~z; ok&=~z
        z=ok&(h>=t); out[z]=t[z]; live&=~z
    return out/e-1
T['trd']=rule()
mn=np.full(len(ii),np.nan,np.float32)
for k in range(1,6): mn=np.fmin(mn,L[np.minimum(ii+k,nd-1),jj])
T['dn5']=mn/O[q,jj]-1
ok=~bad[ii,jj]&(ii>=60)&(ii+21<nd)
for k in ('r10o','fp10_5','up10','on'): ok&=np.isfinite(T[k])
lam=M[:,cols.index('lam')]
df=pd.DataFrame(dict(d=ii,a=np.where(ok,at,np.nan),l=lam)); aq=(df.groupby('d').a.rank(pct=True)*5).clip(upper=4.999).fillna(0).astype(int); lq=(df.groupby('d').l.rank(pct=True)*2).clip(upper=1.999).astype(int); grp=(ii*10+aq.values*2+lq.values).astype(np.int32)
print('행',len(ii),'쓸 수 있음',ok.mean().round(3),{k:float(np.nanmean(v[ok]).round(4)) for k,v in T.items()},'스윙 체결',np.isfinite(T['swl'][ok]).mean().round(3))
np.savez_compressed('rows.npz',codes=np.array(codes),ii=ii.astype(np.int16),jj=jj.astype(np.int16),M=np.clip(M,-6e4,6e4).astype(np.float16),dn=dn,cols=np.array(cols),ok=ok,grp=grp,**{'t_'+k:np.asarray(v,np.float16) for k,v in T.items()})
