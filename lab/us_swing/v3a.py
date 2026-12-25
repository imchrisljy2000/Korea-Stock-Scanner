"""분봉 요약(그 시절 종목 그대로, 없어진 종목 포함) → 회사×날짜 표. 1단계: 구간 나누기, 분할 찾기. python3 v3a.py [seal] → v3/ 또는 v3s/"""
import pandas as pd,numpy as np,numba as nb,re,glob,sys,os,time,gc,warnings;warnings.filterwarnings('ignore')
seal='seal' in sys.argv;OUT='v3s' if seal else 'v3';os.makedirs(OUT,exist_ok=True);END=20991231 if seal else 20231231;t0=time.time();say=lambda *a:print(*a,round(time.time()-t0),flush=True)
fs=[f for f in sorted(glob.glob('mn/m1b_*.parquet')) if int(f[-12:-8])*10000<=END]+(['mn/m1bx_2026.parquet'] if seal else []);mx={}
for f in fs:
    d=pd.read_parquet(f,columns=['ticker','dv']);q=d.groupby('ticker',observed=True).dv.max()
    for s,v in q.items():mx[s]=max(mx.get(s,0),v)
TK=np.array(sorted(s for s,v in mx.items() if v>=3e6 and not re.match(r'^Z[A-Z]ZZ',s)));code=pd.Series(np.arange(len(TK)),index=TK);L=[];say('기호',len(mx),'거래대금 조건',len(TK))
for f in fs:
    d=pd.read_parquet(f,columns=['ticker','d','o','h','l','c','a','v16','v','dv']);k=code.reindex(d.ticker.cat.categories.astype(str)).to_numpy()[d.ticker.cat.codes];g=np.isfinite(k)&(d.d.to_numpy()<=END);d=d[g];k=k[g].astype(np.int32);v16=np.nan_to_num(d.v16.to_numpy());a=d.a.to_numpy();c=d.c.to_numpy()
    with np.errstate(all='ignore'):cl=np.where(np.isfinite(a)&(np.abs(a/c-1)<.2),a,c).astype(np.float32)
    L.append((k,d.d.to_numpy(np.int32),d.o.to_numpy(np.float32),np.fmax(d.h.to_numpy(),cl).astype(np.float32),np.fmin(d.l.to_numpy(),cl).astype(np.float32),cl,(d.v.to_numpy()+v16).astype(np.float32),(d.dv.to_numpy()+v16*cl).astype(np.float32)));del d;gc.collect()
A=[np.concatenate([x[q] for x in L]) for q in range(8)];del L;gc.collect();tk,dd,o,hi,lo,c,vol,amt=A;del A;cal=np.unique(dd[tk==code['SPY']]);T=len(cal);t=np.searchsorted(cal,dd);g=(t<T);g&=cal[np.minimum(t,T-1)]==dd;s=np.flatnonzero(g);s=s[np.lexsort((t[s],tk[s]))];tk,t,o,hi,lo,c,vol,amt=(x[s] for x in(tk,t.astype(np.int32),o,hi,lo,c,vol,amt));del dd,s,g;gc.collect()
u=np.r_[True,(tk[1:]!=tk[:-1])|(t[1:]!=t[:-1])];tk,t,o,hi,lo,c,vol,amt=(x[u] for x in(tk,t,o,hi,lo,c,vol,amt));say('줄',len(tk))
# 튀는 값 지우기
p=np.r_[c[0],c[:-1]];q=np.r_[c[1:],c[-1]];sm=np.r_[False,tk[1:]==tk[:-1]];sn=np.r_[tk[1:]==tk[:-1],False];lp,ln=np.log(c/p),np.log(q/p);bad=sm&sn&(np.abs(lp)>np.log(1.6))&(np.abs(ln)<.18);lo_=np.abs(np.log(o/p));bo=sm&~bad&(((lo_>.3)&(np.abs(lp)<.12))|((lo_>.7)&(np.abs(lp)<.4)));o[bo]=p[bo];m=np.fmax(o,c);k=np.fmin(o,c);hi=np.where(hi>m*1.6,m,hi);lo=np.where(lo<k*.6,k,lo);hi=np.fmax(hi,m);lo=np.fmin(lo,k);print('하루만 튄 줄',int(bad.sum()),'시가만 튄 줄',int(bo.sum()));tk,t,o,hi,lo,c,vol,amt=(x[~bad] for x in(tk,t,o,hi,lo,c,vol,amt));del p,q,sm,sn,lp,ln,bo,m,k,bad;gc.collect()
@nb.njit
def pmed(x,tk,w=20,mn=5):
    """앞선 w줄의 가운데 값(자기 줄 빼고, 같은 기호 안에서)"""
    n=len(x);o=np.full(n,np.nan,np.float32);s=0
    for i in range(n):
        if i and tk[i]!=tk[i-1]:s=i
        a=max(s,i-w)
        if i-a>=mn:o[i]=np.median(x[a:i])
    return o
@nb.njit
def pstd(x,tk,w=20,mn=8):
    n=len(x);o=np.full(n,np.nan,np.float32);s=0
    for i in range(n):
        if i and tk[i]!=tk[i-1]:s=i
        a=max(s,i-w)
        if i-a>=mn:o[i]=x[a:i].std()
    return o
n=len(tk);new=np.r_[True,tk[1:]!=tk[:-1]];gap=np.r_[0,t[1:]-t[:-1]];R=np.r_[1.,o[1:]/c[:-1]];R[new]=1.;mv,ma=pmed(vol,tk),pmed(amt,tk);r1=np.r_[0,np.log(c[1:]/c[:-1])].astype(np.float32);r1[new]=0;sd=pstd(np.clip(r1,-.25,.25),tk);rg=((hi-lo)/c).astype(np.float32);mr=pmed(rg,tk);rr=rg/np.where(mr>0,mr,np.nan);say('평소 값')
FW=np.array([5/4,4/3,3/2,5/3,2,5/2,3,4,5,6,7,8,10,12,15,20,25,30,40,50,75,100,150,200]);lf=np.log(FW);lr=np.log(R);vr=vol/mv;ar=amt/ma;zz=np.abs(lr)/np.where(np.isfinite(sd)&(sd>.004),sd,.02);f=np.ones(n,np.float32);g0=~new&(gap<=4);mg=pd.Series(lr[g0]).groupby(t[g0]).median().reindex(np.arange(T)).fillna(0).to_numpy()[t];cand=np.flatnonzero((np.abs(lr)>np.log(1.2))&~new&(gap<=4)&(zz>4))
for k in cand:
    e=np.abs(np.abs(lr[k])-lf);b=e.argmin();F=FW[b];x=vr[k] if np.isfinite(vr[k]) else 1.;y=ar[k] if np.isfinite(ar[k]) else 1.;w=rr[k] if np.isfinite(rr[k]) else 1.
    if lr[k]<0:                                   # 주식을 쪼갬: 값이 확 낮아지는데 거래대금은 평소와 비슷
        if F>=4 and e[b]<=.22 and x>F*.35 and y<12 and w<4 and c[k-1]>=20:f[k]=F
        elif 2<=F<4 and e[b]<=.12 and x>F*.3 and y<3.5 and w<3 and c[k-1]>=12:f[k]=F
        elif y<1.8 and lr[k]<-.17 and zz[k]>6 and c[k-1]>=8 and mg[k]>-.02:f[k]=F if e[b]<.04 else np.exp(-lr[k])      # 3:2 분할·주식 배당·분사(값이 떨어진 만큼 그대로)
    else:                                         # 합침: 값이 확 뛰는데 거래량은 줄음
        if F>=5 and e[b]<=.25 and y<25:f[k]=1/F
        elif 2<=F<5 and e[b]<=.15 and x<1.0 and y<4:f[k]=1/F
say('분할 후보',int((f!=1).sum()));cut=new|((gap>40)&((R*f>2.2)|(R*f<.45)))|(gap>260);ent=(np.cumsum(cut)-1).astype(np.int32);NE=ent[-1]+1;say('구간',NE)
st=np.flatnonzero(cut);en=np.r_[st[1:],n]-1;E=pd.DataFrame(dict(tk=tk[st],a=t[st],b=t[en],n=en-st+1,c0=o[st],c1=c[en]));E['s']=TK[E.tk];E['la']=[float(np.median(amt[max(a,b-19):b+1])) for a,b in zip(st,en)];E['fa']=[float(np.median(amt[a:min(b,a+19)+1])) for a,b in zip(st,en)];E.to_parquet(f'{OUT}/ent0.parquet')
pd.DataFrame(dict(t=t,ent=ent,o=o,cl=c,hi=hi,lo=lo,vol=vol,amt=amt,f=f)).to_parquet(f'{OUT}/long.parquet');np.savez(f'{OUT}/base.npz',cal=cal,TK=TK);say('끝')
