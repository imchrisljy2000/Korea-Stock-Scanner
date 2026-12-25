"""미장 연구 공통 틀. D=Data()는 2023년까지만 엽니다(봉인 해제는 seal=True로만)."""
import numpy as np,pandas as pd,numba as nb,warnings;warnings.filterwarnings('ignore')
pd.set_option('display.width',250);pd.set_option('display.max_columns',50);pd.set_option('display.unicode.east_asian_width',True);pd.set_option('display.max_rows',400)
BANK={'SIVB':20230310,'FRC':20230501}      # 지수에 있다가 파산해 거래가 멈춘 곳: 마지막 가격 뒤 -95%로 침
# 분할·분사가 앞 가격에 반영되지 않은 자료 오류(확인한 것만): 그날 앞 가격을 그날 시가에 맞춤
FIX=[('STJ',20041123),('QLGC',20060303),('JCI',20070702),('CERN',20101217),('CERN',20110627),('CERN',20130701),('NBL',20130529),('DHR',20160705),('XRX',20170103)]
F32=lambda a:np.array(a,np.float32)
@nb.njit(parallel=True,cache=True)
def _rsum(a,w,mp,kind):
    T,N=a.shape;o=np.full((T,N),np.nan,np.float32)
    for j in nb.prange(N):
        s=0.;q=0.;n=0;m=0.
        # 평균 근처로 옮겨 더해 오차를 줄임
        for t in range(T):
            if a[t,j]==a[t,j]:m=a[t,j];break
        for t in range(T):
            x=a[t,j]
            if x==x and np.isfinite(x):d=x-m;s+=d;q+=d*d;n+=1
            if t>=w:
                y=a[t-w,j]
                if y==y and np.isfinite(y):d=y-m;s-=d;q-=d*d;n-=1
            if t%2000==1999:                        # 쌓인 오차를 털어 냄
                s=0.;q=0.;n=0
                for k in range(max(0,t-w+1),t+1):
                    y=a[k,j]
                    if y==y and np.isfinite(y):d=y-m;s+=d;q+=d*d;n+=1
            if n>=mp and n>0:
                if kind==0:o[t,j]=s/n+m
                elif kind==1:o[t,j]=s+m*n
                elif n>1:
                    v=(q-s*s/n)/(n-1);o[t,j]=np.sqrt(v) if v>0 else 0.
    return o
@nb.njit(parallel=True,cache=True)
def _rmax(a,w,mp,sg):
    T,N=a.shape;o=np.full((T,N),np.nan,np.float32)
    for j in nb.prange(N):
        dq=np.empty(T,np.int64);h=0;e=0;n=0
        for t in range(T):
            x=a[t,j]*sg
            if x==x:
                n+=1
                while e>h and a[dq[e-1],j]*sg<=x:e-=1
                dq[e]=t;e+=1
            if t>=w and a[t-w,j]==a[t-w,j]:n-=1
            while e>h and dq[h]<=t-w:h+=1
            if n>=mp and e>h:o[t,j]=a[dq[h],j]
    return o
def roll(a,w,f='mean',mp=None):
    mp=mp or max(2,int(w*.8));a=np.asarray(a)
    if f in('mean','sum','std') and a.ndim==2:return _rsum(np.ascontiguousarray(a,np.float32),w,mp,dict(mean=0,sum=1,std=2)[f])
    if f in('max','min') and a.ndim==2:return _rmax(np.ascontiguousarray(a,np.float32),w,mp,1. if f=='max' else -1.)
    return F32(getattr(pd.DataFrame(a).rolling(w,min_periods=mp),f)().to_numpy())
def sh(a,k):
    o=np.full_like(a,np.nan)
    if k>0:o[k:]=a[:-k]
    elif k<0:o[:k]=a[-k:]
    else:o[:]=a
    return o
def crank(a,ok):
    """날마다 후보 종목 안에서의 순위(0~1)"""
    return F32(pd.DataFrame(np.where(ok,a,np.nan)).rank(axis=1,pct=True).to_numpy())
class Data:
    def __init__(s,seal=False,liq=2e7):
        z=np.load('/home/claude/uslab/'+('seal.npz' if seal else 'dev.npz'),allow_pickle=True)
        s.cal=z['cal'];s.names=z['names'].astype(str);s.tick=np.array([n.split('/')[1] for n in s.names]);s.T,s.N=z['C'].shape;s.yr=s.cal//10000
        s.O,s.H,s.L,s.C,s.V,s.P=(np.array(z[k]) for k in 'OHLCVP');s.E={k[2:]:z[k] for k in z.files if k.startswith('E_')}
        for t,d in FIX:
            for j in np.flatnonzero(s.tick==t):
                i=np.searchsorted(s.cal,d)
                if i<s.T and s.cal[i]==d and np.isfinite(s.O[i,j]) and np.isfinite(s.C[i-1,j]):
                    k=s.O[i,j]/s.C[i-1,j]
                    if abs(k-1)>.2:
                        for a in (s.O,s.H,s.L,s.C,s.P):a[:i,j]*=k
        # 분할을 되돌린 그날의 실제 주가·거래량(야후 자료는 뒷날의 분할까지 반영돼 있어 그대로 쓰면 미래 정보가 됨)
        import json,datetime as dt
        info=json.load(open('/home/claude/uslab/dat/pxinfo.json'))['info'];s.k=np.ones((s.T,s.N),np.float32);s.ksrc=np.array([n[0]=='Y' for n in s.names])
        for j,n in enumerate(s.names):
            t=n.split('/')[1]
            for d,a,b in (info.get(t) or [0,0,0,0,[]])[4] if t in info else []:
                i=np.searchsorted(s.cal,int(dt.datetime.utcfromtimestamp(d).strftime('%Y%m%d')))
                if a and b:s.k[:i,j]*=a/b
        s.Praw=s.P*s.k;s.Vraw=s.V/s.k
        s.mem=z['MS']|z['MN'];s.MS=z['MS']
        # 뜬금없는 값: 하루에 3배 넘게 뛰었다가 곧 되돌아온 것
        r=s.C[1:]/s.C[:-1];bad=np.zeros_like(s.mem);bad[1:]=(r>3)|(r<.2);s.bad=bad
        # 마지막 거래 뒤 가격: 마지막 종가로 채움(인수). 파산은 -95%
        last=np.array([np.flatnonzero(np.isfinite(s.C[:,j]))[-1] if np.isfinite(s.C[:,j]).any() else -1 for j in range(s.N)]);s.last=last
        s.Of=s.O.copy();s.Cf=F32(pd.DataFrame(s.C).ffill(limit=5).to_numpy())
        cf=F32(pd.DataFrame(s.C).ffill().to_numpy());m=~np.isfinite(s.Of);s.Of[m]=sh(cf,1)[m]
        for t,d in BANK.items():
            for j in np.flatnonzero(s.tick==t):
                if 0<=last[j]<s.T-1 and s.cal[last[j]]<=d+20:s.Of[last[j]+1:,j]=cf[last[j],j]*.05;cf[last[j]+1:,j]=cf[last[j],j]*.05
        s.Cl=cf
        s.amt=roll(s.P*s.V,20,'mean',10);s.hist=np.cumsum(np.isfinite(s.C),0)
        s.ok=s.mem&np.isfinite(s.C)&(s.amt>=liq)&(s.Praw>=5)&(s.hist>=120)&(roll(bad.astype(np.float32),60,'sum',1)==0)
        pc=sh(s.Cf,1);s.r1=F32(s.C/pc-1);tr=np.fmax(s.H-s.L,np.fmax(np.abs(s.H-pc),np.abs(s.L-pc)))/pc;s.atr=np.clip(roll(tr,14,'mean',10),.004,.15)
        s.mk=np.nan_to_num(np.nanmean(np.where(sh1(s.ok),np.clip(s.r1,-.5,.5),np.nan),1))
        s._f={}
    def fwd(s,h,ex=True):
        """t일 종가까지 보고 t+1일 시가에 사서 h거래일 뒤 시가에 파는 수익률. ex: 그날 후보 전체의 평균을 뺌"""
        if (h,ex) in s._f:return s._f[h,ex]
        o=np.full((s.T,s.N),np.nan,np.float32);o[:-1-h]=s.Of[1+h:]/s.Of[1:s.T-h]-1
        o[~np.isfinite(sh(s.O,-1))]=np.nan               # 다음 날 거래가 없으면 못 삼
        if ex:o=o-np.nanmean(np.where(s.ok,o,np.nan),1,keepdims=True)
        s._f[h,ex]=o;return o
    def bench(s,e,h):
        o=s.E[e][:,0];x=np.full(s.T,np.nan,np.float32);x[:-1-h]=o[1+h:]/o[1:s.T-h]-1;return x
def sh1(ok):
    o=np.zeros_like(ok);o[1:]=ok[:-1];return o
def nw(x,h):
    """겹치는 보유기간을 감안한 t값(뉴이-웨스트)"""
    x=x[np.isfinite(x)];n=len(x)
    if n<60:return np.nan
    e=x-x.mean();v=(e*e).mean()
    for k in range(1,min(h,n-1)+1):v+=2*(1-k/(h+1))*(e[k:]*e[:-k]).mean()
    return x.mean()/np.sqrt(max(v,1e-12)/n)
PER=(('10-18',2010,2018),('19-23',2019,2023))
def study(D,name,sig,hs=(5,10,20,40),q=.1,ok=None,cost=0.):
    """신호 상위 q의 앞날 수익(후보 평균 대비, %p)과 순위 상관. 기간별"""
    ok=D.ok if ok is None else ok;s=np.where(ok&np.isfinite(sig),sig,np.nan);n=np.isfinite(s).sum(1);rk=pd.DataFrame(s).rank(axis=1,pct=True).to_numpy();out=dict(신호=name)
    for h in hs:
        f=np.where(np.isfinite(s),D.fwd(h),np.nan);top=np.where(rk>1-q,f,np.nan);bot=np.where(rk<=q,f,np.nan)
        with np.errstate(all='ignore'):a=np.nanmean(top,1)*100;b=np.nanmean(bot,1)*100
        for p,y0,y1 in PER:
            m=(D.yr>=y0)&(D.yr<=y1)&(n>=100);out[f'{h}일 {p}']=f'{np.nanmean(a[m]):+.2f}({nw(a[m],h):+.1f})/{np.nanmean(b[m]):+.2f}({nw(b[m],h):+.1f})'
    return out
