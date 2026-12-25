"""장기 시험판 공통: 점수 → 순위표 → 전액 분산 계좌, SPY(배당 포함)와 비교"""
from robu import *;from core6 import siml
MC=np.load('v_mc.npz');DYr=MC['dy'];MCr=MC['mc'];DYm=np.full((T,N),np.nan,np.float32);DYm[i,j]=DYr;DYm=np.array(pd.DataFrame(DYm).ffill(limit=60).fillna(0),np.float32);DYm[:np.searchsorted(cal,20100601)]=.018
sec=np.zeros(N,np.int64);sec[j]=np.load('v_idx.npz')['sec']+2;W1=np.ones((T,N),np.float32);RV=(np.arange(T)//2)%10==0   # 스무 거래일마다 심사(짝수 날)
R6={h:np.load(f'v_R{h}.npy')*100 for h in(60,120)};B6={}
for h in(60,120):x=np.full(T,np.nan);x[:-1-h]=(SPY[1+h:,0]/SPY[1:T-h,0]-1)*100;B6[h]=x
def pick(v,l=5e7,ks=(10,20,30),a0=2010,b0=2023,ps=PS):
    r,n=dayrank(v,AMT>=l);d={}
    for k in ks:
        for h in(60,120):
            w=(r<=k)&np.isfinite(R6[h]);x=np.where(np.isfinite(R6[h]),np.clip(R6[h],-97,400)+np.nan_to_num(DYr)*100*h/252,np.nan);a=pd.Series(x[w]).groupby(i[w]).mean().reindex(range(T)).to_numpy()-B6[h];m=(yT>=a0)&(yT<=b0)&np.isfinite(a);d[f'{k}종목 {h}일']=f'{a[m].mean():+.1f}(t{nw(a[m],h//2):.1f})'
            if h==120 and k==20:y=pd.Series(a[m]).groupby(yT[m]).mean();d['20종목 120일 기간별']=' '.join(f'{a[(yT>=p)&(yT<=q)&np.isfinite(a)].mean():+.1f}' for p,q in ps)+f' · {(y>0).sum()}/{len(y)}해'
    return d
def ltacc(S,K=20,buyr=40,exitr=100,mn=20,mx=126,sc=5,st=0.,c=.0015,a0=2010,b0=2023,n=8,frac=.7,W=None,ps=PS,mv=None):
    q=[];pp=[];mv=np.full(T,mn,np.int64) if mv is None else mv;t0=int(np.searchsorted(cal,a0*10000+101))
    for sd in range(n):
        S1=rerank(S,np.random.default_rng(sd).random(N)<frac) if n>1 else S;rv=np.roll(RV,2*(sd%10));eq,inv,tr,tu=siml(S1,Of,Cl,DYm,W1 if W is None else W,sec,rv,K,buyr,exitr,mn,mx,sc,st,c,t0,mv);z=perf(eq,yT,a0,b0);b=ab(eq,a0,b0);x=np.array([a[3] for a in tr]);q.append((z[0]*100,z[1],z[2]*100,b[0],b[1],b[2],(x>0).mean()*100,x.mean()*100,np.mean([a[1]-a[0] for a in tr]),len(x)/(b0-a0+1),inv[t0+40:].mean()*100));pp.append([perf(eq,yT,x0,x1)[0]*100 for x0,x1 in ps])
    m=np.median(np.array(q),0);lo=np.quantile(np.array(q),.15,0);return dict(연수익=f'{m[0]:.1f}({lo[0]:.1f})',샤프=f'{m[1]:.2f}({lo[1]:.2f})',낙폭=round(m[2]),베타=round(m[3],2),알파=round(m[4],1),정보=round(m[5],2),승률=round(m[6]),매매당=round(m[7],1),보유=round(m[8]),한해매매=round(m[9]),비중=round(m[10]),기간='/'.join(f'{x:.0f}' for x in np.median(np.array(pp),0)))
