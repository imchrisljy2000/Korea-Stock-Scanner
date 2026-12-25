"""3판 성적표: 순위상관, 상위 종목의 고유·실제 수익, 계좌 모의(없어진 종목 포함)"""
import numpy as np,pandas as pd,sys,warnings;warnings.filterwarnings('ignore')
from core import nw
from port import sim,perf
Z=np.load('v_idx.npz');i,j,cal=Z['i'],Z['j'],Z['cal'];T=len(cal);yT=cal//10000;st=np.searchsorted(i,np.arange(T+1));PX=np.load('v_px.npz');Of,Cl=PX['Of'].astype('f8'),PX['C'].astype('f8');N=Of.shape[1];SPY=PX['E_SPY'];AMT=PX['amt'][i,j];TICK=PX['tick']
Y={h:np.load(f'v_Y{h}.npy') for h in(5,20,40)};R={h:np.load(f'v_R{h}.npy') for h in(5,20,40)};B={}
for h in(5,20,40):b=np.full(T,np.nan);b[:-1-h]=SPY[1+h:,0]/SPY[1:T-h,0]-1;B[h]=b
def dayrank(p,m=None):
    q=np.where(np.isfinite(p)&(True if m is None else m),p,np.nan);r=np.full(len(p),np.nan,np.float32);n=np.zeros(T,int)
    for t in range(T):
        a,b=st[t],st[t+1];g=np.flatnonzero(np.isfinite(q[a:b]))
        if len(g)<100:continue
        o=np.argsort(-q[a:b][g],kind='stable');x=np.empty(len(g));x[o]=np.arange(1,len(g)+1);r[a+g]=x;n[t]=len(g)
    return r,n
def ic(r,n,h):
    c=np.full(T,np.nan)
    for t in np.flatnonzero(n):
        a,b=st[t],st[t+1];g=np.flatnonzero(np.isfinite(r[a:b])&np.isfinite(Y[h][a:b]))
        if len(g)<100:continue
        c[t]=-np.corrcoef(r[a:b][g].argsort().argsort(),Y[h][a:b][g].argsort().argsort())[0,1]
    return c
PS=((2010,2014),(2015,2018),(2019,2023))
def rep(name,p,m=None,hs=(5,20,40),tops=(5,10,20,50),port=True,ps=PS,ports=((5,25,1),(10,40,1),(10,80,5),(20,80,5),(20,200,5),(40,160,5))):
    r,n=dayrank(p,m);print(f'\n== {name}')
    for h in hs:
        c=ic(r,n,h);print(f'{h}일 IC',' '.join(f'{a%100}-{b%100}:{np.nanmean(c[(yT>=a)&(yT<=b)]):+.4f}({nw(c[(yT>=a)&(yT<=b)],h):.1f})' for a,b in ps))
        for k in tops:
            s=[]
            for a,b in ps:
                w=(r<=k)&(yT[i]>=a)&(yT[i]<=b)&np.isfinite(R[h])
                if not w.any():s.append('-');continue
                ct=np.bincount(i[w],minlength=T);u=np.where(ct>0,np.bincount(i[w],weights=np.clip(Y[h][w],-.9,3),minlength=T)/np.maximum(ct,1),np.nan)*100;x=np.where(ct>0,np.bincount(i[w],weights=R[h][w],minlength=T)/np.maximum(ct,1),np.nan)*100-B[h]*100;v=R[h][w];s.append(f'고유{np.nanmean(u):+.2f}({nw(u,h):.1f}) 실제{v.mean()*100:+.2f} 승{(v>.003).mean()*100:.0f} SPY차{np.nanmean(x):+.2f}({nw(x,h):.1f})')
            print(f'   상위{k:>3} | '+' | '.join(s))
    if port:
        S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=2000);S[i[g],j[g]]=r[g];rows=[]
        for K,ex,ev in ports:
            eq,inv,tr=sim(S,Of,Cl,np.arange(T)%ev==0,np.ones(T,bool),np.zeros(T,bool),K,ex,0,0.,.0015,0.);d=dict(방식=f'{K}종목 {ex}위밖 매도 {ev}일마다')
            for a,b in ps:q=perf(eq,yT,a,b);d[f'{a%100}-{b%100}']=f'{q[0]*100:+5.1f}% 샤프{q[1]:4.2f} 낙폭{q[2]*100:4.0f}%'
            x=np.array([z[3] for z in tr]);hh=np.array([z[1]-z[0] for z in tr]);d['매매']=f'{len(x)}번 승{(x>0).mean()*100:.0f} 평균{x.mean()*100:+.2f} 보유{hh.mean():.0f}일';rows.append(d)
        print(pd.DataFrame(rows).to_string(index=False))
def bench(ps=PS):
    for nm in('SPY','RSP','QQQ','IWM'):e=PX['E_'+nm][:,3].astype('f8');print(nm,[f'{q[0]*100:+.1f}% 샤프{q[1]:.2f} 낙폭{q[2]*100:.0f}%' for q in(perf(e,yT,a,b) for a,b in ps)])
if __name__=='__main__':
    bench()
    for f in sys.argv[1:]:
        liq=None
        if '@' in f:f,l=f.split('@');liq=AMT>=float(l)*1e6
        rep(f+('' if liq is None else ' (거래대금 %s백만 달러 이상)'%l),np.load(f'v_p_{f}.npy'),liq)
