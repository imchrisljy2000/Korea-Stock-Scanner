"""고정한 규칙(NOTES.md '봉인 구간을 열기 전에 고정한 규칙') 그대로 채점. python3 fev2.py <처음해> <끝해> <local|git>"""
import numpy as np,pandas as pd,sys,os,warnings;warnings.filterwarnings('ignore')
from scipy.special import ndtri
from core import nw
from core5 import simf
from port import perf
y0,y1,where=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3];CONF=['Y20:l','Y20:X','Y20:L','ZM:l','ZM:X','ZM:L','YM:l','Z20:l'];z=np.load('fin/idx.npz');gd,cal,src,row=z['gd'],z['cal'],z['src'],z['row'];C=list(np.load('fin/cols.npy').astype(str));X=np.load('fin/X.npy',mmap_mode='r');etf=np.load('fin/etf.npy')
sealed=y0>=2024;tg='vs' if sealed else 'v';b=np.load(f'{tg}_idx.npz');PX=np.load(f'{tg}_px.npz');c2=b['cal'];off=np.searchsorted(cal,c2[0]);Of,Cl=PX['Of'].astype('f8'),PX['C'].astype('f8');T,N=Of.shape;SP=pd.DataFrame(PX['E_SPY'].astype('f8')).ffill().bfill().to_numpy();yT=c2//10000;tick=b['tick'].astype(str)
yr=cal[gd]//10000;te=np.flatnonzero((yr>=y0)&(yr<=y1)&(src==(1 if sealed else 0))&~etf);t=gd[te]-off;j=b['j'][row[te]].astype(int);assert (c2[t]==cal[gd[te]]).all() and (b['i'][row[te]]==t).all();sec=np.zeros(N,np.int64);sec[j]=b['sec'][row[te]]+2
R={h:np.load(f'{tg}_R{h}.npy',mmap_mode='r')[row[te]] for h in(5,10,20,40)};Y={h:np.load(f'{tg}_Y{h}.npy',mmap_mode='r')[row[te]] for h in(5,10,20,40)};AMT=PX['amt'][t,j]
def zr(v):
    o=np.full(len(v),np.nan);g=np.isfinite(v);q=pd.DataFrame(dict(d=t[g],v=v[g])).groupby('d').v;o[g]=ndtri(((q.rank(method='first')-.5)/q.transform('size')).to_numpy());return o
P=[];use=np.load('fin/use.npy') if where=='git' else None
for f in CONF:
    p=np.full(len(gd),np.nan,np.float32);g_,tr_=f.split(':')
    for q in range(y0,y1+1):
        if where=='git':w=np.load(f'lo/p_fin_{g_}_{tr_}_{q}_0.npz');p[use[w['idx']]]=w['p']
        else:w=np.load(f'fin/p_{g_}_{tr_}_{q}_0.npz');p[w['te']]=w['p']
    assert np.isfinite(p[te]).mean()>.999,(f,np.isfinite(p[te]).mean());P.append(zr(p[te]))
zm=zr(np.mean(P,0));ch=lambda k:(lambda v:np.where(v==128,0,ndtri(np.clip(v/255-.002,.004,.996))))(np.asarray(X[te,C.index(k)]).astype('f4'))
v=zm-.3*ch('1:vol250')+.15*(ch('1:m12_1')+ch('6:i_m12_1')+ch('3:lvV20'));q=pd.DataFrame(dict(d=t,v=v,z=zm))
def rank(m,k='v'):
    r=np.full(len(v),np.nan);r[m]=q[m].groupby('d')[k].rank(ascending=False,method='first').to_numpy();return r
def series(x,m):return pd.Series(x[m]).groupby(t[m]).mean().reindex(range(T)).to_numpy()
B={h:np.r_[SP[1+h:,0]/SP[1:T-h,0]-1,np.full(1+h,np.nan)]*100 for h in R}
print('기간',cal[gd[te]].min(),cal[gd[te]].max(),'하루 후보',round(len(te)/len(np.unique(t))),'5천만 달러↑',round((AMT>=5e7).sum()/len(np.unique(t))))
for nm,s in(('모델만',zm),('기울인 점수',v)):
    for l in(1e7,5e7):
        o=[]
        for h in(5,20,40):
            m=(AMT>=l)&np.isfinite(Y[h]);d=pd.DataFrame(dict(d=t[m],a=s[m],b=Y[h][m]));g=d.groupby('d');d['ra']=g.a.rank();d['rb']=g.b.rank();c=d.groupby('d').apply(lambda x:np.corrcoef(x.ra,x.rb)[0,1] if len(x)>100 else np.nan);o.append(f'{h}일 {c.mean():+.4f}(t{nw(c.to_numpy(),h):.1f}, 해마다 '+' '.join(f'{a:+.3f}' for a in c.groupby(yT[c.index]).mean())+')')
        print('순위상관(고유 수익)',nm,f'{l/1e6:.0f}M',' | '.join(o))
rows=[]
for l in(1e7,5e7,1e8):
    r=rank(AMT>=l)
    for k in(5,10,20):
        d=dict(문턱=f'{l/1e6:.0f}M',상위=k)
        for h in(5,10,20,40):x=series(np.clip(R[h],-.95,3)*100,(r<=k)&np.isfinite(R[h]))-B[h];d[f'{h}일 SPY차']=f'{np.nanmean(x):+.2f}(t{nw(x,max(1,h)):.1f})'
        m=(r<=k)&np.isfinite(R[20]);x=series(np.clip(R[20],-.95,3)*100,m);g=np.isfinite(x)&np.isfinite(B[20]);be=np.polyfit(B[20][g],x[g],1)[0];d['베타']=round(be,2);d['20일 평균']=round(np.mean(np.clip(R[20][m],-.95,3))*100,2);d['승률']=round((R[20][m]>.003).mean()*100,1);d['SPY 이김']=round((R[20][m]*100-B[20][t[m]]>.3).mean()*100,1);d['해마다 20일 SPY차']=' '.join(f'{yy}:{np.nanmean((x-B[20])[yT==yy]):+.2f}' for yy in range(y0,y1+1));rows.append(d)
pd.set_option('display.width',320);print(pd.DataFrame(rows).to_string(index=False));SR=np.nan_to_num(np.r_[0,SP[1:,3]/SP[:-1,3]-1]);A=(yT>=y0)&(yT<=y1);rows=[]
def desc(nm,eq,tr):
    p=perf(eq,yT,y0,y1);r=np.r_[0,eq[1:]/eq[:-1]-1];m=A&np.isfinite(r);x=pd.Series(SR[m]).rolling(5).sum()[4::5];y=pd.Series(r[m]).rolling(5).sum()[4::5];be=np.cov(x,y)[0,1]/x.var();al=y-be*x;d=dict(방식=nm,연수익=f'{p[0]*100:+.1f}%',샤프=round(p[1],2),낙폭=f'{p[2]*100:.0f}%',베타=round(be,2),알파=f'{al.mean()*5040:+.1f}%',정보비율=round(al.mean()/al.std()*50.4**.5,2) if al.std()>1e-9 else 0)
    if len(tr):x=np.array([q[3] for q in tr]);d['매매']=len(x);d['승률']=round((x>0).mean()*100);d['매매당']=f'{x.mean()*100:+.2f}%';d['보유']=round(np.mean([q[1]-q[0] for q in tr]))
    d['해마다']=' '.join(f'{yy}:{(eq[np.flatnonzero(yT==yy)[-1]]/eq[np.flatnonzero(yT==yy)[0]-1]-1)*100:+.0f}' for yy in range(y0,y1+1));return d
rows.append(desc('SPY',SP[:,3]/SP[0,3],[]));Z0=np.zeros(T,bool);keep={}
def smat(l,k='v'):
    r=rank(AMT>=l,k);S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=1500);S[t[g],j[g]]=r[g].astype(int);return S
def acc(nm,S,K=10,ex=100,sc=3,st=.15,cool=20,c=.0015):
    eq,inv,tr=simf(S,Of,Cl,sec,(S>0).any(1),A,Z0,K,ex,sc,st,cool,c,SR,.0005,0);rows.append(desc(nm,eq,tr));return eq,tr
S5=smat(5e7);keep['main']=acc('★ 고정한 규칙(5천만↑ 10종목)',S5);acc('  비용 왕복 .6%',S5,c=.003);acc('  손절 없음',S5,st=0.);acc('  5종목 60위밖',S5,5,60,2);acc('  20종목 160위밖',S5,20,160,6);acc('  기울이기 없이 모델만',smat(5e7,'z'))
acc('1천만↑ 10종목',smat(1e7));acc('1억↑ 10종목',smat(1e8))
import numba as nb
@nb.njit
def rerank(S,keep):
    T,N=S.shape;o=np.zeros_like(S)
    for t in range(T):
        m=0
        for q in range(N):
            if S[t,q]>m:m=S[t,q]
        if m==0:continue
        f=np.full(m+1,-1,np.int32)
        for q in range(N):
            if S[t,q]>0 and keep[q]:f[S[t,q]]=q
        c=0
        for r in range(1,m+1):
            if f[r]>=0:c+=1;o[t,f[r]]=c
    return o
q_=[]
for sd in range(20):eq,inv,tr=simf(rerank(S5,np.random.default_rng(sd).random(N)<.7),Of,Cl,sec,(S5>0).any(1),A,Z0,10,100,3,.15,20,.0015,SR,.0005,0);p=perf(eq,yT,y0,y1);q_.append(p[:3])
print(pd.DataFrame(rows).to_string(index=False));q_=np.array(q_);sp=perf(SP[:,3]/SP[0,3],yT,y0,y1);print(f'종목 70% 무작위 20번: 연수익 가운데 {np.median(q_[:,0])*100:.1f}% (15% 값 {np.quantile(q_[:,0],.15)*100:.1f}), 샤프 {np.median(q_[:,1]):.2f}, 낙폭 {np.median(q_[:,2])*100:.0f}%, SPY보다 더 번 비율 {(q_[:,0]>sp[0]).mean()*100:.0f}%')
eq,tr=keep['main'];pd.DataFrame([(tick[a[2]],c2[a[0]],c2[a[1]],a[3],a[4]) for a in tr],columns=['s','buy','sell','r','why']).to_csv(f'fin/tr_{y0}_{y1}.csv',index=False);np.savez(f'fin/ev_{y0}_{y1}.npz',t=t,j=j,v=v,zm=zm,te=te,eq=eq,cal=c2,spy=SP[:,3])
