"""정규 점수(z)로 섞기: 모델 z + 무게×성질 z. 성질 z는 한 번 만들어 둠"""
from reg import *;import mdl,os
from scipy.special import ndtri
from tt import series
def zr(v):
    """날마다 순위 → 정규 점수(높을수록 좋음). 빈칸은 nan"""
    o=np.full(len(v),np.nan,np.float32);g=np.flatnonzero(np.isfinite(v));q=pd.DataFrame(dict(d=i[g],v=v[g])).groupby('d').v;o[g]=ndtri(((q.rank(method='first')-.5)/q.transform('size')).to_numpy());return o
def ch(g,k):
    f=f'zc/{g}_{k}.npy'
    if os.path.exists(f):return np.load(f)
    os.makedirs('zc',exist_ok=True);X=np.load(f'v_X{g}.npy',mmap_mode='r');c=list(np.load(f'v_X{g}_c.npy').astype(str));v=np.asarray(X[:,c.index(k)]).astype('f4');z=np.where(v==0,0,ndtri(np.clip(v/255-.002,.004,.996))).astype(np.float32);np.save(f,z);return z
def zm(names):
    """모델들을 z로 평균한 뒤 다시 z로"""
    f=f'zc/m_{abs(hash(names))}.npy';a=[zr(np.load(f'v_p_{x}.npy')) for x in names.split('+')];return zr(np.nanmean(np.stack(a),0)) if len(a)>1 else a[0]
A=np.ones(T,bool);D2=np.arange(T)%2==0;b20=B[20]*100
def score(nm,v,l=1e7,ks=(10,20),ports=((10,80),(20,160)),a0=2010,b0=2023,ps=PS,c=.0015):
    r,n=dayrank(v,AMT>=l);d=dict(방식=nm,문턱=f'{l/1e6:.0f}M')
    for k in ks:
        a,_,_=series(r,k,20);x=a-b20;m=(yT>=a0)&(yT<=b0)&np.isfinite(x)&np.isfinite(b20);be=np.polyfit(b20[m],a[m],1)[0];al=a-be*b20;d[f'SPY차{k}']=f'{np.nanmean(x[m]):+.2f}({nw(x[m],10):.1f})';d[f'알파{k}']=f'{np.nanmean(al[m]):+.2f}({nw(al[m],10):.1f}) β{be:.2f}'
    if ports:
        S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=1500);S[i[g],j[g]]=r[g]
        for K,ex in ports:
            eq,inv,tr=simx(S,Of,Cl,D2,A&(yT>=a0),~A,K,ex,0,c,SR,.0005,np.full(T,K));q=perf(eq,yT,a0,b0);b_=ab(eq,a0,b0);d[f'{K}종목 계좌']=f'{q[0]*100:+.1f}% {q[1]:.2f} {q[2]*100:.0f}% α{b_[1]:+.1f} IR{b_[2]:.2f} '+'/'.join(f'{perf(eq,yT,x0,x1)[0]*100:.0f}' for x0,x1 in ps)
    return d
