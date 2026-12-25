"""한 갈래 결과에 속지 않도록: 종목의 70%만 무작위로 남겨 여러 번 돌린 계좌의 가운데 값과 나쁜 쪽 값"""
from zz import *;import numba as nb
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
def smat(v,l=1e7):
    r,n=dayrank(v,AMT>=l);S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=1500);S[i[g],j[g]]=r[g];return S
def rob(nm,v,l=1e7,K=10,ex=80,al=None,mh=0,c=.0015,n=12,a0=2010,b0=2023,frac=.7,S=None,out=None,cr=None,ps=PS):
    S=smat(v,l) if S is None else S;al=A if al is None else al;q=[];pp=[]
    for sd in range(n):
        k=np.random.default_rng(sd).random(N)<frac;S1=rerank(S,k);eq,inv,tr=simx(S1,Of,Cl,D2,al&(yT>=a0),~A if out is None else out,K,ex,mh,c,SR if cr is None else cr,.0005,np.full(T,K));z=perf(eq,yT,a0,b0);b=ab(eq,a0,b0);q.append((z[0]*100,z[1],z[2]*100,b[0],b[1],b[2],inv[(yT>=a0)&(yT<=b0)].mean()*100,np.mean([x[3] for x in tr])*100 if len(tr) else 0,np.mean([x[1]-x[0] for x in tr]) if len(tr) else 0,len(tr)/(b0-a0+1)));pp.append([perf(eq,yT,x0,x1)[0]*100 for x0,x1 in ps])
    q=np.array(q);m=np.median(q,0);lo=np.quantile(q,.15,0);pm=np.median(np.array(pp),0)
    return dict(방식=nm,문턱=f'{l/1e6:.0f}M',연수익=f'{m[0]:.1f}({lo[0]:.1f})',샤프=f'{m[1]:.2f}({lo[1]:.2f})',낙폭=f'{m[2]:.0f}({lo[2]:.0f})',베타=round(m[3],2),알파=f'{m[4]:+.1f}({lo[4]:+.1f})',정보=f'{m[5]:.2f}({lo[5]:.2f})',비중=round(m[6]),매매당=round(m[7],2),보유=round(m[8]),한해매매=round(m[9]),기간='/'.join(f'{x:.0f}' for x in pm))
