"""60일 비대칭(skew60)·뾰족함(kurt60)을 창마다 정확히 다시 계산(판다스의 이어 계산은 큰 값이 지나간 뒤 오차가 남음). python3 fixsk.py [seal]"""
from v3 import *;import sys,numba as nb;from wfeat import rkv
@nb.njit(parallel=True)
def exact(a,w,mp):
    T,N=a.shape;S=np.full((T,N),np.nan,np.float32);K=np.full((T,N),np.nan,np.float32)
    for j in nb.prange(N):
        for t in range(mp-1,T):
            n=0;m=0.
            for q in range(max(0,t-w+1),t+1):
                x=a[q,j]
                if np.isfinite(x):n+=1;m+=x
            if n<mp:continue
            m/=n;b2=b3=b4=0.
            for q in range(max(0,t-w+1),t+1):
                x=a[q,j]
                if np.isfinite(x):d=x-m;b2+=d*d;b3+=d*d*d;b4+=d*d*d*d
            if b2/n<1e-10:continue
            g1=(b3/n)/(b2/n)**1.5;S[t,j]=g1*np.sqrt(n*(n-1.))/(n-2.);g2=(b4/n)/(b2/n)**2-3.;K[t,j]=(n-1.)/((n-2.)*(n-3.))*((n+1.)*g2+6.)
    return S,K
seal='seal' in sys.argv;tg='vs' if seal else 'v';D=V3(seal=seal);z=np.load(f'{tg}_idx.npz');i,j=z['i'].astype(np.int64),z['j'].astype(np.int64);st=np.searchsorted(i,np.arange(D.T+1));assert D.T==len(z['cal']),(D.T,len(z['cal']))
S,K=exact(D.r1,60,48)
for g,k,v in((1,'skew60',S),(6,'kurt60',K)):
    c=list(np.load(f'{tg}_X{g}_c.npy').astype(str));u=np.zeros(len(i),np.uint8);rkv(v[i,j].astype(np.float32),st,u);X=np.load(f'{tg}_X{g}.npy',mmap_mode='r+');q=c.index(k);old=np.array(X[:,q]);X[:,q]=u;X.flush();print(k,'전과의 상관',round(np.corrcoef(old,u)[0,1],3))
