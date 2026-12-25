"""덜 뺀 정답: Z(베타·변동성·업종만 뺌), V(Z를 그 종목 변동성으로 나눔). 꾸러미에 더함"""
from v3 import *;import sys
tg='vs' if 'seal' in sys.argv else 'v'
z=np.load(f'{tg}_idx.npz');i,j,s=z['i'],z['j'],z['sec'].astype(int)+1;X1=np.load(f'{tg}_X1.npy',mmap_mode='r');c1=list(np.load(f'{tg}_X1_c.npy').astype(str));g=lambda k:X1[:,c1.index(k)].astype(np.float32)/255-.5
B=np.stack([g('beta'),g('atr'),g('vol250')],1);ns=s.max()+1;T=len(z['cal']);st=np.searchsorted(i,np.arange(T+1));atr=np.load(f'{tg}_px.npz')['atr'][i,j]
for h in(5,10,20,40,60):
    y=np.load(f'{tg}_R{h}.npy');u=np.full(len(i),np.nan,np.float32)
    for t in range(T-1-h):
        a,b=st[t],st[t+1]
        if b-a<200:continue
        v=y[a:b];m=np.isfinite(v);S=np.zeros((b-a,ns),np.float32);S[np.arange(b-a),s[a:b]]=1;A=np.concatenate([B[a:b],S],1)[m];w=np.clip(v[m],-.6,.8);G=A.T@A+np.eye(A.shape[1])*.1;c=np.linalg.solve(G,A.T@w);q=np.full(b-a,np.nan,np.float32);q[m]=v[m]-A@c;u[a:b]=q
    np.save(f'{tg}_Z{h}.npy',u);np.save(f'{tg}_V{h}.npy',np.clip(u/atr/np.sqrt(h),-8,8).astype(np.float32));print(h,float(np.nanstd(u)),flush=True)
