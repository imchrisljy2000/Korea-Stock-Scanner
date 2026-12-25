"""장기용 정답: 90·120일 뒤 실제(R)·고유(Y)·덜 뺀(Z) 수익. python3 mk120.py [seal]"""
from v3 import *;import sys,vneut
seal='seal' in sys.argv;tg='vs' if seal else 'v';D=V3(seal=seal);vneut.run(D,tg,hs=(90,120));del D;gc.collect()
z=np.load(f'{tg}_idx.npz');i,j,s=z['i'],z['j'],z['sec'].astype(int)+1;X1=np.load(f'{tg}_X1.npy',mmap_mode='r');c1=list(np.load(f'{tg}_X1_c.npy').astype(str));g=lambda k:X1[:,c1.index(k)].astype(np.float32)/255-.5
B=np.stack([g('beta'),g('atr'),g('vol250')],1);ns=s.max()+1;T=len(z['cal']);st=np.searchsorted(i,np.arange(T+1))
for h in(90,120):
    y=np.load(f'{tg}_R{h}.npy');u=np.full(len(i),np.nan,np.float32)
    for t in range(T-1-h):
        a,b=st[t],st[t+1]
        if b-a<200:continue
        v=y[a:b];m=np.isfinite(v);S=np.zeros((b-a,ns),np.float32);S[np.arange(b-a),s[a:b]]=1;A=np.concatenate([B[a:b],S],1)[m];w=np.clip(v[m],-.7,1.2);G=A.T@A+np.eye(A.shape[1])*.1;c=np.linalg.solve(G,A.T@w);q=np.full(b-a,np.nan,np.float32);q[m]=v[m]-A@c;u[a:b]=q
    np.save(f'{tg}_Z{h}.npy',u);print(h,round(float(np.nanstd(u)),4),flush=True)
