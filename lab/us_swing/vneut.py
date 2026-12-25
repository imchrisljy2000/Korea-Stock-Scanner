"""3판 고유 수익(날마다 크기·베타·변동성·모멘텀·최근 등락·업종 ETF를 회귀로 뺌)과 실제 수익"""
from v3 import *
import sys
def run(D,tg,hs=(1,2,3,5,10,20,30,40,60)):
    z=np.load(f'{tg}_idx.npz');i,j,s=z['i'],z['j'],z['sec'].astype(int)+1;X1=np.load(f'{tg}_X1.npy',mmap_mode='r');c1=list(np.load(f'{tg}_X1_c.npy').astype(str));B=np.stack([X1[:,c1.index(k)].astype(np.float32)/255-.5 for k in('beta','amt','atr','m12_1','ret20','gap200')],1);ns=s.max()+1;st=np.searchsorted(i,np.arange(D.T+1))
    bad=np.array([x[0]=='Z' and x[2:4]=='ZZ' for x in D.tick])[j]
    for h in hs:
        o=np.full((D.T,D.N),np.nan,np.float32);o[:-1-h]=D.Of[1+h:]/D.Of[1:D.T-h]-1;o[~np.isfinite(sh(D.O,-1))]=np.nan;y=o[i,j];del o;y[bad]=np.nan;y=np.clip(y,-.97,4);u=np.full(len(i),np.nan,np.float32)
        for t in range(D.T-1-h):
            a,b=st[t],st[t+1]
            if b-a<200:continue
            v=y[a:b];g=np.isfinite(v);S=np.zeros((b-a,ns),np.float32);S[np.arange(b-a),s[a:b]]=1;A=np.concatenate([B[a:b],S],1)[g];w=np.clip(v[g],-.6,.8);G=A.T@A+np.eye(A.shape[1])*.1;c=np.linalg.solve(G,A.T@w);q=np.full(b-a,np.nan,np.float32);q[g]=v[g]-A@c;u[a:b]=q
        np.save(f'{tg}_Y{h}.npy',u);np.save(f'{tg}_R{h}.npy',y);print(h,round(float(np.nanstd(u)),4),flush=True)
if __name__=='__main__':
    seal='seal' in sys.argv;D=V3(seal=seal);run(D,'vs' if seal else 'v');tg='vs' if seal else 'v'
    np.savez(f'{tg}_px.npz',Of=D.Of,O=D.O,C=D.C,atr=D.atr,amt=D.amt.astype(np.float32),raw=D.Praw,last=D.last,tick=D.tick,cal=D.cal,mk=D.mk,**{'E_'+k:D.E[k] for k in('SPY','QQQ','RSP','IWM','MDY')})
