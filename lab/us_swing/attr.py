"""덤으로 보는 비교(규칙은 바꾸지 않음): 모델 없이 기울이기만, 후보 아무거나, 와 견줘 모델 몫이 있는지"""
import numpy as np,pandas as pd,sys
from scipy.special import ndtri
from core5 import simf
from port import perf
y0,y1=int(sys.argv[1]),int(sys.argv[2]);sealed=y0>=2024;tg='vs' if sealed else 'v';z=np.load(f'fin/ev_{y0}_{y1}.npz');t,j,v,zm,te,cal=(z[k] for k in('t','j','v','zm','te','cal'));yT=cal//10000;b=np.load(f'{tg}_idx.npz');PX=np.load(f'{tg}_px.npz');Of,Cl=PX['Of'].astype('f8'),PX['C'].astype('f8');T,N=Of.shape;A_=PX['amt'][t,j]>=5e7;sec=np.zeros(N,np.int64);sec[j]=b['sec'][np.load('fin/idx.npz')['row'][te]]+2;SR=np.nan_to_num(np.r_[0,z['spy'][1:]/z['spy'][:-1]-1]);al=(yT>=y0)&(yT<=y1)
def run(s):
    q=pd.DataFrame(dict(d=t,s=s))[A_].groupby('d').s.rank(ascending=False,method='first');S=np.zeros((T,N),np.int32);S[t[A_],j[A_]]=q.to_numpy().astype(int);eq,inv,tr=simf(S,Of,Cl,sec,(S>0).any(1),al,np.zeros(T,bool),10,100,3,.15,20,.0015,SR,.0005,0);p=perf(eq,yT,y0,y1);return f'{p[0]*100:+.1f}% 샤프 {p[1]:.2f} 낙폭 {p[2]*100:.0f}% 매매 {len(tr)}'
print('규칙',run(v));print('모델 없이 기울이기만(모멘텀·업종·공매도·저변동)',run(v-zm));print('순위를 거꾸로(가장 나쁜 점수)',run(-v))
rng=np.random.default_rng(0);x=[]
for k in range(20):
    # 종목마다 정한 난수가 천천히 바뀌게 해 보유 기간을 비슷하게
    u=rng.normal(size=(T//25+2,N));w=(t%25)/25;x.append(run(u[t//25,j]*np.sqrt(1-w)+u[t//25+1,j]*np.sqrt(w)))
print('아무거나 20번 연수익',sorted(float(a.split('%')[0]) for a in x))
