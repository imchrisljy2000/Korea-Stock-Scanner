"""계좌 모의 운용: K칸에 똑같이 나눠 담고, 점수 순위가 떨어지면 팔고, 빈칸을 새 상위 종목으로 채움. 모두 다음 날 시가 체결, 편도 비용 c."""
from feat import *
@nb.njit
def sim(S,O,C,day,allow,out,K,exitr,maxh,stop,c,cashr):
    """S[t,j]: 순위(1이 가장 좋음, 0이면 자격 없음). day[t]: 점검하는 날. allow: 새로 사도 되는 날. out: 모두 파는 날"""
    T,N=S.shape;eq=np.ones(T);cash=1.;h=np.zeros(N);ent=np.zeros(N,np.int64);px=np.zeros(N);last=np.zeros(N);n=0;tr=[(0,0,0,0.)][:0];inv=np.zeros(T)
    for t in range(1,T):
        # 어제 종가 판단 → 오늘 시가 체결
        s=t-1
        for j in range(N):
            if h[j]>0:
                o=O[t,j] if np.isfinite(O[t,j]) else last[j];sell=False
                if out[s]:sell=True
                elif day[s] and (S[s,j]==0 or S[s,j]>exitr):sell=True
                elif maxh>0 and t-ent[j]>=maxh:sell=True
                elif stop>0 and last[j]<px[j]*(1-stop):sell=True
                if sell:cash+=h[j]*o*(1-c);tr.append((ent[j],t,j,o*(1-c)/(px[j]*(1+c))-1));h[j]=0;n-=1
        if day[s] and allow[s] and n<K:
            v=cash
            for j in range(N):
                if h[j]>0:v+=h[j]*(O[t,j] if np.isfinite(O[t,j]) else last[j])
            for r in range(1,int(K)+int(exitr)+1):
                if n>=K:break
                for j in range(N):
                    if S[s,j]==r:
                        if h[j]==0 and np.isfinite(O[t,j]) and r<=K+0:
                            a=min(v/K,cash/(1+c))
                            if a>v/K*.2:h[j]=a/O[t,j];cash-=a*(1+c);ent[j]=t;px[j]=O[t,j];last[j]=O[t,j];n+=1
                        break
        v=cash
        for j in range(N):
            if h[j]>0:
                if np.isfinite(C[t,j]):last[j]=C[t,j]
                v+=h[j]*last[j]
        cash+=max(cash,0)*cashr;eq[t]=v;inv[t]=1-cash/v
    return eq,inv,tr
def rankm(sig,ok):return np.nan_to_num(pd.DataFrame(np.where(ok&np.isfinite(sig),-sig,np.nan)).rank(axis=1,method='first').to_numpy()).astype(np.int32)
def perf(eq,yr,a,b):
    m=(yr>=a)&(yr<=b);i=np.flatnonzero(m);e=eq[i[0]-1:i[-1]+1];r=e[1:]/e[:-1]-1;y=len(r)/252;dd=(e/np.maximum.accumulate(e)-1).min();return (e[-1]/e[0])**(1/y)-1,r.mean()/r.std()*252**.5,dd
def line(D,name,eq,inv=None,tr=None,ps=((2005,2009),(2010,2018),(2019,2023))):
    d=dict(전략=name)
    for a,b in ps:
        g,s,m=perf(eq,D.yr,a,b);d[f'{a%100:02d}-{b%100:02d}']=f'{g*100:+5.1f}% 샤프{s:4.2f} 낙폭{m*100:4.0f}%'
    if tr is not None and len(tr):
        x=np.array([q[3] for q in tr]);h=np.array([q[1]-q[0] for q in tr]);d['매매']=f'{len(x)}번 승{(x>0).mean()*100:.0f} 평균{x.mean()*100:+.2f} 보유{h.mean():.0f}일'
    if inv is not None:d['투자비중']=round(float(inv[D.yr>=2005].mean()),2)
    return d
def go(D,sig,K=10,exitr=30,every=5,maxh=0,stop=0.,c=.0015,allow=None,out=None,ok=None):
    S=rankm(sig,D.ok if ok is None else ok);day=np.arange(D.T)%every==0;allow=np.ones(D.T,bool) if allow is None else allow;out=np.zeros(D.T,bool) if out is None else out
    return sim(S,D.O.astype('float64'),D.C.astype('float64'),day,allow,out,K,exitr,maxh,stop,c,0.)
