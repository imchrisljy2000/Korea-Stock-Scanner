"""빈자리 돈은 지수(SPY)에 넣어 두는 계좌 모의: 지정한 장세에만 새 종목을 삼"""
import numpy as np,numba as nb
@nb.njit
def simx(S,O,C,day,allow,out,K,exitr,maxh,c,cr,cx,slotmax):
    """cr[t]: 빈 돈의 하루 수익(지수), cx: 지수로 옮길 때 드는 편도 비용. slotmax[t]: 그날 종목에 쓸 수 있는 자리 수"""
    T,N=S.shape;eq=np.ones(T);cash=1.;h=np.zeros(N);ent=np.zeros(N,np.int64);px=np.zeros(N);last=np.zeros(N);n=0;tr=[(0,0,0,0.)][:0];inv=np.zeros(T)
    for t in range(1,T):
        s=t-1;c0=cash
        for j in range(N):
            if h[j]>0:
                o=O[t,j] if np.isfinite(O[t,j]) else last[j];sell=False
                if out[s]:sell=True
                elif day[s] and (S[s,j]==0 or S[s,j]>exitr):sell=True
                elif maxh>0 and t-ent[j]>=maxh:sell=True
                if sell:cash+=h[j]*o*(1-c);tr.append((ent[j],t,j,o*(1-c)/(px[j]*(1+c))-1));h[j]=0;n-=1
        if day[s] and allow[s] and n<slotmax[s]:
            v=cash
            for j in range(N):
                if h[j]>0:v+=h[j]*(O[t,j] if np.isfinite(O[t,j]) else last[j])
            for r in range(1,int(K)+1):
                if n>=slotmax[s]:break
                for j in range(N):
                    if S[s,j]==r:
                        if h[j]==0 and np.isfinite(O[t,j]):
                            a=min(v/K,cash/(1+c))
                            if a>v/K*.2:h[j]=a/O[t,j];cash-=a*(1+c);ent[j]=t;px[j]=O[t,j];last[j]=O[t,j];n+=1
                        break
        cash-=abs(cash-c0)*cx                         # 지수를 사고판 비용
        cash*=1+cr[t]
        v=cash
        for j in range(N):
            if h[j]>0:
                if np.isfinite(C[t,j]):last[j]=C[t,j]
                v+=h[j]*last[j]
        eq[t]=v;inv[t]=1-cash/v
    return eq,inv,tr
