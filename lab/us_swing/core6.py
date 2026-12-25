"""장기 계좌: 전액을 K종목에 나눔(지수·현금 없음). 최소 보유 mn일, 최대 mx일. 한 달에 한 번(여러 날로 나눈 조각) 심사해 순위 밖이면 팔고 바로 다음 종목으로. 배당은 날마다 dy/252만큼 쌓음"""
import numpy as np,numba as nb
@nb.njit
def siml(S,O,C,DY,W,sec,rev,K,buyr,exitr,mn,mx,scap,stop,c,t0,mv):
    """mv[t]: t일에 산 종목의 최소 보유 일수. S 순위(1=최고), rev[t]: 심사하는 날. W[t,j]: 한 자리의 상대 무게(1=같은 금액). 자리가 비면 다음 날 바로 채움(심사일이 아니어도, 순위가 있는 가장 가까운 날 기준)"""
    T,N=S.shape;eq=np.ones(T);cash=1.;h=np.zeros(N);ent=np.zeros(N,np.int64);px=np.zeros(N);last=np.zeros(N);flag=np.zeros(N,np.bool_);n=0;tr=[(0,0,0,0.,0)][:0];ns=np.zeros(64,np.int64);hold=np.zeros(4096,np.int64);nh=0;inv=np.zeros(T);dv=np.zeros(N);turn=0.
    for t in range(t0,T):
        s=t-1;hasr=False
        for q in range(N):
            if S[s,q]>0:hasr=True;break
        m=0
        for q in range(nh):
            j=hold[q];o=O[t,j] if np.isfinite(O[t,j]) else last[j];a=t-ent[j];why=0
            if not np.isfinite(C[s,j]) and a>5 and not np.isfinite(O[t,j]):why=5
            elif flag[j]:why=2
            elif a>=mx:why=4
            elif rev[s] and hasr and a>=mv[ent[j]] and (S[s,j]==0 or S[s,j]>exitr):why=3
            if why:cash+=h[j]*o*(1-c);turn+=h[j]*o;tr.append((ent[j],t,j,(o*(1-c)+dv[j])/(px[j]*(1+c))-1,why));h[j]=0;n-=1;ns[sec[j]]-=1;flag[j]=False
            else:hold[m]=j;m+=1
        nh=m
        if hasr and n<K:
            v=cash
            for q in range(nh):j=hold[q];v+=h[j]*(O[t,j] if np.isfinite(O[t,j]) else last[j])
            lim=int(K)*6;cand=np.full(lim+1,-1,np.int64)
            for j in range(N):
                if 0<S[s,j]<=lim:cand[S[s,j]]=j
            for r in range(1,min(lim,buyr)+1):
                if n>=K:break
                j=cand[r]
                if j<0 or h[j]>0 or not np.isfinite(O[t,j]):continue
                if scap>0 and ns[sec[j]]>=scap:continue
                a=min(cash/(K-n)*min(W[s,j],1.6),cash/(1+c)) if n<K-1 else cash/(1+c);a=min(a,v/K*2.)
                if a>v/K*.1:h[j]=a/O[t,j];cash-=a*(1+c);ent[j]=t;px[j]=O[t,j];last[j]=O[t,j];dv[j]=0.;n+=1;ns[sec[j]]+=1;hold[nh]=j;nh+=1;flag[j]=False
        v=cash
        for q in range(nh):
            j=hold[q]
            if np.isfinite(C[t,j]):last[j]=C[t,j]
            d=last[j]*DY[t,j]/252.;dv[j]+=d;cash+=h[j]*d;v+=h[j]*last[j]+h[j]*d
            if stop>0 and last[j]/px[j]-1<=-stop:flag[j]=True
        eq[t]=v;inv[t]=1-cash/v
    return eq,inv,tr,turn
