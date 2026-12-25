"""마지막 규칙 그대로의 계좌: 순위 밖 매도, 손절 뒤 쉬는 기간, 업종 상한, 위험할 때 모두 팔기(빈 돈의 수익 cr은 바깥에서 정함)"""
import numpy as np,numba as nb
@nb.njit
def simf(S,O,C,sec,day,allow,out,K,exitr,scap,stop,cool,c,cr,cx,maxh=0):
    T,N=S.shape;eq=np.ones(T);cash=1.;h=np.zeros(N);ent=np.zeros(N,np.int64);px=np.zeros(N);last=np.zeros(N);flag=np.zeros(N,np.bool_);ban=np.zeros(N,np.int64);n=0;tr=[(0,0,0,0.,0)][:0];inv=np.zeros(T);ns=np.zeros(64,np.int64);hold=np.zeros(4096,np.int64);nh=0;lim=int(K)*(4 if scap>0 else 2)
    for t in range(1,T):
        s=t-1;c0=cash;m=0
        for q in range(nh):
            j=hold[q];o=O[t,j] if np.isfinite(O[t,j]) else last[j];why=0
            if out[s]:why=1
            elif flag[j]:why=2
            elif day[s] and (S[s,j]==0 or S[s,j]>exitr):why=3
            elif maxh>0 and t-ent[j]>=maxh:why=4
            if why:
                cash+=h[j]*o*(1-c);tr.append((ent[j],t,j,o*(1-c)/(px[j]*(1+c))-1,why));h[j]=0;n-=1;ns[sec[j]]-=1;flag[j]=False
                if why==2:ban[j]=t+cool
            else:hold[m]=j;m+=1
        nh=m
        if day[s] and allow[s] and n<K:
            v=cash
            for q in range(nh):j=hold[q];v+=h[j]*(O[t,j] if np.isfinite(O[t,j]) else last[j])
            cand=np.full(lim+1,-1,np.int64)
            for j in range(N):
                if 0<S[s,j]<=lim:cand[S[s,j]]=j
            for r in range(1,lim+1):
                if n>=K:break
                j=cand[r]
                if j<0 or h[j]>0 or ban[j]>t or not np.isfinite(O[t,j]):continue
                if scap>0 and ns[sec[j]]>=scap:continue
                a=min(v/K,cash/(1+c))
                if a>v/K*.2:h[j]=a/O[t,j];cash-=a*(1+c);ent[j]=t;px[j]=O[t,j];last[j]=O[t,j];n+=1;ns[sec[j]]+=1;hold[nh]=j;nh+=1;flag[j]=False
        cash-=abs(cash-c0)*cx;cash*=1+cr[t];v=cash
        for q in range(nh):
            j=hold[q]
            if np.isfinite(C[t,j]):last[j]=C[t,j]
            v+=h[j]*last[j]
            if stop>0 and last[j]/px[j]-1<=-stop:flag[j]=True
        eq[t]=v;inv[t]=1-cash/v
    return eq,inv,tr
