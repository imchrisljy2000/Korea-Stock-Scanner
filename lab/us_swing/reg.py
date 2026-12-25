"""장세(변동성·추세)에 따라 종목과 지수를 오가는 방식"""
from vsum import *;from alpha import ab;from core2 import simx;from cond4 import feat
z=np.load('dev.npz',allow_pickle=True);ix=np.searchsorted(z['cal'],cal);ix=np.minimum(ix,len(z['cal'])-1);g_=z['cal'][ix]==cal;vix=np.where(g_,z['E_^VIX'][ix,3],np.nan);s=pd.Series(SPY[:,3].astype('f8'));ma=s.rolling(200).mean();dn=(s<=ma).to_numpy();SR=np.r_[0,s.to_numpy()[1:]/s.to_numpy()[:-1]-1];SR=np.nan_to_num(SR);vx=pd.Series(vix).ffill();v5=vx.rolling(5).mean().to_numpy();vx=vx.to_numpy()
def rmat(p,m=None):
    r,n=dayrank(p,m);S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=1500);S[i[g],j[g]]=r[g];return S
def desc(nm,eq,inv,tr,ps=PS):
    q=perf(eq,yT,2010,2023);B_,A,I=ab(eq);x=np.array([z[3] for z in tr]) if len(tr) else np.zeros(1);hh=np.array([z[1]-z[0] for z in tr]) if len(tr) else np.zeros(1);m=yT>=2010;d=dict(방식=nm,전체=f'{q[0]*100:+.1f}% {q[1]:.2f} {q[2]*100:.0f}%',베타=round(B_,2),알파=round(A,1),정보비율=round(I,2),매매=len(tr),승률=round((x>0).mean()*100),평균=round(x.mean()*100,2),보유=round(hh.mean()),종목비중=f'{inv[m].mean()*100:.0f}%')
    for a,b in ps:q=perf(eq,yT,a,b);z=ab(eq,a,b);d[f'{a%100}-{b%100}']=f'{q[0]*100:+.0f}% {q[1]:.2f} {q[2]*100:.0f}% α{z[1]:+.1f}'
    return d
def cond(p,ks=(10,20),l=0,h=20):
    r,n=dayrank(p,AMT>=l);o=[]
    for k in ks:
        w=(r<=k)&np.isfinite(R[h]);ct=np.bincount(i[w],minlength=T);a=np.where(ct>0,np.bincount(i[w],weights=np.clip(R[h][w],-.95,3),minlength=T)/np.maximum(ct,1),np.nan)*100-B[h]*100
        for nm,m in (('VIX<15',vx<15),('15~18',(vx>=15)&(vx<18)),('18~22',(vx>=18)&(vx<22)),('22~28',(vx>=22)&(vx<28)),('28↑',vx>=28),('200일선 위·VIX<20',~dn&(vx<20)),('200일선 위·VIX≥20',~dn&(vx>=20)),('200일선 아래',dn),('VIX≥20 또는 200일선 아래',dn|(vx>=20))):
            d=dict(상위=k,장세=nm)
            for x,y in PS+((2010,2023),):q=m&(yT>=x)&(yT<=y)&np.isfinite(a);d[f'{x%100}-{y%100}']=f'{np.nanmean(a[q]):+.2f}({nw(a[q],h//2):.1f}) {int(q.sum())*2}일' if q.sum()>15 else '-'
            o.append(d)
    return o
if __name__=='__main__':
    P='lgb_12345678';p=mix('+'.join(f'{P}_{k}_s0' for k in('Y20_b','YM_b','YM_x','YM_l','ZM_b')));print('SPY 대비 20일 초과(%)');print(pd.DataFrame(cond(p)).to_string(index=False));S=rmat(p);D2=np.arange(T)%2==0;o=[]
    q=perf(s.to_numpy(),yT,2010,2023);print('SPY',f'{q[0]*100:.1f}% {q[1]:.2f} {q[2]*100:.0f}%')
    hot=dn|(vx>=20);h18=dn|(vx>=18);h22=dn|(vx>=22);A=np.ones(T,bool)
    for K,ex in((10,80),(20,160)):
        for nm,al,ou in(('늘 종목',A,~A),('뜨거울 때만 새로 삼(VIX20/200일선)',hot,~A),('뜨거울 때만·식으면 다 팖',hot,~hot),('VIX18',h18,~A),('VIX22',h22,~A)):
            for mh in(0,):o.append(desc(f'{nm} {K}종목',*simx(S,Of,Cl,D2,al,ou,K,ex,mh,.0015,SR,.0005,np.full(T,K))))
        for mh in(20,40):o.append(desc(f'뜨거울 때만 {K}종목 최대 {mh}일',*simx(S,Of,Cl,D2,hot,~A,K,1500,mh,.0015,SR,.0005,np.full(T,K))))
    print(pd.DataFrame(o).to_string(index=False))
