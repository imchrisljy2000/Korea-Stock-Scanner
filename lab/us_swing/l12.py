"""금융위기까지 넣은 2007~2023년(17년)으로 위험 줄이기 방식 비교: 종목 안에서 피하기(잔잔한 종목으로) / 현금으로 피하기"""
from l5 import *
idx=np.load('fin/idx.npz');P=[]
for c in('Y20_l','Y20_X','Y20_L','ZM_l','ZM_X','ZM_L','YM_l','Z20_l','ZL_l','ZL_X','ZL_L','YL_l','YL_X'):
    p=np.full(len(i),np.nan,np.float32)
    for y in(2007,2008,2009):w=np.load(f'fin/p_{c}_{y}_0.npz');p[idx['row'][w['te']]]=w['p']
    P.append(zr(p))
zc=zr(np.mean(P,0));z=zm(mdl.H5);z=np.where(np.isfinite(z),z,zc);slow=SL['발행·환원']+SL['이익력']+SL['연구개발']+.5*SL['모멘텀']+.5*SL['실적반응'];sl=zr(np.where(np.isfinite(z),slow,np.nan));be=ch('1','beta')
v10=(pd.Series(vx)/pd.Series(vx).rolling(10).mean()).to_numpy();P2=((2007,2009),(2010,2014),(2015,2018),(2019,2023));o=[];base=z+.35*sl+.15*(mom+im+lv)
q=perf(s.to_numpy(),yT,2007,2023);print('SPY',f'{q[0]*100:.1f}% {q[1]:.2f} {q[2]*100:.0f}%',[round(perf(s.to_numpy(),yT,a,b)[0]*100) for a,b in P2])
from core6 import siml
s60=pd.Series(s);ma=s60.rolling(200).mean().to_numpy();below=(s.to_numpy()<=ma)
def acc(nm,v,cash=None,**k):
    S=smat(v,5e7);o.append(dict(방식=nm)|ltacc(S,k.pop('K',15),30,k.pop('ex',100),20,sc=4,a0=2007,n=10,ps=P2,**k))
def cashacc(nm,v,out,K=15,st_=.25):
    # 현금으로 피하기: 피하는 날에는 순위표를 비우고(새로 안 삼) 모두 팜
    S=smat(v,5e7);q=[];pp=[];t0=int(np.searchsorted(cal,20070101))
    for sd in range(10):
        S1=rerank(S,np.random.default_rng(sd).random(N)<.7);e=np.ones(T);seg=np.flatnonzero(np.r_[True,out[1:]!=out[:-1]]);eq,_,tr,_=siml(S1,Of,Cl,DYm,W1,sec,np.roll(RV,2*(sd%10)),K,30,100,20,126,4,st_,.0015,t0,np.full(T,20,np.int64));r=np.r_[0,eq[1:]/eq[:-1]-1];o1=np.r_[True,out[:-1]];o2=np.r_[True,o1[:-1]];r=np.where(o1,0,r);r=r-np.where(o1!=o2,.0015,0);e=np.cumprod(1+r);p_=perf(e,yT,2007,2023);b=ab(e,2007,2023);q.append((p_[0]*100,p_[1],p_[2]*100,b[0],b[1],b[2]));pp.append([perf(e,yT,x,y)[0]*100 for x,y in P2])
    m=np.median(np.array(q),0);o.append(dict(방식=nm,연수익=f'{m[0]:.1f}',샤프=f'{m[1]:.2f}',낙폭=round(m[2]),베타=round(m[3],2),알파=round(m[4],1),정보=round(m[5],2),기간='/'.join(f'{x:.0f}' for x in np.median(np.array(pp),0))))
ref=base-.3*vol;iv=ch('1','ivol60')
def reg(m,w,b_=0,c=.3,extra=0):x=np.where(m[i],w,c);return base-x*vol-np.where(m[i],b_,0)*be+np.where(m[i],extra,0)*sl
sp=s.to_numpy();m2=sp<=ma*.98;m3=pd.Series(np.where(sp<=ma*.98,1.,np.where(sp>=ma*1.0,0.,np.nan))).ffill().fillna(0).to_numpy()>0;gc=(s60.rolling(50).mean()<s60.rolling(200).mean()).to_numpy()
for w in(1.25,1.5,2,3):acc(f'200일선 아래면 저변동 {w}',reg(dn,w),st=.25)
acc('200일선 2% 아래면 저변동 1.5',reg(m2,1.5),st=.25);acc('200일선 2% 아래~회복 저변동 1.5',reg(m3,1.5),st=.25);acc('50일선<200일선이면 저변동 1.5',reg(gc,1.5),st=.25);acc('둘 중 하나면 저변동 1.5',reg(gc|dn,1.5),st=.25)
acc('200일선 아래 저변동 1.5+저베타 .5',reg(dn,1.5,.5),st=.25);acc('200일선 아래 저변동 1.5·손절 없음',reg(dn,1.5));acc('200일선 아래 저변동 1.5·평소 .5',reg(dn,1.5,0,.5),st=.25);acc('200일선 아래 저변동 1.5·평소 .15',reg(dn,1.5,0,.15),st=.25);acc('늘 저변동 1.0',base-1.*vol,st=.25);acc('늘 저변동 .6',base-.6*vol,st=.25)
for K in(10,20):acc(f'200일선 아래 저변동 1.5 {K}종목',reg(dn,1.5),st=.25,K=K)
acc('200일선 아래 저변동 1.5 비용 .6%',reg(dn,1.5),st=.25,c=.003)
pd.set_option('display.width',240);print(pd.DataFrame(o).drop(columns=['비중'],errors='ignore').to_string(index=False))
