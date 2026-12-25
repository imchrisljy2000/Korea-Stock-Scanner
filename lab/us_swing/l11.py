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
ref=base-.3*vol;acc('고정 규칙(손절 25%)',ref,st=.25);acc('손절 없음',ref);acc('손절 15%',ref,st=.15)
for w in(.6,1.,1.5):
    x=np.where(dn[i],w,.3);acc(f'200일선 아래면 저변동 {w}',base-x*vol,st=.25)
x=np.where(dn[i],1.,0);acc('200일선 아래면 저변동 .8+저베타 .5',base-np.where(dn[i],.8,.3)*vol-.5*x*be,st=.25)
pan=dn&(v10>1.05);x=np.where(pan[i],1.2,.3);acc('200일선 아래·VIX 오름이면 저변동 1.2',base-x*vol,st=.25)
cashacc('200일선 아래면 현금',ref,dn);cashacc('200일선 2% 아래면 현금',ref,s.to_numpy()<=ma*.98);cashacc('200일선 아래·VIX 10일 평균+10% 뒤 회복까지 현금',ref,pd.Series(np.where(dn&(v10>1.1),1.,np.where(~dn|(v10<1),0.,np.nan))).ffill().fillna(0).to_numpy()>0)
gc=(s60.rolling(50).mean()<s60.rolling(200).mean()).to_numpy();cashacc('50일선이 200일선 아래면 현금',ref,gc);cashacc('둘 다(값<200일선·50일선<200일선)면 현금',ref,gc&dn)
pd.set_option('display.width',240);print(pd.DataFrame(o).drop(columns=['비중'],errors='ignore').to_string(index=False))
