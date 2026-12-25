"""마지막 규칙 다듬기: 종목 수·매도 순위·손절 뒤 쉬기·업종 상한·위험 규칙(튼튼한 값, 1천만·5천만·1억 달러)"""
from robu import *;from core5 import simf;import time
t0=time.time();pd.set_option('display.width',330);z=zm(getattr(mdl,sys.argv[1]));mom,im,vol,lv=ch('1','m12_1'),ch('6','i_m12_1'),ch('1','vol250'),ch('3','lvV20');v=z-.3*vol+.15*(mom+im+lv)
sec=np.zeros(N,np.int64);sec[j]=np.load('v_idx.npz')['sec']+2;v10=(pd.Series(vx)/pd.Series(vx).rolling(10).mean()).to_numpy();RISK=(dn&(v10>1.1));AL=~dn|(v10<1);CASH=np.zeros(T)
def rf(nm,S,K,ex,sc=0,st=0.,cool=0,risk=0,c=.0015,n=8,a0=2010,b0=2023,mh=0):
    q=[];pp=[]
    for sd in range(n):
        S1=rerank(S,np.random.default_rng(sd).random(N)<.7);eq,inv,tr=simf(S1,Of,Cl,sec,D2,(AL if risk else A)&(yT>=a0),RISK if risk else ~A,K,ex,sc,st,cool,c,CASH if risk==2 else SR,.0005,mh);p_=perf(eq,yT,a0,b0);b=ab(eq,a0,b0);x=np.array([a[3] for a in tr]);q.append((p_[0]*100,p_[1],p_[2]*100,b[0],b[1],b[2],(x>0).mean()*100,x.mean()*100,len(x)/14,np.mean([a[1]-a[0] for a in tr])));pp.append([perf(eq,yT,x0,x1)[0]*100 for x0,x1 in PS])
    m=np.median(np.array(q),0);lo=np.quantile(np.array(q),.15,0);return dict(방식=nm,연수익=f'{m[0]:.1f}({lo[0]:.1f})',샤프=f'{m[1]:.2f}({lo[1]:.2f})',낙폭=round(m[2]),베타=round(m[3],2),알파=round(m[4],1),정보=round(m[5],2),승률=round(m[6]),매매당=round(m[7],2),한해매매=round(m[8]),보유=round(m[9]),기간='/'.join(f'{x:.0f}' for x in np.median(np.array(pp),0)))
if __name__=='__main__':
    o=[]
    for l in(1e7,5e7,1e8):
        S=smat(v,l);L_=f'{l/1e6:.0f}M'
        for K,ex in((5,40),(5,80),(5,160),(10,80),(10,160),(10,320),(15,160),(20,160)):o.append(rf(f'{L_} {K}종목 {ex}위밖 손절15 쉼20 업종{max(2,K*3//10)}',S,K,ex,max(2,K*3//10),.15,20))
        for nm,k in(('손절 없음',dict(sc=3)),('손절15 쉼0',dict(sc=3,st=.15)),('손절20 쉼20',dict(sc=3,st=.2,cool=20)),('손절15 쉼10',dict(sc=3,st=.15,cool=10)),('업종 상한 없음',dict(st=.15,cool=20)),('위험 때 SPY',dict(sc=3,st=.15,cool=20,risk=1)),('위험 때 현금',dict(sc=3,st=.15,cool=20,risk=2)),('비용 .6%',dict(sc=3,st=.15,cool=20,c=.003))):o.append(rf(f'{L_} 10종목 160위밖 {nm}',S,10,160,**k))
    print(pd.DataFrame(o).to_string(index=False));print(time.time()-t0)
