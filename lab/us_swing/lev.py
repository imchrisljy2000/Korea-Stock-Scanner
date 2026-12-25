"""고정한 장기 규칙 그대로 채점(NOTES.md). python3 lev.py <처음해> <끝해> <local|git>"""
import sys
CODE=open('fev2.py').read();H=CODE[:CODE.index("zm=zr(np.mean(P,0))")].replace("CONF=['Y20:l','Y20:X','Y20:L','ZM:l','ZM:X','ZM:L','YM:l','Z20:l']","CONF=['Y20:l','Y20:X','Y20:L','ZM:l','ZM:X','ZM:L','YM:l','Z20:l','ZL:l','ZL:X','ZL:L','YL:l','YL:X']");exec(H)
from core6 import siml;import numba as nb
zm=zr(np.mean(P,0));rw=row[te]
def ch(g,k):
    X_=np.load(f'{tg}_X{g}.npy',mmap_mode='r');c=list(np.load(f'{tg}_X{g}_c.npy').astype(str));x=np.asarray(X_[rw][:,c.index(k)] if len(rw)<9e6 else 0).astype('f4');return np.where(x==0,0,ndtri(np.clip(x/255-.002,.004,.996)))
q0=lambda x:np.nan_to_num(x);nzm=lambda *a:q0(np.nanmean(np.stack([np.where(x==0,np.nan,x) for x in a]),0))
mom,im,vol,lv=ch('1','m12_1'),ch('6','i_m12_1'),ch('1','vol250'),ch('3','lvV20');slow=nzm(-ch('C','c_iss3'),-ch('9','f_iss'),ch('C','c_ny'))+nzm(ch('9','f_gpa'),ch('C','c_fcfa'))+np.maximum(ch('9','f_rdp'),0)+.25*(mom+im)+.5*ch('A','a_sum4');slow_=zr(slow)
SPs=pd.Series(SP[:,3]);DN=(SPs<=SPs.rolling(200).mean()).to_numpy();VW=np.where(DN,1.5,.3)[t];v=zm+.35*slow_-VW*vol+.15*(mom+im+lv);v0=zm+.35*slow_-.3*vol+.15*(mom+im+lv);print('SPY가 200일선 아래였던 날',{yy:int((DN&(yT==yy)).sum()) for yy in range(y0,y1+1)});M_=np.load(f'{tg}_mc.npz');dyr=np.nan_to_num(M_['dy'][rw]);DYm=np.full((T,N),np.nan,np.float32);DYm[t,j]=M_['dy'][rw];DYm=np.array(pd.DataFrame(DYm).ffill(limit=60).fillna(0),np.float32)
if not sealed:DYm[:]=.018
R6={h:np.load(f'{tg}_R{h}.npy',mmap_mode='r')[rw]*100+(dyr if sealed else .018)*100*h/252 for h in(20,60,120)};Y6={h:np.load(f'{tg}_Y{h}.npy',mmap_mode='r')[rw] for h in(20,60,120)};q=pd.DataFrame(dict(d=t,v=v,z=zm,s=slow_,f=v-.35*slow_,o=v0))
def rank(m,k='v'):
    r=np.full(len(v),np.nan);r[m]=q[m].groupby('d')[k].rank(ascending=False,method='first').to_numpy();return r
def series(x,m):return pd.Series(x[m]).groupby(t[m]).mean().reindex(range(T)).to_numpy()
B={h:np.r_[SP[1+h:,0]/SP[1:T-h,0]-1,np.full(1+h,np.nan)]*100 for h in R6};print('기간',cal[gd[te]].min(),cal[gd[te]].max(),'배당수익률 평균 %.2f%%'%(dyr[AMT>=5e7].mean()*100))
for nm,s in(('장기 점수',v),('느린 점수만',slow_)):
    o=[]
    for h in(20,60,120):
        m=(AMT>=5e7)&np.isfinite(Y6[h]);d=pd.DataFrame(dict(d=t[m],a=s[m],b=Y6[h][m]));g=d.groupby('d');d['ra']=g.a.rank();d['rb']=g.b.rank();c=d.groupby('d').apply(lambda x:np.corrcoef(x.ra,x.rb)[0,1] if len(x)>100 else np.nan);o.append(f'{h}일 {c.mean():+.4f}(t{nw(c.to_numpy(),h):.1f}; '+' '.join(f'{a:+.3f}' for a in c.groupby(yT[c.index]).mean())+')')
    print('순위상관(고유)',nm,' | '.join(o))
rows=[]
for l in(5e7,1e8):
    r=rank(AMT>=l)
    for k in(10,15,20,30):
        d=dict(문턱=f'{l/1e6:.0f}M',상위=k)
        for h in(20,60,120):x=series(np.clip(R6[h],-95,300),(r<=k)&np.isfinite(R6[h]))-B[h];d[f'{h}일 SPY차']=f'{np.nanmean(x):+.2f}(t{nw(x,h):.1f}) '+'/'.join(f'{np.nanmean(x[yT==yy]) if np.isfinite(x[yT==yy]).any() else np.nan:+.1f}' for yy in range(y0,y1+1))
        m=(r<=k)&np.isfinite(R6[60]);d['60일 평균']=round(R6[60][m].mean(),1);d['승률']=round((R6[60][m]>.3).mean()*100);rows.append(d)
pd.set_option('display.width',300);print(pd.DataFrame(rows).to_string(index=False));A=(yT>=y0)&(yT<=y1);SR=np.nan_to_num(np.r_[0,SP[1:,3]/SP[:-1,3]-1]);t0=int(np.searchsorted(c2,y0*10000+101));W1=np.ones((T,N),np.float32);rows=[]
def desc(nm,eq,tr):
    p=perf(eq,yT,y0,y1);r=np.r_[0,eq[1:]/eq[:-1]-1];m=A&np.isfinite(r);x=pd.Series(SR[m]).rolling(5).sum()[4::5];y=pd.Series(r[m]).rolling(5).sum()[4::5];be=np.cov(x,y)[0,1]/x.var();al=y-be*x;d=dict(방식=nm,연수익=f'{p[0]*100:+.1f}%',샤프=round(p[1],2),낙폭=f'{p[2]*100:.0f}%',베타=round(be,2),알파=f'{al.mean()*5040:+.1f}%',정보=round(al.mean()/al.std()*50.4**.5,2) if al.std()>1e-9 else 0)
    if len(tr):x=np.array([q[3] for q in tr]);hh=np.array([q[1]-q[0] for q in tr]);d['매매']=len(x);d['승률']=round((x>0).mean()*100);d['매매당']=f'{x.mean()*100:+.1f}%';d['보유']=f'{hh.mean():.0f}({np.quantile(hh,.1):.0f}~{np.quantile(hh,.9):.0f})'
    d['해마다']=' '.join(f'{yy}:{(eq[np.flatnonzero(yT==yy)[-1]]/eq[np.flatnonzero(yT==yy)[0]-1]-1)*100:+.0f}' for yy in range(y0,y1+1));return d
def smat(l,k='v'):
    r=rank(AMT>=l,k);S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=1500);S[t[g],j[g]]=r[g].astype(int);return S
step=1 if sealed else 2
def acc(S,off=0,K=15,ex=100,mn=20,mx=126,sc=4,st=.25,c=.0015):
    rv=((np.arange(T)//step)-off)%(20//step)==0 if step==1 else ((np.arange(T)//2)-off)%10==0
    return siml(S,Of,Cl,DYm,W1,sec,rv,K,2*K,ex,mn,mx,sc,st,c,t0,np.full(T,mn,np.int64))[:3]
rows.append(desc('SPY',SP[:,3]/SP[0,3],[]));S5=smat(5e7)
def med(nm,S,**k):
    # 심사 날짜를 다섯 가지로 바꿔 낸 계좌를 똑같이 나눠 담은 것
    E=[];TR=[]
    for off in range(0,20//step if step==1 else 10,4 if step==1 else 2):e,_,tr=acc(S,off,**k);E.append(e);TR+=tr
    eq=np.mean([e/e[t0-1] for e in E],0);rows.append(desc(nm,eq,TR));return E,TR
E,TR=med('★ 고정한 장기 규칙(심사일 5갈래 평균)',S5)
for o_,e in enumerate(E):rows.append(desc(f'   갈래 {o_+1}',e,[]))
med('  약세장 규칙 없이',smat(5e7,'o'));med('  비용 .6%',S5,c=.003);med('  손절 없음',S5,st=0.);med('  20종목',S5,K=20,sc=5);med('  10종목',S5,K=10,sc=3);med('  느린 점수 빼고',smat(5e7,'f'));med('  느린 점수만',smat(5e7,'s'));med('  1억↑',smat(1e8))
exec(CODE[CODE.index("import numba as nb"):CODE.index("q_=[]")]);q_=[]
for sd in range(20):e,_,tr=acc(rerank(S5,np.random.default_rng(sd).random(N)<.7),sd%5);q_.append(perf(e,yT,y0,y1)[:3])
print(pd.DataFrame(rows).to_string(index=False));q_=np.array(q_);sp=perf(SP[:,3]/SP[0,3],yT,y0,y1);print(f'종목 70% 무작위 20번: 연수익 가운데 {np.median(q_[:,0])*100:.1f}% (15% 값 {np.quantile(q_[:,0],.15)*100:.1f}), 샤프 {np.median(q_[:,1]):.2f}, 낙폭 {np.median(q_[:,2])*100:.0f}%, SPY보다 더 번 비율 {(q_[:,0]>sp[0]).mean()*100:.0f}%')
pd.DataFrame([(tick[a[2]],c2[a[0]],c2[a[1]],a[3],a[4]) for a in TR],columns=['s','buy','sell','r','why']).to_csv(f'fin/ltr_{y0}_{y1}.csv',index=False);np.savez(f'fin/lev_{y0}_{y1}.npz',t=t,j=j,v=v,te=te,E=np.array(E),cal=c2,spy=SP[:,3])
