"""합친 표(전 종목 + 상장폐지 대형주)의 신호 계산: 기존 142개 + 새 신호(세부 업종, 업종 안 실적 번짐, 배당, 이익 수익률, 금리·유가 민감도, 신고가 뒤 날 수 등)"""
from panel import *
from wfeat import chunked,rows,shortf,rkv,peers5,cap,counts,View
import feat,earn,sys,time,gc
def industry(D):
    """야후 세부 업종(100여 개). 새로 붙인 종목은 가장 비슷하게 움직인 업종으로"""
    p=pd.read_parquet('dat/wprof.parquet').drop_duplicates('s').set_index('s');ind=p.industry.reindex(D.tick).fillna('').astype(str).to_numpy();sec=p.sector.reindex(D.tick).fillna('').astype(str).to_numpy()
    x=np.where(D.ok,np.clip(D.r1-D.mk[:,None],-.3,.3),np.nan).astype(np.float32);cnt=pd.Series(ind).value_counts();us=[u for u in cnt.index if u and cnt[u]>=6];A=np.stack([np.nan_to_num(np.nanmean(x[:,ind==u],1)) for u in us],1)
    s_of={u:pd.Series(sec[ind==u]).mode()[0] for u in us}
    for j in np.flatnonzero((ind=='')|~np.isin(ind,us)):
        g=np.isfinite(x[:,j])
        if g.sum()<100:continue
        a=A[g]-A[g].mean(0);b=x[g,j]-x[g,j].mean();c=(a*b[:,None]).sum(0)/np.sqrt((a**2).sum(0)*(b**2).sum()+1e-12);u=us[int(c.argmax())]
        if ind[j]=='' or ind[j] not in us:ind[j]=u
        if sec[j]=='':sec[j]=s_of[u]
    code={u:q for q,u in enumerate(us)};sc=sorted(set(sec));return np.array([code.get(u,-1) for u in ind]),us,np.array([sc.index(s) for s in sec]),sc
def indf(D,ic,ev):
    """세부 업종 안의 움직임. 자기 자신은 빼고 거래대금 제곱근으로 가중"""
    F={};n=ic.max()+1;w=np.where(D.ok,np.sqrt(np.maximum(D.amt,0)),0).astype(np.float32);C=D.Cf;on=np.zeros((D.N,n),np.float32);g=ic>=0;on[np.flatnonzero(g),ic[g]]=1
    def grp(v,ww=w):
        a=np.where(np.isfinite(v)&(ww>0),v,0)*ww;b=np.where(np.isfinite(v),ww,0);A=a@on;B=b@on;c=(np.isfinite(v)&(ww>0)).astype(np.float32)@on
        num=A[:,np.maximum(ic,0)]-a;den=B[:,np.maximum(ic,0)]-b;m=np.where((den>0)&(c[:,np.maximum(ic,0)]>=4)&g[None],num/np.where(den>0,den,1),np.nan);return F32(m)
    for k in(5,20,60,120):
        v=np.clip(C/sh(C,k)-1,-.6,1.5);m=grp(v);F[f'i_ret{k}']=m;F[f'i_rel{k}']=F32(v-m)
    v=np.clip(sh(C,21)/sh(C,252)-1,-.8,3);m=grp(v);F['i_m12_1']=m;F['i_rel12_1']=F32(v-m)
    # 업종 안에서 최근 20일에 실적을 낸 회사들의 반응(자기 제외)
    R=np.full((D.T,D.N),np.nan,np.float32);sd=roll(D.r1,60,'std',30)
    for j,L in ev.items():
        for t in L:
            x=np.nan_to_num(D.r1[t,j])-D.mk[t];R[t:t+20,j]=np.clip(x/max(np.nan_to_num(sd[t-1,j],nan=.02) if t else .02,.005),-8,8)
    a=np.where(np.isfinite(R)&D.ok,R,0);c=(np.isfinite(R)&D.ok).astype(np.float32);A=(a@on)[:,np.maximum(ic,0)]-a;B=(c@on)[:,np.maximum(ic,0)]-c;F['i_earn']=F32(np.where((B>=2)&g[None],A/np.where(B>0,B,1),np.nan))
    F['i_brd']=grp((C>roll(C,50)).astype(np.float32))
    return F
def divf(D):
    """배당: 최근 1년 배당수익률, 배당 늘림, 다음 배당락 예상일까지 남은 날"""
    d=pd.read_parquet('dat/wdiv.parquet');J={x:j for j,x in enumerate(D.tick)};d=d[d.s.isin(J)&(d.a>0)];T,N=D.T,D.N;y=np.zeros((T,N),np.float32);to=np.full((T,N),np.nan,np.float32);gr=to.copy();cd=D.cal
    raw=np.where(np.isfinite(D.Praw/D.k),D.Praw/D.k,np.nan)
    for s,g in d.groupby('s'):
        j=J[s];t=np.searchsorted(cd,g.d.str.replace('-','').astype(int).to_numpy());a=g.a.to_numpy(float);k=(t>0)&(t<T);t,a=t[k],a[k]
        if not len(t):continue
        o=np.argsort(t);t,a=t[o],a[o]
        for q,(x,v) in enumerate(zip(t,a)):
            y[x:x+252,j]+=v;p=np.flatnonzero(np.abs(t-(x-252))<=12)
            if len(p):gr[x:x+90,j]=np.log(v/a[p[-1]]) if a[p[-1]]>0 else np.nan
            e=t[q+1] if q+1<len(t) else min(T,x+300);nx=[u+252 for u in t[:q+1] if u+252>x+8]
            if nx:to[x:min(e,x+260),j]=np.clip(min(nx)-np.arange(x,min(e,x+260)),-10,70)
    return dict(d_yld=F32(np.where(y>0,y/raw,np.nan)),d_to=to,d_gr=gr)
def epsf(D,eps):
    """이익 수익률과 이익 증가: 분기 끝 60일 뒤부터 안다고 봄"""
    J={x:j for j,x in enumerate(D.tick)};x=eps[eps.s.isin(J)].sort_values(['s','d']);T,N=D.T,D.N;ep=np.full((T,N),np.nan,np.float32);gy=ep.copy();st=ep.copy();raw=np.where(D.k>0,D.Praw/D.k,np.nan)
    dd=(pd.to_datetime(x.d)+pd.Timedelta(days=60)).dt.strftime('%Y%m%d').astype(int).to_numpy();x=x.assign(t=np.searchsorted(D.cal,dd))
    for s,g in x.groupby('s'):
        j=J[s];t=g.t.to_numpy();e=g.e.to_numpy(float)
        for q in range(7,len(t)):
            if t[q]>=T:break
            z=t[q+1] if q+1<len(t) else T;z=min(z,t[q]+100,T);a=e[q-3:q+1].sum();b=e[q-7:q-3].sum();ep[t[q]:z,j]=a;gy[t[q]:z,j]=a-b;st[t[q]:z,j]=sum(e[q-r]>e[q-4-r] for r in range(4))
    return dict(v_ep=F32(ep/raw),v_dep=F32(gy/raw),v_up4=st)
def etc(v,D):
    """시장 요인 민감도 × 최근 요인 움직임, 신고가·신저가 뒤 날 수, 낙폭, 연속 상승 날 수"""
    F={};C=v.Cf;r=v.r1;m=D.mk
    def beta(f,n=120):
        f=np.where(np.isfinite(r),f[:,None],np.nan).astype(np.float32);return (roll(r*f,n)-roll(r,n)*roll(f,n))/(roll(f*f,n)-roll(f,n)**2+1e-9)
    for nm,e in(('tlt','TLT'),('gld','GLD'),('xle','XLE'),('hyg','HYG'),('krw','KRW=X'),('iwm','IWM'),('smh','SMH')):
        if e not in D.E:continue
        p=pd.Series(D.E[e][:,3]).ffill().to_numpy();f=np.r_[0,p[1:]/p[:-1]-1];f=np.nan_to_num(f)-m*0
        x=np.nan_to_num(f-np.nan_to_num(m)*(np.cov(f[250:],m[250:])[0,1]/m[250:].var() if False else 0));b=beta(x);F['b_'+nm]=F32(b);q=np.full(D.T,np.nan,np.float32);q[20:]=p[20:]/p[:-20]-1;F['bm_'+nm]=F32(b*q[:,None])
    H=v.H;T,N=C.shape
    hi=pd.DataFrame(C).rolling(250,min_periods=120).apply(lambda a:len(a)-1-np.argmax(a),raw=True,engine='numba').to_numpy();F['since_hi']=F32(hi);lo=pd.DataFrame(C).rolling(250,min_periods=120).apply(lambda a:len(a)-1-np.argmin(a),raw=True,engine='numba').to_numpy();F['since_lo']=F32(lo)
    F['dd60']=C/roll(C,60,'max',30)-1;F['dd120']=C/roll(C,120,'max',60)-1;u=(r>0).astype(np.float32);F['upd10']=roll(u,10,'sum');F['upd60']=roll(u,60,'mean');F['prc']=np.log(v.Praw)
    F['semi60']=roll(np.where(r<0,r*r,0).astype(np.float32),60)/(roll(r*r,60)+1e-9);F['kurt60']=roll(r,60,'kurt');F['ac20']=roll(r*sh(r,1),20)/(roll(r*r,20)+1e-9)
    V=v.V;x=np.log(V/roll(V,60));F['vp20']=F32(pd.DataFrame(r).rolling(20,min_periods=15).corr(pd.DataFrame(x)).to_numpy());F['vstd20']=roll(V,20,'std')/roll(V,20);F['hl20']=roll((v.H-v.L)/C,20)/(roll(np.abs(r),20)+1e-4)
    F['ret5_vr']=(C/sh(C,5)-1)*np.log(roll(V,5)/roll(V,60)+1e-3);F['ret20_vr']=(C/sh(C,20)-1)*np.log(roll(V,20)/roll(V,250)+1e-3)
    return {k:F32(z) for k,z in F.items()}
if __name__=='__main__':
    t0=time.time();seal='seal' in sys.argv;tg='ms' if seal else 'm';D=loadp(seal);D.k=D.k;i,j=rows(D);st=np.searchsorted(i,np.arange(D.T+1));say=lambda n,k:print(n,k,round(time.time()-t0),flush=True);say('줄',(len(i),D.T,D.N))
    ic,us,sc,sn=industry(D);np.savez(f'{tg}_ind.npz',ic=ic,us=np.array(us),sc=sc,sn=np.array(sn));say('업종',len(us))
    _,c1=chunked(D,i,j,st,lambda v,c:feat.tech(v),parts=4,path=f'{tg}_X1.npy');gc.collect();say('차트',len(c1))
    _,c2=chunked(D,i,j,st,lambda v,c:feat.secf(v)[0],parts=2,path=f'{tg}_X2.npy');say('업종 ETF',len(c2))
    sv,tv=finra(D);np.savez(f'{tg}_fin.npz',sv=sv,tv=tv);_,c3=chunked(D,i,j,st,lambda v,c:shortf(v,sv[:,c],tv[:,c]),parts=2,path=f'{tg}_X3.npy');del sv,tv;gc.collect();say('공매도',len(c3))
    ev=earn.events(D);eps=pd.read_parquet('dat/weps.parquet');G=counts(D)
    def ef(v,c):
        m={int(np.searchsorted(c,k)):x for k,x in ev.items() if c[0]<=k<=c[-1]};F=earn.efeat(v,m,eps,v.tick);F.update(earn.spread(F,v))
        for k,o in G.items():F[k+'_20']=roll(o[:,c],20,'sum',1);F[k+'_r']=roll(o[:,c],20,'sum',1)/(roll(o[:,c],250,'sum',60)/12.5+.5)
        return F
    _,c5=chunked(D,i,j,st,ef,parts=2,path=f'{tg}_X5.npy');say('실적',len(c5));del G;gc.collect()
    P=peers5(D);A=np.zeros((len(i),len(P)),np.uint8);c4=list(P)
    for q,k in enumerate(c4):
        z=np.zeros(len(i),np.uint8);rkv(P[k][i,j].astype(np.float32),st,z);A[:,q]=z
    np.save(f'{tg}_X4.npy',A);del P,A;gc.collect();say('무리',len(c4))
    X=[];c6=[]
    def put(F):
        for k in list(F):
            z=np.zeros(len(i),np.uint8);rkv(F.pop(k)[i,j].astype(np.float32),st,z);X.append(z);c6.append(k)
        gc.collect()
    put(indf(D,ic,ev));say('세부 업종',len(c6));put(divf(D));say('배당',len(c6));put(epsf(D,eps));say('이익',len(c6));Z,c7=chunked(D,i,j,st,lambda v,c:etc(v,D),parts=2)
    np.save(f'{tg}_X6.npy',np.concatenate([np.stack(X,1),Z],1));c6+=c7;say('그 밖',len(c6));np.savez(f'{tg}_idx.npz',i=i.astype(np.int32),j=j.astype(np.int32),c1=np.array(c1),c2=np.array(c2),c3=np.array(c3),c4=np.array(c4),c5=np.array(c5),c6=np.array(c6),tick=D.tick,cal=D.cal,memb=D.memb[i,j],ms=D.ms[i,j],first=D.first,isnew=D.isnew)
