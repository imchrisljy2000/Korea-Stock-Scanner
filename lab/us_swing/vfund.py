"""시점별(그때 알려진 그대로) 재무·8-K 사건·기관 보유 신호. 없어진 회사까지 같은 방식.  python3 vfund.py [seal]
묶음 9 재무, A 8-K(실적 발표일·사건 수), B 기관 보유(13F)"""
from v3 import *
from vmap import norm,Map
from wfeat import rkv
import sys,time
DAY=lambda s:pd.to_datetime(s,errors='coerce').to_numpy().astype('datetime64[D]').astype(np.int64)
def cikmap(D):
    """회사 번호(CIK) → [(j,t0,t1)]. 그 시절 기호와 기간이 겹치는 것으로 짝지음"""
    z=pd.read_parquet('dat/zid.parquet');z['a']=DAY(z.a);z['b']=DAY(z.b);G={}
    for c,t,a,b,n in zip(z.cik.astype(str),z.ticker.astype(str),z.a,z.b,z.n):G.setdefault(norm(t),[]).append((a,b,c,n))
    x=pd.read_parquet('dat/zcus.parquet');x=x[x.cik.astype(str).str.isdigit()];x['a']=DAY(x.a);x['b']=DAY(x.b)
    for c,t,a,b in zip(x.cik.astype(str),x.ticker.astype(str),x.a,x.b):G.setdefault(norm(t),[]).append((a,b,c.zfill(10),1))
    cd=pd.to_datetime(D.cal.astype(str)).to_numpy().astype('datetime64[D]').astype(np.int64);E=pd.read_parquet(f'{D.dir}/ent1.parquet');nj=pd.Series(D.nm.j.to_numpy(),index=D.nm.index);j=nj.reindex(E.root).to_numpy();g=np.isfinite(j);E=E[g].assign(j=j[g].astype(int));M={};hit=0;tot=0
    for s,a,b,q,n in zip(E.s,E.a,E.b,E.j,E.n):
        a-=D.g0;b-=D.g0
        if b<0:continue
        a=max(a,0);da,db=cd[a],cd[b];best=(0,None)
        for u,v,c,m in G.get(norm(s),[]):
            o=min(db,v+200)-max(da,u-400)
            if o>0 and o+min(m,300)*.01>best[0]:best=(o+min(m,300)*.01,c)
        tot+=n
        if best[1]:hit+=n;M.setdefault(best[1],[]).append((q,a,b))
    print('CIK 짝지은 비율(날 수 기준)',round(hit/tot,3),'회사 번호',len(M));return M
def when(D,k):
    """접수 시각(UTC) → 그 내용을 알고 종가 판단에 쓸 수 있는 첫 거래일 t(뉴욕 16시 전 접수는 그날)"""
    e=pd.to_datetime(k,utc=True).dt.tz_convert('America/New_York');day=(e.dt.year*10000+e.dt.month*100+e.dt.day).to_numpy();hm=(e.dt.hour*60+e.dt.minute).to_numpy();t=np.searchsorted(D.cal,day);on=D.cal[np.minimum(t,D.T-1)]==day;return np.where(on&(hm>=960),t+1,t)
class Rows:
    """줄(i,j)을 회사별로 나눠 두고, 회사별 계단 값을 줄에 채움"""
    def __init__(s,i,j,N):s.i=i;s.o=np.argsort(j,kind='stable');s.st=np.searchsorted(j[s.o],np.arange(N+1));s.G={}
    def rows(s,j):return s.o[s.st[j]:s.st[j+1]]
    def step(s,k,r,ts,v,life=200):
        """ts 때 알려진 값 v를 다음 값이 나올 때까지(길어야 life일) 채움"""
        if k not in s.G:s.G[k]=np.full(len(s.i),np.nan,np.float32)
        ii=s.i[r];q=np.searchsorted(ts,ii,side='right')-1;ok=(q>=0);ok[ok]&=(ii[ok]-ts[q[ok]])<=life;s.G[k][r[ok]]=v[q[ok]]
FL='revenue gross_profit cost_of_revenue operating_income net_income research_and_development operating_cash_flow capital_expenditure share_repurchase stock_issued dividends_paid shares_diluted_weighted shares_basic_weighted'.split();IN='total_assets total_equity common_equity cash_and_equivalents short_term_investments current_assets current_liabilities long_term_debt short_term_debt inventory accounts_receivable shares_outstanding'.split()
def fund(D,M,R,K):
    f=pd.read_parquet('dat/zfun.parquet');f['cik']=f.cik.astype(str).str.zfill(10);f=f[f.cik.isin(M)&f.form.astype(str).str.startswith(('10-K','10-Q','20-F','40-F','10-KT'))];f['t']=when(D,f.accepted_at);f=f[f.t<D.T];f['pe']=DAY(f.period_end);f['quarters']=f.quarters.astype(int);f=f[f.quarters.isin([0,1,2,3,4])];f=f.sort_values(['cik','t','accession_number'],kind='stable');say=lambda *a:print(*a,flush=True);say('재무 줄',len(f),'회사',f.cik.nunique())
    A={c:f[c].to_numpy(np.float64) for c in FL+IN};pe,qn,tt=f.pe.to_numpy(),f.quarters.to_numpy(),f.t.to_numpy();acc=f.accession_number.astype(str).to_numpy();ck=f.cik.to_numpy();cut=np.flatnonzero(np.r_[True,ck[1:]!=ck[:-1],True]);raw=D.Praw;keep=[]
    for u,v in zip(cut[:-1],cut[1:]):
        L=M[ck[u]];S={};ref=np.sort(pe[u:v][qn[u:v]==1])[(qn[u:v]==1).sum()//2] if (qn[u:v]==1).any() else pe[u];ix=np.round((pe[u:v]-ref)/91.3125).astype(int);ts=[];vals=[];b=np.flatnonzero(np.r_[True,acc[u+1:v]!=acc[u:v-1],True])+u
        def q1(c,p):
            """p분기의 석 달 값"""
            x=S.get((c,p,1))
            if x is not None:return x
            a,b_=S.get((c,p,4)),S.get((c,p-1,3))
            if a is not None and b_ is not None:return a-b_
            if a is not None:
                w=[S.get((c,p-n,1)) for n in(1,2,3)]
                if None not in w:return a-sum(w)
            for n in(2,3):
                a,b_=S.get((c,p,n)),S.get((c,p-1,n-1))
                if a is not None and b_ is not None:return a-b_
            return None
        def ttm(c,p):
            x=S.get((c,p,4))
            if x is not None:return x
            w=[q1(c,p-n) for n in range(4)];return sum(w) if None not in w else None
        for a,b_ in zip(b[:-1],b[1:]):
            for r in range(a,b_):
                p,n=ix[r-u],qn[r]
                for c in FL:
                    x=A[c][r]
                    if n and x==x:S[(c,p,n)]=x
                for c in IN:
                    x=A[c][r]
                    if x==x:S[(c,p,0)]=x
            w=[ix[r-u] for r in range(a,b_) if qn[r] in(1,2,3,4) and (A['net_income'][r]==A['net_income'][r] or A['total_assets'][r]==A['total_assets'][r])];P=max(w) if w else None
            if P is None:continue
            g=lambda c,p=P:S.get((c,p,0));nz=lambda x:np.nan if x is None else x;ni=[q1('net_income',P-n) for n in range(0,13)];rv=[q1('revenue',P-n) for n in range(0,9)];gp=lambda p:(lambda x,r_,c_:x if x is not None else(r_-c_ if r_ is not None and c_ is not None else None))(ttm('gross_profit',p),ttm('revenue',p),ttm('cost_of_revenue',p))
            ta,ta4=nz(g('total_assets')),nz(g('total_assets',P-4));eq=nz(g('total_equity') if g('total_equity') is not None else g('common_equity'));NI,CFO,CX,RV=(nz(ttm(c,P)) for c in('net_income','operating_cash_flow','capital_expenditure','revenue'));OI=nz(ttm('operating_income',P));shw=[S.get(('shares_diluted_weighted',P-n,1)) or S.get(('shares_diluted_weighted',P-n,4)) or S.get(('shares_basic_weighted',P-n,1)) for n in(0,4)]
            df=[x-y for x,y in zip(ni[:9],ni[4:13]) if x is not None and y is not None];d0=ni[0]-ni[4] if ni[0] is not None and ni[4] is not None else np.nan;gr=lambda a,b:(a/b-1) if a is not None and b is not None and b>0 else np.nan
            ts.append(tt[a]);vals.append([NI,RV,eq,(CFO-CX) if CX==CX else CFO,nz(ttm('share_repurchase',P)),nz(ttm('dividends_paid',P)),nz(ttm('stock_issued',P)),d0,(d0/np.std(df) if len(df)>=5 and np.std(df)>0 else np.nan),gr(rv[0],rv[4]),gr(rv[0],rv[4])-gr(rv[1],rv[5]),nz(gp(P))/ta if ta>0 else np.nan,NI/ta if ta>0 else np.nan,OI/RV if RV>0 else np.nan,(OI/RV-nz(ttm('operating_income',P-4))/nz(ttm('revenue',P-4))) if RV>0 and (ttm('revenue',P-4) or 0)>0 else np.nan,(NI-CFO)/ta if ta>0 else np.nan,ta/ta4-1 if ta4>0 else np.nan,nz(g('long_term_debt'))/ta if ta>0 else np.nan,(nz(g('cash_and_equivalents')))/ta if ta>0 else np.nan,nz(ttm('research_and_development',P)),shw[0] or np.nan,shw[1] or np.nan,nz(g('shares_outstanding')),P,nz(gp(P))/ta-(nz(gp(P-4))/ta4 if ta4>0 else np.nan) if ta>0 else np.nan,nz(g('current_assets'))/nz(g('current_liabilities')) if (g('current_liabilities') or 0)>0 else np.nan])
        if not ts:continue
        ts=np.array(ts);V=np.array(vals,float);o=np.argsort(ts,kind='stable');ts,V=ts[o],V[o]
        for j,t0,t1 in L:
            r=R.rows(j);r=r[(R.i[r]>=t0)&(R.i[r]<=t1+5)]
            if not len(r):continue
            ii=R.i[r];q=np.searchsorted(ts,ii,side='right')-1;ok=q>=0;ok[ok]&=(ii[ok]-ts[q[ok]])<=170
            if not ok.any():continue
            r,ii,q=r[ok],ii[ok],q[ok];W=V[q];tr=ts[q];px=raw[ii,j];kr=K[np.minimum(tr,D.T-1),j]/K[ii,j];sh_=np.where(W[:,22]>1e5,W[:,22],W[:,20])*kr;mc=sh_*px;mc=np.where((mc>2e7)&(mc<5e12),mc,np.nan);put=lambda k,x:R.G.setdefault(k,np.full(len(R.i),np.nan,np.float32)).__setitem__(r,np.where(np.isfinite(x),x,np.nan))
            with np.errstate(all='ignore'):
                put('f_ep',W[:,0]/mc);put('f_sp',W[:,1]/mc);put('f_bp',W[:,2]/mc);put('f_fcfp',W[:,3]/mc);put('f_shy',(np.nan_to_num(W[:,4])+np.nan_to_num(W[:,5])-np.nan_to_num(W[:,6]))/mc);put('f_bb',np.nan_to_num(W[:,4])/mc);put('f_sue',W[:,7]/mc);put('f_suez',W[:,8]);put('f_rg',W[:,9]);put('f_rga',W[:,10]);put('f_gpa',W[:,11]);put('f_roa',W[:,12]);put('f_om',W[:,13]);put('f_dom',W[:,14]);put('f_acc',W[:,15]);put('f_ag',W[:,16]);put('f_ltd',W[:,17]);put('f_cash',W[:,18]);put('f_rdp',np.where(W[:,19]>0,W[:,19],np.nan)/mc);k4=np.log(W[:,20]/W[:,21]);sp=np.log(K[np.maximum(tr-252,0),j]/K[np.minimum(tr,D.T-1),j]);iss=np.where(np.abs(k4)<.45,k4,k4-sp);put('f_iss',np.where(np.abs(iss)<1,iss,np.nan));put('f_mc',np.log(mc));put('f_dgp',W[:,24]);put('f_cr',W[:,25]);put('f_age',(ii-tr).astype(float))
IT={'1.01':'c101','2.01':'c201','2.03':'c203','3.02':'c302','5.02':'c502','7.01':'c701','8.01':'c801','2.05':'c205','2.06':'c205','4.02':'c402','4.01':'c402','3.01':'c301','1.02':'c102','5.07':None}
def ev8k(D,M,R):
    x=pd.read_parquet('dat/z8k.parquet');x['cik']=x.cik.astype(str).str.zfill(10);x=x[x.cik.isin(M)];x['t']=when(D,x.k);x=x[x.t<D.T];x['item']=x.item.astype(str);sd=roll(D.r1,60,'std',30);va=roll(D.V,20,'mean',10);ab=np.nan_to_num(D.r1-D.mk[:,None]);pc=sh(D.Cf,1);G=R.G;new=lambda k:G.setdefault(k,np.full(len(R.i),np.nan,np.float32));n=0
    ks=('a_age','a_ret','a_z','a_gap','a_intr','a_vol','a_drift','a_prev','a_sum4','a_to')
    for k in ks:new(k)
    for c,g in x.groupby('cik'):
        for j,t0,t1 in M[c]:
            r=R.rows(j);r=r[(R.i[r]>=t0)&(R.i[r]<=t1+5)]
            if not len(r):continue
            ii=R.i[r];e=np.unique(g.t[(g.item=='2.02')].to_numpy());L=[]
            for t in e:
                if t<D.T and (not L or t-L[-1]>25) and np.isfinite(D.r1[t,j] if t<D.T else np.nan):L.append(int(t))
            if L:
                n+=len(L);cs=np.cumsum(ab[:,j]);A=np.array(L);q=np.searchsorted(A,ii,side='right')-1;ok=q>=0;ok[ok]&=(ii[ok]-A[q[ok]])<=100;rr,i2,q=r[ok],ii[ok],q[ok]
                if len(rr):
                    e_=A[q];re=ab[A,j];G['a_age'][rr]=i2-e_;G['a_ret'][rr]=re[q];G['a_z'][rr]=(re/np.maximum(np.nan_to_num(sd[np.maximum(A-1,0),j],nan=.02),.005))[q];G['a_gap'][rr]=(D.O[A,j]/pc[A,j]-1)[q];G['a_intr'][rr]=(D.C[A,j]/D.O[A,j]-1)[q];G['a_vol'][rr]=(D.V[A,j]/va[np.maximum(A-1,0),j])[q];G['a_drift'][rr]=cs[i2]-cs[e_];G['a_prev'][rr]=np.r_[np.nan,re[:-1]][q];s4=np.array([re[max(0,m-3):m+1].sum() if m>=3 else np.nan for m in range(len(A))]);G['a_sum4'][rr]=s4[q]
                    # 다음 발표 예상일: 작년 같은 분기 발표일 + 252거래일
                    nx=np.full(len(i2),np.nan)
                    for m in range(len(A)):
                        z=(q==m)
                        if z.any():
                            f_=[A[u]+252 for u in range(max(0,m-6),m+1) if A[u]+252>A[m]+20]
                            if f_:nx[z]=min(f_)-i2[z]
                    G['a_to'][rr]=np.clip(nx,-15,70)
            for it,nm in IT.items():
                if nm is None:continue
                a=np.sort(g.t[g.item==it].to_numpy())
                if not len(a):continue
                for w in(5,20,60):
                    k=f'{nm}_{w}'
                    if k not in G:G[k]=np.zeros(len(R.i),np.float32)
                    G[k][r]+=np.searchsorted(a,ii,side='right')-np.searchsorted(a,ii-w,side='right')
    a=G['a_age']
    for nm,lo,hi in(('n2',0,2),('n5',0,5),('n20',0,20),('n40',5,40)):
        for k in('a_z','a_gap'):y=G[k].copy();y[~((a>=lo)&(a<=hi))]=np.nan;G[f'{k}_{nm}']=y
    print('실적 발표',n)
def inst(D,R,K):
    x=pd.read_parquet('dat/z13f.parquet');x=x[x.pr>=.9];x['t']=when(D,x.k);x=x[(x.t<D.T)];x['q']=DAY(x.q);x=x.sort_values('t').drop_duplicates(['ticker','q']);tk=x.ticker.astype('category');j=Map(D,strip=True)(tk.cat.categories,tk.cat.codes.to_numpy(),x.t.to_numpy(),slack=3);x['j']=j;x=x[j>=0];mc=R.G.get('f_mc');print('13F 줄',len(x),'회사',x.j.nunique())
    for j,g in x.groupby('j'):
        r=R.rows(j);g=g.sort_values('q').drop_duplicates('t',keep='last');t=g.t.to_numpy();o=np.argsort(t,kind='stable');g=g.iloc[o];t=t[o];nm=g.nm.to_numpy(float);S=lambda k,v:R.step(k,r,t,np.asarray(v,np.float32),90)
        with np.errstate(all='ignore'):
            S('h_dn',(g.nn-g.nx).to_numpy(float)/np.maximum(nm,5));S('h_dinc',(g.ni-g.nd).to_numpy(float)/np.maximum(nm,5));q=g.dq.to_numpy(float)/np.maximum(g.sh-g.dq,1).to_numpy(float);S('h_dq',np.where(np.abs(q)<1.5,q,np.nan));S('h_nm',np.log(nm));S('h_dnm',np.r_[np.nan,np.log(nm[1:]/nm[:-1])]);S('h_new',g.nn.to_numpy(float)/np.maximum(nm,5));S('_sh',g.sh.to_numpy(float)*K[np.minimum(t,D.T-1),j]);S('h_age',np.zeros(len(g)))
    a=R.G.pop('_sh') if '_sh' in R.G else None
    if a is not None and mc is not None:
        jj=np.empty(len(R.i),np.int64)
        for q in range(len(R.st)-1):jj[R.o[R.st[q]:R.st[q+1]]]=q
        with np.errstate(all='ignore'):v=a/K[R.i,jj]*D.Praw[R.i,jj]/np.exp(mc);R.G['h_own']=np.where((v>0)&(v<1.6),v,np.nan).astype(np.float32)
    R.G.pop('h_age',None)
if __name__=='__main__':
    only=[a for a in sys.argv[1:] if a!='seal'] or ['9','B','A'];seal='seal' in sys.argv;tg='vs' if seal else 'v';t0=time.time();say=lambda *a:print(*a,round(time.time()-t0),flush=True);D=V3(seal=seal);z=np.load(f'{tg}_idx.npz');i,j=z['i'].astype(np.int64),z['j'].astype(np.int64);st=np.searchsorted(i,np.arange(D.T+1));K=np.array(np.load(f'{D.dir}/K.npy',mmap_mode='r')[D.g0:]);K=pd.DataFrame(K).ffill().bfill().to_numpy(np.float32);M=cikmap(D);say('짝짓기')
    def save(G,g):
        X=[];c=[]
        for k in list(G):y=G.pop(k);u=np.zeros(len(i),np.uint8);rkv(y.astype(np.float32),st,u);X.append(u);c.append(k)
        np.save(f'{tg}_X{g}.npy',np.stack(X,1));np.save(f'{tg}_X{g}_c.npy',np.array(c));say(g,len(c),'채워진 비율(2012년 뒤)',{k:round(float((x[z['cal'][i]>=20120101]>0).mean()),2) for k,x in zip(c,X)})
    R=Rows(i,j,D.N)
    if '9' in only:
        fund(D,M,R,K);mc=R.G['f_mc'].copy();save(R.G,'9')
        if 'B' in only:R.G={'f_mc':mc};inst(D,R,K);R.G.pop('f_mc');save(R.G,'B')
    R.G={}
    if 'A' in only:ev8k(D,M,R);save(R.G,'A')
