"""3판 신호. 모든 종목(없어진 종목 포함)에 똑같이 만들 수 있는 것만. python3 vfeat.py [seal] [묶음들]"""
from v3 import *
from wfeat import chunked,rkv,View,peers5,shortf
from vmap import Map,tix
import feat,glob,sys,time,gc
def sect(D):
    """업종 ETF 가운데 지난 250일 가장 비슷한 것(한 달에 한 번). 큰 표라 종목을 나눠 계산"""
    S=np.full((D.T,D.N),-1,np.int8)
    for a in range(0,D.N,800):
        c=np.arange(a,min(a+800,D.N));S[:,c]=feat.sector(View(D,c))[0]
    return S
def ind_lab(D):
    """세부 업종: 지금 남은 회사는 야후 업종, 나머지는 가장 비슷하게 움직인 업종"""
    p=pd.read_parquet('dat/wprof.parquet').drop_duplicates('s').set_index('s');ind=p.industry.reindex(D.nm.w).fillna('').astype(str).to_numpy().copy();cnt=pd.Series(ind[ind!='']).value_counts();us=[u for u in cnt.index if cnt[u]>=6]
    A=np.zeros((D.T,len(us)),np.float32);x=np.where(D.ok,np.clip(D.r1-D.mk[:,None],-.3,.3),np.nan).astype(np.float32)
    for q,u in enumerate(us):
        with np.errstate(all='ignore'):A[:,q]=np.nan_to_num(np.nanmean(x[:,ind==u],1))
    lab=np.full(D.N,-1)
    for j in range(D.N):
        if ind[j] in us:lab[j]=us.index(ind[j]);continue
        g=np.isfinite(x[:,j])
        if g.sum()<60:continue
        a=A[g]-A[g].mean(0);b=x[g,j]-x[g,j].mean();lab[j]=int(((a*b[:,None]).sum(0)/np.sqrt((a**2).sum(0)*(b**2).sum()+1e-12)).argmax())
    return lab,us
def events(D,i,j):
    """거래량이 평소의 2.2배를 넘고 앞 40일 안에 더 큰 날이 없던 날(대개 실적 발표). 그날의 반응과 그 뒤 흐름, 작년 이맘때로 짐작한 다음 사건까지 남은 날. 줄 모양으로 돌려줌"""
    T,N=D.T,D.N;V=D.V;o=np.argsort(j,kind='stable');st=np.searchsorted(j[o],np.arange(N+1));ks=('e_age','e_ret','e_z','e_gap','e_intr','e_vol','e_drift','e_prev','e_sum4','e_to','e_to_vol');G={k:np.full(len(i),np.nan,np.float32) for k in ks};mk=D.mk;cd=pd.Series
    for q in range(N):
        rows=o[st[q]:st[q+1]]
        if not len(rows):continue
        ii=i[rows];c=D.C[:,q].astype(np.float64);cf=cd(c).ffill(limit=5).to_numpy();pc=np.r_[np.nan,cf[:-1]];r=c/pc-1;x=np.nan_to_num(r-mk);cs=np.cumsum(x);v0=V[:,q].astype(np.float64);v=np.nan_to_num(v0/cd(v0).rolling(20,min_periods=10).mean().shift(1).to_numpy());sd=cd(r).rolling(60,min_periods=30).std().shift(1).to_numpy();op=D.O[:,q];L=[];lv=0;lt=-999
        for t in np.flatnonzero(v>=2.2):
            if t-lt>=40 or v[t]>lv*1.2:
                if L and t-L[-1]<12:
                    if v[t]>lv*1.2:L[-1]=t
                else:L.append(t)
                lt,lv=t,v[t]
        F={k:np.full(T,np.nan) for k in ks}
        for n,t in enumerate(L):
            z=min(L[n+1] if n+1<len(L) else T,t+95,T);s=slice(t,z);F['e_age'][s]=np.arange(z-t);F['e_ret'][s]=x[t];F['e_z'][s]=x[t]/max(np.nan_to_num(sd[t],nan=.02),.005);F['e_gap'][s]=op[t]/pc[t]-1;F['e_intr'][s]=c[t]/op[t]-1;F['e_vol'][s]=v[t];F['e_drift'][s]=cs[s]-cs[t]
            if n:F['e_prev'][s]=x[L[n-1]]
            if n>=3:F['e_sum4'][s]=x[L[n-3:n+1]].sum()
        g=ii[ii>=262]
        if len(g):W=np.lib.stride_tricks.sliding_window_view(np.r_[v,np.zeros(60)],45);w=W[g-251];m=w.max(1);F['e_to'][g]=np.where(m>=1.6,w.argmax(1)+1,np.nan);F['e_to_vol'][g]=m
        for k in ks:G[k][rows]=F[k][ii]
    a=G['e_age']
    for nm,lo,hi in(('n5',0,5),('n20',0,20),('n40',5,40)):
        for k in('e_z','e_gap'):y=G[k].copy();y[~((a>=lo)&(a<=hi))]=np.nan;G[f'{k}_{nm}']=y
    return G
def indf(D,ic):
    """세부 업종 안 움직임(자기 자신 빼고, 거래대금 제곱근 가중). 하나씩 내어 줌"""
    n=ic.max()+1;g=ic>=0;ci=np.maximum(ic,0);C=D.Cf;w=np.sqrt(np.maximum(np.nan_to_num(D.amt),0)).astype(np.float32);w[~D.ok]=0
    def grp(v):
        o=np.full((D.T,D.N),np.nan,np.float32)
        for t in range(D.T):
            m=np.isfinite(v[t])&(w[t]>0)&g
            if m.sum()<50:continue
            q=np.flatnonzero(m);a=v[t,q]*w[t,q];A=np.bincount(ci[q],a,n);B=np.bincount(ci[q],w[t,q],n);c=np.bincount(ci[q],minlength=n);N_=A[ci[q]]-a;E_=B[ci[q]]-w[t,q];k=(c[ci[q]]>=4)&(E_>0);o[t,q[k]]=N_[k]/E_[k]
        return o
    for k in(1,5,20,60,120):
        v=np.clip(C/sh(C,k)-1,-.6,1.5).astype(np.float32);m=grp(v);yield f'i_ret{k}',m
        if k>1:yield f'i_rel{k}',v-m
        del v,m
    v=np.clip(sh(C,21)/sh(C,252)-1,-.8,3).astype(np.float32);m=grp(v);yield 'i_m12_1',m;yield 'i_rel12_1',v-m;del v,m
    v=(C>roll(C,50)).astype(np.float32);v[~np.isfinite(C)]=np.nan;yield 'i_brd',grp(v)
def etc(v,D):
    from pfeat import etc as f
    return f(v,D)
def finra(D):
    M=Map(D,strip=True);sv=np.full((D.T,D.N),np.nan,np.float32);tv=sv.copy();se=sv.copy()
    for y in(2009,2014,2018,2022)+((2024,) if D.dir=='v3s' else ()):
        f=pd.read_parquet(f'dat/xfin_{y}.parquet');f=f[(f.d<=D.cal[-1])&(f.d>=D.cal[0])];t=tix(D,f.d.to_numpy());j=M(f.s.cat.categories,f.s.cat.codes.to_numpy(),t);g=(t>=0)&(j>=0);t,j=t[g],j[g];sv[t,j]=f.sv.to_numpy()[g];tv[t,j]=f.tv.to_numpy()[g];se[t,j]=np.nan_to_num(f.se.to_numpy()[g]);del f;gc.collect()
    return sv,tv,se
def insider(D):
    """내부자가 시장에서 산 것(신고 접수 시각 기준)"""
    x=pd.read_parquet('dat/xins.parquet');k=pd.to_datetime(x.knowledge_date,utc=True).dt.tz_convert('America/New_York');day=(k.dt.year*10000+k.dt.month*100+k.dt.day).to_numpy();hm=(k.dt.hour*60+k.dt.minute).to_numpy();t=np.searchsorted(D.cal,day);on=D.cal[np.minimum(t,D.T-1)]==day;t=np.where(on&(hm>=955),t+1,t);x['t']=t;x=x[(t<D.T)&(day>=D.cal[0])]
    val=(x.shares*x.price).to_numpy(np.float64);lag=(pd.to_datetime(x.knowledge_date,utc=True).dt.tz_localize(None)-pd.to_datetime(x.transaction_date,errors='coerce')).dt.days.to_numpy();g=(val>2000)&(val<5e8)&(lag>=-1)&(lag<=15)&(x.form_type.astype(str)=='4').to_numpy();x=x[g];val=val[g];tk=x.ticker.astype('category');j=Map(D,strip=True)(tk.cat.categories,tk.cat.codes.to_numpy(),x.t.to_numpy(),slack=3);g=(j>=0);x=x[g];val=val[g];j=j[g];t=x.t.to_numpy();P=(x.transaction_code.astype(str)=='P').to_numpy();role=x.primary_role.astype(str).str.lower();top=role.str.contains('ceo|cfo|chief|president|chair').to_numpy();ten=role.str.contains('ten|10').to_numpy();plan=x.is_10b5_1.astype(str).str.lower().eq('true').to_numpy() if 'is_10b5_1' in x else np.zeros(len(x),bool)
    Z=lambda m,w=None:(lambda o:(np.add.at(o,(t[m],j[m]),1. if w is None else w[m]),o)[1])(np.zeros((D.T,D.N),np.float32))
    # 같은 사람·같은 날은 한 번으로
    u=pd.DataFrame(dict(t=t,j=j,p=x.insider_cik.astype(str).to_numpy(),b=P)).duplicated(['t','j','p','b']).to_numpy();n1=~u
    return dict(bn=Z(P&n1&~ten),bv=Z(P&~ten,np.minimum(val,2e7)),btop=Z(P&n1&top),bten=Z(P&ten,np.minimum(val,5e7)),sn=Z(~P&n1&~plan),sv=Z(~P&~plan,np.minimum(val,5e7)))
def insf(B,v,c):
    F={};A=v.amt+1e5
    for n in(5,20,60,120):
        b=roll(B['bn'][:,c],n,'sum',1);F[f'in_bn{n}']=np.where(b>0,b,np.nan);y=roll(B['bv'][:,c],n,'sum',1)/A;F[f'in_bv{n}']=np.where(y>0,y,np.nan)
    b=roll(B['bn'][:,c],60,'sum',1);s=roll(B['sn'][:,c],60,'sum',1);F['in_net60']=np.where(b+s>0,(b-s)/(b+s),0);F['in_net250']=(lambda b,s:np.where(b+s>0,(b-s)/(b+s),0))(roll(B['bn'][:,c],250,'sum',1),roll(B['sn'][:,c],250,'sum',1))
    y=roll(B['btop'][:,c],20,'sum',1);F['in_top20']=np.where(y>0,y,np.nan);y=roll(B['bten'][:,c],20,'sum',1)/A;F['in_ten20']=np.where(y>0,y,np.nan);y=roll(B['sv'][:,c],20,'sum',1)/A;F['in_sv20']=y;y=roll(B['sv'][:,c],60,'sum',1)/A;F['in_sv60']=y
    return {k:F32(x) for k,x in F.items()}
MF='p10 p1530 p1550 v30f v30l v10l sv1 sv2 sv1l spr upm zero hhi topv twap vwap rv rvu r3 r4 bp ac rmax rmin thi tlo'.split()
def minute_rows(D):
    """분봉 요약 줄 → (t,j)"""
    M=Map(D);R=[]
    for f in sorted(glob.glob('mn/m1f_*.parquet')):
        y=int(f[-12:-8])
        if y*10000>D.cal[-1]:continue
        d=pd.read_parquet(f,columns=['ticker','d']);t=tix(D,d.d.to_numpy());j=M(d.ticker.cat.categories.astype(str),d.ticker.cat.codes.to_numpy(),t);R.append((f,t,j))
    return R
def mload(D,R,k,base='m1f'):
    o=np.full((D.T,D.N),np.nan,np.float32)
    for f,t,j in R:
        x=pd.read_parquet(f.replace('m1f_',base+'_'),columns=[k])[k].to_numpy(np.float32);g=(t>=0)&(j>=0);o[t[g],j[g]]=x[g]
    return o
if __name__=='__main__':
    seal='seal' in sys.argv;which=[a for a in sys.argv[1:] if a!='seal'] or ['idx','1','2','3','4','5','6','7','8'];tg='vs' if seal else 'v';t0=time.time();say=lambda *a:print(*a,round(time.time()-t0),flush=True);D=V3(seal=seal);say('불러옴',D.T,D.N)
    i,j=np.nonzero(D.ok&(D.cal>=int(os.environ.get('I0','20040101')))[:,None]);st=np.searchsorted(i,np.arange(D.T+1));say('줄',len(i))
    def put(F,path):
        X=[];c=[]
        for k,y in (F if not isinstance(F,dict) else ((k,F.pop(k)) for k in list(F))):
            y=y if y.ndim==1 else y[i,j];z=np.zeros(len(i),np.uint8);rkv(y.astype(np.float32),st,z);X.append(z);c.append(k)
        np.save(path+'.npy',np.stack(X,1));np.save(path+'_c.npy',np.array(c));gc.collect();return c
    if 'idx' in which:
        S=sect(D);np.save(f'{tg}_sec.npy',S);lab,us=ind_lab(D);np.savez(f'{tg}_ind.npz',lab=lab,us=np.array(us));np.savez(f'{tg}_idx.npz',i=i.astype(np.int32),j=j.astype(np.int32),cal=D.cal,tick=D.tick,sec=S[i,j]);say('업종')
    if '1' in which:c=chunked(D,i,j,st,lambda v,c:feat.tech(v),parts=2,path=f'{tg}_X1.npy')[1];np.save(f'{tg}_X1_c.npy',np.array(c));say('차트',len(c))
    if '2' in which:
        S=np.load(f'{tg}_sec.npy')
        def sf(v,c):
            old=feat.sector;E=[e for e in feat.SEC if e in v.E];feat.sector=lambda D:(S[:,c],E,None);F=feat.secf(v)[0];feat.sector=old;return F
        c=chunked(D,i,j,st,sf,parts=2,path=f'{tg}_X2.npy')[1];np.save(f'{tg}_X2_c.npy',np.array(c));say('업종 ETF',len(c))
    if '3' in which:
        sv,tv,se=finra(D);np.savez(f'{tg}_fin.npz',sv=sv,tv=tv);D.Vraw=D.V/np.load(f'{D.dir}/K.npy',mmap_mode='r')[D.g0:];say('공매도 자료',round(float(np.isfinite(tv[i,j][i>=np.searchsorted(D.cal,20100101)]).mean()),3))
        def f3(v,c):
            F=shortf(v,sv[:,c],tv[:,c]);x=roll(se[:,c],20,'sum',5)/roll(tv[:,c],20,'sum',5);F['sex20']=F32(x);return F
        c=chunked(D,i,j,st,f3,parts=2,path=f'{tg}_X3.npy')[1];np.save(f'{tg}_X3_c.npy',np.array(c));del sv,tv,se;D.Vraw=None;gc.collect();say('공매도',len(c))
    if '4' in which:say('무리',len(put(peers5(D),f'{tg}_X4')))
    if '5' in which:say('사건',len(put(events(D,i,j),f'{tg}_X5')))
    if '6' in which:
        z=np.load(f'{tg}_ind.npz');F=indf(D,z['lab']);c=put(F,f'{tg}_X6a')
        Z,c7=chunked(D,i,j,st,lambda v,c:etc(v,D),parts=3);np.save(f'{tg}_X6.npy',np.concatenate([np.load(f'{tg}_X6a.npy'),Z],1));np.save(f'{tg}_X6_c.npy',np.array(list(c)+c7));say('세부 업종·그 밖',len(c)+len(c7))
    if '7' in which:
        B=insider(D);say('내부자 매수 건수',int(B['bn'].sum()),'매도',int(B['sn'].sum()));c=chunked(D,i,j,st,lambda v,c:insf(B,v,c),parts=1,path=f'{tg}_X7.npy')[1];np.save(f'{tg}_X7_c.npy',np.array(c));say('내부자',len(c));del B
    if '8' in which:
        R=minute_rows(D);say('분봉 줄',sum(int(((t>=0)&(j_>=0)).sum()) for _,t,j_ in R));L=lambda k,b='m1f':mload(D,R,k,b);X=[];c=[];K=np.load(f'{D.dir}/K.npy',mmap_mode='r')[D.g0:]
        def add(nm,x,ws=(1,5,20,60)):
            for w in ws:
                y=x if w==1 else roll(x,w,'mean',max(2,int(w*.6)));z=np.zeros(len(i),np.uint8);rkv(y[i,j].astype(np.float32),st,z);X.append(z);c.append(f'm_{nm}_{w}')
        c0=L('c','m1b');o0=L('o','m1b');p10=c0*(1+L('p10'));p1530=c0*(1+L('p1530'));add('r1st',p10/o0-1);add('rmid',p1530/p10-1);add('rlast',c0/p1530-1);p=c0*(1+L('p1550'));add('r10',c0/p-1);add('auc',L('a','m1b')/c0-1,(1,5,20));del p10,p1530,p,o0;gc.collect()
        raw=D.Praw;pr=L('prel','m1b')/(sh(raw,1)*sh(np.asarray(K,np.float32),1)/K)*1-1 if False else L('prel','m1b')/(sh(D.C,1)*K)-1;add('pre',pr,(1,5,20));del pr;v20=roll(D.V,20,'mean',10)/K;add('prev',L('prev','m1b')/v20,(1,5,20,60));po=L('postl','m1b')/raw-1;add('post',po,(1,5,20));del po;add('postv',L('postv','m1b')/v20,(1,5,20));del v20;gc.collect();say('시간대별',len(c))
        for k in('sv1','sv2','sv1l','spr','upm','zero','hhi','topv','twap','vwap','v30f','v30l','v10l','thi','tlo'):add(k,L(k));
        say('쏠림',len(c));rv=L('rv');rv=np.where(rv>0,rv,np.nan);add('rv',np.sqrt(rv),(1,5,20,60));add('rsj',2*L('rvu')/rv-1);add('rsk',L('r3')*8.83/rv**1.5);add('rku',L('r4')*78/rv**2,(5,20,60));add('jmp',1-1.571*L('bp')/rv,(1,5,20,60));add('ac',L('ac')/rv,(5,20,60));add('rmx',L('rmax'),(1,5,20));add('rmn',L('rmin'),(1,5,20));add('eff',np.abs(np.log(c0/L('o','m1b')))/np.sqrt(rv),(1,5,20));np.save(f'{tg}_X8.npy',np.stack(X,1));np.save(f'{tg}_X8_c.npy',np.array(c));say('장중',len(c))
