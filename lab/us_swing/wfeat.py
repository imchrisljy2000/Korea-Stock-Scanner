"""전 종목 신호(차트·업종·무리·공매도·실적 발표). 하나씩 계산해 그날 순위(1~255, 0=없음)로 줄여 담음"""
from wide import *;import feat,shortx
@nb.njit(parallel=False)
def rk8(v,st,jj,out):
    for t in range(len(st)-1):
        a,b=st[t],st[t+1]
        if b<=a:continue
        n=0;x=np.empty(b-a);p=np.empty(b-a,np.int64)
        for q in range(a,b):
            w=v[t,jj[q]]
            if np.isfinite(w):x[n]=w;p[n]=q;n+=1
        if n<20:continue
        o=np.argsort(x[:n]);k=0
        while k<n:
            e=k
            while e+1<n and x[o[e+1]]==x[o[k]]:e+=1
            r=((k+e)*.5+.5)/n
            for m in range(k,e+1):out[p[o[m]]]=1+int(r*254.999)
            k=e+1
class Sink(dict):
    def __init__(s,D,i,j,keep=()):
        super().__init__();s.D=D;s.jj=j.astype(np.int64);s.st=np.searchsorted(i,np.arange(D.T+1));s.keep=set(keep);s.X=[];s.cols=[]
    def __setitem__(s,k,v):
        v=np.asarray(v,np.float32);o=np.zeros(len(s.jj),np.uint8);rk8(v,s.st,s.jj,o);s.X.append(o);s.cols.append(k)
        if k in s.keep:super().__setitem__(k,v)
def rows(D,y0=20090901):return np.nonzero(D.ok&(D.cal>=y0)[:,None])
def finra(D):
    f=pd.read_parquet('dat/wfinra.parquet');f=f[f.d<=D.cal[-1]];J={x:j for j,x in enumerate(D.tick)};m=np.array([J.get(str(x),-1) for x in f.s.cat.categories]);j=m[f.s.cat.codes.to_numpy()];t=np.searchsorted(D.cal,f.d.to_numpy());k=(j>=0)&(t<D.T);k&=D.cal[np.minimum(t,D.T-1)]==f.d.to_numpy()
    sv=np.full((D.T,D.N),np.nan,np.float32);tv=sv.copy();sv[t[k],j[k]]=f.sv.to_numpy()[k];tv[t[k],j[k]]=f.tv.to_numpy()[k];return sv,tv
class View:
    """종목 일부만 잘라 본 표(시장 전체 값은 그대로)"""
    def __init__(s,D,c):
        for a in('O','H','L','C','V','P','Cf','r1','atr','amt','ok','Vraw','Praw'):setattr(s,a,None if getattr(D,a) is None else getattr(D,a)[:,c])
        s.mk,s.E,s.T,s.N,s.cal,s.yr=D.mk,D.E,D.T,len(c),D.cal,D.yr;s.tick=D.tick[c];s.ksrc=D.ksrc[c]
def shortf(D,sv,tv):
    F={};r=np.where(tv>0,sv/tv,np.nan).astype(np.float32);V=D.Vraw
    for n in(1,3,5,10,20,60):F[f'sr{n}']=r if n==1 else roll(sv,n,'sum',max(1,int(n*.6)))/roll(tv,n,'sum',max(1,int(n*.6)))
    m=roll(r,250,'mean',120);sd=roll(r,250,'std',120);F['srlong']=m;F['srz5']=(roll(r,5,'mean',3)-m)/sd;F['srz20']=(roll(r,20,'mean',12)-m)/sd;F['srsd20']=roll(r,20,'std',12);F['srmin5']=roll(r,5,'min',3);F['srmax5']=roll(r,5,'max',3)
    lt=tv-sv
    for n in(5,20):F[f'svV{n}']=roll(sv,n,'sum',3)/roll(V,n,'sum',3);F[f'lvV{n}']=roll(lt,n,'sum',3)/roll(V,n,'sum',3);F[f'off{n}']=roll(tv,n,'sum',3)/roll(V,n,'sum',3)
    F['ltr5']=roll(lt,5,'sum',3)/roll(lt,60,'sum',35);F['svr5']=roll(sv,5,'sum',3)/roll(sv,60,'sum',35);up=D.r1>0;F['srup20']=roll(np.where(up,r,np.nan),20,'mean',5);F['srdn20']=roll(np.where(~up,r,np.nan),20,'mean',5);return F
def chunked(D,i,j,st,fn,step=400,parts=1,path=None):
    """메모리를 아끼려고 신호를 parts개 묶음으로 나눠 여러 번 계산"""
    X=[];cols=[]
    for q in range(parts):
        x,c=chunk1(D,i,j,st,fn,step,parts,q);X.append(x);cols+=c;gc.collect()
    X=np.concatenate(X,1) if parts>1 else X[0]
    if path:np.save(path,X)
    return X,cols
def chunk1(D,i,j,st,fn,step,parts,part):
    """fn(View)->{이름:표}. 묶음마다 필요한 칸만 모은 뒤 날마다 순위로"""
    o=np.argsort(j,kind='stable');jo=j[o];got={};names=None
    for a in range(0,D.N,step):
        c=np.arange(a,min(a+step,D.N));v=View(D,c);F=fn(v,c);m=o[np.searchsorted(jo,a):np.searchsorted(jo,c[-1]+1)]
        ks=list(F);ks=[k for z,k in enumerate(ks) if z%parts==part]
        for k in [k for k in list(F) if k not in ks]:del F[k]
        for k in ks:
            if k not in got:got[k]=np.full(len(i),np.nan,np.float32)
            got[k][m]=F.pop(k)[i[m],j[m]-a]
        del F,v;gc.collect()
    X=[];cols=[]
    for k in list(got):
        z=np.zeros(len(i),np.uint8);rkv(got.pop(k),st,z);X.append(z);cols.append(k)
    return np.stack(X,1),cols
@nb.njit
def rkv(v,st,out):
    for t in range(len(st)-1):
        a,b=st[t],st[t+1]
        if b<=a:continue
        x=v[a:b];g=np.flatnonzero(np.isfinite(x));n=len(g)
        if n<20:continue
        y=x[g];o=np.argsort(y);k=0
        while k<n:
            e=k
            while e+1<n and y[o[e+1]]==y[o[k]]:e+=1
            r=((k+e)*.5+.5)/n
            for m in range(k,e+1):out[a+g[o[m]]]=1+int(r*254.999)
            k=e+1
def peers5(D,K=8,W=120,step=5):
    """무리(가장 비슷하게 움직인 8종목)는 5일마다 다시 찾음"""
    out={k:np.full((D.T,D.N),np.nan,np.float32) for k in('p_ret1','p_ret5','p_ret20','p_ret60','p_corr','p_lead5','p_lead20')};C=D.Cf;r=np.clip(np.nan_to_num(D.r1),-.3,.3);top=None
    for t in range(W+5,D.T):
        if (t-W)%step==0 or top is None:
            cols=np.flatnonzero(D.ok[t])
            if len(cols)<100:top=None;continue
            x=r[t-W:t][:,cols];x=x-np.median(x,1,keepdims=True);x=x-x.mean(0);z=(x/(np.sqrt((x**2).sum(0))+1e-9)).astype(np.float32);c=z.T@z;np.fill_diagonal(c,-1);tp=np.argpartition(-c,K,1)[:,:K];co=np.take_along_axis(c,tp,1).mean(1);top=cols[tp]
        a={}
        for n in(1,5,20,60):
            v=C[t]/C[t-n]-1;v=v-np.nanmedian(v[cols]);a[n]=(v[cols],np.nanmean(v[top],1))
        out['p_ret1'][t,cols]=a[1][1];out['p_ret5'][t,cols]=a[5][1];out['p_ret20'][t,cols]=a[20][1];out['p_ret60'][t,cols]=a[60][1];out['p_corr'][t,cols]=co;out['p_lead5'][t,cols]=a[5][0]-a[5][1];out['p_lead20'][t,cols]=a[20][0]-a[20][1]
    return out
def cap(D):
    """시가총액·회전율·주식 수 증가. 주식 수는 보고 기준일 60일 뒤부터 안다고 봄"""
    x=pd.read_parquet('dat/wsh.parquet');J={t:j for j,t in enumerate(D.tick)};x=x[x.s.isin(J)&(x.n>0)];o=np.full((D.T,D.N),np.nan,np.float32);dd=(pd.to_datetime(x.d)+pd.Timedelta(days=60)).dt.strftime('%Y%m%d').astype(int).to_numpy();t=np.searchsorted(D.cal,dd);k=t<D.T
    o[t[k],x.s.map(J).to_numpy()[k]]=np.log(x.n.to_numpy()[k]);return F32(pd.DataFrame(o).ffill(limit=300).to_numpy())
def counts(D):
    J={t:j for j,t in enumerate(D.tick)};G={}
    for nm,x in(('f4',pd.read_parquet('dat/wform4.parquet').query("form=='4'")),('f144',pd.read_parquet('dat/wfil.parquet').query("form=='144'").assign(d=lambda z:z.ts.astype(str).str[:10],n=1)),('f8k',pd.read_parquet('dat/wfil.parquet').query("form=='8-K'").assign(d=lambda z:z.ts.astype(str).str[:10],n=1))):
        x=x[x.s.isin(J)];o=np.zeros((D.T,D.N),np.float32);t=np.searchsorted(D.cal,x.d.str.replace('-','').astype(int).to_numpy(),side='right')-1;k=t>=0;np.add.at(o,(t[k],x.s.astype(str).map(J).to_numpy()[k]),x.n.to_numpy(np.float32)[k]);G[nm]=o
    return G
if __name__=='__main__':
    import time,resource,earn,sys;t=time.time();seal='seal' in sys.argv;tg='ws' if seal else 'w';D=load(seal=seal);i,j=rows(D);st=np.searchsorted(i,np.arange(D.T+1));say=lambda n,k:print(n,k,round(time.time()-t),flush=True);say('줄',(len(i),D.T,D.N))
    _,c1=chunked(D,i,j,st,lambda v,c:feat.tech(v),parts=4,path=f'{tg}_X1.npy');gc.collect();say('차트',len(c1))
    SS=np.full((D.T,D.N),-1,np.int8)
    def sf(v,c):
        F,S=feat.secf(v);SS[:,c]=S;return F
    _,c2=chunked(D,i,j,st,sf,parts=2,path=f'{tg}_X2.npy');np.save(f'{tg}_sector.npy',SS);say('업종',len(c2))
    sv,tv=finra(D);_,c3=chunked(D,i,j,st,lambda v,c:shortf(v,sv[:,c],tv[:,c]),parts=2,path=f'{tg}_X3.npy');del sv,tv;gc.collect();say('공매도',len(c3))
    ev=earn.events(D);eps=pd.read_parquet('dat/weps.parquet');sh_=cap(D);G=counts(D)
    def ef(v,c):
        m={int(np.searchsorted(c,k)):x for k,x in ev.items() if c[0]<=k<=c[-1]};F=earn.efeat(v,m,eps,v.tick);F.update(earn.spread(F,v));s=sh_[:,c];lc=s+np.log(np.where(v.C>0,v.C,np.nan));F['mcap']=lc;F['turn20']=np.log(roll(v.V,20,'mean',10)+1)-s;F['turn5']=np.log(roll(v.V,5,'mean',3)+1)-s;F['issue']=s-sh(s,252)
        for k,o in G.items():F[k+'_20']=roll(o[:,c],20,'sum',1);F[k+'_r']=roll(o[:,c],20,'sum',1)/(roll(o[:,c],250,'sum',60)/12.5+.5)
        return F
    _,c5=chunked(D,i,j,st,ef,parts=2,path=f'{tg}_X5.npy');say('실적',len(c5));del sh_,G;gc.collect()
    P=peers5(D);A=np.zeros((len(i),len(P)),np.uint8);c4=list(P)
    for q,k in enumerate(c4):
        z=np.zeros(len(i),np.uint8);rkv(P[k][i,j].astype(np.float32),st,z);A[:,q]=z
    np.save(f'{tg}_X4.npy',A);say('무리',len(c4));np.savez(f'{tg}_idx.npz',i=i.astype(np.int32),j=j.astype(np.int32),c1=np.array(c1),c2=np.array(c2),c3=np.array(c3),c4=np.array(c4),c5=np.array(c5),tick=D.tick,cal=D.cal);print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,'GB 끝')
