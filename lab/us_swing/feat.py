"""신호 만들기. 모두 t일 종가까지 알 수 있는 값만 씀. {이름: 날짜×종목 표}"""
from core import *
SEC='XLK XLF XLE XLV XLI XLY XLP XLU XLB SOXX XBI KRE XHB XRT ITA IGV'.split()
def ema(a,n,mp=None):return F32(pd.DataFrame(a).ewm(alpha=1/n,min_periods=mp or n).mean().to_numpy())
def sector(D):
    """섹터 자리표가 없으니, 지난 250일 가장 비슷하게 움직인 업종 ETF로 그때그때 정함(한 달에 한 번)"""
    E=[e for e in SEC if e in D.E];R=np.stack([np.r_[np.nan,D.E[e][1:,3]/D.E[e][:-1,3]-1] for e in E],1);m=np.r_[np.nan,D.E['SPY'][1:,3]/D.E['SPY'][:-1,3]-1]
    S=np.full((D.T,D.N),-1,np.int8);r=np.nan_to_num(D.r1);R0=np.nan_to_num(R-m[:,None]);r0=np.nan_to_num(D.r1-m[:,None])
    has=np.isfinite(R)
    for t in range(130,D.T):
        if t>130 and D.cal[t]//100==D.cal[t-1]//100:S[t]=S[t-1];continue
        w=slice(max(0,t-250),t);x=r0[w]-r0[w].mean(0);y=R0[w]-R0[w].mean(0);g=has[w].mean(0)>.8
        c=(x.T@y)/(np.sqrt((x**2).sum(0))[:,None]*np.sqrt((y**2).sum(0))[None]+1e-9);c[:,~g]=-9;S[t]=c.argmax(1)
    return S,E,R
def peers(D,K=8,W=120):
    """지난 120일 가장 비슷하게 움직인 8종목의 오늘·5일·20일 움직임(국장 앱과 같은 방식)"""
    out={k:np.full((D.T,D.N),np.nan,np.float32) for k in('p_ret1','p_ret5','p_ret20','p_ret60','p_corr','p_lead5','p_lead20')};C=D.Cf;r=np.clip(np.nan_to_num(D.r1),-.3,.3)
    top=None
    for t in range(W+5,D.T):
        cols=np.flatnonzero(D.ok[t]);
        if len(cols)<100:continue
        x=r[t-W:t][:,cols];x=x-np.median(x,1,keepdims=True);x=x-x.mean(0);z=x/(np.sqrt((x**2).sum(0))+1e-9);c=z.T@z;np.fill_diagonal(c,-1);tp=np.argpartition(-c,K,1)[:,:K]
        a={}
        for n in(1,5,20,60):v=C[t,cols]/C[t-n,cols]-1 if t>=n else np.full(len(cols),np.nan);v=v-np.nanmedian(v);a[n]=(v,np.nanmean(v[tp],1))
        out['p_ret1'][t,cols]=a[1][1];out['p_ret5'][t,cols]=a[5][1];out['p_ret20'][t,cols]=a[20][1];out['p_ret60'][t,cols]=a[60][1];out['p_corr'][t,cols]=np.take_along_axis(c,tp,1).mean(1)
        out['p_lead5'][t,cols]=a[5][0]-a[5][1];out['p_lead20'][t,cols]=a[20][0]-a[20][1]
    return out
def tech(D):
    O,H,L,C,V,r1,ok=D.O,D.H,D.L,D.Cf,D.V,D.r1,D.ok;F={};pc=sh(C,1)
    for n in(1,2,3,5,10,20,60,120,250):F[f'ret{n}']=C/sh(C,n)-1
    F['m12_1']=sh(C,21)/sh(C,252)-1;F['m6_1']=sh(C,21)/sh(C,126)-1;F['m12_7']=sh(C,126)/sh(C,252)-1;F['m36_13']=sh(C,252)/sh(C,756)-1
    ma={n:roll(C,n) for n in(5,20,50,200)}
    for n in ma:F[f'gap{n}']=C/ma[n]-1
    F['slope50']=ma[50]/sh(ma[50],10)-1;F['slope200']=ma[200]/sh(ma[200],20)-1
    F['hi20']=C/roll(H,20,'max')-1;F['hi60']=C/roll(H,60,'max')-1;F['hi250']=C/roll(H,250,'max')-1;F['lo60']=C/roll(L,60,'min')-1;F['lo250']=C/roll(L,250,'min')-1
    F['atr']=D.atr;F['vol20']=roll(r1,20,'std');F['vol60']=roll(r1,60,'std');F['vol250']=roll(r1,250,'std');F['volr']=F['vol20']/F['vol250'];F['squeeze']=D.atr/roll(D.atr,60)
    F['maxr20']=roll(r1,20,'max');F['minr20']=roll(r1,20,'min');F['skew60']=roll(r1,60,'skew')
    rng=np.where(H>L,H-L,np.nan);F['clv']=(D.C-L)/rng;F['body']=(D.C-O)/rng;F['gap_open']=O/pc-1;F['uw']=(H-np.fmax(O,D.C))/rng;F['lw']=(np.fmin(O,D.C)-L)/rng
    F['clv5']=roll(F['clv'],5);F['range_atr']=(H-L)/pc/sh(D.atr,1)
    for n in(2,14):
        u=ema(np.fmax(r1,0),n);d=ema(np.fmax(-r1,0),n);F[f'rsi{n}']=100*u/(u+d+1e-9)
    F['boll']=(C-ma[20])/(2*roll(C,20,'std')+1e-9)
    v20=sh(roll(V,20),1);F['vr1']=V/v20;F['vr5']=roll(V,5)/roll(V,60);F['vr20']=roll(V,20)/roll(V,250);F['amt']=np.log10(D.amt+1);F['amihud']=np.log10(roll(np.abs(r1)/(D.P*V+1),20)*1e9+1e-6)
    up=np.where(r1>0,V,0);F['updown']=roll(up,20,'sum')/roll(V,20,'sum');F['obv60']=roll(V*np.sign(r1),60,'sum')/roll(V,60,'sum');F['vtrend']=roll(V,60)/roll(V,250)
    on=O/pc-1;idr=D.C/O-1
    for n in(5,20,60,250):F[f'on{n}']=roll(on,n);F[f'id{n}']=roll(idr,n)
    F['tug60']=F['on60']-F['id60']
    m=D.mk[:,None];x=r1-m;F['r_ex5']=roll(x,5,'sum');F['r_ex20']=roll(x,20,'sum')
    # 시장 베타와 잔차
    mk=np.repeat(m,D.N,1).astype(np.float32);mk=np.where(np.isfinite(r1),mk,np.nan);cov=roll(r1*mk,250)-roll(r1,250)*roll(mk,250);var=roll(mk*mk,250)-roll(mk,250)**2;b=cov/var;F['beta']=b
    e=r1-sh(b,1)*m;F['ivol60']=roll(e,60,'std');F['res5']=roll(e,5,'sum')/F['ivol60'];F['res20']=roll(e,20,'sum')/F['ivol60'];ce=np.nancumsum(np.nan_to_num(e),0).astype(np.float32);F['res12_1']=(sh(ce,21)-sh(ce,252))/roll(e,250,'std');F['res6_1']=(sh(ce,21)-sh(ce,126))/roll(e,120,'std')
    s=np.sign(r1);F['smooth']=np.sign(F['m12_1'])*(roll((r1>0).astype(np.float32),250)-roll((r1<0).astype(np.float32),250))      # 꾸준히 오른 정도(천천히 끓는 개구리)
    # 같은 달 계절성: 지난 해들의 같은 달(앞으로 20일) 시장 대비 수익 평균
    f=[]
    lp=np.log(np.where(C>0,C,np.nan));q=lp-np.nancumsum(np.nan_to_num(np.log1p(D.mk)))[:,None]
    for y in(1,2,3,4,5):f.append(sh(q,252*y-21)-sh(q,252*y))
    F['season']=np.nanmean(np.stack(f),0);F['season1']=f[0];del f,q,lp
    for k in list(F):F[k]=F32(F[k])
    return F
def secf(D):
    S,E,R=sector(D);F={};n=len(E);C=D.Cf
    P=np.stack([D.E[e][:,3] for e in E],1);spy=D.E['SPY'][:,3]
    take=lambda a:np.where(S>=0,np.take_along_axis(a,np.maximum(S,0).astype(int),1),np.nan)
    for k in(5,20,60,250):
        x=P/sh(P,k)-1-(spy/sh(spy,k)-1)[:,None];F[f's_ret{k}']=take(x);F[f's_rel{k}']=(C/sh(C,k)-1)-take(P/sh(P,k)-1)
    x=sh(P,21)/sh(P,252)-1;F['s_m12_1']=take(x);F['s_rel12_1']=(sh(C,21)/sh(C,252)-1)-F['s_m12_1']
    F['s_gap50']=take(P/roll(P,50)-1)
    return {k:F32(v) for k,v in F.items()},S
def short(D):
    f=pd.read_parquet('dat/finra.parquet');f['s']=f.s.astype(str).str.replace('/','.');f=f[f.d<=D.cal[-1]]
    at={t:j for j,t in reversed(list(enumerate(D.tick)))};j2={}
    # 이름이 바뀐 회사: 그 시절 기호의 공매도 자료를 회사 자리로
    m=pd.read_csv('coverage.csv',dtype=str,keep_default_na=False);jn={n:j for j,n in enumerate(D.names)}
    sv=np.full((D.T,D.N),np.nan,np.float32);tv=sv.copy();ci={int(c):i for i,c in enumerate(D.cal)};G={s:g for s,g in f.groupby('s')}
    for j in range(D.N):
        ts=set(m.t[m.src==D.names[j]])|{D.tick[j]}
        for t in ts:
            if t in G:
                g=G[t];i=np.array([ci.get(int(x),-1) for x in g.d]);k=i>=0;a=g.sv.to_numpy()[k];b=g.tv.to_numpy()[k];i=i[k]
                q=~np.isfinite(tv[i,j])|(b>np.nan_to_num(tv[i,j]));sv[i[q],j]=a[q];tv[i[q],j]=b[q]
    r=np.where(tv>0,sv/tv,np.nan);F={};F['sr1']=r;F['sr5']=roll(sv,5,'sum',3)/roll(tv,5,'sum',3);F['sr20']=roll(sv,20,'sum',12)/roll(tv,20,'sum',12);F['sr5_60']=F['sr5']-roll(r,60,'mean',40);F['sr20_250']=F['sr20']-roll(r,250,'mean',150)
    VR=np.where(D.ksrc[None],D.Vraw,np.nan);F['offx']=roll(tv,20,'sum',12)/roll(VR,20,'sum',12)                      # 장외(다크풀 등)에서 체결된 비중
    F['offx_c']=roll(tv,5,'sum',3)/roll(VR,5,'sum',3)-F['offx'];return {k:F32(v) for k,v in F.items()}
