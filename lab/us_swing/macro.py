"""거시·시장 상태 지표(날짜별 한 줄). 발표가 늦는 지표는 하루 이상 미룸"""
from core import *;import json,io
def series(D):
    m=json.load(open('dat/macro.json'));c=pd.Index(D.cal);X={}
    def put(k,s,lag=0):
        s=s[~s.index.duplicated(keep='last')].sort_index();a=s.reindex(sorted(set(s.index)|set(c))).ffill(limit=10).reindex(c).to_numpy('float64')
        X[k]=np.r_[np.full(lag,np.nan),a[:len(a)-lag]] if lag else a
    for k,v in m.items():
        if k.startswith('fred_'):
            d=pd.read_csv(io.StringIO(v));d.columns=['d','v'];d['v']=pd.to_numeric(d.v,errors='coerce');d=d.dropna();s=pd.Series(d.v.to_numpy(),pd.to_datetime(d.d).dt.strftime('%Y%m%d').astype(int));n=k[5:]
            put(n,s,{'NFCI':6,'STLFSI4':6,'ICSA':5,'WEI':6}.get(n,1))              # 주간 지표는 발표까지 며칠, 일별 지표는 다음 날
        if k.startswith('cboe_'):
            d=pd.read_csv(io.StringIO(v));d.columns=[x.strip().upper() for x in d.columns];s=pd.Series(pd.to_numeric(d.iloc[:,-1],errors='coerce').to_numpy(),pd.to_datetime(d.iloc[:,0]).dt.strftime('%Y%m%d').astype(int));put(k[5:],s.dropna())
        if k.startswith('pc_'):
            L=[x.split(',') for x in v.replace('\r','').split('\n')];r=[(int(pd.to_datetime(x[0]).strftime('%Y%m%d')),float(x[-1])) for x in L if len(x)>=5 and x[0][:1].isdigit() and x[-1].strip()];put(k,pd.Series(dict(r)))
    e=lambda s,q=3:D.E[s][:,q].astype('float64')
    spy,qqq=e('SPY'),e('QQQ');pm=lambda a,n:pd.Series(a).rolling(n).mean().to_numpy()
    def rsi(a,n):
        d=np.diff(a,prepend=np.nan);u=pd.Series(np.maximum(d,0)).ewm(alpha=1/n,min_periods=n).mean();w=pd.Series(np.maximum(-d,0)).ewm(alpha=1/n,min_periods=n).mean();return (100*u/(u+w)).to_numpy()
    X['spy200']=spy/pm(spy,200)-1;X['spy50']=spy/pm(spy,50)-1;X['spy20']=spy/pm(spy,20)-1;X['qqq200']=qqq/pm(qqq,200)-1
    for n in(1,3,5,10,20,60,120):X[f'spy_r{n}']=np.r_[np.full(n,np.nan),spy[n:]/spy[:-n]-1]
    X['spy_rsi2']=rsi(spy,2);X['spy_rsi14']=rsi(spy,14);X['spy_dd']=spy/pd.Series(spy).rolling(250,min_periods=60).max().to_numpy()-1
    h,l=D.E['SPY'][:,1],D.E['SPY'][:,2];X['spy_ibs']=(spy-l)/(h-l+1e-9);X['spy_vol20']=pd.Series(np.r_[np.nan,spy[1:]/spy[:-1]-1]).rolling(20).std().to_numpy()
    for n in(20,50,200):X[f'b{n}']=np.nanmean(np.where(D.ok,D.Cf>roll(D.Cf,n),np.nan),1)
    X['nh']=np.nanmean(np.where(D.ok,D.Cf>=roll(D.H,250,'max')*.995,np.nan),1);X['nl']=np.nanmean(np.where(D.ok,D.Cf<=roll(D.L,250,'min')*1.005,np.nan),1);X['adv']=np.nanmean(np.where(D.ok,D.r1>0,np.nan),1);X['adv5']=pm(X['adv'],5)
    X['disp']=np.nanstd(np.where(D.ok,D.r1,np.nan),1);X['disp20']=pm(X['disp'],20)
    X['vix_r']=X['VIX']/pm(X['VIX'],20)-1;X['vts']=X['VIX']/X['VIX3M'];X['vix_pct']=pd.Series(X['VIX']).rolling(250,min_periods=120).rank(pct=True).to_numpy()
    X['hy20']=X['BAMLH0A0HYM2']-np.r_[np.full(20,np.nan),X['BAMLH0A0HYM2'][:-20]];X['t10_20']=X['DGS10']-np.r_[np.full(20,np.nan),X['DGS10'][:-20]]
    X['baa']=X['DBAA']-X['DGS10'];X['baa20']=X['baa']-np.r_[np.full(20,np.nan),X['baa'][:-20]]
    X['cyc']=pd.Series(e('XLY')/e('XLP')).pct_change(20).to_numpy();X['smid']=pd.Series(e('IWM')/spy).pct_change(20).to_numpy()
    d=pd.to_datetime(c.astype(str));X['dow']=d.dayofweek.to_numpy('float64');X['mon']=d.month.to_numpy('float64');k=pd.Series(np.arange(len(c))).groupby(c.to_numpy()//100);X['tom']=(k.transform('size')-k.cumcount()-1).to_numpy('float64');X['dom']=k.cumcount().to_numpy('float64')
    return X
