"""신호 하나씩: 5천만 달러↑ 가운데 위 5%(또는 아래 5%)를 60·120일 들고 있을 때 SPY차(배당 포함)를 장세별로. 열흘마다"""
from lz import *;import time
t0=time.time();u=np.flatnonzero((yT[i]>=2010)&(AMT>=5e7)&(i%10==0));d=i[u];ud,di=np.unique(d,return_inverse=True);hot=(dn|(vx>=20))[ud];yy=yT[ud];nd_=len(ud);RT={h:np.where(np.isfinite(R6[h][u]),np.clip(R6[h][u],-97,400)+np.nan_to_num(DYr[u])*100*h/252-B6[h][d],np.nan) for h in(60,120)}
def tw(x,h):x=x[np.isfinite(x)];return nw(x,max(1,h//10)) if len(x)>20 else np.nan
def mean_by(sel,h):
    y=RT[h];g=sel&np.isfinite(y);n=np.bincount(di[g],minlength=nd_);return np.where(n>=5,np.bincount(di[g],weights=y[g],minlength=nd_)/np.maximum(n,1),np.nan)
o=[]
for gname in('1','2','3','4','5','6','A','9','B','C'):
    c=np.load(f'v_X{gname}_c.npy').astype(str);X=np.load(f'v_X{gname}.npy',mmap_mode='r')[u]
    for q,k in enumerate(c):
        v=X[:,q].astype('f4');v[v==0]=np.nan
        if np.isfinite(v).mean()<.15:continue
        p=pd.Series(v).groupby(di).rank(pct=True,method='average').to_numpy()
        for side,sel in(('위',p>.95),('아래',p<=.05)):
            a=mean_by(sel,60);b=mean_by(sel,120)
            if np.isfinite(b).sum()<150:continue
            o.append(dict(신호=f'{gname}:{k}',쪽=side,h60=np.nanmean(a),t60=tw(a,60),h120=np.nanmean(b),t120=tw(b,120),뜨60=np.nanmean(a[hot]),평60=np.nanmean(a[~hot]),평t60=tw(np.where(hot,np.nan,a),60),평120=np.nanmean(b[~hot]),평t120=tw(np.where(hot,np.nan,b),120),**{f'{x%100}-{z%100}':np.nanmean(b[(yy>=x)&(yy<=z)]) for x,z in PS}))
    del X
D=pd.DataFrame(o);D.to_parquet('scan6.parquet');D['같음']=(D[['10-14','15-18','19-23']]>0).all(axis=1);pd.set_option('display.width',250);print('시험',len(D),round(time.time()-t0));print('== 120일 t 높은 것');print(D[D['같음']].sort_values('t120',ascending=False).head(28).round(2).to_string(index=False));print('== 평온한 장 60일 t 높은 것');print(D.sort_values('평t60',ascending=False).head(22).round(2).to_string(index=False));print('후보 전체',np.nanmean(mean_by(np.ones(len(u),bool),60)).round(2),np.nanmean(mean_by(np.ones(len(u),bool),120)).round(2))
