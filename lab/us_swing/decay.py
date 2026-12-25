"""추천한 뒤 며칠째까지 이득이 쌓이나: 상위 K의 SPY차(%)를 보유 일수별로, 장세별로"""
from reg import *;import mdl
hot=dn|(vx>=20);fall=vx<pd.Series(vx).rolling(10).mean().to_numpy()
p=mix(getattr(mdl,sys.argv[1]));r,n=dayrank(p);O_=Of;s0=SPY[:,0].astype('f8');o=[]
for k in(5,10,20):
    w=np.flatnonzero((r<=k)&(yT[i]>=2010));d,jj=i[w],j[w]
    for nm,m in(('모든 날',np.ones(T,bool)),('뜨거움',hot),('평온',~hot),('뜨거움·VIX 내림',hot&fall)):
        e=dict(상위=k,장세=nm)
        for h in(1,2,3,5,10,15,20,30,40,60):
            g=(d+1+h<T)&m[d];a=O_[d[g]+1+h,jj[g]]/O_[d[g]+1,jj[g]]-1;b=s0[d[g]+1+h]/s0[d[g]+1]-1;x=np.clip(a,-.95,3)-b;q=pd.Series(x*100).groupby(d[g]).mean();e[f'{h}일']=f'{q.mean():+.2f}({nw(q.reindex(range(T)).to_numpy()[2010*0:],max(1,h//2)):.1f})'
        o.append(e)
print(pd.DataFrame(o).to_string(index=False))
