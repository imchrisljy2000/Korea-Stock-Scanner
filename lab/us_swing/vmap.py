"""(그 시절 기호, 날짜) → 3판 표의 (t,j) 자리 찾기"""
import pandas as pd,numpy as np,re
norm=lambda s:re.sub(r'[^A-Z0-9]','',str(s).upper())
class Map:
    def __init__(s,D,strip=False):
        E=pd.read_parquet(f'{D.dir}/ent1.parquet');nj=pd.Series(D.nm.j.to_numpy(),index=D.nm.index);j=nj.reindex(E.root).to_numpy();g=np.isfinite(j);E=E[g].assign(j=j[g].astype(int));s.g0=D.g0;s.cal=D.cal;s.T=D.T;s.M={};k=[norm(x) for x in E.s] if strip else E.s
        for t,a,b,q,n in zip(k,E.a,E.b,E.j,E.n):s.M.setdefault(t,[]).append((a-D.g0,b-D.g0,q,n))
        s.strip=strip
    def __call__(s,cats,codes,t,slack=0):
        """cats: 기호 목록, codes: 줄마다 기호 번호, t: 줄마다 날짜 번호 → 줄마다 j(-1은 없음)"""
        out=np.full(len(codes),-1,np.int32);o=np.argsort(codes,kind='stable');c=codes[o];st=np.searchsorted(c,np.arange(len(cats)+1))
        for q,x in enumerate(cats):
            a,b=st[q],st[q+1]
            if b<=a:continue
            L=s.M.get(norm(x) if s.strip else str(x))
            if not L:continue
            ix=o[a:b];tt=t[ix]
            for u,v,j,n in sorted(L,key=lambda z:z[3]):
                m=(tt>=u-slack)&(tt<=v+slack);out[ix[m]]=j
        return out
def tix(D,d):
    d=np.asarray(d);t=np.searchsorted(D.cal,d);ok=(t<D.T);ok&=D.cal[np.minimum(t,D.T-1)]==d;return np.where(ok,t,-1)
