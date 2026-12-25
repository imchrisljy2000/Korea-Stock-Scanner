"""분봉이 끝난 뒤(2026-04~)를 야후 일봉으로 잇기: 분할 되돌린 원래 값으로 바꿔 mn/m1bx_2026.parquet 로. 겹치는 기간으로 거래대금·거래량 비율을 견줌"""
import unlock,json,io,pandas as pd,numpy as np,sys,os
if not os.path.exists('dat/xnow.parquet') or 'pull' in sys.argv:
    unlock.pull();open('dat/xnow.parquet','wb').write(unlock.open_('xnow'));open('dat/xnowinfo.json','wb').write(unlock.open_('xnowinfo'))
x=pd.read_parquet('dat/xnow.parquet');J=json.load(open('dat/xnowinfo.json'));print('기호',x.s.nunique(),'줄',len(x),x.d.min(),x.d.max(),'못 받음',len(J['miss']))
x['s']=x.s.astype(str).str.replace('/','.');K=[]
f=np.ones(len(x));s=x.s.to_numpy();d=x.d.to_numpy();idx=x.groupby('s').indices;ns=0
for k,v in J['info'].items():
    k=k.replace('/','.')
    for ts,a,b in v['split']:
        t=int(pd.Timestamp(ts,unit='s').strftime('%Y%m%d'))
        if a and b and a!=b and k in idx:g=idx[k];f[g[d[g]<t]]*=a/b;K.append((k,f'{t//10000}-{t//100%100:02d}-{t%100:02d}',f'{a}:{b}'));ns+=1
for c in 'ohlc':x[c]=(x[c]*f).astype('float32')
x['v']=x.v/f;pd.DataFrame(K,columns=['s','d','f']).to_parquet('dat/xspl.parquet');print('분할',ns)
m=pd.read_parquet('mn/m1b_2026.parquet',columns=['ticker','d','o','h','l','c','a','v16','v','dv']);last=int(m.d.max());print('분봉 끝',last)
q=m.merge(x.rename(columns=dict(s='ticker',o='o2',h='h2',l='l2',c='c2',v='v2')),on=['ticker','d']);q=q[(q.dv>5e6)];cl=np.where(np.isfinite(q.a)&(np.abs(q.a/q.c-1)<.2),q.a,q.c)
print('겹치는 줄',len(q),'종가 차이 가운데/90%',np.nanquantile(np.abs(cl/q.c2-1),[.5,.9,.97]).round(4),'시가',np.nanquantile(np.abs(q.o/q.o2-1),[.5,.9]).round(4))
r=(q.dv+np.nan_to_num(q.v16)*cl)/(q.v2*(q.h2+q.l2+q.c2)/3);rv=(q.v+np.nan_to_num(q.v16))/q.v2;print('거래대금 비율',np.nanquantile(r,[.1,.25,.5,.75,.9]).round(3),'거래량 비율',np.nanquantile(rv,[.1,.5,.9]).round(3))
k=float(np.nanmedian(r));kv=float(np.nanmedian(rv));y=x[x.d>last].copy();y=y[np.isfinite(y.c)&(y.v>0)]
o=pd.DataFrame(dict(ticker=pd.Categorical(y.s),d=y.d.astype('int32'),o=y.o,h=y.h,l=y.l,c=y.c,a=np.nan,v16=0.,v=y.v*kv,dv=y.v*(y.h+y.l+y.c)/3*k));o.to_parquet('mn/m1bx_2026.parquet',index=False);print('이을 줄',len(o),'기호',o.ticker.nunique(),o.d.min(),o.d.max())
