"""봉인용으로 다시 만든 신호가 개발용과 같은지: 2023년(개발 구간)만 견줌"""
import numpy as np,pandas as pd,sys
a=np.load('v_idx.npz');b=np.load('vs_idx.npz');ka=pd.DataFrame(dict(d=a['cal'][a['i']],s=a['tick'][a['j']]));ka['r']=np.arange(len(ka));ka=ka[ka.d>=20230101];kb=pd.DataFrame(dict(d=b['cal'][b['i']],s=b['tick'][b['j']]));kb['q']=np.arange(len(kb));kb=kb[kb.d<20240101];m=ka.merge(kb,on=['d','s']);print('2023년 줄 개발',len(ka),'봉인용',len(kb),'겹침',len(m));m=m.sample(200000,random_state=0) if len(m)>200000 else m
for g in (sys.argv[1] if len(sys.argv)>1 else '123456A'):
    try:x=np.load(f'v_X{g}.npy',mmap_mode='r')[np.sort(m.r)];y=np.load(f'vs_X{g}.npy',mmap_mode='r')
    except FileNotFoundError:print(g,'없음');continue
    m2=m.sort_values('r');y=y[m2.q.to_numpy()];c=np.load(f'v_X{g}_c.npy').astype(str);c2=np.load(f'vs_X{g}_c.npy').astype(str);assert list(c)==list(c2),g
    d=np.abs(x.astype(int)-y.astype(int));bothz=((x==0)!=(y==0)).mean(0);cr=[np.corrcoef(x[:,k],y[:,k])[0,1] if x[:,k].std()>0 and y[:,k].std()>0 else np.nan for k in range(x.shape[1])]
    o=np.argsort(np.nan_to_num(cr,nan=9));print(g,'평균 차이(255 중)',round(d.mean(),2),'빈칸이 다른 비율',round(bothz.mean(),4),'상관 낮은 것',[(c[k],round(float(cr[k]),3)) for k in o[:8]])
r=np.load('v_R20.npy',mmap_mode='r');s=np.load('vs_R20.npy',mmap_mode='r');u=r[m2.r.to_numpy()];v=s[m2.q.to_numpy()];g=np.isfinite(u)&np.isfinite(v);early=(m2.d<20231101).to_numpy();print('20일 수익 상관(2023년 1~10월)',np.corrcoef(u[g&early],v[g&early])[0,1],'빈칸 다름',(np.isfinite(u[early])!=np.isfinite(v[early])).mean())
