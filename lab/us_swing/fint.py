"""마지막 검증용 학습: 그해 전까지만 배워 그해를 예측. python3 fint.py <정답:나무> <해> <시드> → fin/p_*.npy (줄 순서는 fin/idx.npz)"""
import numpy as np,lightgbm as lgb,sys,time,os
t0=time.time();conf,q,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);gl,tr=conf.split(':');nt=int(os.environ.get('NT','2'))
z=np.load('fin/idx.npz');gd,cal=z['gd'],z['cal'];X=np.load('fin/X.npy',mmap_mode='r')
def rk(y):
    o=np.full(len(y),np.nan,np.float32);ok=np.flatnonzero(np.isfinite(y));o_=ok[np.lexsort((y[ok],gd[ok]))];g=gd[o_];s=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]]);n=np.diff(np.r_[s,len(g)]);r=np.arange(len(g))-np.repeat(s,n);m=np.repeat(n,n);v=(r+.5)/m*2-1;v[m<50]=np.nan;o[o_]=v;return o
L=lambda k:np.load(f'fin/{k}.npy')
y,h=(rk(np.mean([rk(L(gl[0]+k)) for k in('10','20','40')],0)),40) if gl in('ZM','YM') else(rk(np.mean([rk(L(gl[0]+k)) for k in('20','40','60')],0)),60) if gl in('ZL','YL') else (rk(L(gl)),int(gl[1:]))
B=dict(objective="regression",learning_rate=.05,num_leaves=16,min_data_in_leaf=4000,feature_fraction=.2,bagging_fraction=.5,bagging_freq=1,lambda_l2=100,verbose=-1,num_threads=nt,max_bin=63)
P,n=dict(b=(B,300),x=(B|dict(extra_trees=True,num_leaves=32),400),l=(B|dict(num_leaves=64,learning_rate=.02,min_data_in_leaf=1500,feature_fraction=.1),900),X=(B|dict(extra_trees=True,num_leaves=128,learning_rate=.03,min_data_in_leaf=1500,feature_fraction=.15),1200),L=(B|dict(num_leaves=192,learning_rate=.015,min_data_in_leaf=800,feature_fraction=.08),1500))[tr]
hi=np.searchsorted(cal,q*10000)-h-2;lo=np.searchsorted(cal,int(os.environ.get('LO','20070101')));etf=np.load('fin/etf.npy');k=np.flatnonzero(np.isfinite(y)&~etf&(gd<hi)&(gd>=lo)&(gd%4==(q+seed)%2*2));te=np.flatnonzero((cal[gd]//10000)==q)
m=lgb.train(P|dict(seed=q+100*seed),lgb.Dataset(np.asarray(X[k]),y[k],params=dict(max_bin=63)),n);p=m.predict(np.asarray(X[te]),num_threads=nt).astype(np.float32);np.savez(f"fin/p_{conf.replace(':','_')}_{q}_{seed}.npz",te=te.astype(np.int32),p=p);m.save_model(f"fin/m_{conf.replace(':','_')}_{q}_{seed}.txt");print(conf,q,seed,'배움',len(k),'예측',len(te),round(time.time()-t0),'초',flush=True)
