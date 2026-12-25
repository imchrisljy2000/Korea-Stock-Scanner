"""장기용 모델 견주기: 기울이기 유무, 60·120일 SPY차와 전액 분산 계좌"""
from lz import *;import time
def cmp(names,ls=(5e7,),tilt=(0,1),n=4,K=20,ex=200,mn=20,**k):
    o=[]
    for f in names:
        z=zm(getattr(mdl,f,f))
        for w in tilt:
            v=z+w*TL
            for l in ls:
                S=smat(v,l);r,_n=dayrank(v,AMT>=l);y=np.nanmean(ic120(r,_n)) if True else 0;o.append(dict(모델=f.replace('lgb_','').replace('_s0','')[:34],기울=w,문턱=f'{l/1e6:.0f}M',IC120=round(y,4))|pick(v,l,ks=(20,))|ltacc(S,K,2*K,ex,mn,n=n,**k))
    return pd.DataFrame(o)
Y120=np.load('v_Y120.npy')
def ic120(r,n):
    c=np.full(T,np.nan)
    for t in range(np.searchsorted(cal,20100101),T,10):
        a,b=st[t],st[t+1];g=np.flatnonzero(np.isfinite(r[a:b])&np.isfinite(Y120[a:b]))
        if len(g)>100:c[t]=-np.corrcoef(r[a:b][g].argsort().argsort(),Y120[a:b][g].argsort().argsort())[0,1]
    return c
mom,im,vol,lv=ch('1','m12_1'),ch('6','i_m12_1'),ch('1','vol250'),ch('3','lvV20');TL=-.3*vol+.15*(mom+im+lv)
if __name__=='__main__':
    pd.set_option('display.width',330);A6='lgb_123456A';A9='lgb_1234569ABC'
    print(cmp(sys.argv[1:] or ['G7',f'{A6}_Z60_l_s0',f'{A6}_ZH_l_s0',f'{A6}_YH_l_s0',f'{A9}_Z60_l_s0',f'{A9}_ZH_l_s0',f'{A9}_YH_l_s0',f'{A9}_ZH_b_s0',f'{A9}_ZH_X_s0',f'{A9}_RH_l_s0','lgb_9BC_ZH_l_s0','lgb_12469BC_ZH_l_s0']).to_string(index=False))
