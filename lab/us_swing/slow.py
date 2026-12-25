"""모델 점수의 힘이 언제까지 가나: 고유 수익을 1~20일, 21~60일, 61~120일 구간으로 나눠 순위상관과 상위 5% 고유 수익"""
from lz import *
YY={h:np.load(f'v_Y{h}.npy') for h in(20,40,60,120)};ZZ={h:np.load(f'v_Z{h}.npy') for h in(20,60,120)};W_={'1-20':YY[20],'21-60':YY[60]-YY[20],'61-120':YY[120]-YY[60],'21-120(Z)':ZZ[120]-ZZ[20]};D_=np.arange(np.searchsorted(cal,20100101)//10*10,T,10);A6='lgb_123456A';A9='lgb_1234569ABC';o=[]
def row(nm,p,l=5e7):
    e=dict(모델=nm);p=np.where(AMT>=l,p,np.nan)
    for k,y in W_.items():
        c=[];tp=[];yr=[]
        for t in D_:
            a,b=st[t],st[t+1];g=np.flatnonzero(np.isfinite(p[a:b])&np.isfinite(y[a:b]))
            if len(g)<100:continue
            x=p[a:b][g];q=y[a:b][g];c.append(np.corrcoef(x.argsort().argsort(),q.argsort().argsort())[0,1]);tp.append(np.clip(q[np.argsort(-x)[:max(10,len(g)//20)]],-.6,1).mean()*100);yr.append(yT[t])
        c=np.array(c);tp=np.array(tp);yr=np.array(yr);lag=dict(zip(W_,(3,5,7,11)))[k];e[k]=f'{c.mean():+.3f}(t{nw(c,lag):.1f}) 상위 {tp.mean():+.2f}(t{nw(tp,lag):.1f}) '+'/'.join(f'{c[(yr>=a)&(yr<=b)].mean():+.2f}' for a,b in PS)
    o.append(e)
for nm,f in(('G7',mdl.G7),('Z60',f'{A6}_Z60_l_s0'),('Z60+재무',f'{A9}_Z60_l_s0'),('ZH',f'{A6}_ZH_l_s0'),('ZH+재무',f'{A9}_ZH_l_s0'),('YH+재무',f'{A9}_YH_l_s0'),('9BC만 ZH','lgb_9BC_ZH_l_s0'),('12469BC ZH','lgb_12469BC_ZH_l_s0')):row(nm,zm(f))
for g,k,sg in(('9','f_rdp',1),('C','c_ny',1),('1','m12_1',1),('6','i_m12_1',1),('9','f_gpa',1),('C','c_iss3',-1),('9','f_ag',-1),('9','f_acc',-1),('A','a_sum4',1),('1','ivol60',-1),('C','c_pio',1),('B','h_dn',1),('C','c_ebev',1)):row(f'{g}:{k}',sg*np.where(np.isfinite(zr(ch(g,k)))&(ch(g,k)!=0),ch(g,k),np.nan))
pd.set_option('display.width',330);pd.set_option('display.max_colwidth',90);print(pd.DataFrame(o).to_string(index=False))
