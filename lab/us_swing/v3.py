"""3판 자료 불러오기: 그 시절 종목 그대로(없어진 종목 포함) 1998~2023(봉인 해제는 seal=True로만)"""
from core import *;import os,gc
class V3:
    def __init__(s,seal=False,liq=1e7,minp=5.,y0=int(os.environ.get('Y0','20020101')),need=('O','H','L','C','V','A','RAW')):
        s.dir='v3s' if seal else 'v3';z=np.load(f'{s.dir}/base.npz',allow_pickle=True);cal=z['cal'];s.g0=int(np.searchsorted(cal,y0));s.cal=cal[s.g0:];s.T=len(s.cal);s.yr=s.cal//10000;s.nm=pd.read_parquet(f'{s.dir}/names.parquet');s.tick=s.nm.s.to_numpy().astype(str);s.N=len(s.tick);G=lambda k:np.load(f'{s.dir}/{k}.npy',mmap_mode='r')[s.g0:]
        s.O,s.H,s.L,s.C,s.V,s.amt1,s.Praw=(np.array(G(k)) if k in need else None for k in('O','H','L','C','V','A','RAW'))
        s.hist0=np.cumsum(np.isfinite(np.load(f'{s.dir}/C.npy',mmap_mode='r')),0)[s.g0:].astype(np.int32)      # 자료가 있는 날 수(상장 나이)
        s.amt=roll(s.amt1,20,'mean',15);s.last=np.array([np.flatnonzero(np.isfinite(s.C[:,j]))[-1] if np.isfinite(s.C[:,j]).any() else -1 for j in range(s.N)])
        s.Cf=F32(pd.DataFrame(s.C).ffill(limit=5).to_numpy());pc=sh(s.Cf,1);s.r1=F32(s.C/pc-1);bad=np.nan_to_num(np.abs(np.log(s.C/pc)))>np.log(3.5)
        s.ok=np.isfinite(s.C)&(s.amt>=liq)&(s.Praw>=minp)&(s.hist0>=250)&(roll(bad.astype(np.float32),60,'sum',1)==0)
        v=roll(s.r1,60,'std',30);s.ok&=np.nan_to_num(v)>.005                                             # 거의 움직이지 않는 것(현금 인수 확정, 스팩) 제외
        tr=np.fmax(s.H-s.L,np.fmax(np.abs(s.H-pc),np.abs(s.L-pc)))/pc;s.atr=np.clip(roll(tr,14,'mean',10),.004,.25)
        # 사라진 뒤의 값: 마지막 종가. 헐값(2달러 아래)이거나 알려진 파산은 크게 깎고, 현금 인수처럼 잠잠했던 게 아니면 5% 깎음
        cf=F32(pd.DataFrame(s.C).ffill().to_numpy());s.Of=s.O.copy();m=~np.isfinite(s.Of);s.Of[m]=sh(cf,1)[m];FAIL={'SIVB':20230310,'SBNY':20230313,'FRC':20230501,'RINO':20101118,'CCME':20110314,'LFT':20110517,'PUDA':20110411,'AHM':20070731,'RFX':20051013,'NEW':20070313,'LEH':20080918}
        s.pen=np.ones(s.N,np.float32)
        for j in range(s.N):
            l=s.last[j]
            if 0<=l<s.T-3:
                q=v[l,j];x=1.
                if s.tick[j] in FAIL and abs(s.cal[l]-FAIL[s.tick[j]])<300:x=.1
                elif s.Praw[l,j]<2:x=.4
                elif not(np.nanstd(s.r1[max(0,l-10):l+1,j])<.007):x=.95
                s.pen[j]=x;s.Of[l+1:,j]=s.C[l,j]*x
        with np.errstate(all='ignore'):s.mk=np.nan_to_num(np.nanmean(np.where(sh1(s.ok),np.clip(s.r1,-.5,.5),np.nan),1))
        z=np.load('seal.npz' if seal else 'dev.npz',allow_pickle=True);c2=z['cal'];ix=np.searchsorted(c2,s.cal);good=(ix<len(c2))&(c2[np.minimum(ix,len(c2)-1)]==s.cal);s.E={}
        for k in z.files:
            if k.startswith('E_'):o=np.full((s.T,5),np.nan,np.float32);o[good]=z[k][ix[good]];s.E[k[2:]]=o
        s.P=s.C;s.mem=s.ok;s.ksrc=np.ones(s.N,bool);s.Vraw=None;s._f={}
    fwd=Data.fwd;bench=Data.bench
if __name__=='__main__':
    D=V3();print(D.T,D.N,D.cal[0],D.cal[-1]);dead=(D.last<D.T-3)
    ew=1+D.mk;rows=[]
    for y in range(2003,2024):
        m=D.yr==y;f=lambda e:(D.E[e][m,3][-1]/D.E[e][np.flatnonzero(m)[0]-1,3]-1)*100 if np.isfinite(D.E[e][np.flatnonzero(m)[0]-1,3]) else np.nan;rows.append(dict(해=y,후보=int(D.ok[m].sum(1).mean()),뒤에사라진비율=round(float((D.ok[m]&dead).sum()/D.ok[m].sum()),2),후보평균=round((np.prod(ew[m])-1)*100,1),SPY=round(f('SPY'),1),RSP=round(f('RSP'),1),IWM=round(f('IWM'),1),MDY=round(f('MDY'),1)))
    print(pd.DataFrame(rows).to_string(index=False));print('끝난 처리',pd.Series(D.pen[dead]).round(2).value_counts().to_dict())
