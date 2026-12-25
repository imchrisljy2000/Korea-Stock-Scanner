"""여러 모델을 한 줄씩: python3 vsum.py [@거래대금(백만)] 이름 ... (이름에 +를 넣으면 순위 평균으로 섞음)"""
from vev import *
def rankz(p):
    r,n=dayrank(p);return np.where(np.isfinite(r),1-(r-.5)/np.maximum(n[i],1),np.nan)
def mix(names):
    a=[rankz(np.load(f'v_p_{x}.npy')) for x in names.split('+')];return np.nanmean(np.stack(a),0) if len(a)>1 else a[0]
def one(name,p,m=None,ps=PS,h=20,ports=((10,60,4),(20,120,4)),eff=None):
    r,n=dayrank(p,m);d={'모델':name}
    for hh in(5,20,40):
        c=ic(r,n,hh);d[f'IC{hh}']=' '.join(f'{np.nanmean(c[(yT>=a)&(yT<=b)]):+.3f}({nw(c[(yT>=a)&(yT<=b)],max(1,hh//2)):.0f})' for a,b in ps)
    for k in(10,20):
        s=[]
        for a,b in ps:
            w=(r<=k)&(yT[i]>=a)&(yT[i]<=b)&np.isfinite(R[h]);ct=np.bincount(i[w],minlength=T);u=np.where(ct>0,np.bincount(i[w],weights=np.clip(Y[h][w],-.9,3),minlength=T)/np.maximum(ct,1),np.nan)*100;x=np.where(ct>0,np.bincount(i[w],weights=np.clip(R[h][w],-1,3),minlength=T)/np.maximum(ct,1),np.nan)*100-B[h]*100;s.append(f'{np.nanmean(u):+.2f}/{np.nanmean(x):+.2f}')
        d[f'상위{k} 고유/SPY차']=' '.join(s)
    S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=1000);S[i[g],j[g]]=r[g]
    for K,ex,ev in ports:
        eq,inv,tr=sim(S,Of,Cl,np.arange(T)%ev==0,np.ones(T,bool),np.zeros(T,bool),K,ex,0,0.,.0015,0.);d[f'{K}종목 계좌(연%/샤프)']=' '.join(f'{q[0]*100:+.0f}/{q[1]:.2f}' for q in(perf(eq,yT,a,b) for a,b in ps))
    return d
if __name__=='__main__':
    liq=None;L=[]
    for a in sys.argv[1:]:
        if a[0]=='@':liq=AMT>=float(a[1:])*1e6;continue
        L.append(one(a.replace('lgb_12345678','L8').replace('_s0','')+(f'' if liq is None else '*'),mix(a),liq))
    pd.set_option('display.width',400);pd.set_option('display.max_colwidth',60);print(pd.DataFrame(L).to_string(index=False))
