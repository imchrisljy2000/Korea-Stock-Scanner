"""첫 모델 점수에 알려진 웃돈(모멘텀·업종 모멘텀·낮은 변동성·공매도 적음)을 얹으면: 거래대금 문턱별 상위 10·20의 SPY차와 알파"""
from reg import *;import mdl;from tt import series
X1=np.load('v_X1.npy',mmap_mode='r');c1=list(np.load('v_X1_c.npy').astype(str));X6=np.load('v_X6.npy',mmap_mode='r');c6=list(np.load('v_X6_c.npy').astype(str));X3=np.load('v_X3.npy',mmap_mode='r');c3=list(np.load('v_X3_c.npy').astype(str))
def col(X,c,k):
    v=np.asarray(X[:,c.index(k)]).astype('f4');v[v==0]=128;return v/255
p=mix(getattr(mdl,sys.argv[1]));m0=np.isfinite(p);q=p
mom,im,vol,lv,r120=col(X1,c1,'m12_1'),col(X6,c6,'i_m12_1'),col(X1,c1,'vol250'),col(X3,c3,'lvV20'),col(X1,c1,'hi250')
o=[]
def ev(nm,v,l):
    r,n=dayrank(np.where(m0,v,np.nan),AMT>=l);d=dict(방식=nm,문턱=f'{l/1e6:.0f}M')
    for k in(10,20):
        a,_,_=series(r,k,20);b=B[20]*100;x=a-b;m=(yT>=2010)&np.isfinite(x)&np.isfinite(b);be=np.polyfit(b[m],a[m],1)[0];al=a-be*b;d[f'SPY차{k}']=f'{np.nanmean(x[m]):+.2f}({nw(x[m],10):.1f})';d[f'베타{k}']=round(be,2);d[f'알파{k}']=f'{np.nanmean(al[m]):+.2f}({nw(al[m],10):.1f})';d[f'기간{k}']=' '.join(f'{np.nanmean(x[m&(yT>=a0)&(yT<=b0)]):+.2f}' for a0,b0 in PS)
    o.append(d)
for l in(1e7,5e7,1e8,3e8):
    ev('E1',q,l)
    for w in(.15,.3):
        ev(f'+모멘텀 {w}',q+w*mom,l);ev(f'+업종모멘텀 {w}',q+w*im,l);ev(f'-변동성 {w}',q-w*vol,l);ev(f'+공매도적음 {w}',q+w*lv,l);ev(f'+모멘텀·업종·공매도-변동성 {w}',q+w*(mom*.5+im*.5+lv*.5-vol*.5),l)
print(pd.DataFrame(o).to_string(index=False))
