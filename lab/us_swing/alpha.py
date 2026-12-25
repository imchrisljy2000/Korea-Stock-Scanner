"""계좌 모의를 SPY에 견줘 베타와 알파(연 %)로. 배당 없는 값이라 알파는 연 1%p쯤 적게 나옴"""
from vsum import *
s=SPY[:,3].astype('f8');sr=np.r_[0,s[1:]/s[:-1]-1]
def ab(eq,a=2010,b=2023):
    r=np.r_[0,eq[1:]/eq[:-1]-1];m=(yT>=a)&(yT<=b);x=pd.Series(sr[m]).rolling(5).sum()[4::5];y=pd.Series(r[m]).rolling(5).sum()[4::5];B=np.cov(x,y)[0,1]/x.var();al=(y-B*x);return B,al.mean()*5040/20*0+al.mean()*50.4*100,al.mean()/al.std()*50.4**.5
def run(p,m=None,K=20,ex=160,ev=2,c=.0015,mh=0,allow=None):
    r,n=dayrank(p,m);S=np.zeros((T,N),np.int32);g=np.isfinite(r)&(r<=1500);S[i[g],j[g]]=r[g];eq,inv,tr=sim(S,Of,Cl,np.arange(T)%ev==0,np.ones(T,bool) if allow is None else allow,np.zeros(T,bool),K,ex,mh,0.,c,0.);return eq,tr
def row(nm,eq,tr,ps=PS):
    q=perf(eq,yT,2010,2023);B,A,I=ab(eq);x=np.array([z[3] for z in tr]);hh=np.array([z[1]-z[0] for z in tr]);d=dict(방식=nm,전체=f'{q[0]*100:+.1f}% {q[1]:.2f} {q[2]*100:.0f}%',베타=round(B,2),알파=round(A,1),정보비율=round(I,2),매매=len(tr),보유=round(hh.mean()));
    for a,b in ps:q=perf(eq,yT,a,b);z=ab(eq,a,b);d[f'{a%100}-{b%100}']=f'{q[0]*100:+.0f}% α{z[1]:+.1f}'
    return d
if __name__=='__main__':
    from cond4 import feat
    atr=feat('atr');be=feat('beta');P='lgb_12345678';p=mix('+'.join(f'{P}_{k}_s0' for k in('Y20_b','YM_b','YM_x','YM_l','ZM_b')));o=[]
    for nm,m in(('모두',None),('5천만↑',AMT>5e7),('1억↑',AMT>1e8),('2억↑',AMT>2e8),('베타 아래 50%',be<.5),('변동성 아래 50%',atr<.5),('1억↑·변동성 아래 60%',(AMT>1e8)&(atr<.6)),('5천만↑·베타 아래 60%',(AMT>5e7)&(be<.6))):
        for K,ex in((10,80),(20,160),(40,300)):eq,tr=run(p,m,K,ex);o.append(row(f'{nm} {K}종목',eq,tr))
    for c in(.0005,.001,.0015,.003):eq,tr=run(p,None,20,160,2,c);o.append(row(f'모두 20종목 편도 {c*100:.2f}%',eq,tr))
    for ex in(20,60):
        for c in(.0005,.0015):eq,tr=run(p,None,20,ex,2,c);o.append(row(f'20종목 {ex}위밖 매도 편도 {c*100:.2f}%',eq,tr))
    print(pd.DataFrame(o).to_string(index=False))
