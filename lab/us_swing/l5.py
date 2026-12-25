"""1963~2009년에 통한 기준만으로 만든 '느린 점수'와 빠른 모델(G7·Z60)을 섞기"""
from l3 import *
pd.set_option('display.width',330);z0=lambda g,k:ch(g,k);nzm=lambda *a:np.nanmean(np.stack([np.where(x==0,np.nan,x) for x in a]),0)   # 빈칸은 빼고 평균
iss=-z0('C','c_iss3');iss1=-z0('9','f_iss');ny=z0('C','c_ny');rd=z0('9','f_rdp');gp=z0('9','f_gpa');fc=z0('C','c_fcfa');inv=-z0('C','c_invg');sue=z0('A','a_sum4')
rd0=np.maximum(rd,0)                                            # 연구개발비가 있는 회사 가운데 큰 쪽만 더함
q=lambda x:np.nan_to_num(x)
SL={'발행·환원':q(nzm(iss,iss1,ny)),'이익력':q(nzm(gp,fc)),'연구개발':rd0,'모멘텀':.5*(mom+im),'실적반응':sue}
G=zm(mdl.G7);Z6=zm('lgb_123456A_Z60_l_s0');ZC=zm('lgb_1234569ABC_Z60_l_s0');D0=np.where(np.isfinite(G),0,np.nan)
slow=SL['발행·환원']+SL['이익력']+SL['연구개발']+.5*SL['모멘텀']+.5*SL['실적반응'];slow_=zr(D0+slow);np.save('v_slow.npy',slow_.astype(np.float32));fast=zr(G+.5*Z6+.5*ZC)
if __name__=='__main__':
    o=[]
    def acc(nm,v,l=5e7,**k):S=smat(v,l);o.append(dict(방식=nm,문턱=f'{l/1e6:.0f}M')|pick(v,l,ks=(20,))|ltacc(S,k.pop('K',20),40,k.pop('ex',150),k.pop('mn',20),n=6,**k))
    for k,x in SL.items():acc('느림만: '+k,zr(D0+x)-.3*vol)
    acc('느린 점수만',slow_);acc('느린 점수만-변동성',slow_-.3*vol);acc('느린 점수만-변동성',slow_-.3*vol,l=2e8)
    for nm,F in(('G7',G),('빠름(G7+Z60 둘)',fast)):
        for w in(0,.25,.5,1):
            acc(f'{nm} + 느림 {w}',F+w*slow_-.3*vol+.15*(mom+im+lv));
        for w in(0,.5):acc(f'{nm} + 느림 {w}',F+w*slow_-.3*vol+.15*(mom+im+lv),l=2e8)
    print(pd.DataFrame(o).to_string(index=False))
