"""1~3개월 정답 모음(H1~H7)을 장기 규칙(15종목, 100위 밖, 최소 1개월·최대 6개월)으로 비교. 느린 점수는 셋 다 .35"""
import sys
from l5 import *
o=[]
for f in sys.argv[1:] or ('G7','H1','H2','H3','H4','H5','H6','H7'):
    z=zm(getattr(mdl,f,f))
    for w in(0,.35):
        for l in(5e7,1e8):
            v=z+w*slow_+TL;S=smat(v,l);r,_n=dayrank(v,AMT>=l);o.append(dict(모델=f,느림=w,문턱=f'{l/1e6:.0f}M')|pick(v,l,ks=(15,20))|ltacc(S,15,30,100 if l<9e7 else 80,20,sc=4,n=10))
pd.set_option('display.width',330);print(pd.DataFrame(o).drop(columns=['비중','20종목 60일']).to_string(index=False))
