"""시험한 모델×매매 규칙을 모두 넣어 과최적화 확률을 셈"""
from pbo import *;import glob,time
t0=time.time();ms=sorted(os.path.basename(f)[4:-4] for f in glob.glob('v_p_*.npy'));ok=[]
for m in ms:
    p=np.load(f'v_p_{m}.npy');g=np.isfinite(p);y=np.unique(yT[i[g]])
    if y.min()<=2010 and y.max()>=2023:ok.append(m)
print('온 기간 예측이 있는 모델',len(ok));mom,im,vol,lv=ch('1','m12_1'),ch('6','i_m12_1'),ch('1','vol250'),ch('3','lvV20');M=[];nm=[]
for m in ok+['E1','E2','E3','E4']:
    z=zm(getattr(mdl,m,m))
    for tn,w in(('0',0),('기울임',1)):
        v=z+w*(-.3*vol+.15*(mom+im+lv))
        for l in(1e7,1e8):
            S=smat(v,l)
            for K,ex in((5,40),(10,80),(10,160),(20,160)):
                eq,inv,tr=simx(S,Of,Cl,D2,A,~A,K,ex,0,.0015,SR,.0005,np.full(T,K));r=np.r_[0,eq[1:]/eq[:-1]-1]-SR;M.append(r[(yT>=2010)&(yT<=2023)]);nm.append(f'{m}|{tn}|{l/1e6:.0f}M|{K}/{ex}')
    if len(M)%80==0:print(len(M),round(time.time()-t0),flush=True)
M=np.array(M).T;np.savez('pbo_m.npz',M=M.astype(np.float32),nm=np.array(nm));sr=M.mean(0)/M.std(0)*252**.5;o=np.argsort(-sr);print('시험한 계좌',M.shape[1]);print(pd.DataFrame(dict(계좌=np.array(nm)[o[:15]],SPY보다_샤프=sr[o[:15]].round(2),한해초과=(M.mean(0)[o[:15]]*25200).round(1))).to_string(index=False))
for lab,q in(('전부',np.ones(len(nm),bool)),('기울임만',np.array(['기울임' in x for x in nm])),('기울임·1천만',np.array([('기울임' in x)&('|10M' in x) for x in nm]))):
    a,b,c=cscv(M[:,q]);print(lab,int(q.sum()),'과최적화 확률',round(a*100,1),'% 고른 것의 뒤 구간 샤프(SPY 대비)',round(b,2),'뒤 구간 마이너스 확률',round(c*100,1),'%')
best=o[0];vs=np.var(M.mean(0)/M.std(0));eff=[1,10,50,200,1000]
for N_ in eff:d=dsr(M[:,best],N_,vs);print('시험 횟수',N_,'우연 최고 샤프',round(d[2],2),'진짜일 확률',round(d[0],4))
