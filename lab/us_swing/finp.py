"""마지막 검증용 꾸러미: 개발 자료(2004~2022, 짝수 날)와 봉인용 자료(2023~, 모든 날)를 한 줄로 이음. 성적은 계산하지 않음"""
import numpy as np,os,gc,time
t0=time.time();os.makedirs('fin',exist_ok=True);G='123456A';a=np.load('v_idx.npz');b=np.load('vs_idx.npz');cal=np.unique(np.r_[a['cal'],b['cal']]);ia=np.searchsorted(cal,a['cal'])[a['i']];ib=np.searchsorted(cal,b['cal'])[b['i']]
ea=np.flatnonzero((a['cal'][a['i']]<20230101)&(a['i']%2==0));eb=np.flatnonzero(b['cal'][b['i']]>=20230101);print('줄',len(ea),len(eb),'달력',cal[0],cal[-1],len(cal))
gd=np.r_[ia[ea],ib[eb]].astype(np.int32);src=np.r_[np.zeros(len(ea),np.int8),np.ones(len(eb),np.int8)];row=np.r_[ea,eb].astype(np.int64);np.savez('fin/idx.npz',gd=gd,src=src,row=row,cal=cal)
C=[];n=0
for g in G:C+=[f'{g}:{c}' for c in np.load(f'v_X{g}_c.npy').astype(str)]
X=np.lib.format.open_memmap('fin/X.npy','w+',np.uint8,(len(gd),len(C)));q=0
for g in G:
    for tg,e,o in(('v',ea,0),('vs',eb,len(ea))):
        f=np.load(f'{tg}_X{g}.npy',mmap_mode='r');k=f.shape[1]
        for s in range(0,len(e),300_000):
            z=f[e[s:s+300_000]];z=np.where(z==0,128,z).astype(np.uint8);X[o+s:o+s+len(z),q:q+k]=z
    q+=k;print(g,q,round(time.time()-t0),flush=True)
X.flush();np.save('fin/cols.npy',np.array(C))
for k in('Y20','Z10','Z20','Z40'):np.save(f'fin/{k}.npy',np.r_[np.load(f'v_{k}.npy',mmap_mode='r')[ea],np.load(f'vs_{k}.npy',mmap_mode='r')[eb]].astype(np.float32))
print('끝',round(time.time()-t0))
