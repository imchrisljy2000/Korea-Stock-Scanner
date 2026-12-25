"""마지막 검증용 묶음을 잠가 finpk/에 (uslab-fin 브랜치로 올림)"""
import numpy as np,os,secrets,time,zstandard as zs
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
t0=time.time();os.makedirs('finpk',exist_ok=True);K=AESGCM(bytes.fromhex(open('pack.key').read().strip()));tot=0
def put(name,a,n=60_000_000):
    global tot
    b=memoryview(np.ascontiguousarray(a)).cast('B');q=0
    for s in range(0,len(b),n):
        c=zs.ZstdCompressor(level=3).compress(b[s:s+n]);iv=secrets.token_bytes(12);d=iv+K.encrypt(iv,c,None);open(f'finpk/{name}.{q:03d}','wb').write(d);tot+=len(d);q+=1
    open(f'finpk/{name}.meta','w').write(f'{a.dtype.str}|{",".join(map(str,a.shape))}|{q}');print(name,a.shape,a.dtype,f'{tot/1e6:.0f}MB',round(time.time()-t0),flush=True)
z=np.load('fin/idx.npz');yr=z['cal'][z['gd']]//10000
# 2007년부터, 2023년 전은 짝수 날(그대로), 뒤는 배우는 데 쓰는 날(네 날에 하나 두 갈래)과 2024년부터 예측할 모든 날
use=np.flatnonzero((yr>=2007)&((yr>=2024)|(z['gd']%2==0)));print('줄',len(use),'/',len(yr));np.save('fin/use.npy',use)
put('gd',z['gd'][use].astype(np.int16));put('cal',z['cal'].astype(np.int32));put('etf',np.load('fin/etf.npy')[use].astype(np.int8))
for k in('Y20','Y10','Y40','Z10','Z20','Z40'):put(k,np.clip(np.load(f'fin/{k}.npy')[use],-1,4).astype(np.float32))
X=np.load('fin/X.npy',mmap_mode='r');a=np.empty((len(use),X.shape[1]),np.uint8)
for s in range(0,len(use),400_000):a[s:s+400_000]=X[use[s:s+400_000]]
put('X',a)
