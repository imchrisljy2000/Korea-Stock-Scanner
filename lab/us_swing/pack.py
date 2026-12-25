"""깃허브 학습용 꾸러미: 짝수 번째 날의 줄(신호 전부, 고유·실제 수익)과 날마다 흐름. 조각마다 잠가서 pk/에"""
import numpy as np,os,sys,time,gc,io,zstandard as zs,secrets
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
t0=time.time();os.makedirs('pk',exist_ok=True);say=lambda *a:print(*a,round(time.time()-t0),flush=True)
if not os.path.exists('pack.key'):open('pack.key','w').write(secrets.token_hex(32))
K=AESGCM(bytes.fromhex(open('pack.key').read().strip()));tot=0
def put(name,a,n=60_000_000):
    """배열을 조각내 압축·잠금. 머리말 없이 .meta 에 모양을 적음"""
    global tot
    b=memoryview(np.ascontiguousarray(a)).cast('B');q=0
    for s in range(0,len(b),n):
        c=zs.ZstdCompressor(level=3).compress(b[s:s+n]);iv=secrets.token_bytes(12);d=iv+K.encrypt(iv,c,None);open(f'pk/{name}.{q:03d}','wb').write(d);tot+=len(d);q+=1
    open(f'pk/{name}.meta','w').write(f'{a.dtype.str}|{",".join(map(str,a.shape))}|{q}');say(name,a.shape,a.dtype,f'{tot/1e6:.0f}MB')
if 'seq' not in sys.argv:
    Z=np.load('v_idx.npz');i,j,cal=Z['i'],Z['j'],Z['cal'];ev=np.flatnonzero((i%2==0)&(cal[i]>=20070101));say('줄',len(ev));put('i',i[ev].astype(np.int16));put('j',j[ev].astype(np.int16));put('cal',cal.astype(np.int32));put('sec',Z['sec'][ev].astype(np.int8))
    for h in(5,10,20,40,60):put(f'Y{h}',np.clip(np.load(f'v_Y{h}.npy')[ev],-1,4).astype(np.float16));put(f'R{h}',np.load(f'v_R{h}.npy')[ev].astype(np.float16))
    C=[]
    for g in range(1,9):
        c=np.load(f'v_X{g}_c.npy').astype(str);C+=[f'{g}|{x}' for x in c];f=np.load(f'v_X{g}.npy',mmap_mode='r');o=np.empty((len(ev),f.shape[1]),np.uint8)
        for a in range(0,len(ev),400_000):o[a:a+400_000]=f[ev[a:a+400_000]]
        put(f'X{g}',o);del o;gc.collect()
    open('pk/cols.txt','w').write('\n'.join(C))
if 'seq' in sys.argv:
    from v3 import *;import vfeat
    D=V3();a=int(np.searchsorted(D.cal,20060601));S=np.zeros((D.T-a,D.N,10),np.float16);pc=sh(D.Cf,1);nz=lambda x,c:np.clip(np.nan_to_num(x[a:],posinf=0,neginf=0),-c,c).astype(np.float16)
    with np.errstate(all='ignore'):
        lr=np.log(D.C/pc);S[...,0]=nz(lr,.5);S[...,1]=nz(np.log(D.O/pc),.5);S[...,2]=nz(np.log(D.H/D.C),.4);S[...,3]=nz(np.log(D.L/D.C),.4);S[...,4]=nz(np.log(D.amt1/roll(D.amt1,60,'mean',20)),4);S[...,5]=nz(lr-np.log1p(D.mk)[:,None],.5)
        z=np.load('v_fin.npz');r=z['sv']/z['tv'];S[...,6]=nz(r-np.nanmedian(r,1,keepdims=True),.6);del r,z;gc.collect();D.O=D.H=D.L=D.V=D.amt1=None;gc.collect();RW=vfeat.minute_rows(D);L=lambda k,b='m1f':vfeat.mload(D,RW,k,b);S[...,7]=nz(L('sv1'),1);c0=L('c','m1b');S[...,8]=nz(-np.log1p(L('p1530')),.2);x=L('p10');S[...,9]=nz(np.log(c0*(1+x)/L('o','m1b')),.3)
    keep=D.ok[a:].any(0);put('S',S);put('S0',np.array([a],np.int32));put('mk',D.mk.astype(np.float32))
say('모두',f'{tot/1e6:.0f}MB')
