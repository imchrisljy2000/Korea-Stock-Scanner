import sys,numpy as np
src=open('pack.py').read();exec(src[:src.index("if 'seq' not in sys.argv:")])
Z=np.load('v_idx.npz');i,cal=Z['i'],Z['cal'];ev=np.flatnonzero((i%2==0)&(cal[i]>=20070101));L=open('pk/cols.txt').read().split('\n')
for g in sys.argv[1:]:
    f=np.load(f'v_X{g}.npy',mmap_mode='r');o=np.empty((len(ev),f.shape[1]),np.uint8)
    for a in range(0,len(ev),400_000):o[a:a+400_000]=f[ev[a:a+400_000]]
    put(f'X{g}',o);L=[x for x in L if not x.startswith(g+'|')]+[f'{g}|{c}' for c in np.load(f'v_X{g}_c.npy').astype(str)]
open('pk/cols.txt','w').write('\n'.join(L))
