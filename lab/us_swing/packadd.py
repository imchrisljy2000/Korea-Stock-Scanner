import sys,re,numpy as np
src=open('pack.py').read();exec(src[:src.index("if 'seq' not in sys.argv:")])
Z=np.load('v_idx.npz');i,cal=Z['i'],Z['cal'];ev=np.flatnonzero((i%2==0)&(cal[i]>=20070101))
for k in sys.argv[1:]:put(k,np.load(f'v_{k}.npy')[ev].astype(np.float16))
