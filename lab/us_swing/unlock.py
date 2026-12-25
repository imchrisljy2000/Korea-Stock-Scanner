"""uslab 브랜치의 잠긴 자료 풀기"""
import sys,glob,subprocess,os,re
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
K=serialization.load_pem_private_key(open('/home/claude/uslab/key.pem','rb').read(),None)
def pull():
    os.system('rm -rf /home/claude/uslab/lk && git clone -q --depth 1 -b uslab https://github.com/imchrisljy2000/Korea-Stock-Scanner /home/claude/uslab/lk')
def open_(name):
    b=b''.join(open(f,'rb').read() for f in sorted(glob.glob(f'/home/claude/uslab/lk/{name}.[0-9][0-9]')))
    n=int.from_bytes(b[:2],'big');k=K.decrypt(b[2:2+n],padding.OAEP(padding.MGF1(hashes.SHA256()),hashes.SHA256(),None))
    return AESGCM(k).decrypt(b[2+n:14+n],b[14+n:],None)
if __name__=='__main__':
    pull();os.makedirs('dat',exist_ok=True)
    for n in sorted({re.sub(r'\.\d\d$','',os.path.basename(f)) for f in glob.glob('lk/*.[0-9][0-9]')}):
        if n=="probe":continue
        d=open_(n);e='json' if d[:1] in b'[{' else 'parquet';open(f'dat/{n}.{e}','wb').write(d);print(n,e,len(d)//1000,'KB')
