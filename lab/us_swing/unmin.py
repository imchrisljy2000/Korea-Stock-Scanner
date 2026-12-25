"""uslab-min 브랜치의 분봉 요약 풀기 → mn/"""
import glob,os,re,sys
from unlock import K,AESGCM,padding,hashes
def pull():os.system('rm -rf /home/claude/uslab/lm && git clone -q --depth 1 -b uslab-min https://github.com/imchrisljy2000/Korea-Stock-Scanner /home/claude/uslab/lm')
def open_(name):
    b=b''.join(open(f,'rb').read() for f in sorted(glob.glob(f'/home/claude/uslab/lm/{name}.[0-9][0-9]')));n=int.from_bytes(b[:2],'big');k=K.decrypt(b[2:2+n],padding.OAEP(padding.MGF1(hashes.SHA256()),hashes.SHA256(),None));return AESGCM(k).decrypt(b[2+n:14+n],b[14+n:],None)
if __name__=='__main__':
    pull();os.makedirs('mn',exist_ok=True)
    for n in sorted({re.sub(r'\.\d\d$','',os.path.basename(f)) for f in glob.glob('lm/*.[0-9][0-9]')}):
        d=open_(n);open(f'mn/{n}.parquet','wb').write(d);print(n,len(d)//1000,'KB')
