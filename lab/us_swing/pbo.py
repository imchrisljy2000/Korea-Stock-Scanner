"""과최적화 확률(CSCV): 시험한 계좌들의 'SPY보다 더 번 하루 수익'을 16조각으로 나눠, 앞서 가장 좋았던 것이 나머지에서도 가운데 위인지. 디플레이트 샤프도 함께"""
from robu import *;from itertools import combinations;from scipy.stats import norm,skew,kurtosis
def rets(v,l,K,ex,al=None):
    eq,inv,tr=simx(smat(v,l),Of,Cl,D2,A if al is None else al,~A,K,ex,0,.0015,SR,.0005,np.full(T,K));r=np.r_[0,eq[1:]/eq[:-1]-1]-SR;return r[(yT>=2010)&(yT<=2023)]
def cscv(M,S=16):
    n=len(M)//S*S;M=M[:n].reshape(S,-1,M.shape[1]);mu=M.mean(1);sq=(M**2).mean(1);lam=[];deg=[]
    for c in combinations(range(S),S//2):
        a=np.zeros(S,bool);a[list(c)]=True;f=lambda m:(mu[m].mean(0)/np.sqrt(np.maximum(sq[m].mean(0)-mu[m].mean(0)**2,1e-12)))
        i_,o_=f(a),f(~a);b=i_.argmax();rk=(o_<o_[b]).mean();rk=np.clip(rk,1/(len(o_)+1),1-1/(len(o_)+1));lam.append(np.log(rk/(1-rk)));deg.append(o_[b]*252**.5)
    lam=np.array(lam);return (lam<=0).mean(),np.mean(deg),(np.array(deg)<0).mean()
def dsr(r,N,vs):
    """디플레이트 샤프: N번 시험했을 때 우연히 나올 최고 샤프를 넘을 확률. vs=시험들의 (하루) 샤프 분산"""
    sr=r.mean()/r.std();e=.5772;s0=np.sqrt(vs)*((1-e)*norm.ppf(1-1/N)+e*norm.ppf(1-1/(N*np.e)));return norm.cdf((sr-s0)*np.sqrt(len(r)-1)/np.sqrt(1-skew(r)*sr+(kurtosis(r,fisher=False)-1)/4*sr**2)),sr*252**.5,s0*252**.5
