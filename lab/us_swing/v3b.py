"""2단계: 이름 바뀐 회사 잇기, 분할 확인(지금 남은 종목의 알려진 분할과 견줌), 지금 남은 회사(전 종목판)와 짝짓기"""
import pandas as pd,numpy as np,sys,time,os,warnings;warnings.filterwarnings('ignore')
seal='seal' in sys.argv;OUT='v3s' if seal else 'v3';t0=time.time();say=lambda *a:print(*a,round(time.time()-t0),flush=True)
E=pd.read_parquet(f'{OUT}/ent0.parquet');z=np.load(f'{OUT}/base.npz',allow_pickle=True);cal,TK=z['cal'],z['TK'];T=len(cal);d=pd.read_parquet(f'{OUT}/long.parquet',columns=['t','ent','cl','f'])
# 지금 남은 종목의 원래 가격(분할 되돌림)
w=pd.read_parquet('dat/wpx.parquet',columns=['s','d','c','v']);w=w[w.d<=cal[-1]];sp=pd.read_parquet('dat/wspl.parquet');sp=pd.concat([sp,pd.read_parquet('dat/xspl.parquet')]).drop_duplicates(['s','d']) if seal else sp;sy=np.array(w.s.cat.categories.astype(str));J={s:j for j,s in enumerate(sy)};ci=pd.Series(np.arange(T),index=cal);tt=ci.reindex(w.d).to_numpy();g=np.isfinite(tt);W=np.full((T,len(sy)),np.nan,np.float32);W[tt[g].astype(int),w.s.cat.codes.to_numpy()[g]]=w.c.to_numpy()[g];del w
KS={}
for s,dd,f in sp.itertuples(index=False):
    if s in J:
        try:a,b=map(float,str(f).split(':'))
        except ValueError:continue
        i=np.searchsorted(cal,int(dd.replace('-','')))
        if a>0 and b>0:
            W[:i,J[s]]*=a/b
            if 0<i<T:KS.setdefault(J[s],{})[i]=a/b
say('남은 종목 원래 가격')
order=d.groupby('ent').indices;m=np.full(len(E),-1);frac=np.zeros(len(E));tv,cv=d.t.to_numpy(),d.cl.to_numpy();rng=np.random.default_rng(0)
for e in range(len(E)):
    ix=order[e]
    if len(ix)<15:continue
    k=ix if len(ix)<=40 else ix[np.unique(np.linspace(0,len(ix)-1,40).astype(int))]
    x=W[tv[k]];r=np.abs(x/cv[k][:,None]-1)<.006;fin=np.isfinite(x);nn=fin.sum(0);h=np.where(nn>=max(8,len(k)*.5),r.sum(0)/np.maximum(nn,1),0);b=h.argmax()
    if h[b]>.6:m[e]=b;frac[e]=h[b]
E['w']=np.where(m>=0,sy[np.maximum(m,0)],'');E['wj']=m;E['wf']=frac;say('남은 종목과 짝',int((m>=0).sum()),'기호가 다른 짝(이름 바뀜)',int(((m>=0)&(E.w.str.replace('-','.')!=E.s)).sum()))
# 잇기: 같은 남은 종목에 붙은 구간들은 한 회사. 나머지는 끝난 다음 날 비슷한 값·거래대금으로 시작한 구간
par=np.arange(len(E))
def find(x):
    while par[x]!=x:x=par[x]
    return x
for j,g in E[E.wj>=0].groupby('wj'):
    g=g.sort_values('a');p=None
    for e in g.index:
        if p is not None and g.a[e]>g.b[p]-3:par[find(e)]=find(p);p=e
        elif p is None:p=e
nl=0;F0=E[(E.wj<0)];st=E.sort_values('a')
for e in F0.index:
    b=E.b[e]
    if b>=T-3:continue
    q=st[(st.a>b)&(st.a<=b+4)&(st.index!=e)&(st.n>=20)];q=q[(q.a>q.a.min()-1)]
    if not len(q):continue
    pr=np.abs(np.log(q.c0/E.c1[e]));ar=np.abs(np.log(q.fa/E.la[e]));k=(pr<.06)&(ar<.9)
    if k.sum()==1:
        n=q.index[k.to_numpy()][0]
        if find(n)!=find(e) and par[n]==n:par[n]=find(e);nl+=1
E['root']=[find(x) for x in range(len(E))];say('이름 바뀐 회사 이음(남지 않은 회사)',nl);E.to_parquet(f'{OUT}/ent1.parquet')
# 분할 찾기 점검: 남은 종목의 알려진 분할과 비교
hit=mis=fa=0;ex=[];gp=d.groupby('ent').t.diff().fillna(0).to_numpy();eo,fo,to=d.ent.to_numpy(),d.f.to_numpy(),d.t.to_numpy();sf={}
for k in np.flatnonzero(fo!=1):sf.setdefault(eo[k],{})[to[k]]=fo[k]
for e in E.index[E.wj>=0]:
    a,b=E.a[e],E.b[e];ix=order[e];tt=to[ix];gg=gp[ix];kn={i:f for i,f in KS.get(E.wj[e],{}).items() if a<i<=b and abs(np.log(f))>np.log(1.2) and gg[min(np.searchsorted(tt,i),len(tt)-1)]<=4};fd=sf.get(e,{})
    for i,f in kn.items():
        q=[x for x in fd if abs(x-i)<=2]
        if q and abs(np.log(fd[q[0]]/f))<.2:hit+=1
        else:mis+=1;ex.append(('놓침',E.s[e],int(cal[i]),round(f,3)))
    for x in fd:
        if not any(abs(x-i)<=2 for i in kn):fa+=1;ex.append(('헛것',E.s[e],int(cal[x]),round(fd[x],3)))
print('알려진 분할 맞힘',hit,'놓침',mis,'헛것',fa);print([x for x in ex if x[0]=='놓침'][:40]);print([x for x in ex if x[0]=='헛것'][:40])

# 최종 분할표: 남은 종목은 알려진 것, 나머지는 찾은 것
G={}
for e in range(len(E)):
    a,b=E.a[e],E.b[e]
    if E.wj[e]>=0:
        for i,f in KS.get(E.wj[e],{}).items():
            if a<i<=b:G[(e,i)]=f
    for i,f in sf.get(e,{}).items():                 # 분사·특별 배당처럼 분할표에 없는 것도 찾은 대로
        if not any((e,i+q) in G for q in range(-3,4)):G[(e,i)]=f
x=pd.DataFrame([(e,i,f) for (e,i),f in G.items()],columns=['ent','t','f']);x.to_parquet(f'{OUT}/split.parquet');print('분할표',len(x))
q=x[~x.ent.isin(E.index[E.wj>=0])].merge(E[['s','la']],left_on='ent',right_index=True).sort_values('la',ascending=False);etf=pd.read_csv('ref/fdb2/etfs.bz2',usecols=['symbol'],low_memory=False).symbol.astype(str);q=q[~q.s.isin(set(etf))];print('없어진 종목에서 찾은 것(큰 종목부터)',[(r.s,int(cal[r.t]),round(r.f,3)) for r in q.head(150).itertuples()])
