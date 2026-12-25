"""1926~2023년 공개 요인 자료: 큰 종목 비중(시가총액 가중) 위 10%를 산 사람이 시장보다 나았나, 시대별로"""
import unlock,os,io,json,gzip,re,pandas as pd,numpy as np
from core import nw
if not os.path.exists('dat/oap_op.csv.gz'):
    unlock.pull()
    for n in('xlong','xlongpx','oap_doc','oap_op','oap_deciles_vw','oap_vw_force','oap_holdper3','oap_holdper6','oap_ex_nyse_p20_me'):
        d=unlock.open_(n);e='json' if n=='xlong' else 'parquet' if n=='xlongpx' else 'csv.gz';open(f'dat/{n}.{e}','wb').write(d)
J=json.load(open('dat/xlong.json'));t=J['ff_F-F_Research_Data_Factors'];L=[x.split(',') for x in t.splitlines() if re.match(r'^\s*\d{6}\s*,',x)];ff=pd.DataFrame([[int(a[0])]+[float(b) for b in a[1:5]] for a in L],columns=['m','mktrf','smb','hml','rf']).set_index('m');mk=ff.mktrf+ff.rf
doc=pd.read_csv('dat/oap_doc.csv.gz');dc=[c for c in doc.columns];doc=doc.set_index('Acronym' if 'Acronym' in dc else 'signalname')
E=((192601,196212),(196301,198912),(199001,200912),(201001,202312))
def tab(nm,top='max'):
    d=pd.read_csv(f'dat/oap_{nm}.csv.gz');d['m']=pd.to_datetime(d.date).dt.strftime('%Y%m').astype(int);d=d[(d.m<=202312)&(d.port!='LS')];d['p']=pd.to_numeric(d.port);o=[]
    for s,g in d.groupby('signalname'):
        q=g[g.p==g.p.max()].set_index('m').ret;b=g[g.p==g.p.min()].set_index('m').ret;x=(q-mk).dropna();r=dict(신호=s,설명=str(doc.loc[s,'LongDescription'])[:44] if s in doc.index and 'LongDescription' in doc else '')
        for a,z in E:
            y=x[(x.index>=a)&(x.index<=z)];r[f'{a//100}-{z//100%100:02d}']=round(y.mean()*12,1) if len(y)>60 else np.nan;r[f't{a//100}']=round(nw(y.to_numpy(),3),1) if len(y)>60 else np.nan
        y=x[(x.index>=196301)];r['63-23']=round(y.mean()*12,1);r['t']=round(nw(y.to_numpy(),3),1);r['종목수']=round(g[g.p==g.p.max()].Nlong.mean());o.append(r)
    return pd.DataFrame(o)
if __name__=='__main__':
    pd.set_option('display.width',260);print('시장 연평균',{f'{a}-{b}':round(mk[(mk.index>=a)&(mk.index<=b)].mean()*12,1) for a,b in E})
    for nm in('deciles_vw','holdper6'):
        D=tab(nm);k=['1963-89','1990-09','2010-23'];g=(D[k]>0).all(axis=1);print('\n==',nm,len(D),'세 시대 모두 플러스',int(g.sum()));print(D[g].sort_values('t',ascending=False).head(38).to_string(index=False));D.to_csv(f'oap_{nm}_tab.csv',index=False)
