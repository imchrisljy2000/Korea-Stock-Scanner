"""장기용 재무 신호(묶음 C): 여러 해 성장·안정·자본 효율·주주 환원·기업가치 대비 값. 접수 시각 뒤에만 씀. python3 vfundc.py [seal]"""
from vfund import *
FL='revenue gross_profit cost_of_revenue operating_income net_income research_and_development selling_general_administrative operating_cash_flow capital_expenditure share_repurchase stock_issued dividends_paid interest_expense depreciation_amortization share_based_compensation shares_diluted_weighted shares_basic_weighted'.split();IN='total_assets total_equity common_equity cash_and_equivalents short_term_investments current_assets current_liabilities long_term_debt short_term_debt inventory accounts_receivable goodwill intangible_assets shares_outstanding ppe_net'.split()
NM='c_rg1 c_rg3 c_racc c_gpg c_gp3 c_nig c_oim c_oim3 c_oist c_roic c_droic c_fcfm c_fcfa c_cfni c_nd c_ndoi c_cov c_ag3 c_rds c_sga c_capx c_gw c_pio c_str c_invg c_recg c_sbc c_roe c_droe'.split()
def fundc(D,M,R,K):
    f=pd.read_parquet('dat/zfun.parquet',columns=['cik','accession_number','period_end','quarters','form','accepted_at']+FL+IN);f['cik']=f.cik.astype(str).str.zfill(10);f=f[f.cik.isin(M)&f.form.astype(str).str.startswith(('10-K','10-Q','20-F','40-F'))];f['t']=when(D,f.accepted_at);f=f[f.t<D.T];f['pe']=DAY(f.period_end);f['quarters']=f.quarters.astype(int);f=f[f.quarters.isin([0,1,2,3,4])].sort_values(['cik','t','accession_number'],kind='stable');print('재무 줄',len(f),flush=True)
    A={c:f[c].to_numpy(np.float64) for c in FL+IN};pe,qn,tt=f.pe.to_numpy(),f.quarters.to_numpy(),f.t.to_numpy();acc=f.accession_number.astype(str).to_numpy();ck=f.cik.to_numpy();cut=np.flatnonzero(np.r_[True,ck[1:]!=ck[:-1],True]);raw=D.Praw;nz=lambda x:np.nan if x is None else x;F_=FL+IN
    for u,v in zip(cut[:-1],cut[1:]):
        L=M[ck[u]];S={};ref=np.sort(pe[u:v][qn[u:v]==1])[(qn[u:v]==1).sum()//2] if (qn[u:v]==1).any() else pe[u];ix=np.round((pe[u:v]-ref)/91.3125).astype(int);ts=[];vals=[];b=np.flatnonzero(np.r_[True,acc[u+1:v]!=acc[u:v-1],True])+u
        def q1(c,p):
            x=S.get((c,p,1))
            if x is not None:return x
            a,b_=S.get((c,p,4)),S.get((c,p-1,3))
            if a is not None and b_ is not None:return a-b_
            for n in(2,3):
                a,b_=S.get((c,p,n)),S.get((c,p-1,n-1))
                if a is not None and b_ is not None:return a-b_
            return None
        def ttm(c,p):
            x=S.get((c,p,4))
            if x is not None:return x
            w=[q1(c,p-n) for n in range(4)];return sum(w) if None not in w else None
        T_=lambda c,p:nz(ttm(c,p));I=lambda c,p:nz(S.get((c,p,0)));Z0=lambda x:0. if x!=x else x
        def GP(p):
            x=T_('gross_profit',p);return x if x==x else T_('revenue',p)-T_('cost_of_revenue',p)
        for a,b_ in zip(b[:-1],b[1:]):
            for r in range(a,b_):
                p,n=ix[r-u],qn[r]
                for c in FL:
                    x=A[c][r]
                    if n and x==x:S[(c,p,n)]=x
                for c in IN:
                    x=A[c][r]
                    if x==x:S[(c,p,0)]=x
            w=[ix[r-u] for r in range(a,b_) if qn[r]>=0 and (A['net_income'][r]==A['net_income'][r] or A['total_assets'][r]==A['total_assets'][r])]
            if not w:continue
            P=max(w)
            with np.errstate(all='ignore'):
                RV=[T_('revenue',P-4*n) for n in range(4)];NI=[T_('net_income',P-4*n) for n in range(4)];OI=[T_('operating_income',P-4*n) for n in range(4)];TA=[I('total_assets',P-4*n) for n in range(4)];g=[GP(P-4*n) for n in range(4)];dv=lambda x,y,lim=9:(x/y if (y==y and x==x and y>0) else np.nan)
                EQ=[(I('total_equity',P-4*n) if I('total_equity',P-4*n)==I('total_equity',P-4*n) else I('common_equity',P-4*n)) for n in range(2)];debt=[Z0(I('long_term_debt',P-4*n))+Z0(I('short_term_debt',P-4*n)) for n in range(2)];cash=[Z0(I('cash_and_equivalents',P-4*n))+Z0(I('short_term_investments',P-4*n)) for n in range(2)];CFO,CX=T_('operating_cash_flow',P),T_('capital_expenditure',P);fcf=CFO-Z0(CX);ic=[EQ[n]+debt[n]-cash[n] for n in range(2)]
                roic=[dv(OI[n],max(ic[n],.1*TA[n]) if ic[n]==ic[n] and TA[n]==TA[n] else np.nan) for n in range(2)];qm=[dv(nz(q1('operating_income',P-n)),nz(q1('revenue',P-n))) for n in range(8)];ni=[q1('net_income',P-n) for n in range(12)];up=[x>y for x,y in zip(ni[:8],ni[4:12]) if x is not None and y is not None];CFO4=T_('operating_cash_flow',P-4)
                pio=[NI[0]>0,CFO>0,dv(NI[0],TA[0])>dv(NI[1],TA[1]),CFO>NI[0],dv(debt[0],TA[0])<=dv(debt[1],TA[1]),dv(I('current_assets',P),I('current_liabilities',P))>dv(I('current_assets',P-4),I('current_liabilities',P-4)),dv(g[0],RV[0])>dv(g[1],RV[1]),dv(RV[0],TA[0])>dv(RV[1],TA[1])]
                rg=dv(RV[0],RV[1])-1
                vals.append([rg,dv(RV[0],RV[3])**(1/3)-1,rg-(dv(RV[1],RV[2])-1),(g[0]-g[1])/TA[1] if TA[1]>0 else np.nan,dv(g[0],TA[0])-dv(g[3],TA[3]),(NI[0]-NI[1])/TA[1] if TA[1]>0 else np.nan,dv(OI[0],RV[0]),dv(OI[0],RV[0])-dv(OI[3],RV[3]),np.nanstd(qm) if np.isfinite(qm).sum()>=6 else np.nan,roic[0],roic[0]-roic[1],dv(fcf,RV[0]),dv(fcf,TA[0]),(CFO-NI[0])/TA[0] if TA[0]>0 else np.nan,(debt[0]-cash[0])/TA[0] if TA[0]>0 else np.nan,dv(debt[0]-cash[0],OI[0]),dv(OI[0],T_('interest_expense',P)),dv(TA[0],TA[3])**(1/3)-1,dv(T_('research_and_development',P),RV[0]),dv(T_('selling_general_administrative',P),RV[0])-dv(T_('selling_general_administrative',P-4),RV[1]),dv(Z0(CX),TA[0]),dv(Z0(I('goodwill',P))+Z0(I('intangible_assets',P)),TA[0]),float(sum(pio)) if NI[0]==NI[0] and TA[1]==TA[1] else np.nan,np.mean(up) if len(up)>=5 else np.nan,dv(I('inventory',P),I('inventory',P-4))-1-rg,dv(I('accounts_receivable',P),I('accounts_receivable',P-4))-1-rg,dv(T_('share_based_compensation',P),RV[0]),dv(NI[0],EQ[0]),dv(NI[0],EQ[0])-dv(NI[1],EQ[1]),
                    # 값 대비로 쓸 원래 수
                    OI[0],RV[0],g[0],fcf,T_('dividends_paid',P),Z0(T_('share_repurchase',P))-Z0(T_('stock_issued',P)),debt[0]-cash[0],T_('depreciation_amortization',P),nz(S.get(('shares_diluted_weighted',P,1)) or S.get(('shares_diluted_weighted',P,4)) or S.get(('shares_basic_weighted',P,1))),nz(S.get(('shares_diluted_weighted',P-12,1)) or S.get(('shares_diluted_weighted',P-12,4)) or S.get(('shares_basic_weighted',P-12,1))),I('shares_outstanding',P),NI[0],T_('dividends_paid',P-4)])
            ts.append(tt[a])
        if not ts:continue
        ts=np.array(ts);V=np.array(vals,float);o=np.argsort(ts,kind='stable');ts,V=ts[o],V[o];n0=len(NM)
        for j,t0,t1 in L:
            r=R.rows(j);r=r[(R.i[r]>=t0)&(R.i[r]<=t1+5)]
            if not len(r):continue
            ii=R.i[r];q=np.searchsorted(ts,ii,side='right')-1;ok=q>=0;ok[ok]&=(ii[ok]-ts[q[ok]])<=170
            if not ok.any():continue
            r,ii,q=r[ok],ii[ok],q[ok];W=V[q];tr=np.minimum(ts[q],D.T-1);px=raw[ii,j];kr=K[tr,j]/K[ii,j];X_=W[:,n0:];sh_=np.where(X_[:,10]>1e5,X_[:,10],X_[:,8])*kr;mc=sh_*px;mc=np.where((mc>2e7)&(mc<8e12),mc,np.nan)
            def put(k,x):R.G.setdefault(k,np.full(len(R.i),np.nan,np.float32)).__setitem__(r,np.where(np.isfinite(x)&(np.abs(x)<1e4),x,np.nan))
            for c,k in enumerate(NM):put(k,W[:,c])
            with np.errstate(all='ignore'):
                ev=mc+np.nan_to_num(X_[:,6]);ev=np.where(ev>.1*mc,ev,np.nan);put('c_ebev',X_[:,0]/ev);put('c_edev',(X_[:,0]+np.nan_to_num(X_[:,7]))/ev);put('c_sev',X_[:,1]/ev);put('c_gpev',X_[:,2]/ev);put('c_fev',X_[:,3]/ev);dy=np.nan_to_num(X_[:,4])/mc;put('c_dy',np.where(dy<.25,dy,np.nan));put('c_ny',(np.nan_to_num(X_[:,4])+X_[:,5])/mc);sp=np.log(K[np.maximum(tr-756,0),j]/K[tr,j]);k3=np.log(X_[:,8]/X_[:,9]);k3=np.where(np.abs(k3)<.6,k3,k3-sp);put('c_iss3',np.where(np.abs(k3)<1.5,k3,np.nan));put('c_pay',np.where(X_[:,11]>0,np.nan_to_num(X_[:,4])/X_[:,11],np.nan));put('c_dg',np.where((X_[:,12]>0),X_[:,4]/X_[:,12]-1,np.nan));put('_mc',np.log(mc));put('_dy',np.where(dy<.25,dy,0))
if __name__=='__main__':
    seal='seal' in sys.argv;tg='vs' if seal else 'v';D=V3(seal=seal);z=np.load(f'{tg}_idx.npz');i,j=z['i'].astype(np.int64),z['j'].astype(np.int64);st=np.searchsorted(i,np.arange(D.T+1));K=np.array(np.load(f'{D.dir}/K.npy',mmap_mode='r')[D.g0:]);K=pd.DataFrame(K).ffill().bfill().to_numpy(np.float32);M=cikmap(D);R=Rows(i,j,D.N);D.O=D.H=D.L=D.V=D.amt1=D.Of=None;import gc;gc.collect();fundc(D,M,R,K);np.savez(f'{tg}_mc.npz',mc=R.G.pop('_mc'),dy=R.G.pop('_dy'));X=[];c=[]
    for k in list(R.G):y=R.G.pop(k);u=np.zeros(len(i),np.uint8);rkv(y.astype(np.float32),st,u);X.append(u);c.append(k)
    np.save(f'{tg}_XC.npy',np.stack(X,1));np.save(f'{tg}_XC_c.npy',np.array(c));yr=z['cal'][i]//10000;print(len(c),'채워진 비율(2013년 뒤)',{k:round(float((x[yr>=2013]>0).mean()),2) for k,x in zip(c,X)})
