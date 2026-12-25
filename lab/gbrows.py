"""나무 모델 실험용 자료 만들기(연구용). 공개된 일별 시세, 공시 목록, 재무 바뀐 날 표, 하루 수급, 미국 지수로 [행 × 변수] 표를 만들고 1바이트로 줄여 저장합니다.

환경값: Y0, Y1(시세 해), OLD=1이면 공시·재무·수급 없이(2001~2013년 검사용). 결과: gb_X.npy(uint8, 255=빈칸), gb_meta.npz, gb_cols.json
묶음: t 차트 71 / g 무리 강도 11 / p 공시·재무·차트 / s 하루 늦은 수급 / n 새로 만든 시세 변수 / u 미국과의 관계(전날까지) / m 그날 밤 미장을 안 뒤(아침) / o 다음 날 시가까지 안 뒤(동시호가 예상가)
"""
import gc, glob, io, json, os, sys, time, warnings
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanner import peers, technical as T
from scanner.shadow import KINDS, WINDOWS
warnings.filterwarnings('ignore'); t0 = time.time(); lap = lambda *a: print(f'[{time.time()-t0:.0f}초]', *a, flush=True)
Y0, Y1, OLD = int(os.getenv('Y0', 2013)), int(os.getenv('Y1', date.today().year)), bool(os.getenv('OLD'))
URL = "https://raw.githubusercontent.com/Horororong/quant-marcap-runner/main/data/krx_equities/yearly/marcap-{}.parquet"
RAW = "https://raw.githubusercontent.com/{}/flows/{}".format(os.getenv('GITHUB_REPOSITORY', 'imchrisljy2000/Korea-Stock-Scanner'), '{}')
cols = ['Date', 'Code', 'Name', 'Market', 'Dept', 'Open', 'High', 'Low', 'Close', 'Volume', 'Amount', 'Changes', 'Marcap']


def got(url):
    for k in range(5):
        try:
            r = requests.get(url, timeout=180); r.raise_for_status(); return r.content
        except requests.RequestException as e:
            print('다시', type(e).__name__); time.sleep(5)
    raise SystemExit('자료를 받지 못함')


def year(y):
    f = Path(f'mc/{y}.parquet'); d = pd.read_parquet(f if f.exists() else io.BytesIO(got(URL.format(y))))
    return d.reindex(columns=cols)


raw = pd.concat([year(y) for y in range(Y0, Y1 + 1)]); raw = raw[raw.Market.isin(['KOSPI', 'KOSDAQ', 'KOSDAQ GLOBAL'])].drop_duplicates(['Date', 'Code'])
raw['Date'] = pd.to_datetime(raw.Date)
cd = pd.Categorical(raw.Code); dts = np.sort(raw.Date.unique()); i = np.searchsorted(dts, raw.Date.values); j = cd.codes; S = (len(dts), len(cd.categories))
idx = pd.Index(pd.to_datetime(dts).strftime('%Y-%m-%d')); C_ = pd.Index(cd.categories).astype(str)


def P(x):
    z = np.full(S, np.nan); z[i, j] = x; return pd.DataFrame(z, idx, C_)


p = {k: P(raw[k].astype(float).values) for k in ['Open', 'High', 'Low', 'Close', 'Volume', 'Amount', 'Changes', 'Marcap']}
bad = raw.Dept.fillna('').astype(str).str.contains('관리종목|투자주의환기|SPAC').values | raw.Name.astype(str).str.contains(r'스팩\d*호?$|스팩$|리츠$').values
badp = P(bad.astype(float)).fillna(1) > 0; kq = raw.Market.ne('KOSPI').groupby(raw.Code.astype(str).values).mean().round().reindex(C_); del raw
halt = (p['Volume'].fillna(0) <= 0) | (p['Open'].fillna(0) <= 0)
base = p['Close'] - p['Changes']; prev = p['Close'].ffill().shift(); fac = (base / prev).where(prev > 0); mv = (fac - 1).abs() > .002
gapday = mv.sum(axis=1) > .3 * fac.notna().sum(axis=1)
fac = fac.where(mv & ((fac - 1).abs() < 20), 1.).fillna(1.); fac[gapday] = 1.
adj = fac.shift(-1).fillna(1.)[::-1].cumprod()[::-1]
px = {k: (p[k] * adj).mask(halt) for k in ['Open', 'High', 'Low', 'Close']}; px['Volume'] = (p['Volume'] / adj).mask(halt); px['Amount'] = p['Amount'].mask(halt)
d_ = pd.to_datetime(idx); ng = pd.Series(np.r_[np.diff(d_.values).astype('timedelta64[D]').astype(int), 1], idx)
px = {k: v.astype('float32') for k, v in px.items()}; mc = p['Marcap'].astype('float32'); rawc = p['Close'].astype('float32'); del p, halt, base, prev, fac, mv, adj; gc.collect()
c = px['Close']; a20 = px['Amount'].fillna(0).rolling(20, min_periods=10).mean()
ok = c.notna() & ~badp & (rawc >= 1000) & (mc >= 5e10) & (a20 >= 2e9) & (c.notna().cumsum() >= 120) & ~((c / c.shift(5) > 1.6) | (c / c.shift(15) > 2))
ok &= pd.DataFrame(np.broadcast_to(C_.str.endswith('0'), S), idx, C_); ok.iloc[:125] = False
lap('시세', S, '하루 후보', ok.sum(axis=1).groupby(idx.str[:4]).mean().round().to_dict())
m = ok.values; del a20, rawc, badp, ok; gc.collect(); XS, I, J = [], [], []
for st in range(125, S[0], 500):
    lo, hi = max(0, st - 300), min(S[0], st + 500); w = slice(lo, hi); use = px['Close'].iloc[w].notna().any().values
    F = T.compute({k: v.iloc[w].loc[:, use] for k, v in px.items()}, mc.iloc[w].loc[:, use], kq, ng); mm = m[w][:, use].copy(); mm[:st - lo] = False; ii, jj = np.nonzero(mm)
    XS.append(np.stack([F[k].values[mm] for k in T.ALL], 1).astype('float32')); I.append(ii + lo); J.append(np.flatnonzero(use)[jj]); del F; gc.collect()
i, j = np.concatenate(I).astype(np.int32), np.concatenate(J).astype(np.int32); R = len(i); lap('차트 71', R, '행')


# ── 1바이트로 줄이기: 전체 행의 순위 칸(최대 254). 나무 모델은 순서만 보므로 값의 순서만 남으면 같음
OUT, NAMES = [], []
def put(name, v):
    v = np.asarray(v, np.float32); f = np.isfinite(v); q = np.full(R, 255, np.uint8)
    if f.any():
        s = v[f]; e = np.unique(np.quantile(s[::max(1, len(s) // 400000)], np.linspace(0, 1, 255)[1:-1])); q[f] = np.searchsorted(e, s, side='left').clip(0, 254).astype(np.uint8)
    OUT.append(q); NAMES.append(name)


for q, k in enumerate(T.ALL):
    put('t_' + k, np.concatenate([x[:, q] for x in XS]))
col = {k: np.concatenate([x[:, T.ALL.index(k)] for x in XS]) for k in ('atr', 'amt', 'clv', 'ret1')}; amt_r20 = np.full(S, np.nan, np.float32); amt_r20[i, j] = np.concatenate([x[:, T.ALL.index('amt_r20')] for x in XS]); del XS; gc.collect()
O, H, L, C, V, AM = (np.asarray(px[k], np.float32) for k in ('Open', 'High', 'Low', 'Close', 'Volume', 'Amount')); nd, nc = C.shape; MCv = np.asarray(mc, np.float32); del mc
dn = np.array([x.replace('-', '') for x in idx]); at_ = lambda a: a[i, j]
# ── g 무리 강도(날마다)
cf = px['Close'].ffill(limit=5).to_numpy('float64'); G11 = np.full((R, len(peers.NAMES)), np.nan, np.float32); TOP = np.full((R, peers.K), -1, np.int16); b_ = np.searchsorted(i, np.arange(nd + 1))
for d in range(peers.W, nd):
    r = slice(b_[d], b_[d + 1])
    if r.stop - r.start >= 50:
        G11[r], TOP[r] = peers.day(cf, amt_r20[d], d, j[r])
for q, k in enumerate(peers.NAMES): put('g_' + k, G11[:, q])
prank = G11[:, [peers.NAMES.index('p_rank20'), peers.NAMES.index('p_rank5')]].copy(); del G11, amt_r20; gc.collect(); lap('무리 강도')


def sh(a, k):
    o = np.full_like(a, np.nan); o[k:] = a[:-k]; return o
def roll(a, w, q, f='mean', **k): return getattr(pd.DataFrame(a).rolling(w, min_periods=q), f)(**k).values.astype(np.float32)
def rm(a, w): return roll(a, w, int(w * .8))
pc = sh(C, 1); r1 = C / pc - 1; on, idr = O / pc - 1, C / O - 1; lam = np.log10(np.maximum(sh(rm(AM, 20), 1), 1))
seen = (at_(lam) >= np.log10(3e9)) & np.array([x[-1] == '0' and x not in ('005930', '000660') for x in C_])[j]
def pp(k, a): put('p_' + k, np.where(seen, at_(a), np.nan))
# ── p 공시·재무 모델의 차트 변수(테마 구성·주가 수준은 뺀 엄격한 묶음)
for k in (1, 3, 5, 10, 20, 60, 120): pp(f'ret{k}', C / sh(C, k) - 1)
for w in (5, 20, 60, 120): pp(f'ma{w}', C / rm(C, w) - 1)
pp('hi250', C / roll(C, 250, 200, 'max') - 1); pp('lo60', C / roll(C, 60, 50, 'min') - 1)
tr = np.fmax(H - L, np.fmax(abs(H - pc), abs(L - pc))) / C; a14 = rm(tr, 14); pp('atr14', a14); pp('atrsq', a14 / rm(tr, 60))
pp('volsq', roll(r1, 20, 16, 'std') / roll(r1, 120, 90, 'std')); v60 = sh(rm(V, 60), 1); pp('vr1', V / v60); pp('vr5', rm(V, 5) / v60); pp('vr20', rm(V, 20) / v60)
pp('lam', lam); pp('amtr', rm(AM, 5) / sh(rm(AM, 20), 1)); pp('clpos', (C - L) / np.maximum(H - L, 1e-6)); pp('upsh', (H - np.fmax(O, C)) / C); pp('body', (C - O) / O)
pp('maxr20', roll(r1, 20, 16, 'max')); pp('nup10_60', roll((r1 >= .1).astype(np.float32), 60, 40, 'sum')); lap('p 차트')
if not OLD:
    Fd = pd.read_csv('dart.csv.gz' if Path('dart.csv.gz').exists() else io.BytesIO(got(RAW.format('lab/dart.csv.gz'))), header=None, names=['d', 'c', 'ty', 'cls', 't', 'no'], dtype=str, compression='gzip')
    cj = {x: q for q, x in enumerate(C_)}; Fd = Fd[Fd.c.isin(cj) & ~Fd.t.str.contains('정정')]; Fd['j'] = Fd.c.map(cj); Fd['i'] = np.searchsorted(dn, Fd.d.values); Fd = Fd[Fd.i < nd]; Fd['x'] = Fd.t.str.replace(r'^(\[[^\]]+\]\s*)+', '', regex=True)
    def cnt(z, w): return pd.DataFrame(z).rolling(w, min_periods=1).sum().values.astype(np.float32)
    for k, pt in WINDOWS.items():
        z = np.zeros(S, np.float32); q = Fd.x.str.contains(pt, regex=True).values & (Fd.i.values < nd - 1); np.add.at(z, (Fd.i.values[q] + 1, Fd.j.values[q]), 1); pp(f'f_{k}5', cnt(z, 5)); pp(f'f_{k}20', cnt(z, 20))
    for k, pt in KINDS.items():
        z = np.zeros(S, np.float32); q = Fd.x.str.contains(pt, regex=True).values; z[Fd.i.values[q], Fd.j.values[q]] = 1; pp(k, z); pp(k + '60', cnt(z, 60))
    del Fd; E = pd.read_csv('fin_ev.csv.gz' if Path('fin_ev.csv.gz').exists() else io.BytesIO(got(RAW.format('lab/fin_ev.csv.gz'))), dtype=dict(c=str, d=str), compression='gzip'); E = E[E.c.isin(cj)]; ei, ej = np.searchsorted(idx, E.d.values), E.c.map(cj).values
    FN = {}
    for k in ('mar', 'debt', 'ey', 'bp', 'g_op', 'g_rev'):      # 바뀐 날의 값(빈칸으로 바뀐 것도)을 다음 바뀔 때까지 이어 씀
        z = np.full(S, np.nan, np.float32); z[ei, ej] = E[k].fillna(-9e30).values; z = pd.DataFrame(z).ffill().to_numpy(copy=True); z[z < -8e30] = np.nan; FN[k] = z
    for a, k in (('마진', FN['mar']), ('부채', FN['debt']), ('익수익률', FN['ey'] / MCv), ('순자산비', FN['bp'] / MCv), ('이익성장', FN['g_op']), ('매출성장', FN['g_rev']), ('시총', np.log10(np.maximum(MCv, 1)))): pp(a, k)
    del FN; gc.collect(); lap('공시·재무')
    # ── s 수급(하루 늦게)
    root = Path(os.getenv('FL', 'fl')); fl = sorted(glob.glob(f'{root}/hist/*.csv.gz')) + sorted(glob.glob(f'{root}/d/*.csv.gz'))
    if fl:
        g = pd.concat([pd.read_csv(f, usecols=['d', 'c', 'fr', 'org', 'ind', 'pen', 'tr', 'pe', 'prog', 'ssr'], dtype={'d': str, 'c': str}) for f in fl]).drop_duplicates(['d', 'c'], keep='last'); g = g[g.d.isin(set(dn)) & g.c.isin(cj)]
        gi, gj = np.searchsorted(dn, g.d.values), g.c.map(cj).values; Gf = {}
        for k in ('fr', 'org', 'ind', 'pen', 'tr', 'pe', 'prog', 'ssr'):
            z = np.full(S, np.nan, np.float32); z[gi, gj] = g[k].values; Gf[k] = z * (1e6 if k not in ('prog', 'ssr') else 1)
        del g; dead = (Gf['fr'] == 0) & (Gf['org'] == 0) & (Gf['ind'] == 0)
        for k in Gf: Gf[k][dead] = np.nan
        def rs(a, w): return pd.DataFrame(a).rolling(w, min_periods=max(3, w * 3 // 5)).sum().values.astype(np.float32)
        i1 = np.maximum(i - 1, 0); ps = lambda k, a: put('s_' + k, a[i1, j]); A5, A20, A60 = rs(AM, 5), rs(AM, 20), rs(AM, 60); K5 = {}
        for k in ('fr', 'org', 'ind', 'pen', 'tr', 'pe', 'prog'):
            a5, a2 = rs(Gf[k], 5) / A5, rs(Gf[k], 20) / A20; ps(k + '1', Gf[k] / AM); ps(k + '5', a5); ps(k + '20', a2); K5[k] = (a5, a2) if k in ('fr', 'org') else None
            put('l_' + k + '60', (rs(Gf[k], 60) / A60)[i1, j])                       # l: 60일 수급(새 묶음)
        f5, f20 = K5['fr'][0] + K5['org'][0], K5['fr'][1] + K5['org'][1]; ps('fo5', f5); ps('fo20', f20); bo = np.where(np.isfinite(Gf['fr']), (Gf['fr'] > 0) & (Gf['org'] > 0), np.nan).astype(np.float32); ps('both5', rs(bo, 5)); ps('both20', rs(bo, 20)); ps('acc', f5 - f20)
        m5 = pd.DataFrame(Gf['ssr']).rolling(5, min_periods=3).mean().values; ps('ss5', m5); ps('ssd', m5 - pd.DataFrame(Gf['ssr']).rolling(60, min_periods=30).mean().values)
        put('l_frmc20', (rs(Gf['fr'], 20) / MCv)[i1, j]); put('l_orgmc20', (rs(Gf['org'], 20) / MCv)[i1, j])      # 시가총액 대비
        del Gf, A5, A20, A60, K5, f5, f20, bo, m5; gc.collect(); lap('수급', len(fl), '파일')
# ── n 새로 만든 시세 변수
mk = np.nanmedian(r1, 1); mko = np.nanmedian(on, 1); mki = np.nanmedian(idr, 1); xr, xo, xi = (np.clip(a - b[:, None], -.3, .3) for a, b in ((r1, mk), (on, mko), (idr, mki))); pn = lambda k, a: put('n_' + k, at_(a))
for w in (60, 120, 250):
    a, b = roll(xo, w, w * 3 // 4), roll(xi, w, w * 3 // 4); pn(f'on{w}', a); pn(f'id{w}', b)
    if w == 120: pn('tug120', a - b)
pn('onhit60', roll((xo > 0).astype(np.float32), 60, 45)); pn('onvol60', roll(xo, 60, 45, 'std')); del xo, xi
to = np.nan_to_num(np.clip(AM / np.maximum(MCv, 1), 0, .5)); ref = np.full(S, np.nan, np.float32); z = np.where(np.isfinite(C[0]), C[0], np.nan); Cn = np.asarray(cf, np.float32)
for d in range(nd):                                      # 거래대금 회전으로 갱신되는 평균 매입가 → 지금 가격이 그 위인지(평가이익)
    x = Cn[d]; z = np.where(np.isfinite(z), z * (1 - to[d]) + np.where(np.isfinite(x), x, z) * to[d], x); ref[d] = z
pn('cgo', C / ref - 1); del ref
for w in (20, 60):                                       # 최근 w일 거래 가운데 지금보다 비싸게 산 몫(머리 위 매물)
    hi = np.zeros(S, np.float32); al = np.zeros(S, np.float32)
    for k in range(1, w + 1): a = np.nan_to_num(sh(AM, k)); hi += a * (sh(C, k) > C * 1.02); al += a
    pn(f'over{w}', hi / np.maximum(al, 1))
vm = pd.Series(mk).rolling(120, min_periods=90).var().values; mr = np.repeat(mk[:, None], nc, 1); be = (roll(r1 * mr, 120, 90) - roll(r1, 120, 90) * roll(mr, 120, 90)) / vm[:, None]; pn('beta', be); pn('idvol', roll(xr, 60, 45, 'std')); pn('skew60', roll(xr, 60, 45, 'skew')); pn('skew120', roll(xr, 120, 90, 'skew'))
xl = sh(xr, 1); s1 = roll(xr, 120, 90, 'std'); pn('rev120', roll(xr * xl, 120, 90) / (s1 * s1)); del xl, s1, mr
pn('illiq', np.log(np.maximum(roll(np.abs(r1) / np.maximum(AM / 1e8, .01), 20, 15), 1e-6))); cl = (C - L) / np.maximum(H - L, 1e-6); pn('clv5', roll(cl, 5, 4)); pn('clv20', roll(cl, 20, 15)); pn('turn20', roll(to, 20, 15)); pn('turnv', roll(to, 20, 15) / roll(to, 120, 90)); del cl, to
pn('dn20', roll(np.minimum(xr, 0) ** 2, 20, 15)); pn('min20', roll(xr, 20, 15, 'min')); pn('hi250d', C / roll(H, 250, 200, 'max') - 1); pn('lo250', C / roll(L, 250, 200, 'min') - 1); pn('mom12', sh(C, 21) / sh(C, 250) - 1); pn('mom6', sh(C, 21) / sh(C, 120) - 1); pn('r3to20', sh(C, 3) / sh(C, 20) - 1); lap('새 시세 변수')
# ── 정답: 종가→시가(on, co3, co5, co10, co20), 시가→종가(id), 앱 규칙대로 판 결과(y), 위아래 먼저 닿기(fp), 10일 안 최고(up)
fw = lambda a, k: np.where(i + k < nd, a[np.minimum(i + k, nd - 1), j], np.nan); Of = pd.DataFrame(O).bfill(limit=5).values; c0 = at_(C); o1 = fw(O, 1); Y = {'on': o1 / c0 - 1, 'id': fw(C, 1) / o1 - 1}
for k in (3, 5, 10, 20): Y[f'co{k}'] = fw(Of, k) / c0 - 1
atr = np.clip(col['atr'], .015, .12); STEP = [1., .7, .5, .3, .2, 0.]
def rule(stop=4., cap=.25, step=STEP, hold=5):
    e = o1.copy(); s_ = e * (1 - np.minimum(stop * atr, cap)); live = np.isfinite(e) & (i + hold + 3 < nd); out = np.full(R, np.nan)
    for d in range(1, hold + 2):
        o, h, l = fw(O, d), fw(H, d), fw(L, d); k = live & np.isfinite(o); t = e * (1 + (step[d - 1] if d <= hold else 0) * atr)
        if d > 1: q = k & ((o <= s_) | (o >= t) | (d == hold + 1)); out[q] = o[q]; live &= ~q; k &= ~q
        q = k & (l <= s_); out[q] = s_[q]; live &= ~q; k &= ~q; q = k & (h >= t); out[q] = t[q]; live &= ~q
    return out / e - 1
Y['y'] = rule(); Y['fill'] = (o1 <= c0 * (1 - .1 * atr)).astype(np.float32); Y['gap'] = Y['on'] / atr
def first(tg, sp, hold):
    e = o1; out = np.full(R, np.nan); live = np.isfinite(e) & (i + hold + 1 < nd)
    for d in range(1, hold + 1):
        o, h, l, x = fw(O, d), fw(H, d), fw(L, d), fw(C, d); k = live & np.isfinite(o)
        if d > 1: q = k & ((o >= e * (1 + tg)) | (o <= e * (1 - sp))); out[q] = o[q] / e[q] - 1; live &= ~q; k &= ~q
        q = k & (l <= e * (1 - sp)); out[q] = -sp; live &= ~q; k &= ~q; q = k & (h >= e * (1 + tg)); out[q] = tg; live &= ~q
        if d == hold: q = live & np.isfinite(x); out[q] = x[q] / e[q] - 1; live &= ~q
    return out
Y['fp15'], Y['fp20'] = first(.15, .08, 5), first(.20, .10, 10); mh = np.full(R, np.nan)
for d in range(1, 11): mh = np.fmax(mh, fw(H, d))
Y['up10'] = mh / o1 - 1; ys = np.full(S, np.nan, np.float32); ys[i, j] = Y['y'] - .0043; ys = sh(ys, 8)      # 이 종목에서 앱 규칙이 최근에 통했는지(끝난 것만)
pn('ys60', roll(ys, 60, 10)); pn('ys250', roll(ys, 250, 40)); pn('yh250', roll(np.where(np.isfinite(ys), (ys > 0).astype(np.float32), np.nan), 250, 40)); del ys; lap('정답')
# ── u·m 미국과의 관계: 간밤 나스닥·반도체 지수가 오를 때 이 종목 시가가 얼마나 따라가는지(최근 250일)
try:
    u = pd.read_csv('us_daily.csv.gz' if Path('us_daily.csv.gz').exists() else io.BytesIO(got(RAW.format('us/daily.csv.gz'))), dtype={'d': str}, compression='gzip'); U = u[u.s.isin(['^IXIC', '^SOX', '^VIX', 'KRW=X'])].pivot_table(index='d', columns='s', values='c').ffill(); ur = np.log(U).diff()
    pos = np.searchsorted(U.index.values, dn) - 1; last = np.where(pos[:, None] >= 0, ur.values[np.maximum(pos, 0)], np.nan); lead_ = np.r_[last[1:], np.full((1, last.shape[1]), np.nan)]      # 아침에 아는 밤(그날 밤 미장)
    new = np.r_[True, pos[1:] != pos[:-1]]; last[~new] = 0
    for q, k in enumerate(U.columns):
        if k == '^VIX': continue
        nm = {'^IXIC': 'nq', '^SOX': 'sox', 'KRW=X': 'krw'}[k]; x = np.repeat(last[:, q:q + 1].astype(np.float32), nc, 1); y_ = np.clip(on, -.3, .3) - mko[:, None]; vx = roll(x, 250, 150, 'var'); b = (roll(x * y_, 250, 150) - roll(x, 250, 150) * roll(y_, 250, 150)) / vx; put('u_b' + nm, at_(b))
        put('m_g' + nm, at_(b) * lead_[i, q]); put('m_r' + nm, lead_[i, q])
        if nm == 'nq': BQ, NQ = b, q
    lap('미국')
except SystemExit:
    print('미국 자료 없음')
# ── o 다음 날 시가까지 안 뒤: 갭, 시장보다 얼마나, 함께 움직이는 여덟 종목의 갭, 미장으로 설명되는 몫을 뺀 갭
gp = np.clip(Y['on'], -.3, .3); mg = np.r_[mko[1:], np.nan][i]; pg = np.full(R, np.nan, np.float32); i2 = np.minimum(i + 1, nd - 1); q = np.flatnonzero(TOP[:, 0] >= 0)
for a in range(0, len(q), 300000): z = q[a:a + 300000]; pg[z] = np.nanmean(np.clip(on, -.3, .3)[i2[z][:, None], TOP[z]], 1)
for k, v in (('gap', gp), ('gapa', gp / atr), ('gapm', (gp - mg) / atr), ('gapp', (gp - pg) / atr), ('pgap', pg), ('mgap', mg), ('gapr', (gp + col['ret1']) / atr)): put('o_' + k, v)
if 'u_bnq' in NAMES: put('o_gapu', (gp - mg - at_(BQ) * lead_[i, NQ]) / atr)
lap('아침 변수')
lock = (col['ret1'] > np.where(idx.values[i] < '2015-06-15', .14, .285)) & (c0 >= at_(H) * .9985)      # 상한가 마감(하루 종일 한 값이었던 날도). 종가에 살 수 없음
X = np.stack(OUT, 1); np.save('gb_X.npy', X); json.dump(NAMES, open('gb_cols.json', 'w'), ensure_ascii=False)
np.savez_compressed('gb_meta.npz', i=i, j=j, idx=np.array(idx, dtype='U10'), codes=np.array(C_, dtype='U6'), atr=col['atr'], amt=col['amt'], lock=lock, prank=prank, **{'y_' + k: np.asarray(v, np.float32) for k, v in Y.items()})
lap('끝', X.shape, round(X.nbytes / 1e6), 'MB', {k: round(float(np.nanmean(v)), 4) for k, v in Y.items()})
