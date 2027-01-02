"""나무 모델·신경망 실험(연구용): python gb.py <정답>_<변수 묶음>_<학습기>[_꼬리표] <시드들> [토막들 또는 @날짜]
정답: on onb onm / co3dm co5dm co5b co10m / ym yf / fp20m fp20b fp15m up10m / idm, 뒤에 X를 붙이면 가짜(같은 무리 안에서 섞음)
묶음 글자: t 차트 g 무리 p 공시·재무 q 공시·재무를 하루 늦게 안 셈 s 수급 l 60일 수급 n 새 시세 u 미국 m 아침(미장) o 아침(예상 시가) c 시장 상태 v 네이버 검색량 h 호재(공시·계약 크기·발표 뒤 반응, gbin 가지) r 회사 신뢰도(3년 공시 횟수, gbin 가지) w 누가 찾는가(네이버) f 시장 투심(네이버) k 5·25·75일선(gbin 가지) / 학습기: lgb ext xgb cat mlp
해마다 그 전 자료로만 배우고 다음 두 해를 예측. 결과 p_<이름>.npz (시드마다 float32, 시험 행 순서는 meta의 행 번호 z)"""
import gc, json, os, sys, time
import numpy as np, pandas as pd
t0 = time.time(); spec = sys.argv[1]; SD = [int(x) for x in sys.argv[2].split(',')]; tg, fs, ln = spec.split('_')[:3]; TAG = spec.split('_')[3:]
BL = [(2017, 2018, 2019), (2019, 2020, 2021), (2021, 2022, 2023), (2023, 2024, 2025), (2025, 2026, 2026)]
if len(sys.argv) > 3 and sys.argv[3]: BL = [(sys.argv[3][1:], 0, 0)] if sys.argv[3][0] == '@' else [tuple(int(y) for y in b.split('-')) for b in sys.argv[3].split(',')]      # @2026-09-30: 그날까지로 배워 그 뒤를 모두 예측
D = os.getenv('GB', '.'); X = np.load(f'{D}/gb_X.npy', mmap_mode='r'); names = json.load(open(f'{D}/gb_cols.json')); M = np.load(f'{D}/gb_meta.npz'); i, yr = M['i'], M['idx'][M['i']]; yr = np.array([int(x[:4]) for x in M['idx']])[i]
lock, atr, amt = M['lock'], M['atr'], M['amt']; COST = .0043; Y0 = int(os.getenv('FROM', 2014)); TH = int(os.getenv('TH', os.cpu_count() or 2))
MK = [c for c in names if c.startswith('t_m_')] + ['t_dow', 't_long_gap']
FIN = ('마진', '부채', '익수익률', '순자산비', '이익성장', '매출성장')
use = [q for q, c in enumerate(names) if (c[0] in fs and c not in MK) or ('c' in fs and c in MK) or ('q' in fs and c[0] == 'p' and c[2:4] != 'd_' and c[2:] not in FIN)]; HZ = dict(on=1, onb=1, onm=1, idm=1, co3dm=3, co5dm=5, co5b=5, co10m=10, co20m=20, co25m=25, co30m=30, ym=7, yf=7, fp15m=6, fp20m=11, fp20b=11, up10m=11, yrm=7, ywb=7, ybl=7, onr=1, yfr=7, yfw=7, sa=4, sbm=6, sc=4)
HX, HN = None, []
if 'h' in fs:      # 호재 변수(2018년부터). 줄 순서는 gb_meta와 같고, 뒤에 더 있는 며칠은 빈칸
    if 'O' in TAG: HX = np.load(f'{D}/gbin/gh_X.npz')['X']; HN = json.load(open(f'{D}/gbin/gh_cols.json')); Y0 = 2013 if fs == 'h' else Y0      # 꼬리표 O: 2012-10부터의 옛 공시까지(제목과 반응만)
    else:
        HX = np.load(f'{D}/gbin/gf_X.npz')['X']; HN = json.load(open(f'{D}/gbin/gf_cols.json')); HX[yr[:len(HX)] < 2018] = 255
        if fs == 'h': Y0 = max(Y0, 2018)
    if 'T' in TAG: k = [q for q, n in enumerate(HN) if not n.startswith(('h_fl_', 'h_ctcap'))]; HX, HN = HX[:, k], [HN[q] for q in k]      # 꼬리표 T: 공시 제목과 발표 뒤 반응만(원문 숫자 뺌)
if 'v' in fs:      # 네이버 검색량 변수(2016년부터, 잠긴 파일). 꼬리표 VX: 같은 날 종목끼리 섞은 가짜
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    import attn; from scanner.extra import unseal
    VX = attn.rows(f'{D}/xd', M['idx'], M['codes'], i, M['j'], unseal); print('검색량 변수', VX.shape, '있는 몫', [round(float((VX[(yr >= 2017) & ~lock, q] < 255).mean()), 3) for q in range(6)], flush=True)
    if 'VX' in TAG: r_ = np.random.default_rng(11); o1, o0 = np.lexsort((r_.random(len(i)), i)), np.lexsort((np.arange(len(i)), i)); W_ = np.empty_like(VX); W_[o0] = VX[o1]; VX = W_
    if HX is not None: P_ = np.full((len(i), HX.shape[1]), 255, np.uint8); P_[:len(HX)] = HX; VX = np.c_[P_, VX]
    HX, HN = VX, HN + attn.COLS
if set('rwfki') & set(fs):      # 회사 신뢰도 r, 누가 찾는가 w, 시장 투심 f, 5·25·75일선 k, 임원 매매 i. 꼬리표 RX: 가짜(r·w·k·i는 같은 날 종목끼리 섞고, f는 1년 반 앞의 것을 붙임)
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    import attn; L_, N_ = [], []
    if 'r' in fs: P_ = np.full((len(i), len(json.load(open(f'{D}/gbin/gr_cols.json')))), 255, np.uint8); r_ = np.load(f'{D}/gbin/gr_X.npz')['X'][:len(i)]; P_[:len(r_)] = r_; L_.append(P_); N_ += json.load(open(f'{D}/gbin/gr_cols.json'))
    if 'k' in fs: P_ = np.full((len(i), len(json.load(open(f'{D}/gbin/ma_cols.json')))), 255, np.uint8); r_ = np.load(f'{D}/gbin/ma_X.npz')['X'][:len(i)]; P_[:len(r_)] = r_; L_.append(P_); N_ += json.load(open(f'{D}/gbin/ma_cols.json'))
    if 'i' in fs: P_ = np.full((len(i), len(json.load(open(f'{D}/gbin/in_cols.json')))), 255, np.uint8); r_ = np.load(f'{D}/gbin/in_X.npz')['X'][:len(i)]; P_[:len(r_)] = r_; L_.append(P_); N_ += json.load(open(f'{D}/gbin/in_cols.json'))
    if 'w' in fs or 'f' in fs: from scanner.extra import unseal
    if 'w' in fs: L_.append(attn.who(f'{D}/xd', M['idx'], M['codes'], i, M['j'], unseal, os.path.join(sys.path[1], 'scanner', 'assets', 'naver_names.csv.gz'))); N_ += attn.WCOLS
    if L_:
        W_ = np.concatenate(L_, 1)
        if 'RX' in TAG: r_ = np.random.default_rng(11); o1, o0 = np.lexsort((r_.random(len(i)), i)), np.lexsort((np.arange(len(i)), i)); G_ = np.empty_like(W_); G_[o0] = W_[o1]; W_ = G_
        L_ = [W_]
    if 'f' in fs: L_.append(attn.mood(f'{D}/xd', M['idx'], i, unseal, 375 if 'RX' in TAG else 0)); N_ += attn.FCOLS
    W_ = np.concatenate(L_, 1); z_ = (yr >= 2018) & ~lock; print('더한 변수', len(N_), '있는 몫', {n: round(float((W_[z_, q] < 255).mean()), 2) for q, n in enumerate(N_)}, flush=True)
    if HX is not None and len(HX) < len(i): HX = np.r_[HX, np.full((len(i) - len(HX), HX.shape[1]), 255, np.uint8)]
    HX, HN = W_ if HX is None else np.c_[HX, W_], HN + N_
GATE, EXTRA, WG = None, {}, next((float(k[1:]) for k in TAG if k[0] == 'W'), 0.)
if 'G' in TAG or WG or tg.rstrip('X') in ('co25m', 'co30m', 'sa', 'sbm', 'sc'):      # 꼬리표 G: 좁은 호재 공시가 20거래일 안에 있는 줄만 배움, W10: 그런 줄에 무게 10배. 25·30거래일 뒤 정답도 같은 파일에
    e = np.load(f'{D}/gbin/y_extra.npz'); g = np.unpackbits(np.load(f'{D}/gbin/gh_gate.npz')['g20'] if 'O' in TAG else e['gate']).astype(bool); GATE = np.zeros(len(i), bool); n = min(len(g), len(i)); GATE[:n] = g[:n]
    for k in ('co25', 'co30'): EXTRA['y_' + k] = np.r_[e[k], np.full(max(0, len(i) - len(e[k])), np.nan, np.float32)][:len(i)]
    if tg.rstrip('X') in ('sa', 'sbm', 'sc'):      # 짧은 급등: sa 3일 안 +10%가 -5%보다 먼저, sb +15/-10/5일 규칙의 수익, sc 3일 안에 하루 +10% 넘는 종가
        e = np.load(f'{D}/gbin/y_sg.npz')
        for k in ('sa', 'sb', 'sc'): q = e[k].astype(np.float32); q[q == 255] = np.nan; EXTRA['y_' + k] = np.r_[q, np.full(max(0, len(i) - len(q)), np.nan, np.float32)][:len(i)]
fake = tg.endswith('X'); tg = tg.rstrip('X'); H = HZ[tg]; bi = tg in ('onb', 'co5b', 'fp20b', 'ywb', 'ybl', 'yfw', 'sa', 'sc'); rng = np.random.default_rng(5)


def groups(z):
    g = pd.DataFrame(dict(i=i[z], a=atr[z], m=amt[z])); return i[z].astype(np.int64) * 10 + (g.groupby('i').a.rank(pct=True).fillna(.5) * 5).clip(upper=4.999).astype(int).values * 2 + (g.groupby('i').m.rank(pct=True).fillna(.5) * 2).clip(upper=1.999).astype(int).values


def matched(v, ok, sub=None, cut=.01):
    """같은 날 닮은 종목(출렁임 5칸×거래대금 2칸) 평균보다 더 번 몫. sub: 배울 행(무리는 ok 전체로 나눔)"""
    za = np.flatnonzero(ok); G = groups(za); z = za if sub is None else np.flatnonzero(ok & sub); G = G if sub is None else G[np.searchsorted(za, z)]
    w = pd.Series(np.clip(v[z].astype(np.float64), *np.quantile(v[z], [cut, 1 - cut]))); n = w.groupby(G).transform('size').values; e = w.values - np.where(n >= 5, w.groupby(G).transform('mean').values, w.groupby(i[z]).transform('mean').values)
    if fake: o1 = np.lexsort((rng.random(len(G)), G)); o0 = np.lexsort((np.arange(len(G)), G)); f = np.empty(len(G)); f[o0] = e[o1]; e = f
    T = np.full(len(i), np.nan, np.float32); T[z] = e; return T


def target():
    if tg in ('sa', 'sc'): return EXTRA['y_' + tg]
    if tg in ('on', 'co3dm', 'co5dm'):
        v = M['y_' + ('on' if tg == 'on' else tg[:3])].astype(np.float64); c = .1 if tg == 'on' else .2; v = np.clip(v, -c, c); return (v - pd.Series(v).groupby(i).transform('mean').values).astype(np.float32)
    if tg in ('onb', 'co5b'):
        v = M['y_' + ('on' if tg == 'onb' else 'co5')]; med = pd.Series(v).groupby(i).transform('median').values; return np.where(np.isfinite(v), (v > np.maximum(med, COST)).astype(np.float32), np.nan)
    k = {'onm': 'on', 'idm': 'id', 'co10m': 'co10', 'co20m': 'co20', 'co25m': 'co25', 'co30m': 'co30', 'ym': 'y', 'yf': 'y', 'fp15m': 'fp15', 'fp20m': 'fp20', 'up10m': 'up10', 'fp20b': 'fp20', 'yrm': 'y', 'ywb': 'y', 'ybl': 'y', 'yfr': 'y', 'yfw': 'y', 'onr': 'on', 'sbm': 'sb'}[tg]; v = EXTRA['y_' + k] if 'y_' + k in EXTRA else M['y_' + k]
    if tg in ('ywb', 'ybl', 'yfw'):      # 비용을 빼고 이겼는지 / 10% 넘게 잃었는지 / 실제로 사게 된 것만 이겼는지
        w = np.where(np.isfinite(v), ((v > COST) if tg != 'ybl' else (v <= -.10)).astype(np.float32), np.nan); return np.where(M['y_fill'] > 0, w, np.nan) if tg == 'yfw' else w
    if tg in ('yrm', 'onr', 'yfr'): v = v / np.clip(atr, .015, .12)      # 하루 평균 움직임으로 나눈 결과(위험을 같게 맞춘 수익)
    if tg == 'fp20b': return np.where(np.isfinite(v), (v >= .199).astype(np.float32), np.nan)
    ok = np.isfinite(v) & ~lock & (yr >= Y0) & (GATE if 'G' in TAG else True); return matched(v, ok, M['y_fill'] > 0 if tg in ('yf', 'yfr') else None)


T = target()
if fake and tg in ('on', 'co3dm', 'co5dm', 'onb', 'co5b', 'ywb', 'ybl', 'yfw', 'fp20b', 'sa', 'sc'):      # 무리 평균을 빼지 않는 정답의 가짜: 같은 날 닮은 종목끼리 섞음
    z = np.flatnonzero(np.isfinite(T) & ~lock & (yr >= Y0) & (GATE if 'G' in TAG else True)); G = groups(z); o1 = np.lexsort((rng.random(len(G)), G)); o0 = np.lexsort((np.arange(len(G)), G)); f = np.empty(len(G), np.float32); f[o0] = T[z][o1]; T = np.full(len(i), np.nan, np.float32); T[z] = f
ok = np.isfinite(T) & ~lock & (yr >= Y0) & (GATE if 'G' in TAG else True); print(spec, '변수', len(use) + len(HN), '배울 행', int(ok.sum()), '평균', float(np.nanmean(T)), flush=True)
def mat(z):
    A = np.empty((len(z), len(use) + len(HN)), np.float32)
    for a in range(0, len(z), 200000):
        if use: B = np.asarray(X[z[a:a + 200000]])[:, use]; q = B.astype(np.float32); q[B == 255] = np.nan; A[a:a + 200000, :len(use)] = q
        if HN: k = z[a:a + 200000]; B = np.full((len(k), len(HN)), 255, np.uint8); g = k < len(HX); B[g] = HX[k[g]]; q = B.astype(np.float32); q[B == 255] = np.nan; A[a:a + 200000, len(use):] = q
    return A


def learn(A, y, B, sd):
    if ln in ('lgb', 'ext'):
        import lightgbm as lgb
        P = dict(objective='binary' if bi else 'regression', num_leaves=31, min_data_in_leaf=3000, learning_rate=.04, feature_fraction=.4, bagging_fraction=.5, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=TH, max_bin=63, seed=sd); r = 220
        if ln == 'ext': P.update(extra_trees=True, num_leaves=63, min_data_in_leaf=1500, feature_fraction=.3, learning_rate=.05); r = 350
        for k in TAG:
            if k[0] == 'r': r = int(k[1:])
            if k[0] == 'L': P['num_leaves'] = int(k[1:])
            if k[0] == 'M': P['min_data_in_leaf'] = int(k[1:])
            if k[0] == 'B': P['lambda_l2'] = float(k[1:])
            if k[0] == 'E': P['learning_rate'] = float(k[1:]) / 1000
        if learn.D is None: learn.D = lgb.Dataset(A, y, weight=learn.w, free_raw_data=False, params=dict(max_bin=63, min_data_in_leaf=P['min_data_in_leaf'], num_threads=TH))
        m = lgb.train(P, learn.D, r); learn.m = m; return m.predict(B, num_threads=TH) if B is not None else None
    if ln == 'xgb':
        import xgboost as xgb
        if learn.D is None: learn.D = xgb.QuantileDMatrix(A, y, max_bin=128, nthread=TH)
        P = dict(objective='binary:logistic' if bi else 'reg:squarederror', max_depth=6, min_child_weight=1500 if not bi else 300, eta=.05, subsample=.5, colsample_bytree=.4, reg_lambda=50, tree_method='hist', max_bin=128, nthread=TH, seed=sd, base_score=float(np.mean(y)))
        return xgb.train(P, learn.D, 250).predict(xgb.DMatrix(B, nthread=TH))
    if ln == 'cat':
        from catboost import CatBoostClassifier, CatBoostRegressor, Pool
        if learn.D is None: learn.D = Pool(A, y, thread_count=TH)
        K = dict(depth=next((int(k[1:]) for k in TAG if k[0] == 'D'), 6), learning_rate=.06, iterations=next((int(k[1:]) for k in TAG if k[0] == 'I'), 350), l2_leaf_reg=next((float(k[1:]) for k in TAG if k[0] == 'B'), 50.), rsm=.4, bootstrap_type='Bernoulli', subsample=.5, border_count=64, thread_count=TH, random_seed=sd, verbose=0, allow_writing_files=False)
        m = (CatBoostClassifier if bi else CatBoostRegressor)(**K).fit(learn.D); return m.predict_proba(B)[:, 1] if bi else m.predict(B)
    if ln == 'mlp':
        import torch, torch.nn as nn
        torch.manual_seed(sd); torch.set_num_threads(TH); f = lambda a: torch.from_numpy(np.nan_to_num(a / 127. - 1., nan=0.)); W = A.shape[1]
        class Net(nn.Module):
            def __init__(s):
                super().__init__(); s.a = nn.Linear(W, 256); s.b = nn.ModuleList([nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 256), nn.Dropout(.1)) for _ in range(3)]); s.o = nn.Linear(256, 1)
            def forward(s, x):
                x = s.a(x)
                for b in s.b: x = x + b(x)
                return s.o(x)[:, 0]
        net = Net(); op = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); E, bs = 5, 8192; n = len(A); st = max(1, n // bs); sc = torch.optim.lr_scheduler.OneCycleLR(op, 2e-3, total_steps=E * st + 1); yt = torch.from_numpy(((y - y.mean()) / y.std()).astype(np.float32)); r = np.random.default_rng(sd); net.train()
        for e in range(E):
            o = r.permutation(n)
            for q in range(st):
                b = np.sort(o[q * bs:(q + 1) * bs]); x = f(A[b]); x = x * (torch.rand_like(x) > .1); l = ((net(x) - yt[b]) ** 2).mean(); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); op.step(); sc.step()
        net.eval()
        with torch.no_grad(): return np.concatenate([net(f(B[a:a + 50000])).numpy() for a in range(0, len(B), 50000)])


def slim(b):
    """모델 글에서 예측에 쓰지 않는 칸(나눌 때의 이득, 무게)을 0으로 줄이고, 칸 번호라 늘 .5인 경계값을 짧게. 예측이 같은지 부르는 쪽에서 확인"""
    out = []
    for x in b.model_to_string().split('\n'):
        k, eq, v = x.partition('=')
        if k == 'tree_sizes': continue
        if k in ('split_gain', 'leaf_weight', 'internal_weight', 'internal_value'): x = k + '=' + ' '.join(['0'] * len(v.split()))
        if k == 'threshold': x = k + '=' + ' '.join(f'{float(q):g}' if abs(float(q)) < 1e6 else q for q in v.split())
        if k == 'leaf_value': x = k + '=' + ' '.join(f'{float(q):.9g}' for q in v.split())
        out.append(x)
    return '\n'.join(out)


if os.getenv('FINAL'):      # 앱에 넣을 모델: 끝난 자료 전부로 배워 파일로 저장(나무 모델만)
    import gzip, lightgbm
    assert ln in ('lgb', 'ext')
    last = i.max() if os.environ['FINAL'] == '1' else i[yr == int(os.environ['FINAL'])].max()      # 해를 적으면 그해까지만(검사한 모델과 똑같은 것을 앱에 넣을 때)
    tr = np.flatnonzero(ok & (i <= last - H)); A, y = mat(tr), T[tr].astype(np.float32); learn.D = None; learn.w = np.where(GATE[tr], WG, 1.).astype(np.float32) if WG else None
    for s in SD:
        learn(A, y, None, s); txt = slim(learn.m); gap = np.abs(lightgbm.Booster(model_str=txt).predict(A[-20000:]) - learn.m.predict(A[-20000:])).max(); assert gap < 1e-6, gap
        open(f'm_{spec}_{s}.txt.gz', 'wb').write(gzip.compress(txt.encode(), 9)); print('저장', s, round(time.time() - t0), '초', os.path.getsize(f'm_{spec}_{s}.txt.gz') // 1000, 'KB, 줄이기 전후 차이', gap, flush=True)
    json.dump(dict(spec=spec, cols=[names[q] for q in use] + HN, until=str(M['idx'][i[tr].max()]), rows=len(tr), mean=float(y.mean())), open(f'm_{spec}.json', 'w'), ensure_ascii=False); sys.exit()
OUT, Z = {str(s): [] for s in SD}, []
for a, b, c in BL:
    last = int(np.searchsorted(M['idx'], a, 'right')) - 1 if isinstance(a, str) else i[yr == a].max() if (yr == a).any() else -1; tr = np.flatnonzero(ok & (i <= last - H)); te = np.flatnonzero((i > last if isinstance(a, str) else (yr >= b) & (yr <= c)) & ~lock)
    if len(tr) < (20000 if 'G' in TAG else 50000) or not len(te): continue
    if ln in ('cat', 'mlp') and len(tr) > 1500000: tr = np.sort(rng.choice(tr, 1500000, replace=False))
    A, B, y = mat(tr), mat(te), T[tr].astype(np.float32); learn.D = None; learn.w = np.where(GATE[tr], WG, 1.).astype(np.float32) if WG else None; Z.append(te)
    for s in SD: OUT[str(s)].append(np.asarray(learn(A, y, B, s), np.float32)); print(a, s, round(time.time() - t0), '초', '날마다 순위상관', round(float(pd.DataFrame(dict(i=i[te], p=OUT[str(s)][-1], t=T[te])).dropna().groupby('i').apply(lambda d: d.p.rank().corr(d.t.rank())).mean()), 4), flush=True)
    del A, B; learn.D = None; gc.collect()
np.savez_compressed(f'p_{spec}.npz', z=np.concatenate(Z).astype(np.int32), **{k: np.concatenate(v) for k, v in OUT.items()}); print('끝', round(time.time() - t0))
