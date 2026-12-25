"""미장 연구용 학습(앱에는 쓰지 않음). 그해 전까지의 자료로만 배우고 뒤를 예측합니다.

    python lab/us_dl.py <설정> <예측할 해들, 예 2013-2015> <시드>
설정: lgb:<신호 묶음>:<정답>:<나무> 또는(뒤에 @Z·@V로 정답을 바꿈) mlp / ic / gru / trans / pre / img / cross / graph / regime / recent / dist
자료는 연구하는 곳에서 만든 꾸러미(uslab-pack 브랜치, 잠금)를 실행 때 받은 열쇠로 풉니다.
"""
import glob
import json
import os
import sys
import time

import numpy as np

PK = os.environ.get("PK", "pk")
T0 = time.time()


def say(*a):
    print(*a, f"({time.time() - T0:.0f}초)", flush=True)


def key() -> bytes:
    if os.path.exists("pack.key"):
        return bytes.fromhex(open("pack.key").read().strip())
    return bytes.fromhex(json.load(open(os.environ["GITHUB_EVENT_PATH"]))["inputs"]["key"])


def load(name: str) -> np.ndarray:
    import zstandard as zs
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    t, s, _ = open(f"{PK}/{name}.meta").read().rsplit("|", 2)
    shape = tuple(int(x) for x in s.split(",") if x)
    o = np.empty(shape, np.dtype(t))
    b, at, k = memoryview(o).cast("B"), 0, AESGCM(key())
    for f in sorted(glob.glob(f"{PK}/{name}.[0-9][0-9][0-9]")):
        d = open(f, "rb").read()
        r = zs.ZstdDecompressor().decompress(k.decrypt(d[:12], d[12:], None))
        b[at:at + len(r)] = r
        at += len(r)
    return o


CFG, YRS, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3])
NAME = CFG
if CFG.startswith("fin:"):
    """마지막 검증용: 그해 전까지의 줄로만 배워 그해의 모든 날을 예측(uslab-fin 꾸러미)"""
    import lightgbm as lgb
    _, gl, tr = CFG.split(":")
    gd, cal, etf, q = load("gd").astype(np.int64), load("cal"), load("etf") > 0, int(YRS)

    def frk(y):
        o, ok = np.full(len(y), np.nan, np.float32), np.flatnonzero(np.isfinite(y))
        ii = ok[np.lexsort((y[ok], gd[ok]))]
        g = gd[ii]
        s = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        n = np.diff(np.r_[s, len(g)])
        m = np.repeat(n, n)
        v = (np.arange(len(g)) - np.repeat(s, n) + .5) / m * 2 - 1
        v[m < 50] = np.nan
        o[ii] = v
        return o
    y, h = (frk(np.mean([frk(load(gl[0] + k)) for k in ("10", "20", "40")], 0)), 40) if gl in ("ZM", "YM") else (frk(np.mean([frk(load(gl[0] + k)) for k in ("20", "40", "60")], 0)), 60) if gl in ("ZL", "YL") else (frk(load(gl)), int(gl[1:]))
    B = dict(objective="regression", learning_rate=.05, num_leaves=16, min_data_in_leaf=4000, feature_fraction=.2, bagging_fraction=.5, bagging_freq=1, lambda_l2=100, verbose=-1, num_threads=4, max_bin=63)
    P, n = dict(l=(B | dict(num_leaves=64, learning_rate=.02, min_data_in_leaf=1500, feature_fraction=.1), 900), X=(B | dict(extra_trees=True, num_leaves=128, learning_rate=.03, min_data_in_leaf=1500, feature_fraction=.15), 1200), L=(B | dict(num_leaves=192, learning_rate=.015, min_data_in_leaf=800, feature_fraction=.08), 1500))[tr]
    X = load("X")
    hi = np.searchsorted(cal, q * 10000) - h - 2
    k = np.flatnonzero(np.isfinite(y) & ~etf & (gd < hi) & (gd % 4 == (q + SEED) % 2 * 2))
    te = np.flatnonzero(cal[gd] // 10000 == q)
    m = lgb.train(P | dict(seed=q + 100 * SEED), lgb.Dataset(X[k], y[k], params=dict(max_bin=63)), n)
    np.savez_compressed(f"p_fin_{gl}_{tr}_{q}_{SEED}.npz", idx=te.astype(np.int32), p=m.predict(X[te]).astype(np.float32) if len(te) else np.zeros(0, np.float32))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from scanner.ustree import pack
    np.savez_compressed(f"p_model_{gl}_{tr}_{q}.npz", **pack(m.model_to_string()))
    say("저장", CFG, q, "배움", len(k), "예측", len(te))
    sys.exit()
CFG, KIND = CFG.split("@") if "@" in CFG else (CFG, "Y")          # 예: gru@Z → Z 정답으로
Y0, Y1 = (int(x) for x in YRS.split("-")) if "-" in YRS else (int(YRS), int(YRS))
i, j, cal = load("i").astype(np.int64), load("j").astype(np.int64), load("cal")
yr = cal[i] // 10000
st = np.searchsorted(i, np.arange(len(cal) + 1))
COLS = [c.split("|") for c in open(f"{PK}/cols.txt").read().split("\n")]
np.random.seed(SEED)


def rk(y: np.ndarray) -> np.ndarray:
    """날마다 순위(-1~1)"""
    o = np.full(len(y), np.nan, np.float32)
    for t in np.unique(i):
        a, b = st[t], st[t + 1]
        g = np.flatnonzero(np.isfinite(y[a:b]))
        if len(g) < 50:
            continue
        r = np.empty(len(g))
        r[np.argsort(y[a:b][g], kind="stable")] = np.arange(len(g))
        o[a + g] = (r + .5) / len(g) * 2 - 1
    return o


def groups(gs: str):
    X, C = [], []
    for g in gs:
        x = load(f"X{g}")
        x[x == 0] = 128
        X.append(x)
        C += [c for q, c in COLS if q == g]
    return (np.concatenate(X, 1) if len(X) > 1 else X[0]), C


def goal(name: str) -> tuple[np.ndarray, int]:
    """정답과 구멍(거래일). 첫 글자 Y 고유 수익, R 실제 수익, Z 베타·변동성·업종만 뺀 수익, V 그것을 변동성으로 나눈 값. 뒤는 며칠 뒤인지(20) 또는 M(10·20·40일 평균), L(20·40·60일), F(5·10·20일), H(60·90·120일), W(20~120일)"""
    a, b = name[0], name[1:]
    if b in ("M", "L", "F", "H", "W"):
        hs = dict(M=(10, 20, 40), L=(20, 40, 60), F=(5, 10, 20), H=(60, 90, 120), W=(20, 40, 60, 90, 120))[b]
        return rk(np.mean([rk(load(f"{a}{h}").astype(np.float32)) for h in hs], 0)), max(hs)
    return rk(load(name).astype(np.float32)), int(b)


def out(p: np.ndarray, extra=None):
    te = np.flatnonzero(np.isfinite(p))
    nm = NAME.replace(":", "_").replace("@", "_")
    np.savez_compressed(f"p_{nm}_{YRS}_{SEED}.npz", idx=te.astype(np.int32), p=p[te].astype(np.float32), **(extra or {}))
    say("저장", nm, len(te))


def ic(p, y, rows):
    r = []
    for t in np.unique(i[rows]):
        a, b = st[t], st[t + 1]
        g = np.isfinite(p[a:b]) & np.isfinite(y[a:b])
        if g.sum() > 100:
            r.append(np.corrcoef(p[a:b][g].argsort().argsort(), y[a:b][g].argsort().argsort())[0, 1])
    return float(np.mean(r)) if r else float("nan")


if CFG.startswith("lgb"):
    import lightgbm as lgb
    _, gs, gl, tr = CFG.split(":")
    y, h = goal(gl)
    X, C = groups(gs)
    # 나무 크기(첫 글자) 뒤에 붙는 글자: h 출렁이는 장(VIX 18↑ 또는 SPY 200일선 아래)만 배움, w 그런 날에 무게 세 배, c 최근일수록 무게(4년마다 반), r 최근 7년만,
    # m 장세 숫자를 신호로 더함, g 거래대금 5천만 달러↑만 배움, q 위 10%에 드는지 맞히기, k 순위 맞히기(위쪽 중시), t 양 끝을 크게 보는 정답, a 모든 짝수 날
    base, md = tr[0], set(tr[1:])
    B = dict(objective="regression", learning_rate=.05, num_leaves=16, min_data_in_leaf=4000, feature_fraction=.2, bagging_fraction=.5, bagging_freq=1, lambda_l2=100, verbose=-1, num_threads=4, max_bin=63)
    P, n = dict(b=(B, 300), d=(B | dict(num_leaves=40, learning_rate=.03, min_data_in_leaf=2500), 500), s=(B | dict(num_leaves=6), 400), x=(B | dict(extra_trees=True, num_leaves=32), 400), l=(B | dict(num_leaves=64, learning_rate=.02, min_data_in_leaf=1500, feature_fraction=.1), 900),
                L=(B | dict(num_leaves=192, learning_rate=.015, min_data_in_leaf=800, feature_fraction=.08), 1500), X=(B | dict(extra_trees=True, num_leaves=128, learning_rate=.03, min_data_in_leaf=1500, feature_fraction=.15), 1200),
                f=(B | dict(boosting="rf", num_leaves=128, min_data_in_leaf=1000, feature_fraction=.1, bagging_fraction=.3, lambda_l2=0), 300))[base]
    hot = load("hot") if md & {"h", "w"} else None
    ok = np.isfinite(y)
    w = None
    if "h" in md:
        ok &= hot[i] > 0
    if "w" in md:
        w = np.where(hot[i] > 0, 3., 1.)
    if "c" in md:
        w = .5 ** ((i.max() - i) / 1008.)
    if "g" in md:
        ok &= load("amt") >= np.log10(5e7)
    if "m" in md:
        mx = np.nan_to_num(load("mkx"))
        z = np.empty((len(i), mx.shape[1]), np.uint8)
        for c in range(mx.shape[1]):          # 앞선 자료로만 등급을 매기지 않아도 나무는 순서만 봄
            e = np.quantile(mx[cal >= 20070101, c], np.linspace(0, 1, 64)[1:-1])
            z[:, c] = np.searchsorted(e, mx[i, c])
        X, C = np.concatenate([X, z], 1), C + ["mk_" + c for c in open(f"{PK}/mkx.txt").read().split("|")]
        P = P | dict(feature_fraction=.3)
    lab = np.nan_to_num(y)
    if "t" in md:
        from statistics import NormalDist
        q = np.array([NormalDist().inv_cdf(x) for x in np.linspace(.0005, .9995, 2001)], np.float32)
        lab = np.where(ok, q[np.clip((lab + 1) * 1000, 0, 2000).astype(int)], 0)
    if "q" in md:
        lab, P = (lab > .8).astype(np.float32), P | dict(objective="binary")
    grp = None
    if "k" in md:
        lab, P = np.clip((lab + 1) * 5, 0, 9).astype(np.int32), P | dict(objective="lambdarank", lambdarank_truncation_level=100, label_gain=[0, 0, 0, 0, 1, 2, 3, 5, 8, 13], min_data_in_leaf=1000, lambda_l2=10)
        grp = np.bincount(i, minlength=len(cal))
        grp = grp[grp > 0]
    D = lgb.Dataset(X, lab, weight=w, group=grp, params=dict(max_bin=63), free_raw_data=False)
    p, imp = np.full(len(i), np.nan, np.float32), 0
    for q in range(Y0, Y1 + 1):
        hi = np.searchsorted(cal, q * 10000) - h - 2
        u = ok & (i < hi) & ((i % 4 == (q + SEED) % 2 * 2) | bool(md & {"h", "a"}))
        if "r" in md:
            u &= i >= hi - 252 * 7
        k = np.flatnonzero(u)
        d = D.subset(k)
        m = lgb.train(P | dict(seed=q + 100 * SEED), d, n)
        te = np.flatnonzero(yr == q)
        p[te] = m.predict(X[te])
        imp = imp + m.feature_importance("gain")
        say(q, len(k), "순위상관", round(ic(p, y, te), 4))
    out(p, dict(imp=imp, cols=np.array(C)))
    sys.exit()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

torch.manual_seed(SEED)
torch.set_num_threads(4)
LEN = dict(trans=120, pre=120, img=60).get(CFG, 60)
SEQ = CFG not in ("mlp", "ic")
hs = (5, 10, 20, 40, 60)
Q = np.stack([rk(load(f"{KIND}{h}").astype(np.float32)) for h in hs], 1)
W = torch.tensor([.5, 1., 1.5, 1.5, 1.])
X, C = groups("".join(sorted({c[0] for c in COLS})))
MK = None
if SEQ or CFG == "regime":
    S, s0 = load("S"), int(load("S0")[0])
    mk = load("mk")
SC = torch.tensor([20., 30., 30., 30., 1., 20., 4., 3., 50., 30.])
ok = np.isfinite(Q[:, 2]) & ((i - (s0 if SEQ else 0)) >= LEN)
a0 = int(np.searchsorted(cal, Y0 * 10000))
va0 = int(np.searchsorted(cal, (Y0 - 1) * 10000 + 101))
tr = np.flatnonzero(ok & (i < va0 - 62))
va = np.flatnonzero(ok & (i >= va0) & (i < a0 - 42))
te = np.flatnonzero((yr >= Y0) & (yr <= Y1) & ((i - (s0 if SEQ else 0)) >= LEN))
Qt = torch.from_numpy(np.nan_to_num(Q))
Qm = torch.from_numpy(np.isfinite(Q).astype(np.float32))
say(CFG, YRS, "배움", len(tr), "확인", len(va), "예측", len(te), "신호", X.shape[1])
off = np.arange(-LEN + 1, 1)
# 장세: 최근 시장 평균 수익·변동(날마다)
if CFG == "regime":
    c = np.r_[0, np.cumsum(mk)]
    f = lambda n: np.array([c[t + 1] - c[max(0, t + 1 - n)] for t in range(len(mk))])
    sd = np.array([mk[max(0, t - 19):t + 1].std() for t in range(len(mk))])
    MK = torch.from_numpy(np.stack([f(5) * 20, f(20) * 10, f(60) * 5, sd * 60], 1).astype(np.float32))


def batch(k):
    z = torch.from_numpy(X[k].astype(np.float32) / 255 - .5)
    if not SEQ:
        return None, z
    x = torch.from_numpy(S[(i[k] - s0)[:, None] + off[None], j[k][:, None], :].astype(np.float32))
    r = x[:, :, 5]
    x = torch.cat([x * SC, (r / (r.std(1, keepdim=True) + 1e-3)).clamp(-5, 5)[:, :, None]], 2)
    return x, z


NF, W0 = 11, 48


def picture(x):
    """로그 수익률에서 봉 차트를 다시 그림: 하루에 세로줄 셋(시가 점, 고가~저가 줄, 종가 점), 20일 평균선, 아래는 거래량"""
    r, g, u, d, v = x[:, :, 0] / 20, x[:, :, 1] / 30, x[:, :, 2] / 30, x[:, :, 3] / 30, x[:, :, 4]
    lc = r.cumsum(1)
    o, h, l = lc - r + g, lc + u, lc + d
    ma = nn.functional.avg_pool1d(nn.functional.pad(lc[:, None], (19, 0), mode="replicate"), 20, 1)[:, 0]
    lo, hi = l.amin(1, True), h.amax(1, True)
    f = lambda q: ((q - lo) / (hi - lo + 1e-6) * 35).round()
    y = torch.arange(36.)[None, :, None]
    dot = lambda q: (y == f(q)[:, None]).float()
    a = torch.stack([dot(o), ((y >= f(l)[:, None]) & (y <= f(h)[:, None])).float(), torch.maximum(dot(lc), .5 * dot(ma))], 3).flatten(2)
    v = ((v - v.amin(1, True)) / (v.amax(1, True) - v.amin(1, True) + 1e-6) * 11).round()
    b = (torch.arange(12.)[None, :, None] <= v[:, None]).float().repeat_interleave(3, 2)
    return torch.cat([b, a], 1)[:, None]


class Patch(nn.Module):
    """닷새씩 묶은 조각을 보는 작은 트랜스포머. 가려진 조각 맞히기로 미리 배울 수 있음"""
    def __init__(s, w=64):
        super().__init__()
        s.n = LEN // 5
        s.em, s.ps, s.mk = nn.Linear(NF * 5, w), nn.Parameter(torch.randn(1, s.n, w) * .02), nn.Parameter(torch.zeros(1, 1, w))
        s.en = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 4, 128, .1, "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        s.de, s.out = nn.Linear(w, NF * 5), nn.Linear(w * 2, W0)

    def body(s, x, m=None):
        e = s.em(x.reshape(len(x), s.n, -1))
        if m is not None:
            e = torch.where(m[:, :, None], s.mk, e)
        return s.en(e + s.ps)

    def forward(s, x):
        h = s.body(x)
        return s.out(torch.cat([h[:, -1], h.mean(1)], 1))

    def guess(s, x):
        m = torch.rand(len(x), s.n) < .35
        return ((s.de(s.body(x, m)) - x.reshape(len(x), s.n, -1)) ** 2)[m].clamp(max=9).mean()


class Net(nn.Module):
    def __init__(s, ns, no):
        super().__init__()
        if CFG in ("trans", "pre"):
            s.sq = Patch()
        elif CFG == "img":
            c = lambda a, b, k: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.GELU(), nn.MaxPool2d(k))
            s.sq = nn.Sequential(c(1, 16, (2, 3)), c(16, 32, 2), c(32, 48, 2), nn.Flatten(), nn.Dropout(.3), nn.Linear(48 * 6 * 15, W0), nn.GELU())
        elif SEQ:
            s.cv = nn.Sequential(nn.Conv1d(NF, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.GELU())
            s.gru = nn.GRU(32, W0, batch_first=True)
        big = CFG in ("mlp", "ic")
        s.st = nn.Sequential(nn.Dropout(.1), nn.Linear(ns, 256 if big else 128), nn.GELU(), nn.Dropout(.25), nn.Linear(256 if big else 128, 64), nn.GELU(), nn.Dropout(.1))
        w = 64 + (W0 if SEQ else 0)
        if CFG == "graph":
            s.nb, s.l2 = nn.Sequential(nn.Linear(w * 3, w), nn.GELU(), nn.Dropout(.1)), nn.LayerNorm(w)
        elif CFG == "cross":
            s.ln, s.at, s.l2 = nn.LayerNorm(w), nn.MultiheadAttention(w, 4, batch_first=True), nn.LayerNorm(w)
        s.no, s.k = no, 4 if CFG == "regime" else 1
        s.hd = nn.Sequential(nn.Linear(w, 96), nn.GELU(), nn.Dropout(.15), nn.Linear(96, no * s.k))
        if s.k > 1:
            s.gt = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, s.k))

    def forward(s, x, z, t=None):
        h = s.st(z)
        if CFG in ("trans", "pre", "img"):
            h = torch.cat([s.sq(picture(x) if CFG == "img" else x), h], 1)
        elif SEQ:
            _, g = s.gru(s.cv(x.transpose(1, 2)).transpose(1, 2))
            h = torch.cat([g[-1], h], 1)
        if CFG == "graph":                    # 지난 60일 시장을 뺀 움직임이 가장 비슷한 10종목(그날까지의 자료만)
            r = x[:, :, 5] - x[:, :, 5].mean(1, True)
            r = r / (r.norm(dim=1, keepdim=True) + 1e-6)
            q = (r @ r.T).fill_diagonal_(-9).topk(min(10, len(r) - 1), 1).indices
            n = h[q]
            h = s.l2(h + s.nb(torch.cat([h, n.mean(1), n.amax(1)], 1)))
        elif CFG == "cross":
            q = s.ln(h)[None]
            h = s.l2(h + s.at(q, q, q, need_weights=False)[0][0])
        o = s.hd(h)
        if s.k > 1:
            o = (o.view(len(o), s.k, s.no) * torch.softmax(s.gt(MK[t]), 1)[:, :, None]).sum(1)
        return o


DAY = CFG in ("cross", "graph", "ic")         # 하루치 종목을 한꺼번에
DIST = CFG == "dist"
TAU = torch.tensor([.1, .3, .5, .7, .9])
net = Net(X.shape[1], 5)
EP, PER, BS = int(os.environ.get("EP") or (6 if CFG != "img" else 5)), int(os.environ.get("PER") or dict(img=250_000, mlp=1_200_000, ic=1_500_000).get(CFG, 450_000)), 1024
opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
steps = EP * (PER // BS)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3 if not CFG == "ic" else 1e-3, total_steps=steps + 10)
days = np.unique(i[tr])
PW = None
if CFG == "recent":
    PW = .5 ** ((i[tr].max() - i[tr]) / 500.)
    PW /= PW.sum()


def predict(rows):
    net.eval()
    o = np.empty((len(rows), 5), np.float32)
    with torch.no_grad():
        if CFG in ("cross", "graph"):
            _, inv = np.unique(i[rows], return_inverse=True)
            G = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
        else:
            G = [np.arange(a, min(a + 4096, len(rows))) for a in range(0, len(rows), 4096)]
        for g in G:
            x, z = batch(rows[g])
            o[g] = net(x, z, i[rows[g]]).numpy()
    net.train()
    return o


def final(o):
    return (o[:, 1] + o[:, 2] * 1.5 + o[:, 3] * 1.5 + o[:, 4]) if not DIST else o[:, 1:4].mean(1)


def loss(o, k):
    y, m = Qt[k], Qm[k]
    if DIST:                                  # 20일 순위의 범위(나쁜 경우~좋은 경우)
        e = y[:, 2:3] - o
        return torch.maximum(TAU * e, (TAU - 1) * e).mean() * 2
    if CFG == "ic":                           # 그날 순위와의 상관을 바로 키움
        a, b = (o - o.mean(0)) * m, (y - y.mean(0)) * m
        return -((a * b).sum(0) / ((a ** 2).sum(0).sqrt() * (b ** 2).sum(0).sqrt() + 1e-6) * W).sum() + .02 * (o ** 2).mean()
    return (nn.functional.smooth_l1_loss(o, y, beta=.5, reduction="none") * m * W).mean()


y20 = Q[:, 2]
best, keep = -9, None
if CFG == "pre":
    pool = np.flatnonzero((i - s0 >= LEN) & (i < a0 - 2))
    o0 = torch.optim.AdamW(net.sq.parameters(), lr=1e-3, weight_decay=1e-4)
    n0 = 3 * (PER // BS)
    s1 = torch.optim.lr_scheduler.OneCycleLR(o0, max_lr=2e-3, total_steps=n0 + 5)
    for q in range(n0):
        g0 = net.sq.guess(batch(np.random.choice(pool, BS))[0])
        o0.zero_grad()
        g0.backward()
        nn.utils.clip_grad_norm_(net.sq.parameters(), 1.)
        o0.step()
        s1.step()
        if q % 300 == 299:
            say("사전학습", q + 1, n0, round(g0.item(), 4))
for ep in range(EP):
    tot = 0
    perm = None if DAY else np.random.choice(tr, PER, replace=len(tr) < PER or PW is not None, p=PW)
    for q in range(PER // BS):
        if DAY:
            t = int(np.random.choice(days))
            k = np.arange(st[t], st[t + 1])
            k = k[ok[k]]
            k = k if len(k) <= 1400 else np.random.choice(k, 1400, replace=False)
        else:
            k = perm[q * BS:(q + 1) * BS]
        x, z = batch(k)
        l = loss(net(x, z, i[k]), k)
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sch.step()
        tot += l.item()
    pv = np.full(len(i), np.nan, np.float32)
    pv[va] = final(predict(va))
    sc = ic(pv, y20, va)
    say(f"ep{ep} 손실 {tot / (PER // BS):.4f} 확인 순위상관 {sc:.4f}")
    if sc > best:
        best, keep = sc, {k: v.clone() for k, v in net.state_dict().items()}
net.load_state_dict(keep)
p = np.full(len(i), np.nan, np.float32)
p[te] = final(predict(te))
say("예측 순위상관", round(ic(p, y20, te), 4))
out(p, dict(best=best))
