"""딥러닝 설정 비교(연구용). 해마다 그 전까지의 자료로만 배우고 그해를 예측합니다.

쓰는 법: python dl.py 설정 해 시드
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn

CFG, YR, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(SEED)
np.random.seed(SEED)
Z = np.load("rows.npz", allow_pickle=True)
ii, jj, M, dn, ok, grp = Z["ii"].astype(np.int64), Z["jj"].astype(np.int64), Z["M"], Z["dn"], Z["ok"], Z["grp"]
cols = [str(c) for c in Z["cols"]]
T = {k[2:]: Z[k].astype(np.float32) for k in Z.files if k.startswith("t_")}
S = np.load("seq.npz")["S"]
d = dn[ii]
CONF = {
    # 이름: (목표, 며칠치 흐름, 흐름을 쓰는지, 같은 날 종목끼리 견주는지)
    "base": ("multi", 60, True, False),       # 지금까지의 방식(기준)
    "peer": ("peer", 60, True, False),        # 같은 날 비슷한 종목보다 나은지
    "peer120": ("peer", 120, True, False),    # 위와 같고 여섯 달 흐름
    "night": ("night", 60, True, False),      # 오버나잇: 종가에 사서 다음 날 시가
    "swing": ("swing", 60, True, False),      # 스윙 규칙 그대로의 결과
    "tab": ("peer", 60, False, False),        # 차트 흐름 없이 숫자만
    "cross": ("peer", 60, True, True),        # 그날 종목들을 한꺼번에 보고 견주기
    "crash": ("crash", 60, True, False),      # 5일 안 -10% 급락
    "surge": ("surge", 60, True, False),      # 닮은 종목 중 급등주 가르기
    "crossnight": ("night", 60, True, True),
    # 2026-12-25에 더한 것
    "trans": ("peer", 120, "trans", False),   # 닷새씩 묶어 보는 트랜스포머
    "pre": ("peer", 120, "trans", False),     # 위와 같지만, 먼저 가려진 구간 맞히기로 차트의 규칙을 익힘(사전학습)
    "img": ("peer", 40, "img", False),        # 차트를 그림으로 그려 눈으로 보듯 읽기
    "all": ("all", 60, True, False),          # 여러 정답을 한꺼번에
    "dist": ("dist", 60, True, False),        # 닮은 종목 대비 수익의 범위(나쁜 경우~좋은 경우)
    "graph": ("peer", 60, True, "graph"),     # 그날까지 함께 움직인 종목 10개의 상태를 함께 봄
    "regime": ("peer", 60, True, False),      # 장세마다 다른 전문가 넷
    "recent": ("peer", 60, True, False),      # 최근 자료에 더 무게
    # 2026-12-25 오후에 더한 것: 앱 규칙으로 사고판 결과가 비슷한 종목들의 평균보다 얼마나 나은지(수급 흐름까지)
    "tr": ("trade", 60, True, False),
    "trx": ("trade", 60, True, True),
}
GOAL, LEN, SEQ, CROSS = CONF[CFG]


def peer(v):
    """같은 날·비슷한 변동성·비슷한 거래대금 무리 안에서의 순위(-1~1). 평균이 아니라 순위라 몇 종목의 급등에 끌려가지 않습니다."""
    o = np.full(len(v), np.nan, np.float32)
    k = np.flatnonzero(ok & np.isfinite(v))
    s = np.lexsort((v[k], grp[k]))
    k = k[s]
    g = grp[k]
    st = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    n = np.diff(np.r_[st, len(g)])
    r = np.arange(len(g)) - np.repeat(st, n)
    o[k] = (r + .5) / np.repeat(n, n) * 2 - 1
    return o


hurt = {"night": 1, "swing": 7, "crash": 6, "trade": 7}.get(GOAL, 11)
if GOAL == "multi":
    B = np.stack([T["fp10_5"] >= .095, T["fp15_5"] >= .145, T["up10"] >= .15], 1).astype(np.float32)
    Q = np.stack([np.clip(T["r5o"], -.3, .3), np.clip(T["r10o"], -.4, .4)], 1) * 5
elif GOAL == "peer":
    B = np.stack([T["fp20_10"] >= .195, T["dn5"] <= -.10], 1).astype(np.float32)
    Q = np.stack([peer(T["r5o"]), peer(T["r10o"]), peer(T["r20o"])], 1)
elif GOAL == "night":
    B = np.stack([T["on"] > .0025, T["on"] < -.01], 1).astype(np.float32)
    Q = np.stack([np.clip(T["on"], -.08, .08) * 12, peer(T["on"])], 1)
elif GOAL == "swing":
    B = np.stack([T["swo"] > .0025, T["swo"] <= -.07], 1).astype(np.float32)
    Q = np.stack([np.clip(T["swo"], -.17, .1) * 8, peer(T["swo"])], 1)
elif GOAL == "crash":
    B = np.stack([T["dn5"] <= -.10, T["dn5"] <= -.15], 1).astype(np.float32)
    Q = np.stack([peer(T["dn5"])], 1)
elif GOAL == "surge":
    B = np.stack([T["fp20_10"] >= .195, T["up10"] >= .25, T["dn5"] <= -.10], 1).astype(np.float32)
    Q = np.stack([peer(T["up10"])], 1)
elif GOAL == "all":
    B = np.stack([T["fp20_10"] >= .195, T["fp20_10"] <= -.0995, T["dn5"] <= -.10, T["swo"] > .0025, T["on"] > .0025], 1).astype(np.float32)
    Q = np.stack([peer(T["r5o"]), peer(T["r10o"]), peer(T["r20o"]), peer(T["fp20_10"]), peer(T["on"]), peer(T["swo"])], 1)
elif GOAL == "dist":
    import pandas as pd
    B = np.stack([T["fp20_10"] >= .195, T["fp20_10"] <= -.0995], 1).astype(np.float32)
    ex = T["r10o"] - pd.Series(np.where(ok, T["r10o"], np.nan)).groupby(grp).transform("median").values.astype(np.float32)
    Q = np.repeat((np.clip(ex, -.4, .4) * 5)[:, None], 5, 1)
elif GOAL == "trade":
    import pandas as pd
    y = np.where(ok, T["trd"], np.nan)
    w = np.clip(y, *np.nanquantile(y, [.01, .99]))
    EX = (w - pd.Series(w).groupby(grp).transform("mean").values).astype(np.float32)       # 무리 '평균'을 뺌(가운데를 빼면 덜 출렁이는 종목이 거저 유리해짐)
    B = np.stack([y > .0043, y <= -.10], 1).astype(np.float32)
    Q = np.stack([EX * 12, peer(T["trd"])], 1)
TAU = torch.tensor([.1, .25, .5, .75, .9])
use = ok & np.isfinite(Q).all(1) & (ii >= LEN)
last = np.searchsorted(dn, f"{YR}0101") - 1
gap = 22 if GOAL in ("multi", "peer", "surge", "all", "dist") else 8
tr = use & (d >= "20140101") & (ii < np.searchsorted(dn, f"{YR-1}0701") - gap)
va = use & (d >= f"{YR-1}0701") & (ii <= last - gap)
te = ok & (d >= f"{YR}0101") & (d < f"{YR+1}0101") & (ii >= LEN)
print(CFG, YR, SEED, "train", tr.sum(), "val", va.sum(), "test", te.sum(), "cpu", torch.get_num_threads(), flush=True)
sam = M[np.flatnonzero(tr)[::20]].astype(np.float32)
mu, sd = np.nanmedian(sam, 0), np.nanpercentile(sam, 75, 0) - np.nanpercentile(sam, 25, 0)
sd[sd == 0] = 1
off = np.arange(-LEN + 1, 1)


def batch(k):
    z = torch.from_numpy(np.nan_to_num(np.clip((M[k].astype(np.float32) - mu) / sd, -6, 6)))
    x = torch.from_numpy(S[ii[k][:, None] + off[None], jj[k][:, None], :].astype(np.float32)) if SEQ else None
    return x, z


W0 = 48                                       # 흐름을 읽은 결과의 폭


def picture(x):
    """로그 수익률에서 봉 차트를 다시 그림: 하루에 세로줄 셋(시가 점, 고가~저가 줄, 종가 점), 20일 평균선, 아래는 거래량. [묶음, 1, 48, 날*3]"""
    lc = x[:, :, 0].cumsum(1)
    o, h, l = lc - x[:, :, 0] + x[:, :, 1], lc + x[:, :, 2], lc + x[:, :, 3]
    ma = nn.functional.avg_pool1d(nn.functional.pad(lc[:, None], (9, 0), mode="replicate"), 10, 1)[:, 0]
    lo, hi = l.amin(1, True), h.amax(1, True)
    f = lambda v: ((v - lo) / (hi - lo + 1e-6) * 35).round()
    r = torch.arange(36.)[None, :, None]
    dot = lambda v: (r == f(v)[:, None]).float()
    a = torch.stack([dot(o), ((r >= f(l)[:, None]) & (r <= f(h)[:, None])).float(), torch.maximum(dot(lc), .5 * dot(ma))], 3).flatten(2)
    v = x[:, :, 5]
    v = ((v - v.amin(1, True)) / (v.amax(1, True) - v.amin(1, True) + 1e-6) * 11).round()
    b = (torch.arange(12.)[None, :, None] <= v[:, None]).float().repeat_interleave(3, 2)
    return torch.cat([b, a], 1)[:, None]


class Patch(nn.Module):
    """닷새씩 묶은 24조각을 보는 작은 트랜스포머. 가려진 조각 맞히기로 미리 배울 수 있음"""
    def __init__(s, nf, w=64):
        super().__init__()
        s.n, s.w = LEN // 5, w
        s.em, s.ps = nn.Linear(nf * 5, w), nn.Parameter(torch.randn(1, s.n, w) * .02)
        s.mk = nn.Parameter(torch.zeros(1, 1, w))
        s.en = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 4, 128, .1, "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        s.de, s.out = nn.Linear(w, 6 * 5), nn.Linear(w * 2, W0)

    def body(s, x, mask=None):
        e = s.em(x.reshape(len(x), s.n, -1))
        if mask is not None:
            e = torch.where(mask[:, :, None], s.mk, e)
        return s.en(e + s.ps)

    def forward(s, x):
        h = s.body(x)
        return s.out(torch.cat([h[:, -1], h.mean(1)], 1))

    def guess(s, x):
        m = torch.rand(len(x), s.n) < .35
        t = x[:, :, :6].reshape(len(x), s.n, 5, 6).transpose(2, 3).flatten(2) * SC
        return ((s.de(s.body(x, m)) - t) ** 2)[m].clamp(max=9).mean()


SC = torch.tensor([20., 20., 30., 30., 20., 1.]).repeat_interleave(5)      # 채널마다 크기를 비슷하게
MKT = [cols.index(k) for k in ("mk1", "mk20", "breadth", "hot_mk")]


class Net(nn.Module):
    def __init__(s, ns, no, nf):
        super().__init__()
        if SEQ == "trans":
            s.sq = Patch(nf)
        elif SEQ == "img":
            c = lambda a, b, k: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.GELU(), nn.MaxPool2d(k))
            s.sq = nn.Sequential(c(1, 16, (2, 3)), c(16, 32, 2), c(32, 48, 2), nn.Flatten(), nn.Dropout(.3), nn.Linear(48 * 6 * 10, W0), nn.GELU())
        elif SEQ:
            st = 2 if LEN > 60 else 1
            s.cv = nn.Sequential(nn.Conv1d(nf, 32, 5, padding=2, stride=st), nn.GELU(), nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.GELU())
            s.gru = nn.GRU(32, 48, batch_first=True)
        s.st = nn.Sequential(nn.Linear(ns, 128), nn.GELU(), nn.Dropout(.15), nn.Linear(128, 64), nn.GELU())
        w = 64 + (48 if SEQ else 0)
        if CROSS == "graph":
            s.nb, s.l2 = nn.Sequential(nn.Linear(w * 3, w), nn.GELU(), nn.Dropout(.1)), nn.LayerNorm(w)
        elif CROSS:
            s.ln, s.at, s.l2 = nn.LayerNorm(w), nn.MultiheadAttention(w, 4, batch_first=True), nn.LayerNorm(w)
        s.no = no
        s.k = 4 if CFG == "regime" else 1
        s.hd = nn.Sequential(nn.Linear(w, 96), nn.GELU(), nn.Dropout(.15), nn.Linear(96, no * s.k))
        if s.k > 1:
            s.gt = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, s.k))

    def forward(s, x, z):
        h = s.st(z)
        if SEQ in ("trans", "img"):
            h = torch.cat([s.sq(picture(x) if SEQ == "img" else x), h], 1)
        elif SEQ:
            _, g = s.gru(s.cv(x.transpose(1, 2)).transpose(1, 2))
            h = torch.cat([g[-1], h], 1)
        if CROSS == "graph":                  # 지난 60일 시장을 뺀 움직임이 가장 비슷한 10종목(그날까지의 자료만)
            r = x[:, :, 8] - x[:, :, 8].mean(1, True)
            r = r / (r.norm(dim=1, keepdim=True) + 1e-6)
            k = min(10, len(r) - 1)
            if k > 0:
                q = (r @ r.T).fill_diagonal_(-9).topk(k, 1).indices
                n = h[q]
                h = s.l2(h + s.nb(torch.cat([h, n.mean(1), n.amax(1)], 1)))
        elif CROSS:
            q = s.ln(h)[None]
            h = s.l2(h + s.at(q, q, q, need_weights=False)[0][0])
        o = s.hd(h)
        if s.k > 1:
            o = (o.view(len(o), s.k, s.no) * torch.softmax(s.gt(z[:, MKT]), 1)[:, :, None]).sum(1)
        return o


nb, nq = B.shape[1], Q.shape[1]
net = Net(M.shape[1], nb + nq, S.shape[2])
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-4)
import os
EP, PER, BS = int(os.environ.get('EP') or (6 if CFG == 'img' else 7)), int(os.environ.get('PER') or (250_000 if CFG == 'img' else 600_000)), 1024      # 그림은 느려서 덜 봄
tri, vai, tei = np.flatnonzero(tr), np.flatnonzero(va), np.flatnonzero(te)
bce, hub = nn.BCEWithLogitsLoss(), nn.SmoothL1Loss(beta=.3)
days = np.unique(ii[tri])
by = {int(k): v for k, v in zip(*(lambda o: (np.unique(ii[tri][o]), np.split(tri[o], np.flatnonzero(np.diff(ii[tri][o])) + 1)))(np.argsort(ii[tri], kind="stable")))}
steps = EP * (PER // BS)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps + 10)


def predict(idx):
    net.eval()
    out = np.empty((len(idx), nb + nq), np.float32)
    with torch.no_grad():
        if CROSS:
            _, inv = np.unique(ii[idx], return_inverse=True)
            groups = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
        else:
            groups = [np.arange(a, min(a + 4096, len(idx))) for a in range(0, len(idx), 4096)]
        for g in groups:
            o = net(*batch(idx[g]))
            out[g] = torch.cat([torch.sigmoid(o[:, :nb]), o[:, nb:]], 1).numpy()
    net.train()
    return out


def loss_q(o, y):
    if GOAL == "trade":                       # 평균을 배워야 하므로 첫 칸은 제곱 오차
        return .5 * ((o[:, 0] - y[:, 0]) ** 2).mean() + hub(o[:, 1], y[:, 1])
    if GOAL != "dist":
        return hub(o, y)
    e = y - o
    return torch.maximum(TAU * e, (TAU - 1) * e).mean() * 2


def score(P):
    """검증 점수: 날마다 예상과 실제의 순위가 얼마나 맞는지(순위 상관의 날짜 평균)"""
    import pandas as pd
    real = {"night": T["on"], "swing": T["swo"], "crash": T["dn5"], "surge": T["up10"], "trade": EX if GOAL == "trade" else None}.get(GOAL, T["r10o"])[vai]
    pred = P[:, nb] if GOAL not in ("peer", "all", "dist") else P[:, nb + (2 if GOAL == "dist" else 1)]
    if GOAL == "multi":
        pred = P[:, nb + 1]
    f = pd.DataFrame(dict(d=ii[vai], p=pred, r=real))
    f["p"], f["r"] = f.groupby("d").p.rank(pct=True), f.groupby("d").r.rank(pct=True)
    return float(f.groupby("d").apply(lambda x: x.p.corr(x.r), include_groups=False).mean())


best, keep, t0 = -9, None, time.time()
if CFG == "pre":                              # 정답 없이 먼저: 그 시점까지의 모든 줄에서 가려진 닷새 조각 맞히기
    pool = np.flatnonzero((ii >= LEN) & (ii <= last))
    o0 = torch.optim.AdamW(net.sq.parameters(), lr=1e-3, weight_decay=1e-4)
    n0 = 4 * (PER // BS)
    s0 = torch.optim.lr_scheduler.OneCycleLR(o0, max_lr=2e-3, total_steps=n0 + 5)
    tot = 0
    for q in range(n0):
        g0 = net.sq.guess(batch(np.random.choice(pool, BS))[0])
        o0.zero_grad()
        g0.backward()
        nn.utils.clip_grad_norm_(net.sq.parameters(), 1.)
        o0.step()
        s0.step()
        tot += g0.item()
        if q % 500 == 499:
            print(f"사전학습 {q + 1}/{n0} 오차 {tot / 500:.4f} ({int(time.time() - t0)}초)", flush=True)
            tot = 0
PW = None
if CFG == "recent":                           # 1년 반마다 무게가 절반
    PW = .5 ** ((last - ii[tri]) / 370.)
    PW = PW / PW.sum()
for ep in range(EP):
    perm = None if CROSS else np.random.choice(tri, PER, replace=len(tri) < PER or PW is not None, p=PW)
    tot = 0
    for q in range(PER // BS):
        if CROSS:
            k = by[int(np.random.choice(days))]
            k = k if len(k) <= BS else np.random.choice(k, BS, replace=False)
        else:
            k = perm[q * BS:(q + 1) * BS]
        o = net(*batch(k))
        loss = bce(o[:, :nb], torch.from_numpy(B[k])) + loss_q(o[:, nb:], torch.from_numpy(Q[k].astype(np.float32)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sch.step()
        tot += loss.item()
    sc = score(predict(vai))
    print(f"ep{ep} 손실 {tot / (PER // BS):.4f} 검증 순위상관 {sc:.4f} ({int(time.time() - t0)}초)", flush=True)
    if sc > best:
        best, keep = sc, {k: v.clone() for k, v in net.state_dict().items()}
net.load_state_dict(keep)
np.savez_compressed(f"p_{CFG}_{YR}_{SEED}.npz", idx=tei.astype(np.int32), P=predict(tei).astype(np.float16), best=best)
print("저장", best, flush=True)
