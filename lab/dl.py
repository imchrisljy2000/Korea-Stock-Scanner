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


hurt = {"night": 1, "swing": 7, "crash": 6}.get(GOAL, 11)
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
use = ok & np.isfinite(Q).all(1) & (ii >= LEN)
last = np.searchsorted(dn, f"{YR}0101") - 1
gap = 22 if GOAL in ("multi", "peer", "surge") else 8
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


class Net(nn.Module):
    def __init__(s, ns, no, nf):
        super().__init__()
        if SEQ:
            st = 2 if LEN > 60 else 1
            s.cv = nn.Sequential(nn.Conv1d(nf, 32, 5, padding=2, stride=st), nn.GELU(), nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.GELU())
            s.gru = nn.GRU(32, 48, batch_first=True)
        s.st = nn.Sequential(nn.Linear(ns, 128), nn.GELU(), nn.Dropout(.15), nn.Linear(128, 64), nn.GELU())
        w = 64 + (48 if SEQ else 0)
        if CROSS:
            s.ln, s.at, s.l2 = nn.LayerNorm(w), nn.MultiheadAttention(w, 4, batch_first=True), nn.LayerNorm(w)
        s.hd = nn.Sequential(nn.Linear(w, 96), nn.GELU(), nn.Dropout(.15), nn.Linear(96, no))

    def forward(s, x, z):
        h = s.st(z)
        if SEQ:
            _, g = s.gru(s.cv(x.transpose(1, 2)).transpose(1, 2))
            h = torch.cat([g[-1], h], 1)
        if CROSS:
            q = s.ln(h)[None]
            h = s.l2(h + s.at(q, q, q, need_weights=False)[0][0])
        return s.hd(h)


nb, nq = B.shape[1], Q.shape[1]
net = Net(M.shape[1], nb + nq, S.shape[2])
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-4)
import os
EP, PER, BS = int(os.environ.get('EP', 7)), int(os.environ.get('PER', 600_000)), 1024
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


def score(P):
    """검증 점수: 날마다 예상과 실제의 순위가 얼마나 맞는지(순위 상관의 날짜 평균)"""
    import pandas as pd
    real = {"night": T["on"], "swing": T["swo"], "crash": T["dn5"], "surge": T["up10"]}.get(GOAL, T["r10o"])[vai]
    pred = P[:, nb] if GOAL != "peer" else P[:, nb + 1]
    if GOAL == "multi":
        pred = P[:, nb + 1]
    f = pd.DataFrame(dict(d=ii[vai], p=pred, r=real))
    f["p"], f["r"] = f.groupby("d").p.rank(pct=True), f.groupby("d").r.rank(pct=True)
    return float(f.groupby("d").apply(lambda x: x.p.corr(x.r), include_groups=False).mean())


best, keep, t0 = -9, None, time.time()
for ep in range(EP):
    perm = None if CROSS else np.random.choice(tri, PER, replace=len(tri) < PER)
    tot = 0
    for q in range(PER // BS):
        if CROSS:
            k = by[int(np.random.choice(days))]
            k = k if len(k) <= BS else np.random.choice(k, BS, replace=False)
        else:
            k = perm[q * BS:(q + 1) * BS]
        o = net(*batch(k))
        loss = bce(o[:, :nb], torch.from_numpy(B[k])) + hub(o[:, nb:], torch.from_numpy(Q[k].astype(np.float32)))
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
