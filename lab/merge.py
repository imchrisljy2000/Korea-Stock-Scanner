"""나눠 돌린 예측을 모아 날마다의 순위(0~254, 255=없음)로 줄이고, 기본 성적표를 찍습니다(연구용)."""
import glob
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
Z = np.load(glob.glob("**/rows.npz", recursive=True)[0], allow_pickle=True)
ii, jj, dn, codes, ok, cols = Z["ii"].astype(int), Z["jj"].astype(int), Z["dn"], Z["codes"], Z["ok"], [str(c) for c in Z["cols"]]
T = {k[2:]: Z[k].astype(np.float32) for k in Z.files if k.startswith("t_")}
lam = Z["M"][:, cols.index("lam")].astype(np.float32)
NAMES = {"base": ["p10", "p15", "pup", "r5", "r10"], "peer": ["p20", "pdn", "k5", "k10", "k20"], "night": ["pwin", "pbad", "r", "k"],
         "swing": ["pwin", "pbad", "r", "k"], "crash": ["p10", "p15", "k"], "surge": ["p20", "p25", "pdn", "k"]}
NAMES.update(peer120=NAMES["peer"], tab=NAMES["peer"], cross=NAMES["peer"], crossnight=NAMES["night"], **{k: NAMES["peer"] for k in ("trans", "pre", "img", "graph", "regime", "recent")})
NAMES.update(tr=["pwin", "pbad", "ex", "k"], trx=["pwin", "pbad", "ex", "k"])
NAMES.update(all=["p20", "pdn", "pcrash", "pswing", "pnight", "k5", "k10", "k20", "kfp", "knight", "kswing"], dist=["p20", "pdn", "q10", "q25", "q50", "q75", "q90"])
F = {}
for f in glob.glob("**/p_*.npz", recursive=True):
    m = re.search(r"p_([a-z0-9]+)_(\d+)_(\d+)\.npz$", f)
    F.setdefault(m[1], {}).setdefault(int(m[2]), []).append(f)
U = lam >= np.log10(3e9)
Y = np.array([int(x[:4]) for x in dn])[ii]
i0 = int(np.searchsorted(dn, "20200101"))
out = {"dn": dn[i0:], "codes": codes}
COST = .0025


def show(x, col, cost):
    v = T[col][x] - cost
    v = np.sort(v[np.isfinite(v)])
    return f"평균{v.mean()*100:6.2f} 상위2%뺀{v[:int(len(v)*.98)].mean()*100:6.2f} 중앙{np.median(v)*100:6.2f} 승{(v > 0).mean()*100:3.0f}" if len(v) else "-"


for c, ys in sorted(F.items()):
    P = np.full((len(ii), len(NAMES[c])), np.nan, np.float32)
    for y, fs in ys.items():
        q = [np.load(f) for f in fs]
        P[q[0]["idx"]] = np.mean([z["P"].astype(np.float32) for z in q], 0)
    have = np.isfinite(P[:, 0]) & U
    print(f"\n##### {c} 해 {sorted(ys)} 시드 {max(map(len, ys.values()))}", flush=True)
    for a, nm in enumerate(NAMES[c]):
        k = np.flatnonzero(have)
        d = pd.DataFrame(dict(x=k, d=ii[k], s=P[k, a]))
        d["r"] = d.groupby("d").s.rank(pct=True)
        g = np.full((len(dn) - i0, len(codes)), 255, np.uint8)
        g[ii[k] - i0, jj[k]] = np.round(d.r.values * 254).astype(np.uint8)
        out[f"{c}_{nm}"] = g
        neg = nm in ("pbad", "pdn", "pcrash") or c == "crash" and nm != "k"
        d = d.sort_values(["d", "s"], ascending=[True, neg])
        for per, lo, hi in (("21~23", 2021, 2024), ("24~26", 2024, 2027)):
            top = d.groupby("d").head(2).x.values
            top = top[(Y[top] >= lo) & (Y[top] < hi) & ok[top]]
            tgt = [("on", .0025), ("swo", .0025), ("r10o", .0043), ("fp20_10", .0043)]
            print(f"{per} {nm:5s} 하루 {'하위' if neg else '상위'}2 | " + " | ".join(f"{t} {show(top, t, k_)}" for t, k_ in tgt), flush=True)
np.savez_compressed("lab_out.npz", **out)
