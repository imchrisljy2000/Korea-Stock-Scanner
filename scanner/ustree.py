"""미국 종목 점수용 나무 모델: 배운 나무(LightGBM)를 작은 숫자표로 줄여 두고, 그 표만으로 점수를 냅니다(LightGBM 없이)."""
import numpy as np


def pack(text: str) -> dict:
    """LightGBM 글자 모델 → 숫자표. 신호는 모두 0~255 정수라 나누는 값도 정수로 줄임"""
    F, Q, L, R, V, S, leaf0 = [], [], [], [], [], [], 0
    n = l = 0
    for b in text.split("\nTree=")[1:]:
        d = dict(x.split("=", 1) for x in b.split("\n") if "=" in x)
        v = np.array(d["leaf_value"].split(), np.float64)
        S.append(n if int(d["num_leaves"]) > 1 else -1 - l)
        if int(d["num_leaves"]) > 1:
            f = np.array(d["split_feature"].split(), np.int64)
            a, z = (np.array(d[k].split(), np.int64) for k in ("left_child", "right_child"))
            F.append(f.astype(np.uint8 if f.max() < 256 else np.uint16))
            Q.append(np.floor(np.array(d["threshold"].split(), np.float64)).clip(0, 255).astype(np.uint8))
            L.append(np.where(a >= 0, a + n, a - l))                 # 잎은 음수(-1-번호)
            R.append(np.where(z >= 0, z + n, z - l))
            n += len(f)
        V.append(v)
        l += len(v)
    return dict(f=np.concatenate(F).astype(np.uint8), q=np.concatenate(Q), l=np.concatenate(L).astype(np.int32), r=np.concatenate(R).astype(np.int32), v=np.concatenate(V).astype(np.float32), s=np.array(S, np.int32))


def predict(m: dict, X: np.ndarray) -> np.ndarray:
    """X: 줄×신호(0~255). 나무마다 모든 줄을 한 칸씩 내려보냄"""
    f, q, l, r, v = m["f"], m["q"], m["l"], m["r"], m["v"]
    n, out = len(X), np.zeros(len(X))
    row = np.arange(n)
    for s in m["s"]:
        p = np.full(n, s, np.int64)
        go = p >= 0
        while go.any():
            k = p[go]
            p[go] = np.where(X[row[go], f[k]] <= q[k], l[k], r[k])
            go = p >= 0
        out += v[-1 - p]
    return out
