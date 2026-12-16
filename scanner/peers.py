"""같은 무리(테마) 강도: 최근 120거래일 동안 실제로 함께 움직인 8종목의 오늘 움직임.

테마 이름표는 과거 기록이 없어 검증에 쓸 수 없습니다. 대신 그날까지의 시세만으로 무리를 찾으므로 과거에도 똑같이 계산됩니다.
"""
from __future__ import annotations

import numpy as np

W, K = 120, 8
NAMES = ["p_ret1", "p_ret5", "p_ret20", "p_up2", "p_corr", "p_amt", "p_lead1", "p_lead5", "p_lead20", "p_rank5", "p_rank20"]


def day(close: np.ndarray, amt_r20: np.ndarray, d: int, cols: np.ndarray):
    """close: 날짜×종목(빈 날은 앞 값으로 채움), cols: 그날 대상 종목의 열 번호. 반환: (특징 종목×11, 무리 종목 열 번호 종목×8)"""
    c = close[d - W:d + 1][:, cols].astype("float64")
    r = np.clip(c[1:] / c[:-1] - 1, -.3, .3)                 # 마지막 줄이 오늘
    past = r[:-1] - np.nanmedian(r[:-1], axis=1, keepdims=True)
    past = np.nan_to_num(past - np.nanmean(past, axis=0))
    z = past / (np.sqrt((past ** 2).sum(0)) + 1e-9)
    cor = z.T @ z
    np.fill_diagonal(cor, -1)
    top = np.argpartition(-cor, K, axis=1)[:, :K]
    r1, r5, r20 = r[-1], c[-1] / c[-6] - 1, c[-1] / c[-21] - 1
    m1, m5, m20 = np.nanmedian(r1), np.nanmedian(r5), np.nanmedian(r20)
    mean = lambda v: np.nanmean(v[top], axis=1)
    p1, p5, p20 = mean(r1) - m1, mean(r5) - m5, mean(r20) - m20
    rank = lambda v: np.argsort(np.argsort(v)) / max(len(v) - 1, 1)
    f = np.column_stack([p1, p5, p20, mean((r1 > .02).astype(float)), np.take_along_axis(cor, top, 1).mean(1), mean(np.clip(np.nan_to_num(amt_r20[cols], nan=1.), 0, 10)),
                         r1 - m1 - p1, r5 - m5 - p5, r20 - m20 - p20, rank(p5), rank(p20)])
    return f.astype("float32"), cols[top]
