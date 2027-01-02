"""공개된 차트 AI(Kronos, MIT)를 우리 종목에 그대로 대 봄. 배운 기간(2024년 6월) 뒤의 날만. 결과는 날짜별 예상 수익 표
쓰는 법: python lab/kronos_run.py 몇번째 모두몇개 [모델]"""
import gc, sys
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/FinanceData/marcap/master/data/marcap-{}.parquet"
OFF = "https://raw.githubusercontent.com/Horororong/quant-marcap-runner/main/data/krx_equities/yearly/marcap-{}.parquet"
BACK, AHEAD, EVERY, TOP = 120, 5, 5, 500


def prices():
    rows = []
    for y in (2023, 2024, 2025, 2026):
        x = pd.read_parquet((URL if y < 2025 else OFF).format(y), columns=["Date", "Code", "Name", "Market", "Changes", "Open", "High", "Low", "Close", "Volume", "Amount"])
        x["Date"], x["Code"] = x.Date.astype(str).str[:10], x.Code.astype(str).str.zfill(6)
        x = x[x.Code.str.match(r"^\d{5}0$") & ~x.Name.astype(str).str.contains("스팩") & x.Market.astype(str).str.contains("KOSPI|KOSDAQ") & (x.Date >= "2023-11-01")].drop(columns=["Name", "Market"])
        for c in x.columns[2:]:
            x[c] = pd.to_numeric(x[c], errors="coerce").astype("float64")
        rows.append(x.drop_duplicates(["Code", "Date"])); gc.collect()
    d = pd.concat(rows); days, codes = np.array(sorted(d.Date.unique())), np.array(sorted(d.Code.unique()))
    i, j = np.searchsorted(days, d.Date.values), np.searchsorted(codes, d.Code.values); M = {}
    for c in ("Changes", "Open", "High", "Low", "Close", "Volume", "Amount"):
        M[c] = np.full((len(days), len(codes)), np.nan); M[c][i, j] = d[c].values
    r = M["Close"] / (M["Close"] - M["Changes"]); r[~np.isfinite(r)] = 1.
    adj = np.exp(np.cumsum(np.log(np.clip(r, .5, 2.)), 0)); k = adj / M["Close"]          # 그날 값을 이어 붙인 값으로 바꾸는 배수
    bad = ~(M["Volume"] > 0)
    for c in ("Open", "High", "Low"):
        v = np.where(M[c] > 0, M[c], M["Close"]); M[c] = v * k
    M["Volume"] = M["Volume"] / k / np.nanmedian(1 / k, 0); M["raw"] = M["Close"]; M["Close"] = adj
    return days, codes, M, bad


def main(n, of, name):
    import torch
    sys.path.insert(0, "kr")
    from model import Kronos, KronosPredictor, KronosTokenizer
    torch.set_num_threads(4); torch.manual_seed(7)
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base"); net = Kronos.from_pretrained(f"NeoQuasar/{name}"); tok.eval(); net.eval()
    P = KronosPredictor(net, tok, device="cpu", max_context=512)
    days, codes, M, bad = prices(); am = pd.DataFrame(M["Amount"]).rolling(20, min_periods=15).mean().values
    at = [t for t in range(np.searchsorted(days, "2024-07-01"), len(days) - 6, EVERY)][n::of]; print(len(days), days[-1], "날", len(at), flush=True); out = []
    for q, t in enumerate(at):
        ok = np.isfinite(M["Close"][t - BACK + 1:t + 1]).all(0) & (bad[t - BACK + 1:t + 1].sum(0) <= 3) & (am[t] >= 1e9) & (M["raw"][t] >= 1000)
        js = np.flatnonzero(ok); js = js[np.argsort(-am[t, js])][:TOP]; xt = pd.Series(pd.to_datetime(days[t - BACK + 1:t + 1])); yt = pd.Series(pd.bdate_range(days[t], periods=AHEAD + 1)[1:])
        for s in range(0, len(js), 50):
            g = js[s:s + 50]; L = [pd.DataFrame({c.lower(): np.nan_to_num(M[c][t - BACK + 1:t + 1, j]) for c in ("Open", "High", "Low", "Close", "Volume", "Amount")}) for j in g]
            R = P.predict_batch(L, [xt] * len(g), [yt] * len(g), AHEAD, T=.6, top_p=.9, sample_count=5, verbose=False)
            for j, z in zip(g, R):
                b = M["Close"][t, j]; out.append((days[t], codes[j], *np.round(z.close.values / b - 1, 5), round(z.high.max() / b - 1, 5), round(z.low.min() / b - 1, 5)))
        print(q + 1, "/", len(at), days[t], len(js), flush=True)
    Path("out").mkdir(exist_ok=True); pd.DataFrame(out, columns=["d", "c", "p1", "p2", "p3", "p4", "p5", "h", "l"]).to_csv(f"out/{name}-{n}.csv.gz", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "Kronos-small")
