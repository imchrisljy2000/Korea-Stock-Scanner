"""미장 연구: 공개 1분봉(허깅페이스 mito0o852/OHLCV-1m, 그 시절 종목 그대로·상장폐지 포함)을 하루 한 줄로 줄입니다.

    python lab/us_min.py <해> <나갈 폴더> [달]
m1b_<해>: 정규장 시가·고가·저가·종가·거래량·거래대금, 장 전·장 뒤 마지막 값과 거래량
m1f_<해>: 장중 모양(시간대별 값, 5분 변동, 오른 때·내린 때 거래량, 체결 쏠림 등)
원본은 남기지 않고, 줄인 표도 잠가서 둡니다.
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import requests

from us_fetch import UA, lock, table

HF = "https://huggingface.co/datasets/mito0o852/OHLCV-1m/resolve/main/data/ohlcv_"
G = ["ticker", "d"]


def day(df: pl.DataFrame, liq: float = 1e6) -> tuple[pl.DataFrame, pl.DataFrame]:
    t = pl.col("timestamp")
    if df.schema["timestamp"].time_zone is None:
        t = t.dt.replace_time_zone("UTC")
    df = (df.with_columns(t=t.dt.convert_time_zone("America/New_York"))
          .with_columns(d=pl.col("t").dt.year().cast(pl.Int32) * 10000 + pl.col("t").dt.month().cast(pl.Int32) * 100 + pl.col("t").dt.day().cast(pl.Int32),
                        m=pl.col("t").dt.hour().cast(pl.Int16) * 60 + pl.col("t").dt.minute().cast(pl.Int16))
          .filter((pl.col("m") >= 240) & (pl.col("m") < 1200) & (pl.col("close") > 0) & (pl.col("volume") > 0) & (pl.col("open") > 0))
          .select("ticker", "d", "m", *(pl.col(c).cast(pl.Float32) for c in ("open", "high", "low", "close")), pl.col("volume").cast(pl.Float64)))
    a = df.filter(pl.col("m").is_between(570, 960)).group_by(G).agg(x=(pl.col("close") * pl.col("volume")).sum())
    keep = a.group_by("ticker").agg(pl.col("x").median(), n=pl.len()).filter((pl.col("x") >= liq))["ticker"]
    df = df.filter(pl.col("ticker").is_in(keep.implode())).sort("ticker", "d", "m")
    R = df.filter((pl.col("m") >= 570) & (pl.col("m") < 960)).with_columns(dv=pl.col("close") * pl.col("volume"), pc=pl.col("close").shift(1).over(G))
    c, o, v, m, dv = (pl.col(k) for k in ("close", "open", "volume", "m", "dv"))
    at = lambda k: c.filter(m < k).last()
    sg, s2 = (c - o).sign(), (c - pl.col("pc")).sign().fill_null(0)
    base = R.group_by(G, maintain_order=True).agg(
        o=o.first(), h=pl.col("high").max(), l=pl.col("low").min(), c=c.last(), v=v.sum(), dv=dv.sum(), n=pl.len(), m0=m.first(), m1=m.last(),
        p10=at(600), p11=at(660), p12=at(720), p14=at(840), p15=at(900), p1530=at(930), p1550=at(950),
        v30f=v.filter(m < 600).sum() / v.sum(), v30l=v.filter(m >= 930).sum() / v.sum(), v10l=v.filter(m >= 950).sum() / v.sum(),
        sv1=(sg * dv).sum() / dv.sum(), sv2=(s2 * dv).sum() / dv.sum(), sv1l=(sg * dv).filter(m >= 900).sum() / dv.sum(), spr=((pl.col("high") - pl.col("low")) / c).mean(),
        upm=(s2 > 0).mean(), zero=(s2 == 0).mean(), hhi=(dv * dv).sum() / dv.sum() ** 2, topv=dv.max() / dv.sum(),
        thi=m.get(pl.col("high").arg_max()), tlo=m.get(pl.col("low").arg_min()), twap=c.mean() / c.last() - 1, vwap=dv.sum() / v.sum() / c.last() - 1)
    b5 = (R.with_columns(b=(m - 570) // 5).group_by([*G, "b"], maintain_order=True).agg(c=c.last(), o=o.first())
          .with_columns(r=(c5 := pl.col("c")).log() - pl.when(c5.shift(1).over(G).is_null()).then(pl.col("o")).otherwise(c5.shift(1).over(G)).log())
          .with_columns(r1=pl.col("r").shift(1).over(G)))
    r, r1 = pl.col("r"), pl.col("r1")
    q = b5.group_by(G, maintain_order=True).agg(rv=(r * r).sum(), rvu=(r * r).filter(r > 0).sum(), r3=(r ** 3).sum(), r4=(r ** 4).sum(), bp=(r.abs() * r1.abs()).sum(), ac=(r * r1).sum(), rmax=r.max(), rmin=r.min())
    x16 = df.filter(m == 960).group_by(G).agg(a=o.first(), b=c.last(), v16=v.sum())
    pre = df.filter(m < 570).group_by(G, maintain_order=True).agg(prel=c.last(), prev=v.sum())
    post = df.filter(m > 960).group_by(G, maintain_order=True).agg(postl=c.last(), postv=v.sum())
    z = base.join(q, on=G, how="left").join(x16, on=G, how="left").join(pre, on=G, how="left").join(post, on=G, how="left")
    f32 = lambda ks: [pl.col(k).cast(pl.Float32) for k in ks]
    B = z.select(*G, *f32("o h l c a b v16 v dv prel prev postl postv".split()), pl.col("n").cast(pl.Int16), pl.col("m0").cast(pl.Int16), pl.col("m1").cast(pl.Int16))
    rel = lambda k: (pl.col(k) / pl.col("c") - 1).alias(k)
    F = z.select(*G, *[rel(k) for k in ("p10", "p11", "p12", "p14", "p15", "p1530", "p1550")], *[pl.col(k) for k in "v30f v30l v10l sv1 sv2 sv1l spr upm zero hhi topv twap vwap rv rvu r3 r4 bp ac rmax rmin".split()], pl.col("thi").cast(pl.Float32), pl.col("tlo").cast(pl.Float32))
    # 자릿수를 줄여 담음(유효숫자 4자리)
    F = F.with_columns([pl.col(k).cast(pl.Float32).round_sig_figs(4) for k in F.columns[2:]])
    return B, F


def main(y: int, out: Path, months) -> None:
    Bs, Fs, t0 = [], [], time.time()
    for mo in months:
        f = Path(f"/tmp/m{y}{mo:02d}.parquet")
        for k in range(5):
            try:
                with requests.get(f"{HF}{y}-{mo:02d}.parquet", headers=UA, timeout=300, stream=True) as r:
                    if r.status_code == 404:
                        break
                    r.raise_for_status()
                    with open(f, "wb") as o:
                        for c in r.iter_content(1 << 22):
                            o.write(c)
                break
            except requests.RequestException as e:
                print(mo, repr(e)[:150], flush=True)
                time.sleep(10 * (k + 1))
        if not f.exists():
            print(mo, "없음", flush=True)
            continue
        B, F = day(pl.read_parquet(f, columns=["timestamp", "open", "high", "low", "close", "volume", "ticker"]))
        f.unlink()
        Bs.append(B)
        Fs.append(F)
        print(y, mo, len(B), B["ticker"].n_unique(), f"{time.time() - t0:.0f}초", flush=True)
    for nm, L in (("m1b", Bs), ("m1f", Fs))[:2 if y >= 2008 else 1]:          # 장중 모양은 2008년부터만 담음(크기)
        d = pl.concat(L).to_pandas()
        d["ticker"] = d.ticker.astype("category")
        lock(out, f"{nm}_{y}", table(d))


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    main(int(sys.argv[1]), o, [int(sys.argv[3])] if len(sys.argv) > 3 else range(1, 13))
