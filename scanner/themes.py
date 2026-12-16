"""테마 목록: 한국투자증권이 공개하는 테마 코드 파일(앱키 필요 없음). 일주일에 한 번 새로 받습니다."""
from __future__ import annotations

import io
import time
import zipfile

import pandas as pd
import requests

from .data import CACHE

URL = "https://new.real.download.dws.co.kr/common/master/theme_code.mst.zip"


def parse(raw: bytes) -> pd.DataFrame:
    """한 줄 = 테마코드 3자리 + 테마 이름 + 종목코드(끝 10자리)."""
    rows = []
    for line in raw.decode("cp949", errors="replace").splitlines():
        line = line.rstrip("\r\n")
        if len(line) > 13:
            rows.append((line[:3].strip(), line[3:-10].strip(), line[-10:].strip()))
    t = pd.DataFrame(rows, columns=["id", "theme", "code"])
    return t[t.theme.ne("") & t.code.str.fullmatch(r"[0-9A-Z]{6}")].drop_duplicates(["id", "code"])


def load(log=print) -> pd.DataFrame:
    """종목별 테마 표. 받지 못하면 전에 받아 둔 것, 그것도 없으면 빈 표."""
    path = CACHE / "theme.csv"
    if not path.exists() or time.time() - path.stat().st_mtime > 7 * 86400:
        try:
            r = requests.get(URL, timeout=30)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                name = z.namelist()[0]
                if z.getinfo(name).file_size > 20_000_000:
                    raise ValueError("파일이 너무 큽니다")
                t = parse(z.read(name))
            if len(t) < 500:
                raise ValueError(f"{len(t)}줄뿐입니다")
            path.parent.mkdir(exist_ok=True)
            t.to_csv(path, index=False)
            log(f"테마 {t.id.nunique()}개, 종목 {t.code.nunique():,}개")
        except (requests.RequestException, zipfile.BadZipFile, ValueError, IndexError) as e:
            log(f"테마 목록을 받지 못했습니다({type(e).__name__}).")
    return pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["id", "theme", "code"])


def grouped(codes, log=print) -> list:
    """[[이름, [종목코드...]]]. 앱에 있는 종목이 3개 이상인 테마만."""
    t = load(log)
    t = t[t.code.isin(set(codes)) & ~t.theme.str.contains("신규 상장주")]
    return [[g.theme.iloc[0], list(g.code)] for _, g in t.groupby("id", sort=False) if len(g) >= 3]
