"""Pull official FINRA Consolidated Short Interest (2017-12 -> 2026-12, zero key)
and Ken French Daily Factor files (FF5 + Momentum + Short-Term Reversal).
"""
from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from .config import (
        FINRA_SI_PATH,
        IBKR_DAILY_PATH,
        KEN_FRENCH_PATH,
        PROCESSED_DIR,
        normalize_ticker,
        to_finra_symbol,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.config import (
        FINRA_SI_PATH,
        IBKR_DAILY_PATH,
        KEN_FRENCH_PATH,
        PROCESSED_DIR,
        normalize_ticker,
        to_finra_symbol,
    )

FINRA_URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
KF_URLS = {
    "ff5": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip",
    "st_rev": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_ST_Reversal_Factor_daily_CSV.zip",
}


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("https://", adapter)
    return s


def _fetch_finra_symbol(session: requests.Session, canon_sym: str) -> pd.DataFrame | None:
    """Query FINRA consolidatedShortInterest for one stock (handling dot/dash ticker variants)."""
    candidates = [to_finra_symbol(canon_sym)]
    if "-" in canon_sym:
        candidates.append(canon_sym.replace("-", ""))  # e.g., BRKB / BFB
        candidates.append(canon_sym)

    for qsym in candidates:
        try:
            r = session.post(
                FINRA_URL,
                json={
                    "limit": 500,
                    "compareFilters": [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": qsym}],
                },
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                timeout=20,
            )
        except requests.RequestException:
            continue
        if r.status_code == 200 and r.text.strip():
            data = r.json()
            if data:
                df = pd.DataFrame(data)
                df["symbol"] = canon_sym
                return df
    return None


def fetch_all_finra_si(max_workers: int = 8) -> pd.DataFrame:
    ib = pd.read_parquet(IBKR_DAILY_PATH, columns=["symbol"])
    symbols = sorted({normalize_ticker(s) for s in ib["symbol"].unique()})
    print(f"Pulling official FINRA Consolidated Short Interest for {len(symbols)} symbols (workers={max_workers}) ...")

    session = _make_session()
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_finra_symbol, session, s): s for s in symbols}
        for i, fut in enumerate(as_completed(futs), 1):
            sym = futs[fut]
            df = fut.result()
            if df is not None and not df.empty:
                frames.append(df)
            else:
                missing.append(sym)
            if i % 100 == 0 or i == len(symbols):
                print(f"  progress: {i}/{len(symbols)} | fetched={len(frames)} | missing={len(missing)}")

    if not frames:
        raise RuntimeError("No FINRA short interest data fetched!")

    full = pd.concat(frames, ignore_index=True)
    keep = [
        "symbol", "symbolCode", "settlementDate", "currentShortPositionQuantity",
        "previousShortPositionQuantity", "averageDailyVolumeQuantity",
        "daysToCoverQuantity", "changePreviousNumber", "changePercent",
        "stockSplitFlag", "revisionFlag", "marketClassCode",
    ]
    full = full[[c for c in keep if c in full.columns]].copy()
    full["settlementDate"] = pd.to_datetime(full["settlementDate"]).dt.normalize()
    for col in ("currentShortPositionQuantity", "previousShortPositionQuantity",
                "averageDailyVolumeQuantity", "daysToCoverQuantity",
                "changePreviousNumber", "changePercent"):
        if col in full.columns:
            full[col] = pd.to_numeric(full[col], errors="coerce")
    full = full.drop_duplicates(subset=["symbol", "settlementDate"], keep="last")
    full = full.sort_values(["symbol", "settlementDate"]).reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    full.to_parquet(FINRA_SI_PATH, index=False)
    print(
        f"  [SAVED] {FINRA_SI_PATH.name}: {len(full):,} rows | {full['symbol'].nunique()} symbols | "
        f"{full['settlementDate'].min().date()} -> {full['settlementDate'].max().date()}"
    )
    if missing:
        print(f"  Missing ({len(missing)}): {missing[:15]}")
    return full


def _parse_kf_daily_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        fname = zf.namelist()[0]
        lines = zf.read(fname).decode("utf-8", errors="ignore").splitlines()

    header_idx = None
    data_lines = []
    for i, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and len(parts[0]) == 8:
            if header_idx is None:
                header_idx = i - 1
            data_lines.append(line)
        elif header_idx is not None and data_lines and not (parts and parts[0].isdigit() and len(parts[0]) == 8):
            break

    header = [h.strip() for h in lines[header_idx].split(",")]
    header[0] = "date"
    csv_text = ",".join(header) + "\n" + "\n".join(data_lines)
    df = pd.read_csv(io.StringIO(csv_text))
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
    return df.set_index("date").sort_index()


def fetch_ken_french_factors() -> pd.DataFrame:
    print("\nDownloading Ken French daily factors (FF5 + MOM + ST_Rev) ...")
    session = _make_session()
    dfs = {}
    for name, url in KF_URLS.items():
        r = session.get(url, timeout=20)
        r.raise_for_status()
        df = _parse_kf_daily_zip(r.content)
        if name == "mom":
            df.columns = ["MOM"]
        elif name == "st_rev":
            df.columns = ["ST_Rev"]
        dfs[name] = df

    merged = dfs["ff5"].join(dfs["mom"], how="outer").join(dfs["st_rev"], how="outer")
    merged = merged[merged.index >= "2017-01-01"].reset_index()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(KEN_FRENCH_PATH, index=False)
    print(
        f"  [SAVED] {KEN_FRENCH_PATH.name}: {len(merged):,} rows | cols={list(merged.columns)} | "
        f"{merged['date'].min().date()} -> {merged['date'].max().date()}"
    )
    return merged


def main() -> None:
    fetch_all_finra_si(max_workers=8)
    fetch_ken_french_factors()


if __name__ == "__main__":
    main()
