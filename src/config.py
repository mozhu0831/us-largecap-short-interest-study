"""Central configuration for U.S. Large-Cap Fortnightly Short-Interest Study."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SI_DATA_ROOT", str(PROJECT_ROOT / "data")))
RAW_DIR = Path(os.environ.get("SI_RAW_DIR", str(DATA_DIR / "raw")))
PROCESSED_DIR = Path(os.environ.get("SI_PROCESSED_DIR", str(DATA_DIR / "processed")))
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Input dataset paths (raw market data is excluded from version control; see README.md)
IBKR_DAILY_PATH = RAW_DIR / "ibkr_daily.parquet"
IBKR_HV_PATH = RAW_DIR / "ibkr_hv.parquet"
CONSTITUENTS_PATH = RAW_DIR / "constituents.csv"
YF_SPLIT_CLOSE_PATH = RAW_DIR / "yf_split_close.parquet"
AV_SPLITS_PATH = RAW_DIR / "av_splits.parquet"
AV_SHARES_PATH = RAW_DIR / "av_shares.parquet"
FRED_RATES_PATH = RAW_DIR / "fred_rates.csv"

FINRA_SI_PATH = PROCESSED_DIR / "finra_short_interest.parquet"
KEN_FRENCH_PATH = PROCESSED_DIR / "ken_french_factors.parquet"
EXPERIMENT_LOG_CSV = RESULTS_DIR / "experiment_log.csv"

# Pre-registered sample split (4-year In-Sample Tune + 5-year Out-of-Sample Holdout)
MIN_DATA_DATE = "2017-01-01"
TUNE_START = "2018-01-01"
TUNE_END = "2021-12-31"
HOLDOUT_START = "2022-01-01"
HOLDOUT_END = "2026-12-08"

# FINRA Rule 4560: published ~4:40 PM ET on the 7th NYSE trading day after settlementDate
FINRA_PUB_OFFSET_TDAYS = 7


def normalize_ticker(sym: str) -> str:
    """Canonical dash-normalized equity symbol (e.g., `BRK B` / `BRK.B` -> `BRK-B`)."""
    s = str(sym).strip().upper()
    s = s.replace(" ", "-").replace(".", "-")
    return s


def to_finra_symbol(canon_sym: str) -> str:
    """Convert canonical ticker (`BRK-B`) to FINRA symbolCode (`BRK.B`)."""
    return canon_sym.replace("-", ".")
