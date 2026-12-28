"""Point-in-Time data alignment, split-adjustment, FINRA pub calendar, and Dynamic Top-100 mask.

Key invariants:
1. Both FINRA raw shares short and Alpha Vantage raw shares outstanding are converted to
   split-adjusted shares via `cum_future_split(date) = prod(split_factor for effective_date > date)`
   using non-spinoff splits (`is_spin_off_proxy == False`).
2. Alpha Vantage 10^6 unit-flip glitches in `shares_outstanding_basic` are sanitized strictly
   causally (no future leakage).
3. FINRA `publicationDate` = 7th NYSE trading day after `settlementDate` (~4:40 PM ET);
   earliest legal execution = `T_pub + 1` (8th trading day).
4. Dynamic PIT Top-100 mask ranks S&P 500 stocks by lagged 20-day mean market cap
   strictly <= `publicationDate`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FINRA_PUB_OFFSET_TDAYS, normalize_ticker


def compute_cum_future_split_factor(
    dates: pd.DatetimeIndex, splits_df: pd.DataFrame, symbol_col: str = "symbol"
) -> pd.DataFrame:
    """Cumulative split multiplier for splits STRICTLY AFTER `date`."""
    if splits_df is None or splits_df.empty:
        return pd.DataFrame(index=dates, dtype=float)
    sp = splits_df.copy()
    if "is_spin_off_proxy" in sp.columns:
        sp = sp[~sp["is_spin_off_proxy"].fillna(False)].copy()
    sp[symbol_col] = sp[symbol_col].map(normalize_ticker)
    sp["effective_date"] = pd.to_datetime(sp["effective_date"]).dt.normalize()
    sp["split_factor"] = pd.to_numeric(sp["split_factor"], errors="coerce")
    sp = sp.dropna(subset=["effective_date", "split_factor"])
    sp = sp[sp["split_factor"] > 0]

    syms = sorted(sp[symbol_col].unique())
    date_arr = dates.to_numpy()
    out = np.ones((len(dates), len(syms)), dtype=float)

    for j, sym in enumerate(syms):
        sub = sp[sp[symbol_col] == sym]
        for eff_dt, fac in zip(sub["effective_date"].to_numpy(), sub["split_factor"].to_numpy()):
            mask = date_arr < eff_dt
            out[mask, j] *= float(fac)

    return pd.DataFrame(out, index=dates, columns=syms)


def sanitize_and_align_shares(
    shares_df: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    split_mult: pd.DataFrame,
    filing_lag_days: int = 45,
) -> pd.DataFrame:
    """Return PIT-safe, unit-sanitized, split-adjusted daily shares outstanding (date x symbol)."""
    sh = shares_df.copy()
    sh["symbol"] = sh["symbol"].map(normalize_ticker)
    sh["date"] = pd.to_datetime(sh["date"]).dt.normalize()
    sh["raw_sh"] = pd.to_numeric(sh["shares_outstanding_basic"], errors="coerce")
    if "shares_outstanding_diluted" in sh.columns:
        dil = pd.to_numeric(sh["shares_outstanding_diluted"], errors="coerce")
        sh["raw_sh"] = sh["raw_sh"].fillna(dil)
    sh = sh.dropna(subset=["date", "raw_sh"])
    sh = sh[sh["raw_sh"] > 0].sort_values(["symbol", "date"])

    cleaned_rows = []
    for sym, grp in sh.groupby("symbol", sort=False):
        vals = grp["raw_sh"].to_numpy(dtype=float).copy()
        dts = grp["date"].to_numpy()
        prev_valid = None
        for i in range(len(vals)):
            v = vals[i]
            if prev_valid is not None and v > 0:
                ratio = prev_valid / v
                if 1e4 < ratio < 1e8:
                    v = v * 1e6
                elif 1e4 < (v / prev_valid) < 1e8:
                    v = v / 1e6
            elif prev_valid is None and v < 1e5:
                v = v * 1e6
            vals[i] = v
            prev_valid = v

        if sym in split_mult.columns:
            sm_s = split_mult[sym]
            idx_pos = np.searchsorted(sm_s.index.to_numpy(), dts, side="left")
            idx_pos = np.clip(idx_pos, 0, len(sm_s) - 1)
            facs = sm_s.to_numpy()[idx_pos]
        else:
            facs = np.ones(len(dts), dtype=float)
        adj_vals = vals * facs
        avail_dts = pd.to_datetime(dts) + pd.Timedelta(days=filing_lag_days)
        cleaned_rows.append(pd.DataFrame({"avail_date": avail_dts, "symbol": sym, "adj_shares": adj_vals}))

    all_sh = pd.concat(cleaned_rows, ignore_index=True)
    piv = all_sh.pivot_table(index="avail_date", columns="symbol", values="adj_shares", aggfunc="last").sort_index()
    full_idx = trading_dates.union(piv.index).sort_values()
    daily_adj_shares = piv.reindex(full_idx).ffill().reindex(trading_dates)
    return daily_adj_shares


def map_finra_publication_dates(
    settlement_dates: pd.Series | pd.DatetimeIndex,
    trading_dates: pd.DatetimeIndex,
    pub_offset_tdays: int = FINRA_PUB_OFFSET_TDAYS,
) -> pd.DataFrame:
    """Map each FINRA `settlementDate` to exact NYSE `publicationDate` (+7 trading days)."""
    td = pd.DatetimeIndex(sorted(pd.unique(trading_dates)))
    td_arr = td.to_numpy()
    uniq_settle = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(pd.to_datetime(settlement_dates)).normalize())))

    rows = []
    for sd in uniq_settle:
        pos = int(np.searchsorted(td_arr, np.datetime64(sd), side="right")) - 1
        if pos < 0:
            continue
        pub_pos = pos + pub_offset_tdays
        e1_pos = pub_pos + 1
        e2_pos = pub_pos + 2
        if e1_pos >= len(td):
            continue
        rows.append(
            {
                "settlementDate": sd,
                "settle_tday": td[pos],
                "publicationDate": td[pub_pos],
                "entry_t1": td[e1_pos],
                "entry_t2": td[e2_pos] if e2_pos < len(td) else pd.NaT,
            }
        )
    return pd.DataFrame(rows)


def prepare_short_interest_dataset(
    ibkr_daily: pd.DataFrame,
    yf_split_close: pd.DataFrame,
    av_splits: pd.DataFrame,
    av_shares: pd.DataFrame,
    finra_si: pd.DataFrame,
    constituents: pd.DataFrame,
    top_n: int = 100,
) -> dict[str, pd.DataFrame]:
    """Assemble fully aligned, split-adjusted, zero-look-ahead matrices for U.S. Large-Cap Short-Interest L/S."""
    ib = ibkr_daily.copy()
    ib["date"] = pd.to_datetime(ib["date"]).dt.normalize()
    ib["symbol"] = ib["symbol"].map(normalize_ticker)
    ib = ib.drop_duplicates(subset=["date", "symbol"], keep="last").sort_values(["symbol", "date"])

    open_px = ib.pivot_table(index="date", columns="symbol", values="open", aggfunc="last").sort_index()
    close_px = ib.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
    vol_px = ib.pivot_table(index="date", columns="symbol", values="volume", aggfunc="last").sort_index()
    trading_dates = close_px.index
    symbols = close_px.columns

    yf = yf_split_close.copy()
    yf["date"] = pd.to_datetime(yf["date"]).dt.normalize()
    yf["symbol"] = yf["ticker"].map(normalize_ticker)
    yf_close = (
        yf.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
        .reindex(index=trading_dates, columns=symbols)
    )
    split_only_close = yf_close.combine_first(close_px)

    split_mult_raw = compute_cum_future_split_factor(trading_dates, av_splits)
    split_mult = split_mult_raw.reindex(index=trading_dates, columns=symbols, fill_value=1.0)

    adj_shares = sanitize_and_align_shares(av_shares, trading_dates, split_mult, filing_lag_days=45)
    adj_shares = adj_shares.reindex(index=trading_dates, columns=symbols)
    mkt_cap = split_only_close * adj_shares
    mkt_cap_lag20 = mkt_cap.rolling(20, min_periods=5).mean().shift(1)
    top100_mask = (mkt_cap_lag20.rank(axis=1, ascending=False, method="first") <= top_n).fillna(False)

    si = finra_si.copy()
    si["symbol"] = si["symbol"].map(normalize_ticker)
    si["settlementDate"] = pd.to_datetime(si["settlementDate"]).dt.normalize()
    si = si[si["symbol"].isin(symbols)].copy()
    si = si.drop_duplicates(subset=["symbol", "settlementDate"], keep="last").sort_values(["symbol", "settlementDate"])

    cal = map_finra_publication_dates(si["settlementDate"], trading_dates)
    si = si.merge(cal, on="settlementDate", how="inner")

    sm_vals = split_mult.to_numpy()
    r_idx = trading_dates.get_indexer(si["settle_tday"])
    c_idx = symbols.get_indexer(si["symbol"])
    si["split_mult_at_settle"] = sm_vals[r_idx, c_idx]
    si["si_adj"] = si["currentShortPositionQuantity"] * si["split_mult_at_settle"]

    si = si.sort_values(["symbol", "settlementDate"])
    si["prev_si_adj"] = si.groupby("symbol")["si_adj"].shift(1)
    si["prev_dtc"] = si.groupby("symbol")["daysToCoverQuantity"].shift(1)
    si["prev_settle"] = si.groupby("symbol")["settlementDate"].shift(1)
    gap_ok = (si["settlementDate"] - si["prev_settle"]).dt.days <= 35
    si.loc[~gap_ok, ["prev_si_adj", "prev_dtc"]] = np.nan

    sh_vals = adj_shares.to_numpy()
    p_idx = trading_dates.get_indexer(si["publicationDate"])
    si["adj_shares_at_pub"] = sh_vals[p_idx, c_idx]

    si["sir"] = si["si_adj"] / si["adj_shares_at_pub"]
    si["prev_sir"] = si["prev_si_adj"] / si["adj_shares_at_pub"]
    si["delta_sir"] = si["sir"] - si["prev_sir"]
    si["log_si_chg"] = np.where(
        (si["si_adj"] > 0) & (si["prev_si_adj"] > 0),
        np.log(si["si_adj"] / si["prev_si_adj"]),
        np.nan,
    )
    si["delta_dtc"] = si["daysToCoverQuantity"] - si["prev_dtc"]

    cl_vals = close_px.to_numpy()
    si["ret_settle_to_pub"] = cl_vals[p_idx, c_idx] / cl_vals[r_idx, c_idx] - 1.0

    t100_vals = top100_mask.to_numpy()
    si["in_top100_pit"] = t100_vals[p_idx, c_idx]

    cst = constituents.copy()
    cst["symbol"] = cst["ticker"].map(normalize_ticker)
    sec_map = cst.drop_duplicates("symbol").set_index("symbol")["sector"].to_dict()
    si["sector"] = si["symbol"].map(sec_map).fillna("Unknown")

    return {
        "open": open_px,
        "close": close_px,
        "volume": vol_px,
        "adj_shares": adj_shares,
        "split_mult": split_mult,
        "top100_mask": top100_mask,
        "si_events": si.reset_index(drop=True),
        "calendar": cal,
    }
