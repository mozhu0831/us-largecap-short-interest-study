"""Stage 1 Tune-Only Forensic Diagnostics for U.S. Large-Cap Short-Interest L/S (2018-01-01 -> 2021-12-31).

Holdout (2022-2026) is STRICTLY LOCKED and never inspected or written by this script.
Outputs:
  - outputs/stage1_yearly_breakdown.csv
  - outputs/stage1_stock_concentration.csv
  - outputs/stage1_leave_top_out.csv
  - outputs/stage1_sector_attribution.csv
  - outputs/stage1_daily_drift_anatomy.csv
  - outputs/stage1_turnover_and_persistence.csv
  - outputs/stage1_factor_loadings.csv
  - outputs/stage1_diagnostics_dashboard.png
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:
    from .backtest_engine import (
        ShortInterestConfig,
        _orthogonalize_signal,
        run_factor_regression,
        run_short_interest_backtest,
    )
    from .config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        FINRA_SI_PATH,
        FRED_RATES_PATH,
        IBKR_DAILY_PATH,
        KEN_FRENCH_PATH,
        FIGURES_DIR,
        RESULTS_DIR,
        TUNE_END,
        TUNE_START,
        YF_SPLIT_CLOSE_PATH,
    )
    from .data_prep import prepare_short_interest_dataset
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.backtest_engine import (
        ShortInterestConfig,
        _orthogonalize_signal,
        run_factor_regression,
        run_short_interest_backtest,
    )
    from src.config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        FINRA_SI_PATH,
        FRED_RATES_PATH,
        IBKR_DAILY_PATH,
        KEN_FRENCH_PATH,
        FIGURES_DIR,
        RESULTS_DIR,
        TUNE_END,
        TUNE_START,
        YF_SPLIT_CLOSE_PATH,
    )
    from src.data_prep import prepare_short_interest_dataset

TUNE_START_TS = pd.Timestamp(TUNE_START)
TUNE_END_TS = pd.Timestamp(TUNE_END)
HARD_LOCK_TS = pd.Timestamp("2021-12-31")


def _build_stage1_specs() -> list[ShortInterestConfig]:
    """Top 5 Tune specs + #7 structural reference (exact defaults matching Tune grid)."""
    return [
        ShortInterestConfig(name="C_delta_sir_h10_n20", signal_col="delta_sir", hold_days=10, n_per_leg=20, entry_exec="t_pub_p1_open"),
        ShortInterestConfig(name="B_delta_sir_h7_eq", signal_col="delta_sir", hold_days=7, n_per_leg=10, entry_exec="t_pub_p1_open"),
        ShortInterestConfig(name="C_delta_sir_h10_n15", signal_col="delta_sir", hold_days=10, n_per_leg=15, entry_exec="t_pub_p1_open"),
        ShortInterestConfig(name="A_baseline_delta_sir_h10_eq", signal_col="delta_sir", hold_days=10, n_per_leg=10, entry_exec="t_pub_p1_open"),
        ShortInterestConfig(name="C_delta_sir_h10_p1close", signal_col="delta_sir", hold_days=10, n_per_leg=10, entry_exec="t_pub_p1_close"),
        ShortInterestConfig(name="B_resid_delta_sir_h10_eq", signal_col="resid_delta_sir", hold_days=10, n_per_leg=10, entry_exec="t_pub_p1_open"),
    ]


def _assert_locked(obj: pd.DataFrame | pd.Series, label: str, date_col: str | None = None) -> None:
    if date_col is not None:
        max_dt = pd.to_datetime(obj[date_col]).max()
    else:
        max_dt = pd.to_datetime(obj.index).max()
    assert max_dt <= HARD_LOCK_TS, f"HOLDOUT LOCK VIOLATION in {label}: max_dt={max_dt} > {HARD_LOCK_TS}"


def _reconstruct_cycle_windows_and_open_adj(
    data: dict[str, pd.DataFrame],
    cfg: ShortInterestConfig,
    held_w_full: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Recompute exact open-entry adjustment matrix and cycle windows matching backtest_engine.py."""
    open_px = data["open"]
    close_px = data["close"]
    si = data["si_events"]
    dates = close_px.index
    syms = close_px.columns
    n_t, n_s = close_px.shape

    op_arr = open_px.to_numpy(dtype=float)
    cl_arr = close_px.to_numpy(dtype=float)
    cc_arr = close_px.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    oc_arr = (close_px / open_px - 1.0).fillna(0.0).to_numpy(dtype=float)

    pub_dates = sorted(si["publicationDate"].dropna().unique())
    pub_to_idx = {d: int(dates.get_loc(d)) for d in pub_dates if d in dates}

    entry_open_adj_mat = np.zeros((n_t, n_s), dtype=float)
    cycles: list[dict[str, Any]] = []

    for k, pub_dt in enumerate(pub_dates):
        if pub_dt not in pub_to_idx:
            continue
        p_idx = pub_to_idx[pub_dt]
        if cfg.entry_exec == "t_pub_p1_open":
            e_idx = p_idx + 1
            use_open_entry = True
        elif cfg.entry_exec == "t_pub_p1_close":
            e_idx = p_idx + 2
            use_open_entry = False
        elif cfg.entry_exec == "t_pub_p2_open":
            e_idx = p_idx + 2
            use_open_entry = True
        else:
            raise ValueError(f"Unknown entry_exec: {cfg.entry_exec}")

        if e_idx >= n_t:
            continue

        grp = si[(si["publicationDate"] == pub_dt) & (si["in_top100_pit"])].copy()
        if len(grp) < 2 * cfg.n_per_leg:
            continue

        if cfg.signal_col == "resid_delta_sir":
            grp["sig"] = _orthogonalize_signal(grp, "delta_sir")
        else:
            grp["sig"] = grp[cfg.signal_col].astype(float)

        if cfg.sector_neutral:
            sec_med = grp.groupby("sector")["sig"].transform("median")
            grp["sig"] = grp["sig"] - sec_med

        grp = grp.dropna(subset=["sig"]).copy()
        c_idx_all = syms.get_indexer(grp["symbol"])
        valid_px = np.isfinite(cl_arr[e_idx, c_idx_all]) & np.isfinite(op_arr[e_idx, c_idx_all])
        grp = grp.iloc[np.flatnonzero(valid_px)]
        if len(grp) < 2 * cfg.n_per_leg:
            continue

        grp_sorted = grp.sort_values("sig", ascending=True)
        long_syms = grp_sorted.head(cfg.n_per_leg)["symbol"].tolist()
        short_syms = grp_sorted.tail(cfg.n_per_leg)["symbol"].tolist()

        if k + 1 < len(pub_dates) and pub_dates[k + 1] in pub_to_idx:
            next_p = pub_to_idx[pub_dates[k + 1]]
            next_e = next_p + (1 if cfg.entry_exec == "t_pub_p1_open" else 2)
        else:
            next_e = n_t

        end_idx = min(e_idx + cfg.hold_days, next_e, n_t)
        prev_w = held_w_full[e_idx - 1, :] if e_idx > 0 else np.zeros(n_s)
        w_vec = held_w_full[e_idx, :]

        if use_open_entry:
            dw_ent = w_vec - prev_w
            entry_open_adj_mat[e_idx, :] += dw_ent * (oc_arr[e_idx, :] - cc_arr[e_idx, :])

        # Only store Tune-window cycles (strictly ending <= TUNE_END)
        e_dt = dates[e_idx]
        last_dt = dates[end_idx - 1]
        if TUNE_START_TS <= e_dt <= TUNE_END_TS:
            cycles.append({
                "pub_dt": pub_dt,
                "e_dt": e_dt,
                "last_dt": min(last_dt, TUNE_END_TS),
                "long_syms": long_syms,
                "short_syms": short_syms,
                "w_vec": w_vec.copy(),
            })

    return entry_open_adj_mat, cycles


def _compute_stock_net_pnl_tune(
    data: dict[str, pd.DataFrame],
    cfg: ShortInterestConfig,
    res: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Compute exact per-stock daily net, gross, long-net, and short-net P&L strictly in Tune."""
    close_px = data["close"]
    dates = close_px.index
    syms = close_px.columns
    cc_arr = close_px.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)

    held_w_df = res["held_weights"]
    held_w_full = held_w_df.to_numpy(dtype=float)
    dw_full = np.diff(held_w_full, axis=0, prepend=0.0)

    entry_open_adj_mat, tune_cycles = _reconstruct_cycle_windows_and_open_adj(data, cfg, held_w_full)

    total_bps_side = cfg.comm_bps_per_side + cfg.slippage_bps_per_side
    tx_rate = total_bps_side / 10_000.0
    borrow_daily_rate = (cfg.borrow_bps_ann / 10_000.0) / 252.0

    # Exact gross/cost decomposition per stock
    gross_mat = held_w_full * cc_arr + entry_open_adj_mat
    tx_mat = np.abs(dw_full) * tx_rate
    borrow_mat = np.abs(np.minimum(held_w_full, 0.0)) * borrow_daily_rate
    net_mat = gross_mat - tx_mat - borrow_mat

    # Attribute long-side vs short-side cleanly:
    # For tx cost, attribute by the sign of the weight on day t (or prev weight if exiting to 0).
    prev_w_full = np.vstack([np.zeros((1, held_w_full.shape[1])), held_w_full[:-1, :]])
    side_ref = np.where(np.abs(held_w_full) > 1e-12, held_w_full, prev_w_full)
    is_long_side = side_ref > 0
    is_short_side = side_ref < 0

    long_net_mat = np.where(is_long_side, gross_mat - tx_mat, 0.0)
    short_net_mat = np.where(is_short_side, gross_mat - tx_mat - borrow_mat, 0.0)

    # Slice strictly to Tune window
    mask = (dates >= TUNE_START_TS) & (dates <= TUNE_END_TS)
    t_dates = dates[mask]
    ts_tune = res["timeseries"].loc[t_dates].copy()
    w_tune = pd.DataFrame(held_w_full[mask], index=t_dates, columns=syms)
    stock_net_tune = pd.DataFrame(net_mat[mask], index=t_dates, columns=syms)
    stock_long_net_tune = pd.DataFrame(long_net_mat[mask], index=t_dates, columns=syms)
    stock_short_net_tune = pd.DataFrame(short_net_mat[mask], index=t_dates, columns=syms)

    # Hard Holdout Lock assertions
    _assert_locked(ts_tune, f"{cfg.name}.ts_tune")
    _assert_locked(w_tune, f"{cfg.name}.w_tune")
    _assert_locked(stock_net_tune, f"{cfg.name}.stock_net_tune")

    # Exact reconciliation assertion (< 1e-9)
    max_diff = float(np.abs(stock_net_tune.sum(axis=1) - ts_tune["net_excess"]).max())
    print(f"  [Reconcile] {cfg.name:30s} max_abs_diff = {max_diff:.3e}")
    assert max_diff < 1e-9, f"Per-stock P&L reconciliation FAILED for {cfg.name}: {max_diff}"

    # Verify long + short == total net within float precision
    ls_diff = float(np.abs((stock_long_net_tune + stock_short_net_tune).sum(axis=1) - ts_tune["net_excess"]).max())
    assert ls_diff < 1e-9, f"Long+Short split reconciliation FAILED for {cfg.name}: {ls_diff}"

    return ts_tune, w_tune, stock_net_tune, stock_long_net_tune, stock_short_net_tune, tune_cycles


def _calc_slice_stats(r: pd.Series) -> dict[str, float]:
    eq_final = float((1.0 + r).prod())
    yrs = len(r) / 252.0
    is_single_yr = len(r) <= 260
    ret_metric = (eq_final - 1.0) if is_single_yr else (eq_final ** (1.0 / yrs) - 1.0 if yrs > 0 and eq_final > 0 else -1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(252.0))
    sr = float(r.mean() / r.std(ddof=1) * np.sqrt(252.0)) if r.std(ddof=1) > 1e-12 else 0.0
    eq = (1.0 + r).cumprod()
    max_dd = float((eq / eq.cummax() - 1.0).min())
    return {
        "ret": ret_metric,
        "ann_vol": ann_vol,
        "sharpe": sr,
        "max_dd": max_dd,
        "years": yrs,
    }


def _cagr(r: pd.Series) -> float:
    eq = float((1.0 + r).prod())
    yrs = len(r) / 252.0
    return float(eq ** (1.0 / yrs) - 1.0) if yrs > 0 and eq > 0 else -1.0


def run_analysis_a_yearly(
    spec_results: dict[str, dict[str, Any]],
    out_dir: Path,
) -> pd.DataFrame:
    slices = [
        ("2018", "2018-01-01", "2018-12-31"),
        ("2019", "2019-01-01", "2019-12-31"),
        ("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
        ("2018-2019", "2018-01-01", "2019-12-31"),
        ("2020-2021", "2020-01-01", "2021-12-31"),
        ("2018-2021", "2018-01-01", "2021-12-31"),
    ]
    rows = []
    for name, bundle in spec_results.items():
        ts = bundle["ts_tune"]
        cycles = bundle["tune_cycles"]
        _assert_locked(ts, f"analysis_a.{name}")

        # Precompute per-cycle net return (compounded over [e_dt, last_dt])
        cyc_recs = []
        for cyc in cycles:
            seg = ts.loc[cyc["e_dt"]:cyc["last_dt"], "net_excess"]
            if len(seg) > 0:
                cyc_recs.append({
                    "e_dt": cyc["e_dt"],
                    "cyc_net_ret": float((1.0 + seg).prod() - 1.0),
                })
        cyc_df = pd.DataFrame(cyc_recs)

        for label, s_dt, e_dt in slices:
            sub = ts.loc[s_dt:e_dt]
            _assert_locked(sub, f"analysis_a.{name}.{label}")
            yrs = len(sub) / 252.0
            is_single_yr = label in {"2018", "2019", "2020", "2021"}

            st = _calc_slice_stats(sub["net_excess"])
            gross_ret = (float((1.0 + sub["gross_excess"]).prod()) - 1.0) if is_single_yr else _cagr(sub["gross_excess"])

            active = sub["gross_exposure"] > 0.1
            long_vs_ew_ann = float(((sub.loc[active, "long_leg_gross"] - sub.loc[active, "ew_top100"]).sum()) / yrs)
            short_vs_ew_ann = float(((sub.loc[active, "short_leg_gross"] + sub.loc[active, "ew_top100"]).sum()) / yrs)
            tx_cost_ann = float(sub["tx_cost"].sum() / yrs)
            borrow_cost_ann = float(sub["borrow_cost"].sum() / yrs)

            m_rets = sub["net_excess"].resample("ME").apply(lambda x: float((1.0 + x).prod() - 1.0))
            worst_month = float(m_rets.min()) if len(m_rets) else np.nan

            c_sub = cyc_df[(cyc_df["e_dt"] >= pd.Timestamp(s_dt)) & (cyc_df["e_dt"] <= pd.Timestamp(e_dt))]
            cyc_win = float((c_sub["cyc_net_ret"] > 0).mean()) if len(c_sub) else np.nan
            worst_cyc_bps = float(c_sub["cyc_net_ret"].min() * 1e4) if len(c_sub) else np.nan

            rows.append({
                "spec": name,
                "slice": label,
                "metric_type": "total_return" if is_single_yr else "cagr",
                "days": int(len(sub)),
                "n_cycles": int(len(c_sub)),
                "net_excess_ret": st["ret"],
                "gross_ret": gross_ret,
                "ann_vol": st["ann_vol"],
                "sharpe_excess": st["sharpe"],
                "max_dd_excess": st["max_dd"],
                "long_vs_ew_ann": long_vs_ew_ann,
                "short_vs_ew_ann": short_vs_ew_ann,
                "tx_cost_ann": tx_cost_ann,
                "borrow_cost_ann": borrow_cost_ann,
                "worst_month_ret": worst_month,
                "cycle_win_rate": cyc_win,
                "worst_cycle_bps": worst_cyc_bps,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage1_yearly_breakdown.csv", index=False)
    return df


def run_analysis_b_concentration_and_sectors(
    spec_results: dict[str, dict[str, Any]],
    sector_map: dict[str, str],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    conc_rows = []
    lto_rows = []
    sec_rows = []

    sector_specs = {"A_baseline_delta_sir_h10_eq", "C_delta_sir_h10_n20", "B_delta_sir_h7_eq"}

    for name, bundle in spec_results.items():
        w_tune = bundle["w_tune"]
        s_net = bundle["stock_net_tune"]
        s_long = bundle["stock_long_net_tune"]
        s_short = bundle["stock_short_net_tune"]
        _assert_locked(s_net, f"analysis_b.{name}")

        tot_by_sym = s_net.sum(axis=0)
        long_by_sym = s_long.sum(axis=0)
        short_by_sym = s_short.sum(axis=0)
        days_long = (w_tune > 1e-12).sum(axis=0)
        days_short = (w_tune < -1e-12).sum(axis=0)
        total_spec_net = float(tot_by_sym.sum())

        sym_df = pd.DataFrame({
            "symbol": tot_by_sym.index,
            "sector": [sector_map.get(s, "Unknown") for s in tot_by_sym.index],
            "total_net_pct": tot_by_sym.values * 100.0,
            "share_of_total_net_pct": (tot_by_sym.values / total_spec_net * 100.0) if abs(total_spec_net) > 1e-12 else np.nan,
            "long_side_net_pct": long_by_sym.values * 100.0,
            "short_side_net_pct": short_by_sym.values * 100.0,
            "days_held_long": days_long.values,
            "days_held_short": days_short.values,
        })
        held_any = sym_df[(sym_df["days_held_long"] > 0) | (sym_df["days_held_short"] > 0)].copy()

        top10 = held_any.sort_values("total_net_pct", ascending=False).head(10).copy()
        top10.insert(0, "rank_group", "top_winner")
        top10.insert(1, "rank", np.arange(1, len(top10) + 1))

        bot5 = held_any.sort_values("total_net_pct", ascending=True).head(5).copy()
        bot5.insert(0, "rank_group", "top_loser")
        bot5.insert(1, "rank", np.arange(1, len(bot5) + 1))

        part = pd.concat([top10, bot5], ignore_index=True)
        part.insert(0, "spec", name)
        conc_rows.append(part)

        # Leave-Top-K-Out
        sorted_syms_desc = tot_by_sym.sort_values(ascending=False).index.tolist()
        sorted_syms_asc = tot_by_sym.sort_values(ascending=True).index.tolist()

        scenarios = [
            ("Full Tune", []),
            ("Excl Top-1 Winner", sorted_syms_desc[:1]),
            ("Excl Top-3 Winners", sorted_syms_desc[:3]),
            ("Excl Top-5 Winners", sorted_syms_desc[:5]),
            ("Excl Top-3 Winners & Top-3 Losers", list(set(sorted_syms_desc[:3] + sorted_syms_asc[:3]))),
        ]
        for sc_name, excl_syms in scenarios:
            if excl_syms:
                adj_daily = s_net.drop(columns=excl_syms).sum(axis=1)
                l_sum = float(s_long.drop(columns=excl_syms).to_numpy().sum())
                s_sum = float(s_short.drop(columns=excl_syms).to_numpy().sum())
            else:
                adj_daily = s_net.sum(axis=1)
                l_sum = float(s_long.to_numpy().sum())
                s_sum = float(s_short.to_numpy().sum())

            st = _calc_slice_stats(adj_daily)
            lto_rows.append({
                "spec": name,
                "scenario": sc_name,
                "excluded_symbols": ",".join(sorted(excl_syms)),
                "net_excess_cagr": st["ret"],
                "ann_vol": st["ann_vol"],
                "sharpe_excess": st["sharpe"],
                "max_dd_excess": st["max_dd"],
                "total_net_sum_pct": float(adj_daily.sum() * 100.0),
                "long_net_sum_pct": l_sum * 100.0,
                "short_net_sum_pct": s_sum * 100.0,
            })

        # Sector Attribution (selected specs)
        if name in sector_specs:
            avg_gross_w_by_sym = np.abs(w_tune).mean(axis=0)
            avg_net_w_by_sym = w_tune.mean(axis=0)
            sec_df = pd.DataFrame({
                "sector": [sector_map.get(s, "Unknown") for s in tot_by_sym.index],
                "total_net": tot_by_sym.values,
                "long_net": long_by_sym.values,
                "short_net": short_by_sym.values,
                "avg_gross_w": avg_gross_w_by_sym.values,
                "avg_net_w": avg_net_w_by_sym.values,
            }).groupby("sector", as_index=False).sum()
            sec_df = sec_df.sort_values("total_net", ascending=False)
            sec_df["spec"] = name
            sec_df["total_net_pct"] = sec_df["total_net"] * 100.0
            sec_df["long_net_pct"] = sec_df["long_net"] * 100.0
            sec_df["short_net_pct"] = sec_df["short_net"] * 100.0
            sec_df["share_of_total_net_pct"] = (
                sec_df["total_net"] / total_spec_net * 100.0 if abs(total_spec_net) > 1e-12 else np.nan
            )
            sec_rows.append(
                sec_df[
                    ["spec", "sector", "total_net_pct", "share_of_total_net_pct",
                     "long_net_pct", "short_net_pct", "avg_gross_w", "avg_net_w"]
                ]
            )

    conc_df = pd.concat(conc_rows, ignore_index=True)
    lto_df = pd.DataFrame(lto_rows)
    sec_out_df = pd.concat(sec_rows, ignore_index=True)

    conc_df.to_csv(out_dir / "stage1_stock_concentration.csv", index=False)
    lto_df.to_csv(out_dir / "stage1_leave_top_out.csv", index=False)
    sec_out_df.to_csv(out_dir / "stage1_sector_attribution.csv", index=False)
    return conc_df, lto_df, sec_out_df


def run_analysis_c_daily_drift(
    data: dict[str, pd.DataFrame],
    out_dir: Path,
) -> pd.DataFrame:
    """Incremental single-day gross returns (Days 1..10, Overnight, Cum 1..7, Cum 8..10) strictly in Tune."""
    open_px = data["open"].loc[:TUNE_END_TS]
    close_px = data["close"].loc[:TUNE_END_TS]
    t100_mask = data["top100_mask"].loc[:TUNE_END_TS]
    si = data["si_events"]
    si_tune = si[
        (si["publicationDate"] >= TUNE_START_TS)
        & (si["publicationDate"] <= TUNE_END_TS)
        & (si["in_top100_pit"])
    ].copy()

    _assert_locked(open_px, "analysis_c.open")
    _assert_locked(close_px, "analysis_c.close")
    _assert_locked(si_tune, "analysis_c.si_tune", date_col="publicationDate")

    dates = close_px.index
    syms = close_px.columns
    op_arr = open_px.to_numpy(dtype=float)
    cl_arr = close_px.to_numpy(dtype=float)
    cc_arr = close_px.pct_change(fill_method=None).to_numpy(dtype=float)
    oc_arr = (close_px / open_px - 1.0).to_numpy(dtype=float)
    ovn_arr = (open_px / close_px.shift(1) - 1.0).to_numpy(dtype=float)
    t100_lag = t100_mask.shift(1).fillna(False).to_numpy(dtype=bool)

    ew_cc = np.array([
        np.nanmean(cc_arr[i, t100_lag[i]]) if t100_lag[i].any() else np.nan
        for i in range(len(dates))
    ])
    ew_oc = np.array([
        np.nanmean(oc_arr[i, t100_lag[i]]) if t100_lag[i].any() else np.nan
        for i in range(len(dates))
    ])
    ew_ovn = np.array([
        np.nanmean(ovn_arr[i, t100_lag[i]]) if t100_lag[i].any() else np.nan
        for i in range(len(dates))
    ])

    combos = [
        ("delta_sir", 10),
        ("delta_sir", 15),
        ("delta_sir", 20),
        ("resid_delta_sir", 10),
    ]

    rows = []
    for sig_col, n_leg in combos:
        buckets: dict[str, dict[str, list[float]]] = {}
        labels = ["Overnight (T_pub C->+1 O)"] + [f"Day {d}" for d in range(1, 11)] + [
            "Cum Day 1..7", "Cum Day 8..10", "Cum Day 1..10"
        ]
        for lb in labels:
            buckets[lb] = {"ls": [], "long_vs_ew": [], "short_vs_ew": []}

        for pub_dt, grp in si_tune.groupby("publicationDate"):
            if pub_dt not in dates:
                continue
            p_i = int(dates.get_loc(pub_dt))
            if p_i + 10 >= len(dates):
                # Strictly exclude any cycle whose Day 10 enters 2022
                continue
            g = grp.copy()
            if sig_col == "resid_delta_sir":
                g["sig"] = _orthogonalize_signal(g, "delta_sir")
            else:
                g["sig"] = g[sig_col].astype(float)
            g = g.dropna(subset=["sig"]).copy()
            c_idx_all = syms.get_indexer(g["symbol"])
            valid_px = np.isfinite(cl_arr[p_i + 1, c_idx_all]) & np.isfinite(op_arr[p_i + 1, c_idx_all])
            g = g.iloc[np.flatnonzero(valid_px)]
            if len(g) < 2 * n_leg:
                continue

            g = g.sort_values("sig", ascending=True)
            l_c = syms.get_indexer(g.head(n_leg)["symbol"])
            s_c = syms.get_indexer(g.tail(n_leg)["symbol"])

            # Overnight: T_pub Close -> T_pub+1 Open
            r_l_ov = float(np.nanmean(ovn_arr[p_i + 1, l_c]))
            r_s_ov = float(np.nanmean(ovn_arr[p_i + 1, s_c]))
            e_ov = float(ew_ovn[p_i + 1])
            buckets["Overnight (T_pub C->+1 O)"]["ls"].append(r_l_ov - r_s_ov)
            buckets["Overnight (T_pub C->+1 O)"]["long_vs_ew"].append(r_l_ov - e_ov)
            buckets["Overnight (T_pub C->+1 O)"]["short_vs_ew"].append(-(r_s_ov - e_ov))

            daily_ls, daily_l_ex, daily_s_ex = [], [], []
            for d in range(1, 11):
                idx = p_i + d
                if d == 1:
                    r_l = float(np.nanmean(oc_arr[idx, l_c]))
                    r_s = float(np.nanmean(oc_arr[idx, s_c]))
                    e_r = float(ew_oc[idx])
                else:
                    r_l = float(np.nanmean(cc_arr[idx, l_c]))
                    r_s = float(np.nanmean(cc_arr[idx, s_c]))
                    e_r = float(ew_cc[idx])
                ls = r_l - r_s
                l_ex = r_l - e_r
                s_ex = -(r_s - e_r)
                lb = f"Day {d}"
                buckets[lb]["ls"].append(ls)
                buckets[lb]["long_vs_ew"].append(l_ex)
                buckets[lb]["short_vs_ew"].append(s_ex)
                daily_ls.append(ls)
                daily_l_ex.append(l_ex)
                daily_s_ex.append(s_ex)

            buckets["Cum Day 1..7"]["ls"].append(float(np.sum(daily_ls[:7])))
            buckets["Cum Day 1..7"]["long_vs_ew"].append(float(np.sum(daily_l_ex[:7])))
            buckets["Cum Day 1..7"]["short_vs_ew"].append(float(np.sum(daily_s_ex[:7])))

            buckets["Cum Day 8..10"]["ls"].append(float(np.sum(daily_ls[7:])))
            buckets["Cum Day 8..10"]["long_vs_ew"].append(float(np.sum(daily_l_ex[7:])))
            buckets["Cum Day 8..10"]["short_vs_ew"].append(float(np.sum(daily_s_ex[7:])))

            buckets["Cum Day 1..10"]["ls"].append(float(np.sum(daily_ls)))
            buckets["Cum Day 1..10"]["long_vs_ew"].append(float(np.sum(daily_l_ex)))
            buckets["Cum Day 1..10"]["short_vs_ew"].append(float(np.sum(daily_s_ex)))

        for lb in labels:
            arr_ls = np.asarray(buckets[lb]["ls"], dtype=float)
            arr_l = np.asarray(buckets[lb]["long_vs_ew"], dtype=float)
            arr_s = np.asarray(buckets[lb]["short_vs_ew"], dtype=float)
            ok = np.isfinite(arr_ls)
            arr_ls, arr_l, arr_s = arr_ls[ok], arr_l[ok], arr_s[ok]
            n = len(arr_ls)
            mu = float(arr_ls.mean()) if n else np.nan
            se = float(arr_ls.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            tstat = float(mu / se) if se and se > 1e-12 else np.nan
            rows.append({
                "signal": sig_col,
                "n_per_leg": n_leg,
                "window": lb,
                "n_cycles": n,
                "total_ls_bps": mu * 1e4,
                "total_ls_tstat": tstat,
                "ls_hit_rate": float((arr_ls > 0).mean()) if n else np.nan,
                "long_vs_ew_bps": float(np.nanmean(arr_l) * 1e4) if n else np.nan,
                "short_vs_ew_bps": float(np.nanmean(arr_s) * 1e4) if n else np.nan,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage1_daily_drift_anatomy.csv", index=False)
    return df


def run_analysis_d_turnover_and_persistence(
    spec_results: dict[str, dict[str, Any]],
    data: dict[str, pd.DataFrame],
    out_dir: Path,
) -> pd.DataFrame:
    rows = []

    # Part 1: Portfolio cycle-to-cycle overlap & churn (all 6 specs)
    for name, bundle in spec_results.items():
        ts = bundle["ts_tune"]
        cycles = bundle["tune_cycles"]
        cfg: ShortInterestConfig = bundle["config"]
        _assert_locked(ts, f"analysis_d.{name}")

        pct_l_stay, pct_s_stay, pct_flip, pct_exit, rt_turn_cyc = [], [], [], [], []
        for i in range(1, len(cycles)):
            prev_l = set(cycles[i - 1]["long_syms"])
            prev_s = set(cycles[i - 1]["short_syms"])
            curr_l = set(cycles[i]["long_syms"])
            curr_s = set(cycles[i]["short_syms"])
            n_l = max(len(prev_l), 1)
            n_s = max(len(prev_s), 1)
            n_tot = len(prev_l) + len(prev_s)

            l_stay = len(prev_l & curr_l)
            s_stay = len(prev_s & curr_s)
            flips = len(prev_l & curr_s) + len(prev_s & curr_l)
            exits = len((prev_l | prev_s) - (curr_l | curr_s))

            pct_l_stay.append(l_stay / n_l * 100.0)
            pct_s_stay.append(s_stay / n_s * 100.0)
            pct_flip.append(flips / n_tot * 100.0)
            pct_exit.append(exits / n_tot * 100.0)

            # Actual round-trip turnover between previous cycle entry and current cycle entry (incl. cash exit if h=7)
            seg = ts.loc[cycles[i - 1]["e_dt"]:cycles[i]["e_dt"], "turnover"]
            # exclude prev entry day itself
            if len(seg) > 1:
                rt_turn_cyc.append(float(seg.iloc[1:].sum()))

        yrs = len(ts) / 252.0
        rows.append({
            "section": "portfolio_overlap",
            "name": name,
            "n_per_leg": cfg.n_per_leg,
            "hold_days": cfg.hold_days,
            "n_cycle_pairs": len(pct_l_stay),
            "pct_long_stay_long": float(np.mean(pct_l_stay)),
            "pct_short_stay_short": float(np.mean(pct_s_stay)),
            "pct_flip_long_short": float(np.mean(pct_flip)),
            "pct_exit_to_flat": float(np.mean(pct_exit)),
            "mean_turn_per_cycle": float(np.mean(rt_turn_cyc)) if rt_turn_cyc else np.nan,
            "annual_turnover": float(ts["turnover"].sum() / yrs),
            "tx_cost_ann_pct": float(ts["tx_cost"].sum() / yrs * 100.0),
            "avg_gross_exp": float(ts["gross_exposure"].mean()),
            "pct_still_top_n": np.nan,
            "pct_still_top_n_p5": np.nan,
            "pct_still_top_n_p10": np.nan,
            "pct_still_top_n_p20": np.nan,
            "pct_same_side_median": np.nan,
            "spearman_rank_corr": np.nan,
        })

    # Part 2: Signal rank persistence for delta_sir at N=10, 15, 20
    si = data["si_events"]
    si_tune = si[
        (si["publicationDate"] >= TUNE_START_TS)
        & (si["publicationDate"] <= TUNE_END_TS)
        & (si["in_top100_pit"])
    ].copy()
    _assert_locked(si_tune, "analysis_d.si_tune", date_col="publicationDate")

    pub_dates = sorted(si_tune["publicationDate"].unique())
    cyc_frames: dict[pd.Timestamp, pd.DataFrame] = {}
    for dt in pub_dates:
        g = si_tune[si_tune["publicationDate"] == dt].dropna(subset=["delta_sir"]).copy()
        if len(g) >= 40:
            g["rank_asc"] = g["delta_sir"].rank(method="first", ascending=True)   # 1 = biggest fall (Long)
            g["rank_desc"] = g["delta_sir"].rank(method="first", ascending=False) # 1 = biggest rise (Short)
            g["n_univ"] = len(g)
            cyc_frames[dt] = g.set_index("symbol")

    valid_dts = sorted(cyc_frames.keys())
    for n_leg in (10, 15, 20):
        for side in ("Long (most neg delta_sir)", "Short (most pos delta_sir)", "Combined L+S"):
            r_n, r_p5, r_p10, r_p20, r_med, r_sp = [], [], [], [], [], []
            for i in range(1, len(valid_dts)):
                prev = cyc_frames[valid_dts[i - 1]]
                curr = cyc_frames[valid_dts[i]]
                common = prev.index.intersection(curr.index)
                if len(common) < 30:
                    continue

                if side.startswith("Combined"):
                    rho, _ = stats.spearmanr(prev.loc[common, "delta_sir"], curr.loc[common, "delta_sir"])
                    if np.isfinite(rho):
                        r_sp.append(float(rho))

                l_picks = prev.nsmallest(n_leg, "rank_asc").index.intersection(curr.index)
                s_picks = prev.nsmallest(n_leg, "rank_desc").index.intersection(curr.index)

                def _frac_within(picks: pd.Index, col: str, thresh: float) -> float:
                    return float((curr.loc[picks, col] <= thresh).mean() * 100.0) if len(picks) else np.nan

                med_th = float(curr["n_univ"].iloc[0] / 2.0)
                if side.startswith("Long"):
                    r_n.append(_frac_within(l_picks, "rank_asc", n_leg))
                    r_p5.append(_frac_within(l_picks, "rank_asc", n_leg + 5))
                    r_p10.append(_frac_within(l_picks, "rank_asc", n_leg + 10))
                    r_p20.append(_frac_within(l_picks, "rank_asc", n_leg + 20))
                    r_med.append(_frac_within(l_picks, "rank_asc", med_th))
                elif side.startswith("Short"):
                    r_n.append(_frac_within(s_picks, "rank_desc", n_leg))
                    r_p5.append(_frac_within(s_picks, "rank_desc", n_leg + 5))
                    r_p10.append(_frac_within(s_picks, "rank_desc", n_leg + 10))
                    r_p20.append(_frac_within(s_picks, "rank_desc", n_leg + 20))
                    r_med.append(_frac_within(s_picks, "rank_desc", med_th))
                else:
                    all_cnt = len(l_picks) + len(s_picks)
                    if all_cnt == 0:
                        continue
                    for arr, off in [(r_n, 0), (r_p5, 5), (r_p10, 10), (r_p20, 20)]:
                        hits = int((curr.loc[l_picks, "rank_asc"] <= n_leg + off).sum()) + int((curr.loc[s_picks, "rank_desc"] <= n_leg + off).sum())
                        arr.append(hits / all_cnt * 100.0)
                    hits_m = int((curr.loc[l_picks, "rank_asc"] <= med_th).sum()) + int((curr.loc[s_picks, "rank_desc"] <= med_th).sum())
                    r_med.append(hits_m / all_cnt * 100.0)

            rows.append({
                "section": "signal_persistence",
                "name": f"delta_sir_N{n_leg}_{side}",
                "n_per_leg": n_leg,
                "hold_days": np.nan,
                "n_cycle_pairs": len(r_n),
                "pct_long_stay_long": np.nan,
                "pct_short_stay_short": np.nan,
                "pct_flip_long_short": np.nan,
                "pct_exit_to_flat": np.nan,
                "mean_turn_per_cycle": np.nan,
                "annual_turnover": np.nan,
                "tx_cost_ann_pct": np.nan,
                "avg_gross_exp": np.nan,
                "pct_still_top_n": float(np.nanmean(r_n)),
                "pct_still_top_n_p5": float(np.nanmean(r_p5)),
                "pct_still_top_n_p10": float(np.nanmean(r_p10)),
                "pct_still_top_n_p20": float(np.nanmean(r_p20)),
                "pct_same_side_median": float(np.nanmean(r_med)),
                "spearman_rank_corr": float(np.nanmean(r_sp)) if r_sp else np.nan,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage1_turnover_and_persistence.csv", index=False)
    return df


def run_analysis_e_factors(
    spec_results: dict[str, dict[str, Any]],
    kf_tune: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    _assert_locked(kf_tune, "analysis_e.kf_tune", date_col="date")
    rows = []
    for name, bundle in spec_results.items():
        ts = bundle["ts_tune"]
        _assert_locked(ts, f"analysis_e.{name}")
        ff = run_factor_regression(ts["net_excess"], kf_tune)
        rows.append({"spec": name, **ff})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage1_factor_loadings.csv", index=False)
    return df


def make_dashboard_png(
    spec_results: dict[str, dict[str, Any]],
    yr_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    lto_df: pd.DataFrame,
    out_path: Path,
) -> None:
    top5 = [
        "C_delta_sir_h10_n20",
        "B_delta_sir_h7_eq",
        "C_delta_sir_h10_n15",
        "A_baseline_delta_sir_h10_eq",
        "C_delta_sir_h10_p1close",
    ]
    short_labels = {
        "C_delta_sir_h10_n20": "N=20 h=10",
        "B_delta_sir_h7_eq": "N=10 h=7",
        "C_delta_sir_h10_n15": "N=15 h=10",
        "A_baseline_delta_sir_h10_eq": "Base N=10 h=10",
        "C_delta_sir_h10_p1close": "P1-Close N=10",
    }
    colors = ["#2563eb", "#059669", "#7c3aed", "#d97706", "#dc2626"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.suptitle(
        "U.S. Large-Cap Short-Interest Study: Stage 1 In-Sample Diagnostics (2018–2021)  |  Holdout 2022–2026 LOCKED",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel 1: Yearly Net Excess Returns
    ax = axes[0, 0]
    years = ["2018", "2019", "2020", "2021"]
    x = np.arange(len(years))
    w = 0.16
    for i, sp in enumerate(top5):
        vals = [
            float(yr_df[(yr_df["spec"] == sp) & (yr_df["slice"] == y)]["net_excess_ret"].iloc[0]) * 100.0
            for y in years
        ]
        ax.bar(x + (i - 2) * w, vals, width=w, label=short_labels[sp], color=colors[i], alpha=0.9)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("Net Excess Return (%)")
    ax.set_title("1. Year-by-Year Net Excess Return (200% Gross, 5.5bp/side + 35bp borrow)")
    ax.legend(fontsize=7.8, ncol=2)
    ax.grid(alpha=0.25, axis="y")

    # Panel 2: Incremental Day-by-Day Gross Spread (delta_sir N=10 vs N=20, Long vs Short split)
    ax = axes[0, 1]
    day_labels = [f"Day {d}" for d in range(1, 11)]
    d_x = np.arange(1, 11)
    d10 = drift_df[(drift_df["signal"] == "delta_sir") & (drift_df["n_per_leg"] == 10) & (drift_df["window"].isin(day_labels))].copy()
    d20 = drift_df[(drift_df["signal"] == "delta_sir") & (drift_df["n_per_leg"] == 20) & (drift_df["window"].isin(day_labels))].copy()
    d10["d"] = d10["window"].str.replace("Day ", "").astype(int)
    d20["d"] = d20["window"].str.replace("Day ", "").astype(int)
    d10 = d10.sort_values("d")
    d20 = d20.sort_values("d")

    ax.axvspan(7.5, 10.5, color="#fef3c7", alpha=0.65, label="Days 8–10 (post-peak?)")
    ax.bar(d_x - 0.18, d10["long_vs_ew_bps"], width=0.34, color="#059669", alpha=0.72, label="N=10 Long-vs-EW")
    ax.bar(d_x + 0.18, d10["short_vs_ew_bps"], width=0.34, color="#dc2626", alpha=0.72, label="N=10 Short-vs-EW")
    ax.plot(d_x, d10["total_ls_bps"], color="#111827", marker="o", lw=1.8, label="N=10 Total L/S (bps)")
    ax.plot(d_x, d20["total_ls_bps"], color="#2563eb", marker="s", ls="--", lw=1.6, label="N=20 Total L/S (bps)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(d_x)
    ax.set_ylabel("Mean Incremental Daily Spread (bps)")
    ax.set_xlabel("Trading Day Held After Publication (Day 1 = T_pub+1 O->C)")
    ax.set_title("2. Incremental Day-by-Day Gross Drift (delta_sir, 2018–2021)")
    ax.legend(fontsize=7.2, loc="upper right", ncol=2)
    ax.grid(alpha=0.25, axis="y")

    # Panel 3: Leave-Top-K-Out Sharpe
    ax = axes[1, 0]
    scens = ["Full Tune", "Excl Top-1 Winner", "Excl Top-3 Winners", "Excl Top-5 Winners"]
    scen_lbls = ["Full", "Excl\nTop-1", "Excl\nTop-3", "Excl\nTop-5"]
    sx = np.arange(len(scens))
    for i, sp in enumerate(top5):
        vals = [
            float(lto_df[(lto_df["spec"] == sp) & (lto_df["scenario"] == sc)]["sharpe_excess"].iloc[0])
            for sc in scens
        ]
        ax.bar(sx + (i - 2) * w, vals, width=w, label=short_labels[sp], color=colors[i], alpha=0.9)
    ax.axhline(1.0, color="crimson", ls="--", lw=1.1, label="Target Sharpe = 1.0")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(sx)
    ax.set_xticklabels(scen_lbls)
    ax.set_ylabel("Excess Sharpe Ratio")
    ax.set_title("3. Single-Stock Concentration: Leave-Top-K-Out Sharpe")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25, axis="y")

    # Panel 4: Tune-Only Equity Curves (2018-2021)
    ax = axes[1, 1]
    for i, sp in enumerate(top5):
        ts = spec_results[sp]["ts_tune"]
        _assert_locked(ts, f"plot.{sp}")
        eq = (1.0 + ts["net_excess"]).cumprod()
        ax.plot(eq.index, eq.values, label=short_labels[sp], color=colors[i], lw=1.6)
    ax.axhline(1.0, color="gray", ls=":", lw=0.9)
    ax.set_ylabel("Cumulative Growth ($1, Pure L/S Excess)")
    ax.set_title("4. Tune-Only Cumulative Equity Curves (2018-01 -> 2021-12)")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=145)
    plt.close(fig)


def main() -> None:
    print("=== STAGE 1 IN-SAMPLE FORENSIC DIAGNOSTICS (2018-01-01 -> 2021-12-31) ===")
    print("HOLDOUT (2022-2026) STRICTLY LOCKED.\n")

    ib = pd.read_parquet(IBKR_DAILY_PATH)
    yf = pd.read_parquet(YF_SPLIT_CLOSE_PATH)
    sp = pd.read_parquet(AV_SPLITS_PATH)
    sh = pd.read_parquet(AV_SHARES_PATH)
    si = pd.read_parquet(FINRA_SI_PATH)
    cst = pd.read_csv(CONSTITUENTS_PATH)
    rates = pd.read_csv(FRED_RATES_PATH)
    kf = pd.read_parquet(KEN_FRENCH_PATH)
    kf["date"] = pd.to_datetime(kf["date"]).dt.normalize()
    kf_tune = kf[(kf["date"] >= TUNE_START_TS) & (kf["date"] <= TUNE_END_TS)].copy()
    _assert_locked(kf_tune, "kf_tune", date_col="date")

    # Build sector lookup from prepared si_events
    data = prepare_short_interest_dataset(ib, yf, sp, sh, si, cst, top_n=100)
    sec_src = data["si_events"][["symbol", "sector"]].dropna().drop_duplicates("symbol", keep="last")
    sector_map = dict(zip(sec_src["symbol"], sec_src["sector"]))

    specs = _build_stage1_specs()
    spec_results: dict[str, dict[str, Any]] = {}

    print("1) Running backtests and reconciling exact per-stock daily net P&L (Tune only) ...")
    for cfg in specs:
        res = run_short_interest_backtest(data, cfg, rates_df=rates)
        ts_tune, w_tune, s_net, s_long, s_short, tune_cycles = _compute_stock_net_pnl_tune(data, cfg, res)
        spec_results[cfg.name] = {
            "config": cfg,
            "ts_tune": ts_tune,
            "w_tune": w_tune,
            "stock_net_tune": s_net,
            "stock_long_net_tune": s_long,
            "stock_short_net_tune": s_short,
            "tune_cycles": tune_cycles,
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("\n2) Analysis A: Year-by-year & split-half stability ...")
    yr_df = run_analysis_a_yearly(spec_results, RESULTS_DIR)

    print("3) Analysis B: Stock concentration, Leave-Top-K-Out & sector attribution ...")
    conc_df, lto_df, sec_df = run_analysis_b_concentration_and_sectors(spec_results, sector_map, RESULTS_DIR)

    print("4) Analysis C: Day-by-day incremental drift (Days 1..10) ...")
    drift_df = run_analysis_c_daily_drift(data, RESULTS_DIR)

    print("5) Analysis D: Cycle overlap, churn & signal rank persistence ...")
    turn_df = run_analysis_d_turnover_and_persistence(spec_results, data, RESULTS_DIR)

    print("6) Analysis E: Full FF5 + MOM + ST_Rev factor loadings ...")
    ff_df = run_analysis_e_factors(spec_results, kf_tune, RESULTS_DIR)

    print("7) Plotting 2x2 diagnostic dashboard ...")
    make_dashboard_png(spec_results, yr_df, drift_df, lto_df, FIGURES_DIR / "stage1_diagnostics_dashboard.png")

    # Compact console summary
    print("\n--- YEARLY & SPLIT-HALF NET EXCESS RETURN (%) ---")
    piv_r = yr_df.pivot(index="spec", columns="slice", values="net_excess_ret") * 100.0
    print(piv_r[["2018", "2019", "2020", "2021", "2018-2019", "2020-2021", "2018-2021"]].round(2).to_string())

    print("\n--- YEARLY & SPLIT-HALF EXCESS SHARPE ---")
    piv_s = yr_df.pivot(index="spec", columns="slice", values="sharpe_excess")
    print(piv_s[["2018", "2019", "2020", "2021", "2018-2019", "2020-2021", "2018-2021"]].round(2).to_string())

    print("\n--- LEAVE-TOP-K-OUT SHARPE ---")
    piv_lto = lto_df.pivot(index="spec", columns="scenario", values="sharpe_excess")
    print(piv_lto[["Full Tune", "Excl Top-1 Winner", "Excl Top-3 Winners", "Excl Top-5 Winners", "Excl Top-3 Winners & Top-3 Losers"]].round(2).to_string())

    print("\n--- TOP 5 WINNERS (A_baseline_delta_sir_h10_eq) ---")
    print(
        conc_df[(conc_df["spec"] == "A_baseline_delta_sir_h10_eq") & (conc_df["rank"] <= 5)]
        [["rank_group", "rank", "symbol", "sector", "total_net_pct", "share_of_total_net_pct", "long_side_net_pct", "short_side_net_pct"]]
        .round(2).to_string(index=False)
    )

    print("\n--- DAY-BY-DAY DRIFT: delta_sir (N=10) ---")
    d10 = drift_df[(drift_df["signal"] == "delta_sir") & (drift_df["n_per_leg"] == 10)]
    print(d10[["window", "n_cycles", "total_ls_bps", "total_ls_tstat", "ls_hit_rate", "long_vs_ew_bps", "short_vs_ew_bps"]].round(2).to_string(index=False))

    print("\n--- TURNOVER & OVERLAP SUMMARY ---")
    ov = turn_df[turn_df["section"] == "portfolio_overlap"]
    print(ov[["name", "pct_long_stay_long", "pct_short_stay_short", "pct_flip_long_short", "pct_exit_to_flat", "annual_turnover", "tx_cost_ann_pct", "avg_gross_exp"]].round(2).to_string(index=False))

    print("\n--- SIGNAL RANK PERSISTENCE (delta_sir, Combined L+S) ---")
    spers = turn_df[(turn_df["section"] == "signal_persistence") & (turn_df["name"].str.contains("Combined"))]
    print(spers[["name", "n_cycle_pairs", "pct_still_top_n", "pct_still_top_n_p5", "pct_still_top_n_p10", "pct_still_top_n_p20", "pct_same_side_median", "spearman_rank_corr"]].round(2).to_string(index=False))

    print("\n--- FULL FF7 FACTOR LOADINGS (Tune 2018-2021) ---")
    cols = ["spec", "ff_alpha_ann", "ff_alpha_tstat", "ff_r2", "beta_Mkt-RF", "t_Mkt-RF", "beta_SMB", "beta_HML", "beta_RMW", "beta_CMA", "beta_MOM", "t_MOM", "beta_ST_Rev", "t_ST_Rev"]
    print(ff_df[[c for c in cols if c in ff_df.columns]].round(3).to_string(index=False))

    print("\n=== STAGE 1 COMPLETE (NO HOLDOUT DATA TOUCHED) ===")


if __name__ == "__main__":
    main()
