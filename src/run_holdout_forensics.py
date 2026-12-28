"""Post-Holdout Forensic Audit for U.S. Large-Cap Short-Interest L/S (STRICTLY NO RE-TUNING).

Evaluates ONLY the two frozen specs (`C_delta_sir_h10_n20` and `A_baseline_delta_sir_h10_eq`,
plus `C_delta_sir_h10_n20` at 2.5 bps/side all-in realistic auction cost for reporting).
Does NOT append to experiment_log.csv and does NOT test any new parameters.

Outputs:
  - outputs/holdout_yearly_regimes.csv
  - outputs/holdout_stock_concentration.csv
  - outputs/holdout_leave_top_out.csv
  - outputs/holdout_sector_attribution.csv
  - outputs/holdout_event_decay.csv
  - outputs/holdout_factor_loadings.csv
  - outputs/holdout_forensics_2022_2026.png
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

try:
    from .backtest_engine import (
        ShortInterestConfig,
        run_factor_regression,
        run_short_interest_backtest,
    )
    from .config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        FINRA_SI_PATH,
        FRED_RATES_PATH,
        HOLDOUT_END,
        HOLDOUT_START,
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
        run_factor_regression,
        run_short_interest_backtest,
    )
    from src.config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        FINRA_SI_PATH,
        FRED_RATES_PATH,
        HOLDOUT_END,
        HOLDOUT_START,
        IBKR_DAILY_PATH,
        KEN_FRENCH_PATH,
        FIGURES_DIR,
        RESULTS_DIR,
        TUNE_END,
        TUNE_START,
        YF_SPLIT_CLOSE_PATH,
    )
    from src.data_prep import prepare_short_interest_dataset


def _cagr(r: pd.Series | np.ndarray) -> float:
    a = np.asarray(r, dtype=float)
    eq = float(np.prod(1.0 + a))
    yrs = len(a) / 252.0
    return float(eq ** (1.0 / yrs) - 1.0) if yrs > 0 and eq > 0 else -1.0


def _sharpe(r: pd.Series | np.ndarray) -> float:
    a = np.asarray(r, dtype=float)
    sd = float(np.std(a, ddof=1))
    return float(np.mean(a) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0


def _max_dd(r: pd.Series | np.ndarray) -> float:
    eq = np.cumprod(1.0 + np.asarray(r, dtype=float))
    return float(np.min(eq / np.maximum.accumulate(eq) - 1.0))


def _reconstruct_open_adj_and_cycles(
    data: dict[str, pd.DataFrame],
    cfg: ShortInterestConfig,
    held_w_full: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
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
        e_idx = p_idx + 1 if cfg.entry_exec == "t_pub_p1_open" else p_idx + 2
        use_open_entry = cfg.entry_exec in ("t_pub_p1_open", "t_pub_p2_open")
        if e_idx >= n_t:
            continue

        grp = si[(si["publicationDate"] == pub_dt) & (si["in_top100_pit"])].copy()
        if len(grp) < 2 * cfg.n_per_leg:
            continue
        grp["sig"] = grp[cfg.signal_col].astype(float)
        grp = grp.dropna(subset=["sig"]).copy()
        c_idx_all = syms.get_indexer(grp["symbol"])
        valid_px = np.isfinite(cl_arr[e_idx, c_idx_all]) & np.isfinite(op_arr[e_idx, c_idx_all])
        grp = grp.iloc[np.flatnonzero(valid_px)]
        if len(grp) < 2 * cfg.n_per_leg:
            continue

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

        cycles.append({
            "pub_dt": pub_dt,
            "e_dt": dates[e_idx],
            "last_dt": dates[end_idx - 1],
        })
    return entry_open_adj_mat, cycles


def _compute_stock_pnl_matrices(
    data: dict[str, pd.DataFrame],
    cfg: ShortInterestConfig,
    res: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    close_px = data["close"]
    dates = close_px.index
    syms = close_px.columns
    cc_arr = close_px.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)

    held_w_full = res["held_weights"].to_numpy(dtype=float)
    dw_full = np.diff(held_w_full, axis=0, prepend=0.0)
    entry_open_adj_mat, cycles = _reconstruct_open_adj_and_cycles(data, cfg, held_w_full)

    tx_rate = (cfg.comm_bps_per_side + cfg.slippage_bps_per_side) / 10_000.0
    borrow_daily = (cfg.borrow_bps_ann / 10_000.0) / 252.0
    gross_mat = held_w_full * cc_arr + entry_open_adj_mat
    tx_mat = np.abs(dw_full) * tx_rate
    borrow_mat = np.abs(np.minimum(held_w_full, 0.0)) * borrow_daily
    net_mat = gross_mat - tx_mat - borrow_mat

    prev_w_full = np.vstack([np.zeros((1, held_w_full.shape[1])), held_w_full[:-1, :]])
    side_ref = np.where(np.abs(held_w_full) > 1e-12, held_w_full, prev_w_full)
    long_net_mat = np.where(side_ref > 0, gross_mat - tx_mat, 0.0)
    short_net_mat = np.where(side_ref < 0, gross_mat - tx_mat - borrow_mat, 0.0)

    s_net = pd.DataFrame(net_mat, index=dates, columns=syms)
    s_long = pd.DataFrame(long_net_mat, index=dates, columns=syms)
    s_short = pd.DataFrame(short_net_mat, index=dates, columns=syms)
    w_df = pd.DataFrame(held_w_full, index=dates, columns=syms)

    max_diff = float(np.abs(s_net.loc[TUNE_START:HOLDOUT_END].sum(axis=1) - res["timeseries"].loc[TUNE_START:HOLDOUT_END, "net_excess"]).max())
    print(f"  [Reconcile] {cfg.name:36s} max_abs_diff = {max_diff:.3e}")
    assert max_diff < 1e-9, f"Holdout reconciliation FAILED for {cfg.name}: {max_diff:.3e}"
    return s_net, s_long, s_short, w_df, cycles


def _run_yearly_regimes(spec_bundles: dict[str, dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    slices = [
        ("2018", "2018-01-01", "2018-12-31", True),
        ("2019", "2019-01-01", "2019-12-31", True),
        ("2020", "2020-01-01", "2020-12-31", True),
        ("2021", "2021-01-01", "2021-12-31", True),
        ("2022", "2022-01-01", "2022-12-31", True),
        ("2023", "2023-01-01", "2023-12-31", True),
        ("2024", "2024-01-01", "2024-12-31", True),
        ("2025", "2025-01-01", "2025-12-31", True),
        ("2026", "2026-01-01", HOLDOUT_END, True),
        ("Pre-T+1 OOS", "2022-01-01", "2024-05-27", False),
        ("Post-T+1 OOS", "2024-05-28", HOLDOUT_END, False),
        ("TUNE (2018-2021)", TUNE_START, TUNE_END, False),
        ("HOLDOUT (2022-2026)", HOLDOUT_START, HOLDOUT_END, False),
        ("FULL 9Y (2018-2026)", TUNE_START, HOLDOUT_END, False),
    ]
    rows = []
    for nm, b in spec_bundles.items():
        ts = b["ts"]
        cycles = b["cycles"]
        cyc_df = pd.DataFrame([
            {
                "e_dt": c["e_dt"],
                "cyc_net_ret": float((1.0 + ts.loc[c["e_dt"]:c["last_dt"], "net_excess"]).prod() - 1.0),
            }
            for c in cycles
            if pd.Timestamp(TUNE_START) <= c["e_dt"] <= pd.Timestamp(HOLDOUT_END)
        ])
        for label, s_dt, e_dt, is_tot in slices:
            sub = ts.loc[s_dt:e_dt]
            yrs = len(sub) / 252.0
            ret_fn = (lambda r: float((1.0 + r).prod() - 1.0)) if is_tot else _cagr
            active = sub["gross_exposure"] > 0.1
            m_rets = sub["net_excess"].resample("ME").apply(lambda x: float((1.0 + x).prod() - 1.0))
            c_sub = cyc_df[(cyc_df["e_dt"] >= pd.Timestamp(s_dt)) & (cyc_df["e_dt"] <= pd.Timestamp(e_dt))]
            rows.append({
                "spec": nm,
                "slice": label,
                "metric_type": "total_return" if is_tot else "cagr",
                "days": int(len(sub)),
                "n_cycles": int(len(c_sub)),
                "net_excess_ret": ret_fn(sub["net_excess"]),
                "total_ret_with_cash": ret_fn(sub["total_ret"]),
                "tbill_ret": ret_fn(sub["rf_daily"]),
                "gross_ret": ret_fn(sub["gross_excess"]),
                "ann_vol": float(sub["net_excess"].std(ddof=1) * np.sqrt(252.0)),
                "sharpe_excess": _sharpe(sub["net_excess"]),
                "max_dd_excess": _max_dd(sub["net_excess"]),
                "long_vs_ew_ann": float(((sub.loc[active, "long_leg_gross"] - sub.loc[active, "ew_top100"]).sum()) / yrs),
                "short_vs_ew_ann": float(((sub.loc[active, "short_leg_gross"] + sub.loc[active, "ew_top100"]).sum()) / yrs),
                "tx_cost_ann": float(sub["tx_cost"].sum() / yrs),
                "worst_month_ret": float(m_rets.min()) if len(m_rets) else np.nan,
                "cycle_win_rate": float((c_sub["cyc_net_ret"] > 0).mean()) if len(c_sub) else np.nan,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "holdout_yearly_regimes.csv", index=False)
    return df


def _run_holdout_concentration(
    spec_bundles: dict[str, dict[str, Any]],
    sector_map: dict[str, str],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    conc_rows, lto_rows, sec_rows = [], [], []
    for nm in ("C_delta_sir_h10_n20", "A_baseline_delta_sir_h10_eq"):
        b = spec_bundles[nm]
        s_net = b["s_net"].loc[HOLDOUT_START:HOLDOUT_END]
        s_long = b["s_long"].loc[HOLDOUT_START:HOLDOUT_END]
        s_short = b["s_short"].loc[HOLDOUT_START:HOLDOUT_END]
        w_oos = b["w_df"].loc[HOLDOUT_START:HOLDOUT_END]

        tot_sym = s_net.sum(axis=0)
        long_sym = s_long.sum(axis=0)
        short_sym = s_short.sum(axis=0)
        d_l = (w_oos > 1e-12).sum(axis=0)
        d_s = (w_oos < -1e-12).sum(axis=0)
        tot_spec = float(tot_sym.sum())

        sym_df = pd.DataFrame({
            "symbol": tot_sym.index,
            "sector": [sector_map.get(s, "Unknown") for s in tot_sym.index],
            "total_net_pct": tot_sym.values * 100.0,
            "long_side_net_pct": long_sym.values * 100.0,
            "short_side_net_pct": short_sym.values * 100.0,
            "days_held_long": d_l.values,
            "days_held_short": d_s.values,
        })
        held = sym_df[(sym_df["days_held_long"] > 0) | (sym_df["days_held_short"] > 0)].copy()
        top10 = held.sort_values("total_net_pct", ascending=False).head(10).copy()
        top10.insert(0, "rank_group", "top_winner")
        top10.insert(1, "rank", np.arange(1, len(top10) + 1))
        bot10 = held.sort_values("total_net_pct", ascending=True).head(10).copy()
        bot10.insert(0, "rank_group", "top_loser")
        bot10.insert(1, "rank", np.arange(1, len(bot10) + 1))
        part = pd.concat([top10, bot10], ignore_index=True)
        part.insert(0, "spec", nm)
        conc_rows.append(part)

        desc = tot_sym.sort_values(ascending=False).index.tolist()
        asc = tot_sym.sort_values(ascending=True).index.tolist()
        for sc_name, excl in [
            ("Full OOS", []),
            ("Excl Top-1 Winner", desc[:1]),
            ("Excl Top-3 Winners", desc[:3]),
            ("Excl Top-5 Winners", desc[:5]),
            ("Excl Top-1 Loser", asc[:1]),
            ("Excl Top-3 Losers", asc[:3]),
            ("Excl Top-5 Losers", asc[:5]),
            ("Excl Top-3 Winners & Top-3 Losers", list(set(desc[:3] + asc[:3]))),
        ]:
            adj = s_net.drop(columns=excl).sum(axis=1) if excl else s_net.sum(axis=1)
            lto_rows.append({
                "spec": nm,
                "scenario": sc_name,
                "excluded_symbols": ",".join(sorted(excl)),
                "net_excess_cagr": _cagr(adj),
                "ann_vol": float(adj.std(ddof=1) * np.sqrt(252.0)),
                "sharpe_excess": _sharpe(adj),
                "max_dd_excess": _max_dd(adj),
                "total_net_sum_pct": float(adj.sum() * 100.0),
            })

        sec_df = pd.DataFrame({
            "sector": [sector_map.get(s, "Unknown") for s in tot_sym.index],
            "total_net_pct": tot_sym.values * 100.0,
            "long_net_pct": long_sym.values * 100.0,
            "short_net_pct": short_sym.values * 100.0,
            "avg_gross_w": np.abs(w_oos).mean(axis=0).values,
            "avg_net_w": w_oos.mean(axis=0).values,
        }).groupby("sector", as_index=False).sum().sort_values("total_net_pct", ascending=False)
        sec_df.insert(0, "spec", nm)
        sec_df["tot_spec_net_pct"] = tot_spec * 100.0
        sec_rows.append(sec_df)

    conc_df = pd.concat(conc_rows, ignore_index=True)
    lto_df = pd.DataFrame(lto_rows)
    sec_out = pd.concat(sec_rows, ignore_index=True)
    conc_df.to_csv(out_dir / "holdout_stock_concentration.csv", index=False)
    lto_df.to_csv(out_dir / "holdout_leave_top_out.csv", index=False)
    sec_out.to_csv(out_dir / "holdout_sector_attribution.csv", index=False)
    return conc_df, lto_df, sec_out


def _run_holdout_event_decay(data: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    open_px = data["open"]
    close_px = data["close"]
    t100_mask = data["top100_mask"]
    si = data["si_events"]
    dates = close_px.index
    syms = close_px.columns
    op_arr = open_px.to_numpy(dtype=float)
    cl_arr = close_px.to_numpy(dtype=float)
    ovn_arr = (open_px / close_px.shift(1) - 1.0).to_numpy(dtype=float)
    t100_lag = t100_mask.shift(1).fillna(False).to_numpy(dtype=bool)

    rows = []
    for sample_lbl, dt_lo, dt_hi in [
        ("TUNE (2018-2021)", TUNE_START, TUNE_END),
        ("HOLDOUT (2022-2026)", HOLDOUT_START, HOLDOUT_END),
    ]:
        si_s = si[(si["publicationDate"] >= dt_lo) & (si["publicationDate"] <= dt_hi) & (si["in_top100_pit"])]
        for n_leg in (20, 10):
            pre_pub, ovn = [], []
            cum_ls: dict[int, list[float]] = {h: [] for h in range(1, 11)}
            cum_l_ex: dict[int, list[float]] = {h: [] for h in range(1, 11)}
            cum_s_ex: dict[int, list[float]] = {h: [] for h in range(1, 11)}
            d8_10 = []
            for pub_dt, grp in si_s.groupby("publicationDate"):
                if pub_dt not in dates:
                    continue
                p_i = int(dates.get_loc(pub_dt))
                s_dt = grp["settle_tday"].iloc[0]
                s_i = int(dates.get_loc(s_dt))
                if p_i + 10 >= len(dates):
                    continue
                g = grp.dropna(subset=["delta_sir"]).sort_values("delta_sir", ascending=True)
                if len(g) < 2 * n_leg:
                    continue
                l_c = syms.get_indexer(g.head(n_leg)["symbol"])
                s_c = syms.get_indexer(g.tail(n_leg)["symbol"])

                pre_pub.append(float(np.nanmean(cl_arr[p_i, l_c] / cl_arr[s_i, l_c] - 1.0) - np.nanmean(cl_arr[p_i, s_c] / cl_arr[s_i, s_c] - 1.0)))
                ovn.append(float(np.nanmean(ovn_arr[p_i + 1, l_c]) - np.nanmean(ovn_arr[p_i + 1, s_c])))
                ew_mask = t100_lag[p_i + 1]
                for h in range(1, 11):
                    r_l = float(np.nanmean(cl_arr[p_i + h, l_c] / op_arr[p_i + 1, l_c] - 1.0))
                    r_s = float(np.nanmean(cl_arr[p_i + h, s_c] / op_arr[p_i + 1, s_c] - 1.0))
                    r_ew = float(np.nanmean(cl_arr[p_i + h, ew_mask] / op_arr[p_i + 1, ew_mask] - 1.0)) if ew_mask.any() else np.nan
                    cum_ls[h].append(r_l - r_s)
                    cum_l_ex[h].append(r_l - r_ew)
                    cum_s_ex[h].append(-(r_s - r_ew))
                d8_10.append(cum_ls[10][-1] - cum_ls[7][-1])

            def _st(arr: list[float]) -> tuple[float, float, float]:
                a = np.asarray(arr, dtype=float)
                a = a[np.isfinite(a)]
                if len(a) < 5:
                    return np.nan, np.nan, np.nan
                mu = float(a.mean())
                se = float(a.std(ddof=1) / np.sqrt(len(a)))
                return mu * 1e4, (mu / se if se > 1e-12 else np.nan), float((a > 0).mean())

            mu, t, hr = _st(pre_pub)
            rows.append({"sample": sample_lbl, "n_per_leg": n_leg, "window": "PrePub (T_settle->T_pub)", "horizon_d": -1, "n_cycles": len(pre_pub), "mean_bps": mu, "t_stat": t, "hit_rate": hr, "long_vs_ew_bps": np.nan, "short_vs_ew_bps": np.nan})
            mu, t, hr = _st(ovn)
            rows.append({"sample": sample_lbl, "n_per_leg": n_leg, "window": "Overnight (T_pub C->+1 O)", "horizon_d": 0, "n_cycles": len(ovn), "mean_bps": mu, "t_stat": t, "hit_rate": hr, "long_vs_ew_bps": np.nan, "short_vs_ew_bps": np.nan})
            for h in range(1, 11):
                mu, t, hr = _st(cum_ls[h])
                rows.append({
                    "sample": sample_lbl, "n_per_leg": n_leg, "window": f"Cum Day 1..{h}", "horizon_d": h,
                    "n_cycles": len(cum_ls[h]), "mean_bps": mu, "t_stat": t, "hit_rate": hr,
                    "long_vs_ew_bps": float(np.nanmean(cum_l_ex[h]) * 1e4),
                    "short_vs_ew_bps": float(np.nanmean(cum_s_ex[h]) * 1e4),
                })
            mu, t, hr = _st(d8_10)
            rows.append({"sample": sample_lbl, "n_per_leg": n_leg, "window": "Day 8..10 Incr", "horizon_d": 99, "n_cycles": len(d8_10), "mean_bps": mu, "t_stat": t, "hit_rate": hr, "long_vs_ew_bps": np.nan, "short_vs_ew_bps": np.nan})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "holdout_event_decay.csv", index=False)
    return df


def _run_factor_table(spec_bundles: dict[str, dict[str, Any]], kf_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for nm, b in spec_bundles.items():
        ts = b["ts"]
        for lbl, lo, hi in [
            ("TUNE_2018_2021", TUNE_START, TUNE_END),
            ("HOLDOUT_2022_2026", HOLDOUT_START, HOLDOUT_END),
            ("FULL_9Y_2018_2026", TUNE_START, HOLDOUT_END),
        ]:
            ff = run_factor_regression(ts.loc[lo:hi, "net_excess"], kf_df)
            rows.append({"spec": nm, "sample": lbl, **ff})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "holdout_factor_loadings.csv", index=False)
    return df


def _plot_dashboard(
    spec_bundles: dict[str, dict[str, Any]],
    yr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    lto_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8))
    fig.suptitle(
        "U.S. Large-Cap Short-Interest Study: 5-Year Out-of-Sample Holdout Audit (2022–2026)  |  VERDICT: REJECTED",
        fontsize=13.5, fontweight="bold", y=0.98, color="#991b1b",
    )

    # Panel 1: Year-by-year Net Excess Return (2018-2026)
    ax = axes[0, 0]
    years = [str(y) for y in range(2018, 2027)]
    x = np.arange(len(years))
    ax.axvspan(3.5, 8.5, color="#fee2e2", alpha=0.45, label="Holdout (2022–2026)")
    specs = [
        ("C_delta_sir_h10_n20_opt_2bp_35b", "N=20 h=10 (2.5bp/side)", "#059669"),
        ("C_delta_sir_h10_n20", "N=20 h=10 (5.5bp/side)", "#2563eb"),
        ("A_baseline_delta_sir_h10_eq", "Baseline N=10 (5.5bp)", "#dc2626"),
    ]
    bw = 0.25
    for i, (nm, lbl, col) in enumerate(specs):
        vals = [float(yr_df[(yr_df["spec"] == nm) & (yr_df["slice"] == y)]["net_excess_ret"].iloc[0]) * 100.0 for y in years]
        ax.bar(x + (i - 1) * bw, vals, width=bw, color=col, alpha=0.9, label=lbl)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(3.5, color="#991b1b", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("Annual Net Excess Return (%)")
    ax.set_title("1. Year-by-Year Net Excess Return (Tune 2018–21 vs Holdout 2022–26)")
    ax.legend(fontsize=7.6, loc="lower left")
    ax.grid(alpha=0.25, axis="y")

    # Panel 2: Holdout-Only Equity Curves (2022-2026)
    ax = axes[0, 1]
    for nm, lbl, col, ls in [
        ("C_delta_sir_h10_n20", "N=20 h=10 Pure L/S (5.5bp)", "#2563eb", "-"),
        ("C_delta_sir_h10_n20_opt_2bp_35b", "N=20 h=10 Pure L/S (2.5bp)", "#059669", "-"),
        ("A_baseline_delta_sir_h10_eq", "Baseline N=10 Pure L/S (5.5bp)", "#dc2626", "-"),
    ]:
        ts_oos = spec_bundles[nm]["ts"].loc[HOLDOUT_START:HOLDOUT_END]
        eq_ex = (1.0 + ts_oos["net_excess"]).cumprod()
        ax.plot(eq_ex.index, eq_ex.values, color=col, ls=ls, lw=1.8, label=lbl)
    ts_ref = spec_bundles["C_delta_sir_h10_n20"]["ts"].loc[HOLDOUT_START:HOLDOUT_END]
    ax.plot(ts_ref.index, (1.0 + ts_ref["rf_daily"]).cumprod().values, color="gray", ls="--", lw=1.4, label="3M T-Bills (DGS3MO)")
    ax.plot(ts_ref.index, (1.0 + ts_ref["total_ret"]).cumprod().values, color="#1d4ed8", ls=":", lw=1.4, label="N=20 Total w/ IBKR Cash (5.5bp)")
    ax.axhline(1.0, color="black", lw=0.6, alpha=0.5)
    ax.set_ylabel("Cumulative Growth ($1 from 2022-01)")
    ax.set_title("2. Holdout Equity Curves (2022-01 → 2026-12)")
    ax.legend(fontsize=7.4, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel 3: Tune vs Holdout Event-Time Drift (delta_sir N=20)
    ax = axes[1, 0]
    for samp, col, mkr in [("TUNE (2018-2021)", "#059669", "o"), ("HOLDOUT (2022-2026)", "#dc2626", "s")]:
        sub = ev_df[(ev_df["sample"] == samp) & (ev_df["n_per_leg"] == 20) & (ev_df["horizon_d"].between(1, 10))].sort_values("horizon_d")
        ax.plot(sub["horizon_d"], sub["mean_bps"], color=col, marker=mkr, lw=2.0, label=f"{samp} (n={int(sub['n_cycles'].iloc[0])} cyc)")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(22, color="gray", ls="--", lw=1.0, label="~22 bps RT cost (5.5bp/side × 2 legs)")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Trading Days Held After Publication (T_pub+1 Open → +h Close)")
    ax.set_ylabel("Cumulative Gross L/S Spread (bps)")
    ax.set_title("3. Post-Publication Drift Reversed in Holdout (delta_sir, N=20)")
    ax.legend(fontsize=8.0, loc="best")
    ax.grid(alpha=0.25)

    # Panel 4: Holdout Leave-Top-K-Out Sharpe
    ax = axes[1, 1]
    scens = ["Full OOS", "Excl Top-1 Winner", "Excl Top-3 Winners", "Excl Top-3 Losers", "Excl Top-3 Winners & Top-3 Losers"]
    lbls = ["Full\nOOS", "Excl\nTop-1 W", "Excl\nTop-3 W", "Excl\nTop-3 L", "Sym\nExcl-3"]
    sx = np.arange(len(scens))
    for i, (nm, s_lbl, col) in enumerate([
        ("C_delta_sir_h10_n20", "N=20 h=10 (5.5bp)", "#2563eb"),
        ("A_baseline_delta_sir_h10_eq", "Baseline N=10 (5.5bp)", "#dc2626"),
    ]):
        vals = [float(lto_df[(lto_df["spec"] == nm) & (lto_df["scenario"] == sc)]["sharpe_excess"].iloc[0]) for sc in scens]
        ax.bar(sx + (i - 0.5) * 0.34, vals, width=0.32, color=col, alpha=0.9, label=s_lbl)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(sx)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Holdout Excess Sharpe (2022–2026)")
    ax.set_title("4. Holdout Trim Audit: Failure Is Broad-Based, Not One Outlier")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(alpha=0.25, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=145)
    plt.close(fig)


def main() -> None:
    print("=== POST-HOLDOUT FORENSIC AUDIT (NO RE-TUNING) ===\n")
    ib = pd.read_parquet(IBKR_DAILY_PATH)
    yf = pd.read_parquet(YF_SPLIT_CLOSE_PATH)
    sp = pd.read_parquet(AV_SPLITS_PATH)
    sh = pd.read_parquet(AV_SHARES_PATH)
    si = pd.read_parquet(FINRA_SI_PATH)
    cst = pd.read_csv(CONSTITUENTS_PATH)
    rates = pd.read_csv(FRED_RATES_PATH)
    kf = pd.read_parquet(KEN_FRENCH_PATH)
    kf["date"] = pd.to_datetime(kf["date"]).dt.normalize()

    data = prepare_short_interest_dataset(ib, yf, sp, sh, si, cst, top_n=100)
    sec_src = data["si_events"][["symbol", "sector"]].dropna().drop_duplicates("symbol", keep="last")
    sector_map = dict(zip(sec_src["symbol"], sec_src["sector"]))

    frozen_cfgs = [
        ShortInterestConfig(name="C_delta_sir_h10_n20", signal_col="delta_sir", n_per_leg=20, hold_days=10, weighting="equal"),
        ShortInterestConfig(name="C_delta_sir_h10_n20_opt_2bp_35b", signal_col="delta_sir", n_per_leg=20, hold_days=10, weighting="equal", slippage_bps_per_side=2.0, borrow_bps_ann=35.0),
        ShortInterestConfig(name="A_baseline_delta_sir_h10_eq", signal_col="delta_sir", n_per_leg=10, hold_days=10, weighting="equal"),
    ]

    spec_bundles: dict[str, dict[str, Any]] = {}
    print("1) Reconciling per-stock P&L (2018-2026) ...")
    for cfg in frozen_cfgs:
        res = run_short_interest_backtest(data, cfg, rates_df=rates)
        s_net, s_long, s_short, w_df, cycles = _compute_stock_pnl_matrices(data, cfg, res)
        spec_bundles[cfg.name] = {
            "config": cfg,
            "ts": res["timeseries"],
            "s_net": s_net,
            "s_long": s_long,
            "s_short": s_short,
            "w_df": w_df,
            "cycles": cycles,
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    yr_df = _run_yearly_regimes(spec_bundles, RESULTS_DIR)
    conc_df, lto_df, sec_df = _run_holdout_concentration(spec_bundles, sector_map, RESULTS_DIR)
    ev_df = _run_holdout_event_decay(data, RESULTS_DIR)
    ff_df = _run_factor_table(spec_bundles, kf, RESULTS_DIR)
    _plot_dashboard(spec_bundles, yr_df, ev_df, lto_df, FIGURES_DIR / "holdout_forensics_2022_2026.png")

    print("\n--- YEAR-BY-YEAR & REGIME NET EXCESS RETURN (%) ---")
    piv = (yr_df.pivot(index="slice", columns="spec", values="net_excess_ret") * 100.0).round(2)
    order = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "Pre-T+1 OOS", "Post-T+1 OOS", "TUNE (2018-2021)", "HOLDOUT (2022-2026)", "FULL 9Y (2018-2026)"]
    print(piv.reindex(order).to_string())

    print("\n--- HOLDOUT LEAVE-TOP-K-OUT SHARPE ---")
    print(lto_df.pivot(index="spec", columns="scenario", values="sharpe_excess").round(2).to_string())

    print("\n--- TOP 10 HOLDOUT LOSERS & TOP 5 WINNERS (C_delta_sir_h10_n20) ---")
    c20 = conc_df[conc_df["spec"] == "C_delta_sir_h10_n20"]
    print(pd.concat([c20[c20["rank_group"] == "top_winner"].head(5), c20[c20["rank_group"] == "top_loser"].head(10)])[["rank_group", "rank", "symbol", "sector", "total_net_pct", "long_side_net_pct", "short_side_net_pct", "days_held_long", "days_held_short"]].round(2).to_string(index=False))

    print("\n--- HOLDOUT SECTOR ATTRIBUTION (C_delta_sir_h10_n20) ---")
    print(sec_df[sec_df["spec"] == "C_delta_sir_h10_n20"][["sector", "total_net_pct", "long_net_pct", "short_net_pct", "avg_gross_w"]].round(2).to_string(index=False))

    print("\n--- EVENT-TIME DECAY: TUNE vs HOLDOUT (delta_sir, N=20) ---")
    e20 = ev_df[ev_df["n_per_leg"] == 20]
    print(e20[e20["horizon_d"].isin([-1, 0, 1, 3, 5, 7, 10, 99])][["sample", "window", "n_cycles", "mean_bps", "t_stat", "hit_rate", "long_vs_ew_bps", "short_vs_ew_bps"]].round(2).to_string(index=False))

    print("\n--- FF7 FACTOR LOADINGS (TUNE / HOLDOUT / FULL) ---")
    cols = ["spec", "sample", "n_obs", "ff_alpha_ann", "ff_alpha_tstat", "ff_r2", "beta_Mkt-RF", "t_Mkt-RF", "beta_MOM", "t_MOM", "beta_ST_Rev", "t_ST_Rev"]
    print(ff_df[[c for c in cols if c in ff_df.columns]].round(3).to_string(index=False))

    print("\n=== FORENSIC AUDIT COMPLETE ===")


if __name__ == "__main__":
    main()
