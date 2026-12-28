"""Stage 2 Tune-Only Controlled Optimization, Plateau Check & Cost Stress (U.S. Large-Cap Short-Interest L/S).

Strictly restricted to 2018-01-01 -> 2021-12-31. Holdout (2022-2026) is 100% LOCKED.
Outputs:
  - outputs/stage2_tune_matrix.csv
  - outputs/stage2_cost_stress.csv
  - outputs/stage2_optimization_dashboard.png
  - outputs/experiment_log.csv (idempotently updated with new stage2_* rows)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .backtest_engine import (
        ShortInterestConfig,
        _compute_rank_blend_sir_log,
        _orthogonalize_signal,
        append_experiment_log,
        compute_performance_metrics,
        run_short_interest_backtest,
    )
    from .config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        EXPERIMENT_LOG_CSV,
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
        _compute_rank_blend_sir_log,
        _orthogonalize_signal,
        append_experiment_log,
        compute_performance_metrics,
        run_short_interest_backtest,
    )
    from src.config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        EXPERIMENT_LOG_CSV,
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


def _assert_locked(obj: pd.DataFrame | pd.Series, label: str, date_col: str | None = None) -> None:
    max_dt = pd.to_datetime(obj[date_col]).max() if date_col else pd.to_datetime(obj.index).max()
    assert max_dt <= HARD_LOCK_TS, f"HOLDOUT LOCK VIOLATION in {label}: {max_dt} > {HARD_LOCK_TS}"


def _cagr(r: pd.Series | np.ndarray) -> float:
    arr = np.asarray(r, dtype=float)
    eq = float(np.prod(1.0 + arr))
    yrs = len(arr) / 252.0
    return float(eq ** (1.0 / yrs) - 1.0) if yrs > 0 and eq > 0 else -1.0


def _sharpe(r: pd.Series | np.ndarray) -> float:
    arr = np.asarray(r, dtype=float)
    sd = float(np.std(arr, ddof=1))
    return float(np.mean(arr) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0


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
    tune_cycles: list[dict[str, Any]] = []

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
        elif cfg.signal_col == "rank_blend_sir_log":
            grp["sig"] = _compute_rank_blend_sir_log(grp)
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

        e_dt = dates[e_idx]
        last_dt = dates[end_idx - 1]
        if TUNE_START_TS <= e_dt <= TUNE_END_TS:
            tune_cycles.append({"e_dt": e_dt, "last_dt": min(last_dt, TUNE_END_TS)})

    return entry_open_adj_mat, tune_cycles


def _evaluate_spec_tune(
    data: dict[str, pd.DataFrame],
    rates: pd.DataFrame,
    kf_tune: pd.DataFrame,
    cfg: ShortInterestConfig,
    group_tag: str,
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Run one spec, assert Holdout lock + exact per-stock P&L reconciliation, return row + metrics + ts_tune."""
    res = run_short_interest_backtest(data, cfg, rates_df=rates)
    ts_full = res["timeseries"]
    held_w_full = res["held_weights"].to_numpy(dtype=float)
    dates = data["close"].index
    syms = data["close"].columns

    # Full metrics strictly in Tune window
    m = compute_performance_metrics(ts_full, TUNE_START, TUNE_END, label="TUNE", kf_df=kf_tune)

    # Reconciled per-stock daily net P&L
    cc_arr = data["close"].pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    dw_full = np.diff(held_w_full, axis=0, prepend=0.0)
    entry_open_adj_mat, tune_cycles = _reconstruct_open_adj_and_cycles(data, cfg, held_w_full)

    tx_rate = (cfg.comm_bps_per_side + cfg.slippage_bps_per_side) / 10_000.0
    borrow_daily_rate = (cfg.borrow_bps_ann / 10_000.0) / 252.0
    net_mat = (
        held_w_full * cc_arr
        + entry_open_adj_mat
        - np.abs(dw_full) * tx_rate
        - np.abs(np.minimum(held_w_full, 0.0)) * borrow_daily_rate
    )

    mask = (dates >= TUNE_START_TS) & (dates <= TUNE_END_TS)
    t_dates = dates[mask]
    ts_tune = ts_full.loc[t_dates].copy()
    stock_net_tune = pd.DataFrame(net_mat[mask], index=t_dates, columns=syms)

    _assert_locked(ts_tune, f"{cfg.name}.ts_tune")
    _assert_locked(stock_net_tune, f"{cfg.name}.stock_net_tune")

    max_diff = float(np.abs(stock_net_tune.sum(axis=1) - ts_tune["net_excess"]).max())
    assert max_diff < 1e-9, f"Per-stock reconciliation FAILED for {cfg.name}: {max_diff:.3e}"

    # Leave-Top-K-Out forensics
    tot_by_sym = stock_net_tune.sum(axis=0)
    total_spec_net = float(tot_by_sym.sum())
    desc = tot_by_sym.sort_values(ascending=False).index.tolist()
    asc = tot_by_sym.sort_values(ascending=True).index.tolist()
    top3 = desc[:3]
    bot3 = asc[:3]
    top3_sum = float(tot_by_sym.loc[top3].sum())
    top3_share_pct = (top3_sum / total_spec_net * 100.0) if abs(total_spec_net) > 1e-12 else np.nan

    ex1 = stock_net_tune.drop(columns=desc[:1]).sum(axis=1)
    ex3 = stock_net_tune.drop(columns=top3).sum(axis=1)
    ex3_sym = stock_net_tune.drop(columns=list(set(top3 + bot3))).sum(axis=1)

    # Yearly & split-half metrics
    yr_map: dict[str, tuple[float, float]] = {}
    for y in ("2018", "2019", "2020", "2021"):
        s = ts_tune.loc[f"{y}-01-01":f"{y}-12-31", "net_excess"]
        yr_map[y] = (float((1.0 + s).prod() - 1.0), _sharpe(s))
    sr_h1 = _sharpe(ts_tune.loc["2018-01-01":"2019-12-31", "net_excess"])
    sr_h2 = _sharpe(ts_tune.loc["2020-01-01":"2021-12-31", "net_excess"])
    n_pos_years = sum(1 for y in ("2018", "2019", "2020", "2021") if yr_map[y][0] > 0.0)

    m_rets = ts_tune["net_excess"].resample("ME").apply(lambda x: float((1.0 + x).prod() - 1.0))
    worst_month = float(m_rets.min())

    cyc_rets = [
        float((1.0 + ts_tune.loc[c["e_dt"]:c["last_dt"], "net_excess"]).prod() - 1.0)
        for c in tune_cycles
    ]
    cyc_win = float(np.mean([r > 0 for r in cyc_rets])) if cyc_rets else np.nan

    row: dict[str, Any] = {
        "group": group_tag,
        "name": cfg.name,
        "signal_col": cfg.signal_col,
        "n_per_leg": cfg.n_per_leg,
        "hold_days": cfg.hold_days,
        "weighting": cfg.weighting,
        "entry_exec": cfg.entry_exec,
        "reconcile_max_diff": max_diff,
        "gross_cagr": m["gross_cagr"],
        "net_excess_cagr": m["net_excess_cagr"],
        "total_cagr_with_ibkr_cash": m["total_cagr_with_ibkr_cash"],
        "ann_vol": m["ann_vol"],
        "sharpe_excess": m["sharpe_excess"],
        "sortino": m["sortino"],
        "calmar_excess": m["calmar_excess"],
        "max_dd_excess": m["max_dd_excess"],
        "ff7_alpha_ann": m["ff7_alpha_ann"],
        "ff7_alpha_tstat": m["ff7_alpha_tstat"],
        "long_leg_alpha_ann": m["long_leg_alpha_ann"],
        "short_leg_alpha_ann": m["short_leg_alpha_ann"],
        "annual_turnover": m["annual_turnover"],
        "trades_per_year": m["trades_per_year"],
        "tx_cost_ann": m["tx_cost_ann"],
        "borrow_cost_ann": m["borrow_cost_ann"],
        "avg_gross_exp": m["avg_gross_exp"],
        "top3_winners": ",".join(top3),
        "top3_share_pct": top3_share_pct,
        "excl_top1_sharpe": _sharpe(ex1),
        "excl_top3_sharpe": _sharpe(ex3),
        "excl_top3_cagr": _cagr(ex3),
        "excl_top3_max_dd": _max_dd(ex3),
        "excl_top3_sym_sharpe": _sharpe(ex3_sym),
        "ret_2018": yr_map["2018"][0],
        "ret_2019": yr_map["2019"][0],
        "ret_2020": yr_map["2020"][0],
        "ret_2021": yr_map["2021"][0],
        "sr_2018": yr_map["2018"][1],
        "sr_2019": yr_map["2019"][1],
        "sr_2020": yr_map["2020"][1],
        "sr_2021": yr_map["2021"][1],
        "sr_2018_2019": sr_h1,
        "sr_2020_2021": sr_h2,
        "min_half_sharpe": min(sr_h1, sr_h2),
        "n_pos_years": int(n_pos_years),
        "worst_month_ret": worst_month,
        "cycle_win_rate": cyc_win,
    }
    return row, m, ts_tune


def _add_robustness_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    r_ex3 = out["excl_top3_sharpe"].rank(ascending=False, method="average")
    r_mh = out["min_half_sharpe"].rank(ascending=False, method="average")
    r_sr = out["sharpe_excess"].rank(ascending=False, method="average")
    out["rob_rank_score"] = (r_ex3 + r_mh + r_sr) / 3.0
    out["passes_gate"] = (out["n_pos_years"] >= 3) & (out["ff7_alpha_tstat"] >= 1.8)
    return out


def _solve_breakeven_bps(
    gross: np.ndarray,
    turnover: np.ndarray,
    gross_short: np.ndarray,
    borrow_bps_ann: float,
    target_metric: str,
    target_val: float,
) -> float:
    """Solve exact all-in bps/side where Tune CAGR or Sharpe equals target_val via bisection."""
    borrow_daily = gross_short * (borrow_bps_ann / 10_000.0) / 252.0

    def _eval(bps_side: float) -> float:
        r = gross - turnover * (bps_side / 10_000.0) - borrow_daily
        return (_cagr(r) if target_metric == "cagr" else _sharpe(r)) - target_val

    lo, hi = 0.0, 40.0
    f_lo, f_hi = _eval(lo), _eval(hi)
    if f_lo < 0:
        return 0.0
    if f_hi > 0:
        return np.nan
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _eval(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _rewrite_log_without_stage2(log_path: Path) -> int:
    """Keep all original non-stage2_* experiment rows intact for idempotent re-runs."""
    if not log_path.exists():
        return 0
    df = pd.read_csv(log_path)
    keep = df[~df["note"].astype(str).str.startswith("stage2_")].copy()
    keep.to_csv(log_path, index=False)
    return len(keep)


def _make_stage2_dashboard(
    mat_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    finalists: list[str],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(15.5, 10.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.25)
    fig.suptitle(
        "U.S. Large-Cap Short-Interest Study: Stage 2 Optimization & Cost Stress (2018–2021)  |  Holdout 2022–2026 LOCKED",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    # Panel 1 (Top-Left): Split sub-grid for Equal vs Capped Inv-Vol Heatmaps
    gs_tl = gs[0, 0].subgridspec(1, 2, wspace=0.22)
    plat = mat_df[mat_df["group"] == "plateau_grid"].copy()
    ns = [15, 20, 25]
    hs = [7, 8, 10]
    vmin = float(min(plat["excl_top3_sharpe"].min(), 0.25))
    vmax = float(max(plat["excl_top3_sharpe"].max(), 0.75))

    for idx_w, (wt, title_w) in enumerate([("equal", "Equal Weight"), ("capped_inv_vol", "Capped Inv-Vol (0.5–1.75×)")]):
        ax_h = fig.add_subplot(gs_tl[0, idx_w])
        grid_ex3 = np.full((len(ns), len(hs)), np.nan)
        grid_full = np.full((len(ns), len(hs)), np.nan)
        for i_n, n_v in enumerate(ns):
            for i_h, h_v in enumerate(hs):
                sub = plat[(plat["n_per_leg"] == n_v) & (plat["hold_days"] == h_v) & (plat["weighting"] == wt)]
                if not sub.empty:
                    grid_ex3[i_n, i_h] = float(sub["excl_top3_sharpe"].iloc[0])
                    grid_full[i_n, i_h] = float(sub["sharpe_excess"].iloc[0])
        im = ax_h.imshow(grid_ex3, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
        ax_h.set_xticks(range(len(hs)))
        ax_h.set_xticklabels([f"h={h}" for h in hs], fontsize=9)
        ax_h.set_yticks(range(len(ns)))
        ax_h.set_yticklabels([f"N={n}" for n in ns], fontsize=9)
        ax_h.set_title(f"1{'ab'[idx_w]}. {title_w}\n(Cell: Full SR / Excl-3 SR)", fontsize=9.5)
        for i_n in range(len(ns)):
            for i_h in range(len(hs)):
                if np.isfinite(grid_ex3[i_n, i_h]):
                    ax_h.text(
                        i_h, i_n,
                        f"{grid_full[i_n, i_h]:.2f}\n/ {grid_ex3[i_n, i_h]:.2f}",
                        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111827",
                    )
        if idx_w == 1:
            cbar = fig.colorbar(im, ax=ax_h, fraction=0.055, pad=0.04)
            cbar.set_label("Excl Top-3 SR", fontsize=8)

    # Panel 2 (Top-Right): Concentration Robustness Scatter
    ax2 = fig.add_subplot(gs[0, 1])
    color_map = {"reference": "#6b7280", "plateau_grid": "#2563eb", "signal_exec": "#7c3aed"}
    label_map = {"reference": "Stage 0 Ref (N=10)", "plateau_grid": "Stage 2 Plateau (N=15–25)", "signal_exec": "Signal / Exec Check"}
    for grp, gdf in mat_df.groupby("group"):
        ax2.scatter(
            gdf["sharpe_excess"], gdf["excl_top3_sharpe"],
            c=color_map.get(grp, "#111827"), s=58, alpha=0.85,
            edgecolors="white", linewidths=0.7, label=label_map.get(grp, grp),
        )
    highlight_names = list(dict.fromkeys(finalists + ["A_baseline_delta_sir_h10_eq"]))
    for nm in highlight_names:
        r = mat_df[mat_df["name"] == nm].iloc[0]
        is_base = nm == "A_baseline_delta_sir_h10_eq"
        ax2.scatter(
            [r["sharpe_excess"]], [r["excl_top3_sharpe"]],
            s=115, facecolors="none", edgecolors="#dc2626" if is_base else "#059669", linewidths=2.0, zorder=5,
        )
        short_nm = nm.replace("S2_", "").replace("delta_sir_", "ds_").replace("capped_inv_vol", "civ")
        offset = (-18, -14) if is_base else ((-72, 6) if "civ" in nm else (-58, -14) if "h10_n20" in nm else (6, 4))
        ax2.annotate(
            short_nm, (r["sharpe_excess"], r["excl_top3_sharpe"]),
            xytext=offset, textcoords="offset points", fontsize=7.0,
            color="#dc2626" if is_base else "#065f46", fontweight="bold",
        )
    ax2.axvline(1.0, color="crimson", ls="--", lw=0.9, alpha=0.7, label="Full SR = 1.0")
    ax2.set_xlabel("Full Tune Excess Sharpe (2018–2021)")
    ax2.set_ylabel("Excl Top-3 Winners Excess Sharpe")
    ax2.set_title("2. Robustness vs Headline Sharpe (Top-Right = Best)")
    ax2.legend(fontsize=7.5, loc="upper left")
    ax2.grid(alpha=0.25)

    # Panel 3 (Bottom-Left): Yearly Net Excess Returns for Top 3 Finalists + Baseline
    ax3 = fig.add_subplot(gs[1, 0])
    plot_specs = finalists[:3] + ["A_baseline_delta_sir_h10_eq"]
    pal = ["#059669", "#2563eb", "#7c3aed", "#dc2626"]
    years = ["2018", "2019", "2020", "2021"]
    x = np.arange(len(years))
    bw = 0.19
    for i, nm in enumerate(plot_specs):
        r = mat_df[mat_df["name"] == nm].iloc[0]
        vals = [float(r[f"ret_{y}"]) * 100.0 for y in years]
        short_nm = nm.replace("S2_", "").replace("delta_sir_", "ds_").replace("capped_inv_vol", "civ")
        lbl = f"{short_nm} (H1 {r['sr_2018_2019']:.2f} | H2 {r['sr_2020_2021']:.2f})"
        ax3.bar(x + (i - 1.5) * bw, vals, width=bw, color=pal[i], alpha=0.88, label=lbl)
    ax3.axhline(0, color="black", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(years)
    ax3.set_ylabel("Net Excess Return (%)")
    ax3.set_title("3. Year-by-Year Return & Split-Half Sharpe (Top 3 Finalists vs Base)")
    ax3.legend(fontsize=7.3, loc="upper left")
    ax3.grid(alpha=0.25, axis="y")

    # Panel 4 (Bottom-Right): Cost & Borrow Breakeven Curves
    ax4 = fig.add_subplot(gs[1, 1])
    for i, nm in enumerate(plot_specs):
        short_nm = nm.replace("S2_", "").replace("delta_sir_", "ds_").replace("capped_inv_vol", "civ")
        s35 = stress_df[(stress_df["name"] == nm) & (stress_df["borrow_bps_ann"] == 35.0)].sort_values("all_in_bps_per_side")
        s75 = stress_df[(stress_df["name"] == nm) & (stress_df["borrow_bps_ann"] == 75.0)].sort_values("all_in_bps_per_side")
        ax4.plot(s35["all_in_bps_per_side"], s35["sharpe_excess"], color=pal[i], lw=1.9, marker="o", ms=4, label=f"{short_nm} (35bp)")
        ax4.plot(s75["all_in_bps_per_side"], s75["sharpe_excess"], color=pal[i], lw=1.3, ls="--", alpha=0.8)
    ax4.axhline(1.0, color="crimson", ls=":", lw=1.0, label="Target Sharpe = 1.0")
    ax4.axhline(0.0, color="black", lw=0.8)
    ax4.axvline(2.5, color="#059669", ls="-.", lw=1.0, alpha=0.75, label="2.5 bp/side (S&P 100 auction)")
    ax4.axvline(5.5, color="#6b7280", ls="-.", lw=1.0, alpha=0.75, label="5.5 bp/side (default stress)")
    ax4.set_xlabel("All-In Commission + Slippage (bps / side)")
    ax4.set_ylabel("Excess Sharpe Ratio (2018–2021)")
    ax4.set_title("4. Cost & Borrow Stress (Solid: 35bp | Dashed: 75bp borrow)")
    ax4.legend(fontsize=7.0, loc="upper right", ncol=2)
    ax4.grid(alpha=0.25)

    fig.subplots_adjust(left=0.055, right=0.96, top=0.90, bottom=0.075)
    fig.savefig(out_path, dpi=145)
    plt.close(fig)


def main() -> None:
    print("=== STAGE 2 IN-SAMPLE OPTIMIZATION & COST STRESS (2018-01-01 -> 2021-12-31) ===")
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

    data = prepare_short_interest_dataset(ib, yf, sp, sh, si, cst, top_n=100)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    n_orig_log = _rewrite_log_without_stage2(EXPERIMENT_LOG_CSV)
    print(f"Preserved {n_orig_log} original non-Stage-2 rows in experiment_log.csv.")

    # References (already in tune_grid; do NOT re-log)
    refs = [
        ShortInterestConfig(name="A_baseline_delta_sir_h10_eq", signal_col="delta_sir", n_per_leg=10, hold_days=10, weighting="equal"),
        ShortInterestConfig(name="B_delta_sir_h7_eq", signal_col="delta_sir", n_per_leg=10, hold_days=7, weighting="equal"),
    ]

    # Part A: 18-config Core Plateau Grid (N in {15,20,25} x hold in {7,8,10} x weighting in {equal, capped_inv_vol})
    plateau_cfgs: list[tuple[ShortInterestConfig, bool]] = []
    existing_names = {
        (15, 10, "equal"): "C_delta_sir_h10_n15",
        (20, 10, "equal"): "C_delta_sir_h10_n20",
    }
    for n_leg in (15, 20, 25):
        for h_d in (7, 8, 10):
            for wt in ("equal", "capped_inv_vol"):
                wt_short = "eq" if wt == "equal" else "civ"
                key = (n_leg, h_d, wt)
                if key in existing_names:
                    nm = existing_names[key]
                    is_new = False
                else:
                    nm = f"S2_delta_sir_n{n_leg}_h{h_d}_{wt_short}"
                    is_new = True
                plateau_cfgs.append((
                    ShortInterestConfig(name=nm, signal_col="delta_sir", n_per_leg=n_leg, hold_days=h_d, weighting=wt, entry_exec="t_pub_p1_open"),
                    is_new,
                ))

    rows: list[dict[str, Any]] = []
    cfg_lookup: dict[str, ShortInterestConfig] = {}
    ts_lookup: dict[str, pd.DataFrame] = {}

    print("\n1) Evaluating Stage 0 references + 18-config Core Parameter Plateau Grid ...")
    for cfg in refs:
        row, _, ts_t = _evaluate_spec_tune(data, rates, kf_tune, cfg, "reference")
        rows.append(row)
        cfg_lookup[cfg.name] = cfg
        ts_lookup[cfg.name] = ts_t

    n_new_logged = 0
    for cfg, is_new in plateau_cfgs:
        row, m, ts_t = _evaluate_spec_tune(data, rates, kf_tune, cfg, "plateau_grid")
        rows.append(row)
        cfg_lookup[cfg.name] = cfg
        ts_lookup[cfg.name] = ts_t
        if is_new:
            append_experiment_log(EXPERIMENT_LOG_CSV, cfg, m, note="stage2_plateau")
            n_new_logged += 1

    # Select top 2 distinct finalists from Part A
    part_a_df = _add_robustness_score(pd.DataFrame([r for r in rows if r["group"] == "plateau_grid"]))
    qualified = part_a_df[part_a_df["passes_gate"]].sort_values(["rob_rank_score", "excl_top3_sharpe"], ascending=[True, False])
    if len(qualified) >= 2:
        top2_df = qualified.head(2)
    else:
        print("  [Note] Fewer than 2 plateau configs passed strict gate (n_pos_years>=3 & ff7_t>=1.8); ranking all Part A.")
        top2_df = part_a_df.sort_values(["rob_rank_score", "excl_top3_sharpe"], ascending=[True, False]).head(2)
    top2_names = top2_df["name"].tolist()
    print(f"\n  Selected Top 2 Part A Finalists for Signal/Exec check: {top2_names}")

    # Part B: Signal cleanliness & execution check (3 tests x 2 finalists = 6 new configs)
    print("\n2) Running Part B Signal Cleanliness & Execution Checks (6 new configs) ...")
    for base_nm in top2_names:
        bc = cfg_lookup[base_nm]
        wt_short = "eq" if bc.weighting == "equal" else "civ"
        variants = [
            ShortInterestConfig(
                name=f"S2_blend_n{bc.n_per_leg}_h{bc.hold_days}_{wt_short}",
                signal_col="rank_blend_sir_log",
                n_per_leg=bc.n_per_leg, hold_days=bc.hold_days, weighting=bc.weighting, entry_exec="t_pub_p1_open",
            ),
            ShortInterestConfig(
                name=f"S2_resid_n{bc.n_per_leg}_h{bc.hold_days}_{wt_short}",
                signal_col="resid_delta_sir",
                n_per_leg=bc.n_per_leg, hold_days=bc.hold_days, weighting=bc.weighting, entry_exec="t_pub_p1_open",
            ),
            ShortInterestConfig(
                name=f"S2_p1close_n{bc.n_per_leg}_h{bc.hold_days}_{wt_short}",
                signal_col=bc.signal_col,
                n_per_leg=bc.n_per_leg, hold_days=bc.hold_days, weighting=bc.weighting, entry_exec="t_pub_p1_close",
            ),
        ]
        for cfg in variants:
            row, m, ts_t = _evaluate_spec_tune(data, rates, kf_tune, cfg, "signal_exec")
            rows.append(row)
            cfg_lookup[cfg.name] = cfg
            ts_lookup[cfg.name] = ts_t
            append_experiment_log(EXPERIMENT_LOG_CSV, cfg, m, note="stage2_signal_exec")
            n_new_logged += 1

    mat_df = _add_robustness_score(pd.DataFrame(rows)).sort_values(
        ["passes_gate", "rob_rank_score", "excl_top3_sharpe"], ascending=[False, True, False]
    )
    mat_df.to_csv(RESULTS_DIR / "stage2_tune_matrix.csv", index=False)

    # Top 3 overall Stage 2 finalists (excluding Stage 0 refs) + A_baseline for Cost Stress
    s2_only = mat_df[mat_df["group"] != "reference"].copy()
    top3_finalists = s2_only.head(3)["name"].tolist()
    stress_names = list(dict.fromkeys(top3_finalists + ["A_baseline_delta_sir_h10_eq"]))

    # Part C: Cost & Borrow Breakeven Stress Matrix (NOT logged to experiment_log.csv)
    print(f"\n3) Running Part C Cost & Borrow Stress Matrix on: {stress_names} ...")
    stress_rows = []
    be_rows = []
    for nm in stress_names:
        ts_t = ts_lookup[nm]
        _assert_locked(ts_t, f"stress.{nm}")
        gross = ts_t["gross_excess"].to_numpy(dtype=float)
        turn = ts_t["turnover"].to_numpy(dtype=float)
        # Recover daily gross short exposure from default borrow_cost column
        base_b = cfg_lookup[nm].borrow_bps_ann
        g_short = ts_t["borrow_cost"].to_numpy(dtype=float) * (252.0 * 10_000.0 / base_b)

        for borrow in (35.0, 75.0, 150.0):
            be_cagr0 = _solve_breakeven_bps(gross, turn, g_short, borrow, "cagr", 0.0)
            be_sr1 = _solve_breakeven_bps(gross, turn, g_short, borrow, "sharpe", 1.0)
            be_rows.append({
                "name": nm,
                "borrow_bps_ann": borrow,
                "breakeven_cagr0_all_in_bps_side": be_cagr0,
                "breakeven_sr1_all_in_bps_side": be_sr1,
            })
            for slip in (1.0, 2.5, 5.0, 7.5, 10.0):
                all_in = 0.5 + slip
                net_r = gross - turn * (all_in / 10_000.0) - g_short * (borrow / 10_000.0) / 252.0
                stress_rows.append({
                    "name": nm,
                    "slippage_bps_per_side": slip,
                    "all_in_bps_per_side": all_in,
                    "borrow_bps_ann": borrow,
                    "net_excess_cagr": _cagr(net_r),
                    "sharpe_excess": _sharpe(net_r),
                    "max_dd_excess": _max_dd(net_r),
                    "breakeven_cagr0_bps_side": be_cagr0,
                    "breakeven_sr1_bps_side": be_sr1,
                })

    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(RESULTS_DIR / "stage2_cost_stress.csv", index=False)

    print("\n4) Plotting Stage 2 2x2 optimization dashboard ...")
    _make_stage2_dashboard(mat_df, stress_df, top3_finalists, FIGURES_DIR / "stage2_optimization_dashboard.png")

    # Verify final experiment_log.csv integrity
    log_df = pd.read_csv(EXPERIMENT_LOG_CSV)
    print(f"\nExperiment log verified: {len(log_df)} total rows ({n_orig_log} original + {n_new_logged} new stage2 rows; dup names={log_df['name'].duplicated().sum()}).")

    # Console Summary Tables
    print("\n=== STAGE 2 TUNE MATRIX (SORTED BY ROBUSTNESS GATE + COMPOSITE RANK) ===")
    cols = [
        "name", "group", "passes_gate", "net_excess_cagr", "sharpe_excess",
        "excl_top3_sharpe", "excl_top3_sym_sharpe", "top3_share_pct",
        "max_dd_excess", "ff7_alpha_ann", "ff7_alpha_tstat",
        "sr_2018_2019", "sr_2020_2021", "n_pos_years", "annual_turnover", "tx_cost_ann",
    ]
    disp = mat_df[cols].copy()
    for c in ("net_excess_cagr", "max_dd_excess", "ff7_alpha_ann", "tx_cost_ann"):
        disp[c] = (disp[c] * 100.0).round(2)
    for c in ("sharpe_excess", "excl_top3_sharpe", "excl_top3_sym_sharpe", "ff7_alpha_tstat", "sr_2018_2019", "sr_2020_2021"):
        disp[c] = disp[c].round(2)
    disp["top3_share_pct"] = disp["top3_share_pct"].round(1)
    disp["annual_turnover"] = disp["annual_turnover"].round(1)
    print(disp.to_string(index=False))

    print("\n=== BREAKEVEN ALL-IN COST (bps/side) ===")
    print(pd.DataFrame(be_rows).round(2).to_string(index=False))

    print("\n=== COST STRESS SNAPSHOT (35 bps/yr borrow) ===")
    s35 = stress_df[stress_df["borrow_bps_ann"] == 35.0]
    piv_c = (s35.pivot(index="name", columns="all_in_bps_per_side", values="net_excess_cagr") * 100.0).round(2)
    piv_s = s35.pivot(index="name", columns="all_in_bps_per_side", values="sharpe_excess").round(2)
    print("-- Net Excess CAGR (%) --")
    print(piv_c.to_string())
    print("-- Excess Sharpe --")
    print(piv_s.to_string())

    print("\n=== STAGE 2 COMPLETE (HOLDOUT 2022-2026 REMAINS 100% LOCKED) ===")


if __name__ == "__main__":
    main()
