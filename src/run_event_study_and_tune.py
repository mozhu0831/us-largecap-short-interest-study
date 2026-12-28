"""Run Fortnightly Short-Interest Event-Time Decay Study, Controlled Tuning Grid (2018-2021),
FF5+MOM+ST_Rev Attribution, and locked single-shot Holdout (2022-2026).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .backtest_engine import (
        ShortInterestConfig,
        append_experiment_log,
        compute_performance_metrics,
        run_factor_regression,
        run_short_interest_backtest,
    )
    from .config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        EXPERIMENT_LOG_CSV,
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
        append_experiment_log,
        compute_performance_metrics,
        run_factor_regression,
        run_short_interest_backtest,
    )
    from src.config import (
        AV_SHARES_PATH,
        AV_SPLITS_PATH,
        CONSTITUENTS_PATH,
        EXPERIMENT_LOG_CSV,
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


def run_event_decay_study(data: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    """Measure Long-10 minus Short-10 spread from T_settle -> T_pub and T_pub+1 -> T_pub+10 (Tune ONLY)."""
    open_px = data["open"]
    close_px = data["close"]
    dates = close_px.index
    syms = close_px.columns
    op_arr = open_px.to_numpy()
    cl_arr = close_px.to_numpy()

    si = data["si_events"]
    si_tune = si[(si["publicationDate"] >= TUNE_START) & (si["publicationDate"] <= TUNE_END) & (si["in_top100_pit"])]

    rows = []
    for sig_col in ("delta_sir", "log_si_chg", "delta_dtc"):
        pre_pub, ovn_gap = [], []
        post_days: dict[int, list[float]] = {h: [] for h in range(1, 11)}
        for pub_dt, grp in si_tune.groupby("publicationDate"):
            sub = grp.dropna(subset=[sig_col]).sort_values(sig_col, ascending=True)
            if len(sub) < 20 or pub_dt not in dates:
                continue
            p_i = int(dates.get_loc(pub_dt))
            s_dt = sub["settle_tday"].iloc[0]
            s_i = int(dates.get_loc(s_dt))
            if p_i + 10 >= len(dates):
                continue

            l_c = syms.get_indexer(sub.head(10)["symbol"])
            s_c = syms.get_indexer(sub.tail(10)["symbol"])

            r_pre_l = np.nanmean(cl_arr[p_i, l_c] / cl_arr[s_i, l_c] - 1.0)
            r_pre_s = np.nanmean(cl_arr[p_i, s_c] / cl_arr[s_i, s_c] - 1.0)
            pre_pub.append(r_pre_l - r_pre_s)

            r_ov_l = np.nanmean(op_arr[p_i + 1, l_c] / cl_arr[p_i, l_c] - 1.0)
            r_ov_s = np.nanmean(op_arr[p_i + 1, s_c] / cl_arr[p_i, s_c] - 1.0)
            ovn_gap.append(r_ov_l - r_ov_s)

            for h in range(1, 11):
                r_hl = np.nanmean(cl_arr[p_i + h, l_c] / op_arr[p_i + 1, l_c] - 1.0)
                r_hs = np.nanmean(cl_arr[p_i + h, s_c] / op_arr[p_i + 1, s_c] - 1.0)
                post_days[h].append(r_hl - r_hs)

        def _stat(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=float)
            a = a[np.isfinite(a)]
            if len(a) < 5:
                return np.nan, np.nan
            mu = float(a.mean())
            se = float(a.std(ddof=1) / np.sqrt(len(a)))
            return mu * 1e4, (mu / se if se > 1e-12 else np.nan)

        mu_pre, t_pre = _stat(pre_pub)
        mu_ov, t_ov = _stat(ovn_gap)
        rows.append({"signal": sig_col, "stage": "PrePub (T_settle->T_pub)", "horizon_d": -1, "n_cycles": len(pre_pub), "mean_bps": mu_pre, "t_stat": t_pre})
        rows.append({"signal": sig_col, "stage": "Overnight (T_pub C->+1 O)", "horizon_d": 0, "n_cycles": len(ovn_gap), "mean_bps": mu_ov, "t_stat": t_ov})
        for h in range(1, 11):
            mu_h, t_h = _stat(post_days[h])
            rows.append({"signal": sig_col, "stage": f"Tradable (+1 O -> +{h} C)", "horizon_d": h, "n_cycles": len(post_days[h]), "mean_bps": mu_h, "t_stat": t_h})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "event_decay_table.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 2.5]})
    pre_df = df[df["horizon_d"] == -1]
    ax1.bar(pre_df["signal"], pre_df["mean_bps"], color=["#2563eb", "#059669", "#d97706"], alpha=0.88)
    ax1.axhline(0, color="gray", lw=0.9)
    ax1.set_title("Pre-Publication (Non-Tradable)\nT_settle → T_pub Close")
    ax1.set_ylabel("Mean L/S Spread per Cycle (bps)")
    ax1.grid(alpha=0.3, axis="y")

    post_df = df[df["horizon_d"] >= 1]
    for sig, grp in post_df.groupby("signal"):
        ax2.plot(grp["horizon_d"], grp["mean_bps"], marker="o", lw=1.8, label=sig)
    ax2.axhline(0, color="gray", lw=0.9)
    ax2.axhline(20, color="crimson", ls="--", lw=1.0, label="~20 bps RT cost (5bp/side × 2 legs)")
    ax2.set_title("Tradable Post-Publication Drift (Tune 2018–2021)\nT_pub+1 Open → T_pub+h Close")
    ax2.set_xlabel("Trading Days Held After Publication")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "event_decay_curve.png", dpi=140)
    plt.close(fig)
    return df


def _build_tune_grid() -> list[ShortInterestConfig]:
    cfgs: list[ShortInterestConfig] = [
        ShortInterestConfig(name="A_baseline_delta_sir_h10_eq", signal_col="delta_sir", hold_days=10, n_per_leg=10),
    ]
    for sig in ("delta_sir", "log_si_chg", "delta_dtc", "resid_delta_sir"):
        for h in (3, 5, 7, 10):
            if sig == "delta_sir" and h == 10:
                continue
            cfgs.append(ShortInterestConfig(name=f"B_{sig}_h{h}_eq", signal_col=sig, hold_days=h))
    cfgs += [
        ShortInterestConfig(name="C_delta_sir_h10_invvol", signal_col="delta_sir", hold_days=10, weighting="inv_vol"),
        ShortInterestConfig(name="C_delta_sir_h10_secneut", signal_col="delta_sir", hold_days=10, sector_neutral=True),
        ShortInterestConfig(name="C_delta_sir_h10_n5", signal_col="delta_sir", hold_days=10, n_per_leg=5),
        ShortInterestConfig(name="C_delta_sir_h10_n15", signal_col="delta_sir", hold_days=10, n_per_leg=15),
        ShortInterestConfig(name="C_delta_sir_h10_n20", signal_col="delta_sir", hold_days=10, n_per_leg=20),
        ShortInterestConfig(name="C_delta_sir_h10_p1close", signal_col="delta_sir", hold_days=10, entry_exec="t_pub_p1_close"),
        ShortInterestConfig(name="C_delta_sir_h10_p2open", signal_col="delta_sir", hold_days=10, entry_exec="t_pub_p2_open"),
        ShortInterestConfig(name="C_log_si_h10_secneut", signal_col="log_si_chg", hold_days=10, sector_neutral=True),
        ShortInterestConfig(name="C_delta_dtc_h10_secneut", signal_col="delta_dtc", hold_days=10, sector_neutral=True),
    ]
    return cfgs


def _plot_equity_curves(ts_map: dict[str, pd.DataFrame], out_path: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for lbl, ts in ts_map.items():
        sl = ts[(ts.index >= TUNE_START) & (ts.index <= HOLDOUT_END)]
        eq_ex = (1.0 + sl["net_excess"]).cumprod()
        ax1.plot(eq_ex.index, eq_ex.values, label=f"{lbl} (Pure L/S Excess)", lw=1.6)
        dd = eq_ex / eq_ex.cummax() - 1.0
        ax2.plot(dd.index, dd.values * 100.0, label=lbl, lw=1.1)
    any_ts = next(iter(ts_map.values()))
    sl0 = any_ts[(any_ts.index >= TUNE_START) & (any_ts.index <= HOLDOUT_END)]
    eq_tb = (1.0 + sl0["rf_daily"]).cumprod()
    ax1.plot(eq_tb.index, eq_tb.values, label="3M T-Bills (DGS3MO)", lw=1.2, ls="--", color="gray")
    for ax in (ax1, ax2):
        ax.axvline(pd.Timestamp(HOLDOUT_START), color="black", ls=":", lw=1.2, label="Holdout Start (2022-01)" if ax is ax1 else None)
    ax1.set_title(title)
    ax1.set_ylabel("Cumulative Growth ($1)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(alpha=0.3)
    ax2.set_ylabel("Excess Drawdown (%)")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--unlock-holdout", action="store_true")
    p.add_argument("--frozen-spec", default=None)
    args = p.parse_args()

    print("Loading local equity data, FINRA short interest, and Ken French factors ...")
    ib = pd.read_parquet(IBKR_DAILY_PATH)
    yf = pd.read_parquet(YF_SPLIT_CLOSE_PATH)
    sp = pd.read_parquet(AV_SPLITS_PATH)
    sh = pd.read_parquet(AV_SHARES_PATH)
    si = pd.read_parquet(FINRA_SI_PATH)
    cst = pd.read_csv(CONSTITUENTS_PATH)
    rates = pd.read_csv(FRED_RATES_PATH)
    kf = pd.read_parquet(KEN_FRENCH_PATH)

    data = prepare_short_interest_dataset(ib, yf, sp, sh, si, cst, top_n=100)
    si_ev = data["si_events"]
    print(
        f"Prepared dataset: {data['close'].shape[1]} symbols | {len(data['calendar'])} bi-monthly cycles | "
        f"avg PIT Top-100 coverage per cycle = {si_ev[si_ev['in_top100_pit']].groupby('publicationDate')['symbol'].nunique().mean():.1f}"
    )

    for sym, dt_lo, dt_hi in [("AAPL", "2020-08-01", "2020-09-30"), ("NVDA", "2024-05-15", "2024-07-15")]:
        chk = si_ev[(si_ev["symbol"] == sym) & (si_ev["settlementDate"] >= dt_lo) & (si_ev["settlementDate"] <= dt_hi)]
        print(f"Split check {sym}:", chk[["settlementDate", "currentShortPositionQuantity", "si_adj", "sir", "log_si_chg"]].round(4).to_dict("records"))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = _build_tune_grid()
    cfg_map = {c.name: c for c in cfgs}

    if not args.unlock_holdout:
        if EXPERIMENT_LOG_CSV.exists():
            EXPERIMENT_LOG_CSV.unlink()

        decay = run_event_decay_study(data, RESULTS_DIR)
        print("\n=== EVENT-TIME DECAY STUDY (TUNE 2018-01 -> 2021-12) ===")
        print(decay[decay["horizon_d"].isin([-1, 0, 1, 3, 5, 7, 10])].round(2).to_string(index=False))

        rows = []
        for cfg in cfgs:
            res = run_short_interest_backtest(data, cfg, rates_df=rates)
            m = compute_performance_metrics(res["timeseries"], TUNE_START, TUNE_END, label="TUNE", kf_df=kf)
            append_experiment_log(EXPERIMENT_LOG_CSV, cfg, m, note="tune_grid")
            rows.append({"name": cfg.name, **m})

            if cfg.name == "A_baseline_delta_sir_h10_eq":
                ff = run_factor_regression(res["timeseries"].loc[TUNE_START:TUNE_END, "net_excess"], kf)
                print("\n=== BASELINE FF5 + MOM + ST_Rev REGRESSION (TUNE 2018-2021) ===")
                print({k: round(v, 4) for k, v in ff.items()})

        sdf = pd.DataFrame(rows).sort_values("sharpe_excess", ascending=False)
        sdf.to_csv(RESULTS_DIR / "tune_grid_summary.csv", index=False)
        cols = [
            "name", "gross_cagr", "net_excess_cagr", "total_cagr_with_ibkr_cash",
            "sharpe_excess", "max_dd_excess", "ff7_alpha_ann", "ff7_alpha_tstat",
            "long_leg_alpha_ann", "short_leg_alpha_ann", "trades_per_year", "tx_cost_ann", "borrow_cost_ann",
        ]
        print("\n=== TUNE GRID RESULTS (2018-01 -> 2021-12, 200% Gross, 5bp slip + 35bp borrow) ===")
        print(sdf[cols].round(3).to_string(index=False))
        print(f"\n[HOLDOUT LOCKED] {HOLDOUT_START} -> {HOLDOUT_END} NOT evaluated. Pick 1 frozen spec & pass --unlock-holdout --frozen-spec <name>.")
        return

    if not args.frozen_spec or args.frozen_spec not in cfg_map:
        raise SystemExit(f"ERROR: Pass valid --frozen-spec from {len(cfg_map)} configs.")

    base_cfg = cfg_map["A_baseline_delta_sir_h10_eq"]
    best_cfg = cfg_map[args.frozen_spec]
    best_opt = ShortInterestConfig(**{**best_cfg.__dict__, "name": f"{best_cfg.name}_opt_2bp_35b", "slippage_bps_per_side": 2.0, "borrow_bps_ann": 35.0})
    best_stress = ShortInterestConfig(**{**best_cfg.__dict__, "name": f"{best_cfg.name}_stress_10bp_150b", "slippage_bps_per_side": 10.0, "borrow_bps_ann": 150.0})

    ts_plot = {}
    oos_rows = []
    print("\n=== SINGLE-SHOT 5-YEAR HOLDOUT EVALUATION (2022-01-01 -> 2026-12-08) ===")
    for cfg in (base_cfg, best_cfg, best_opt, best_stress):
        res = run_short_interest_backtest(data, cfg, rates_df=rates)
        ts = res["timeseries"]
        mt = compute_performance_metrics(ts, TUNE_START, TUNE_END, label="TUNE_2018_2021", kf_df=kf)
        mo = compute_performance_metrics(ts, HOLDOUT_START, HOLDOUT_END, label="HOLDOUT_2022_2026", kf_df=kf)
        mf = compute_performance_metrics(ts, TUNE_START, HOLDOUT_END, label="FULL_9Y_2018_2026", kf_df=kf)
        append_experiment_log(EXPERIMENT_LOG_CSV, cfg, mo, note="holdout_single_shot")
        for m in (mt, mo, mf):
            oos_rows.append({"name": cfg.name, **m})
        if cfg.name in (base_cfg.name, best_cfg.name, best_stress.name):
            ts_plot[cfg.name] = ts

        print(f"\n--- {cfg.name} ---")
        for tag, m in (("TUNE (4y) ", mt), ("OOS  (5y) ", mo), ("FULL (9y) ", mf)):
            print(
                f"  {tag}: gross={m['gross_cagr']*100:+5.2f}% | net_ex={m['net_excess_cagr']*100:+5.2f}% | "
                f"tot+cash={m['total_cagr_with_ibkr_cash']*100:+5.2f}% (Tbill={m['tbill_cagr']*100:4.2f}%) | "
                f"SR={m['sharpe_excess']:+5.2f} [{m['sharpe_ci95_lo']:+.2f},{m['sharpe_ci95_hi']:+.2f}] | "
                f"MaxDD={m['max_dd_excess']*100:+5.1f}% | FF7_a={m['ff7_alpha_ann']*100:+5.2f}% (t={m['ff7_alpha_tstat']:+.2f}) | "
                f"L_a={m['long_leg_alpha_ann']*100:+5.2f}% S_a={m['short_leg_alpha_ann']*100:+5.2f}% | trades/yr={m['trades_per_year']:.0f}"
            )

        if cfg.name == best_cfg.name:
            ff_oos = run_factor_regression(ts.loc[HOLDOUT_START:HOLDOUT_END, "net_excess"], kf)
            print("  OOS FF5+MOM+ST_Rev loadings:", {k: round(v, 3) for k, v in ff_oos.items()})

    pd.DataFrame(oos_rows).to_csv(RESULTS_DIR / "holdout_summary.csv", index=False)
    _plot_equity_curves(ts_plot, FIGURES_DIR / "equity_curves_2018_2026.png", f"Fortnightly Short-Interest L/S: Baseline vs. {best_cfg.name} (200% Gross)")
    print(f"\nSaved -> {RESULTS_DIR / 'holdout_summary.csv'}")
    print(f"Saved -> {RESULTS_DIR / 'equity_curves_2018_2026.png'}")


if __name__ == "__main__":
    main()
