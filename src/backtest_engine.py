"""Zero-look-ahead fortnightly dollar-neutral short-interest L/S backtest engine (U.S. Large-Cap Short-Interest L/S)."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class ShortInterestConfig:
    name: str = "baseline_delta_sir_10d"
    signal_col: str = "delta_sir"           # "delta_sir", "log_si_chg", "delta_dtc", "resid_delta_sir", "rank_blend_sir_log"
    n_per_leg: int = 10
    hold_days: int = 10
    entry_exec: str = "t_pub_p1_open"       # "t_pub_p1_open", "t_pub_p1_close", "t_pub_p2_open"
    weighting: str = "equal"                # "equal", "inv_vol", or "capped_inv_vol"
    sector_neutral: bool = False
    gross_leverage: float = 2.0             # 2.0 = 100% Long / 100% Short (Reg-T standard)
    comm_bps_per_side: float = 0.5
    slippage_bps_per_side: float = 5.0
    borrow_bps_ann: float = 35.0
    ibkr_cash_spread_bps: float = 100.0


def _prepare_daily_rf(rates_df: pd.DataFrame | None, dates: pd.DatetimeIndex) -> pd.Series:
    if rates_df is None or rates_df.empty:
        return pd.Series(0.0, index=dates, name="rf_daily")
    rdf = rates_df[rates_df["series_id"] == "DGS3MO"].copy() if "series_id" in rates_df.columns else rates_df.copy()
    rdf["date"] = pd.to_datetime(rdf["date"]).dt.normalize()
    rdf["value"] = pd.to_numeric(rdf["value"], errors="coerce")
    s = rdf.dropna(subset=["value"]).drop_duplicates("date", keep="last").set_index("date")["value"].sort_index()
    aligned = s.reindex(dates.union(s.index)).sort_index().ffill().reindex(dates).shift(1).fillna(0.0) / 100.0
    return aligned / 252.0


def _orthogonalize_signal(grp: pd.DataFrame, sig_col: str) -> pd.Series:
    """Cross-sectional OLS residual of `sig_col` on `ret_settle_to_pub` (strictly <= T_pub)."""
    sub = grp[[sig_col, "ret_settle_to_pub"]].dropna()
    out = pd.Series(np.nan, index=grp.index, dtype=float)
    if len(sub) < 15:
        return grp[sig_col].astype(float)
    y = sub[sig_col].to_numpy(dtype=float)
    x = sub["ret_settle_to_pub"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(sub)), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    out.loc[sub.index] = y - X @ coef
    return out


def _compute_rank_blend_sir_log(grp: pd.DataFrame) -> pd.Series:
    """Zero-parameter 50/50 cross-sectional pct-rank blend of delta_sir and log_si_chg."""
    sub = grp[["delta_sir", "log_si_chg"]].dropna()
    out = pd.Series(np.nan, index=grp.index, dtype=float)
    if sub.empty:
        return out
    r1 = sub["delta_sir"].rank(pct=True)
    r2 = sub["log_si_chg"].rank(pct=True)
    out.loc[sub.index] = 0.5 * r1 + 0.5 * r2
    return out


def _capped_inv_vol_weights(
    inv_vol: np.ndarray,
    total_leg_weight: float,
    min_mult: float = 0.5,
    max_mult: float = 1.75,
) -> np.ndarray:
    """Inverse-vol leg weights iteratively clamped to [min_mult, max_mult] * equal_weight."""
    iv = np.asarray(inv_vol, dtype=float)
    n = len(iv)
    if n == 0:
        return np.zeros(0, dtype=float)
    if not np.all(np.isfinite(iv)) or np.any(iv <= 0):
        pos = iv[np.isfinite(iv) & (iv > 0)]
        fill = float(np.median(pos)) if len(pos) > 0 else 1.0
        iv = np.where(np.isfinite(iv) & (iv > 0), iv, fill)

    eq = total_leg_weight / n
    lo = min_mult * eq
    hi = max_mult * eq
    w = total_leg_weight * (iv / iv.sum())

    for _ in range(20):
        w = np.clip(w, lo, hi)
        rem = total_leg_weight - float(w.sum())
        if abs(rem) < 1e-12:
            break
        if rem > 0:
            free = w < (hi - 1e-15)
        else:
            free = w > (lo + 1e-15)
        if not np.any(free):
            break
        free_sum = float(w[free].sum())
        if free_sum > 1e-15:
            w[free] += rem * (w[free] / free_sum)
        else:
            w[free] += rem / float(free.sum())

    w = np.clip(w, lo, hi)
    # Final tiny rounding adjustment strictly if non-degenerate
    if abs(total_leg_weight - float(w.sum())) > 1e-15:
        rem = total_leg_weight - float(w.sum())
        free = (w < hi - 1e-15) if rem > 0 else (w > lo + 1e-15)
        if np.any(free):
            w[free] += rem / float(free.sum())
    return w


def run_short_interest_backtest(
    data: dict[str, pd.DataFrame],
    cfg: ShortInterestConfig,
    rates_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run fortnightly dollar-neutral short-interest L/S backtest with exact open/close accounting."""
    open_px = data["open"]
    close_px = data["close"]
    top100_mask = data["top100_mask"]
    si = data["si_events"].copy()

    dates = close_px.index
    syms = close_px.columns
    n_t, n_s = close_px.shape

    cc_ret = close_px.pct_change(fill_method=None)
    oc_ret = close_px / open_px - 1.0
    vol_30d = cc_ret.rolling(30, min_periods=15).std(ddof=1).shift(1).clip(lower=0.005)

    cc_arr = cc_ret.fillna(0.0).to_numpy(dtype=float)
    oc_arr = oc_ret.fillna(0.0).to_numpy(dtype=float)
    vol_arr = vol_30d.to_numpy(dtype=float)

    pub_dates = sorted(si["publicationDate"].dropna().unique())
    pub_to_idx = {d: int(dates.get_loc(d)) for d in pub_dates if d in dates}

    held_w = np.zeros((n_t, n_s), dtype=float)
    entry_open_adj = np.zeros(n_t, dtype=float)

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
        valid_px = np.isfinite(close_px.to_numpy()[e_idx, c_idx_all]) & np.isfinite(open_px.to_numpy()[e_idx, c_idx_all])
        grp = grp.iloc[np.flatnonzero(valid_px)]
        if len(grp) < 2 * cfg.n_per_leg:
            continue

        # Long N with biggest FALL (most negative ΔSI); Short N with biggest RISE (most positive ΔSI)
        grp_sorted = grp.sort_values("sig", ascending=True)
        long_syms = grp_sorted.head(cfg.n_per_leg)["symbol"].tolist()
        short_syms = grp_sorted.tail(cfg.n_per_leg)["symbol"].tolist()

        w_vec = np.zeros(n_s, dtype=float)
        half_g = 0.5 * cfg.gross_leverage
        l_cols = syms.get_indexer(long_syms)
        s_cols = syms.get_indexer(short_syms)

        if cfg.weighting == "equal":
            w_vec[l_cols] = half_g / len(l_cols)
            w_vec[s_cols] = -half_g / len(s_cols)
        elif cfg.weighting == "inv_vol":
            l_iv = 1.0 / np.where(np.isfinite(vol_arr[p_idx, l_cols]), vol_arr[p_idx, l_cols], 0.02)
            s_iv = 1.0 / np.where(np.isfinite(vol_arr[p_idx, s_cols]), vol_arr[p_idx, s_cols], 0.02)
            w_vec[l_cols] = half_g * (l_iv / l_iv.sum())
            w_vec[s_cols] = -half_g * (s_iv / s_iv.sum())
        elif cfg.weighting == "capped_inv_vol":
            l_iv = 1.0 / np.where(np.isfinite(vol_arr[p_idx, l_cols]), vol_arr[p_idx, l_cols], 0.02)
            s_iv = 1.0 / np.where(np.isfinite(vol_arr[p_idx, s_cols]), vol_arr[p_idx, s_cols], 0.02)
            w_vec[l_cols] = _capped_inv_vol_weights(l_iv, half_g, min_mult=0.5, max_mult=1.75)
            w_vec[s_cols] = -_capped_inv_vol_weights(s_iv, half_g, min_mult=0.5, max_mult=1.75)
        else:
            raise ValueError(f"Unknown weighting: {cfg.weighting}")

        if k + 1 < len(pub_dates) and pub_dates[k + 1] in pub_to_idx:
            next_p = pub_to_idx[pub_dates[k + 1]]
            next_e = next_p + (1 if cfg.entry_exec == "t_pub_p1_open" else 2)
        else:
            next_e = n_t

        end_idx = min(e_idx + cfg.hold_days, next_e, n_t)
        prev_w = held_w[e_idx - 1, :].copy() if e_idx > 0 else np.zeros(n_s)
        held_w[e_idx:end_idx, :] = w_vec

        if use_open_entry:
            dw_ent = w_vec - prev_w
            entry_open_adj[e_idx] += float(np.sum(dw_ent * (oc_arr[e_idx, :] - cc_arr[e_idx, :])))

    gross_ret = (held_w * cc_arr).sum(axis=1) + entry_open_adj
    long_gross = (np.maximum(held_w, 0.0) * cc_arr).sum(axis=1)
    short_gross = (np.minimum(held_w, 0.0) * cc_arr).sum(axis=1)

    t100_lag = top100_mask.shift(1).fillna(False).to_numpy(dtype=bool)
    ew_cnt = t100_lag.sum(axis=1)
    ew_top100 = np.divide((cc_arr * t100_lag).sum(axis=1), ew_cnt, out=np.zeros(n_t), where=ew_cnt > 0)

    dw = np.diff(held_w, axis=0, prepend=0.0)
    turnover = np.abs(dw).sum(axis=1)
    total_bps_side = cfg.comm_bps_per_side + cfg.slippage_bps_per_side
    tx_cost = turnover * (total_bps_side / 10_000.0)
    trade_events = (np.abs(dw) > 1e-6).sum(axis=1)

    gross_short = np.abs(np.minimum(held_w, 0.0)).sum(axis=1)
    gross_long = np.maximum(held_w, 0.0).sum(axis=1)
    borrow_cost = gross_short * (cfg.borrow_bps_ann / 10_000.0) / 252.0

    net_excess = gross_ret - tx_cost - borrow_cost
    rf_daily = _prepare_daily_rf(rates_df, dates)
    ibkr_cash_daily = np.maximum(rf_daily - (cfg.ibkr_cash_spread_bps / 10_000.0) / 252.0, 0.0)
    total_ret = net_excess + ibkr_cash_daily

    ts = pd.DataFrame(
        {
            "gross_excess": gross_ret,
            "net_excess": net_excess,
            "total_ret": total_ret,
            "rf_daily": rf_daily,
            "ibkr_cash_daily": ibkr_cash_daily,
            "ew_top100": ew_top100,
            "long_leg_gross": long_gross,
            "short_leg_gross": short_gross,
            "tx_cost": tx_cost,
            "borrow_cost": borrow_cost,
            "turnover": turnover,
            "trade_events": trade_events,
            "gross_exposure": gross_long + gross_short,
            "net_exposure": gross_long - gross_short,
        },
        index=dates,
    )
    return {"timeseries": ts, "held_weights": pd.DataFrame(held_w, index=dates, columns=syms), "config": cfg}


def _cagr(r: pd.Series) -> float:
    eq = float((1.0 + r).prod())
    yrs = len(r) / 252.0
    if yrs <= 0 or eq <= 0:
        return -1.0
    return float(eq ** (1.0 / yrs) - 1.0)


def _max_dd(r: pd.Series) -> float:
    eq = (1.0 + r).cumprod()
    return float((eq / eq.cummax() - 1.0).min())


def _sharpe_ci(r: pd.Series) -> tuple[float, float, float]:
    v = r.dropna().to_numpy(dtype=float)
    n = len(v)
    if n < 20:
        return np.nan, np.nan, np.nan
    sd = float(np.std(v, ddof=1))
    if sd <= 1e-12:
        return 0.0, 0.0, 0.0
    sr = float(np.mean(v) / sd * np.sqrt(252.0))
    se = float(np.sqrt((1.0 + 0.5 * (sr / np.sqrt(252.0)) ** 2) / n) * np.sqrt(252.0))
    return sr, sr - 1.96 * se, sr + 1.96 * se


def run_factor_regression(net_excess: pd.Series, kf_df: pd.DataFrame) -> dict[str, float]:
    """OLS regression of daily net L/S excess returns on FF5 + MOM + ST_Rev (no statsmodels)."""
    kf = kf_df.copy()
    kf["date"] = pd.to_datetime(kf["date"]).dt.normalize()
    kf = kf.set_index("date").sort_index()
    factor_cols = [c for c in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM", "ST_Rev") if c in kf.columns]
    df = pd.concat([net_excess.rename("y"), kf[factor_cols]], axis=1).dropna()
    n = len(df)
    if n < 40:
        return {"n_obs": n, "ff_alpha_ann": np.nan, "ff_alpha_tstat": np.nan}

    y = df["y"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), df[factor_cols].to_numpy(dtype=float)])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = n - X.shape[1]
    s2 = float(np.sum(resid**2) / dof)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tstats = coef / se
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else np.nan

    out = {
        "n_obs": n,
        "ff_alpha_ann": float(coef[0] * 252.0),
        "ff_alpha_tstat": float(tstats[0]),
        "ff_alpha_pval": float(2.0 * (1.0 - stats.t.cdf(abs(tstats[0]), dof))),
        "ff_r2": float(r2),
    }
    for i, col in enumerate(factor_cols, 1):
        out[f"beta_{col}"] = float(coef[i])
        out[f"t_{col}"] = float(tstats[i])
    return out


def compute_performance_metrics(
    ts: pd.DataFrame,
    start: str,
    end: str,
    label: str = "sample",
    kf_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    sub = ts[(ts.index >= pd.Timestamp(start)) & (ts.index <= pd.Timestamp(end))]
    if len(sub) < 40:
        raise ValueError(f"Slice '{label}' too short ({len(sub)} days)")

    ex = sub["net_excess"]
    tot = sub["total_ret"]
    ew = sub["ew_top100"]
    rf = sub["rf_daily"]
    yrs = len(sub) / 252.0

    ex_cagr = _cagr(ex)
    tot_cagr = _cagr(tot)
    tbill_cagr = _cagr(rf)
    ew_cagr = _cagr(ew)
    ann_vol = float(ex.std(ddof=1) * np.sqrt(252.0))
    sr, sr_lo, sr_hi = _sharpe_ci(ex)

    dn = np.minimum(ex.to_numpy(dtype=float), 0.0)
    dd_sd = float(np.sqrt(np.mean(dn**2)) * np.sqrt(252.0))
    sortino = float(ex.mean() * 252.0 / dd_sd) if dd_sd > 1e-12 else 0.0
    max_dd_ex = _max_dd(ex)
    max_dd_tot = _max_dd(tot)
    calmar = float(ex_cagr / abs(max_dd_ex)) if abs(max_dd_ex) > 1e-12 else 0.0

    X = np.column_stack([np.ones(len(sub)), (ew - rf).to_numpy(dtype=float)])
    yv = ex.to_numpy(dtype=float)
    coef, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    s2 = float(np.sum(resid**2) / (len(sub) - 2))
    se_a = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]))
    alpha_t = float(coef[0] / se_a) if se_a > 1e-12 else np.nan

    active = sub["gross_exposure"] > 0.1
    long_vs_ew = float(((sub.loc[active, "long_leg_gross"] - sub.loc[active, "ew_top100"]).sum()) / yrs)
    short_vs_ew = float(((sub.loc[active, "short_leg_gross"] + sub.loc[active, "ew_top100"]).sum()) / yrs)

    m: dict[str, Any] = {
        "label": label,
        "start": sub.index.min().strftime("%Y-%m-%d"),
        "end": sub.index.max().strftime("%Y-%m-%d"),
        "days": int(len(sub)),
        "years": round(yrs, 2),
        "gross_cagr": _cagr(sub["gross_excess"]),
        "net_excess_cagr": ex_cagr,
        "total_cagr_with_ibkr_cash": tot_cagr,
        "tbill_cagr": tbill_cagr,
        "ew_top100_cagr": ew_cagr,
        "ann_vol": ann_vol,
        "sharpe_excess": sr,
        "sharpe_ci95_lo": sr_lo,
        "sharpe_ci95_hi": sr_hi,
        "sortino": sortino,
        "calmar_excess": calmar,
        "max_dd_excess": max_dd_ex,
        "max_dd_total": max_dd_tot,
        "alpha_vs_oex_ann": float(coef[0] * 252.0),
        "alpha_vs_oex_tstat": alpha_t,
        "beta_vs_oex": float(coef[1]),
        "long_leg_alpha_ann": long_vs_ew,
        "short_leg_alpha_ann": short_vs_ew,
        "annual_turnover": float(sub["turnover"].sum() / yrs),
        "trades_per_year": float(sub["trade_events"].sum() / yrs),
        "tx_cost_ann": float(sub["tx_cost"].sum() / yrs),
        "borrow_cost_ann": float(sub["borrow_cost"].sum() / yrs),
        "avg_gross_exp": float(sub["gross_exposure"].mean()),
    }
    if kf_df is not None and not kf_df.empty:
        ff = run_factor_regression(ex, kf_df)
        m["ff7_alpha_ann"] = ff.get("ff_alpha_ann", np.nan)
        m["ff7_alpha_tstat"] = ff.get("ff_alpha_tstat", np.nan)
        m["ff7_r2"] = ff.get("ff_r2", np.nan)
    return m


def append_experiment_log(
    log_path: Path, cfg: ShortInterestConfig, metrics: dict[str, Any], note: str = ""
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": note,
        **asdict(cfg),
        **metrics,
    }
    exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        if not exists:
            w.writeheader()
        w.writerow(rec)
