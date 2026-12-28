# Empirical Research Report — Fortnightly U.S. Large-Cap Short-Interest Long/Short (2018–2026)

> **Final Verdict: `REJECTED` (Do Not Deploy)**
>
> Both the frozen primary specification (`C_delta_sir_h10_n20`) and the untouched baseline (`A_baseline_delta_sir_h10_eq`) suffered a **statistically significant, broad-based reversal** across the locked 5-year out-of-sample Holdout (`2022-01-03 → 2026-12-08`). Even before transaction costs, `C_delta_sir_h10_n20` lost **`-6.99%/yr` gross** (`-11.63%/yr` net excess, Sharpe **`-1.01`**, MaxDD **`-49.6%`**, 7-factor $\alpha = -11.59\%$, $t = -2.24$). No post-holdout re-tuning or sign inversion was performed.

---

## 1. Executive Summary

- **Strategy Concept:** Twice monthly following FINRA's Consolidated Short Interest publication (`T_pub`, ~4:40 PM ET on the 7th NYSE trading day after settlement), buy the $N$ largest U.S. stocks with the largest two-week drop in split-adjusted Short Interest Ratio (`delta_sir`) and short the $N$ with the largest rise, dollar-neutral (`200%` Gross: `+100%` L / `-100%` S), held up to 10 trading days.
- **Universe & Data:** Dynamic point-in-time Top-100 U.S. equities by lagged 20-day mean market cap within a 512-stock S&P 500 daily universe (`98.0 / 100` avg coverage per cycle), paired with the official FINRA Consolidated Short Interest API (`2017-12-29 → 2026-12-15`, `104,214` rows, `0` missing symbols), split-adjusted non-spinoff share counts, daily OHLC bars, FRED `DGS3MO`, and Ken French daily FF5 + Momentum + Short-Term Reversal factors (`n_obs = 1,212` in Holdout through `2026-10-30`; `2,220` full 9Y).
- **Root Cause of Out-of-Sample Failure:** Post-publication drift **inverted into pre-publication front-running and post-publication mean reversion**:
  - In **Tune (`2018–2021`, 95 cycles)**, `delta_sir N=20` moved **`-16.4 bps` ($t = -0.97$)** before publication (`T_settle → T_pub`), then drifted **`+60.1 bps` ($t = +3.37$)** over Days `1..10` post-publication.
  - In **Holdout (`2022–2026`, 118 cycles)**, `delta_sir N=20` moved **`+41.1 bps` ($t = +2.40$, `60%` hit)** *before* publication (`T_settle → T_pub`, non-tradable) and then **reversed `-32.1 bps` ($t = -1.49$)** over Days `1..10` *after* publication. (`N=10` shows the exact same mirror-image flip: **`+48.5 bps` ($t = +2.01$)** pre-pub → **`-65.7 bps` ($t = -1.95$)** post-pub.)
  - Daily factor regressions corroborate this structural regime shift: `beta_ST_Rev` flipped from **`-0.053` ($t = -3.28$)** in Tune to **`+0.104` ($t = +4.78$)** in Holdout.
- **Experiment Count Disclosure:** **`51` total logged runs** in [`results/experiment_log.csv`](../results/experiment_log.csv) (`25` initial grid + `16` Stage 2 parameter plateau + `6` Stage 2 signal/execution checks = `47` Tune runs, plus `4` single-shot Holdout evaluations).

---

## 2. Pre-Registered Acceptance Scorecard (`2022-01-03 → 2026-12-08`, 4.91 yrs)

| Criterion | Target Threshold | `C_delta_sir_h10_n20` (`5.5 bp/side`, `35 bp` borrow) | `C_delta_sir_h10_n20` (`2.5 bp/side`, `35 bp` borrow) | `C_delta_sir_h10_n20` (`10.5 bp/side`, `150 bp` borrow) | `A_baseline_delta_sir_h10_eq` (`5.5 bp/side`, `35 bp` borrow) | Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Net Excess CAGR (Pure L/S) | `≥ 10%` | **`-11.63%`** | `-9.29%` | `-16.32%` | `-18.52%` | **FAIL** |
| Total CAGR w/ Cash (`T-Bill = 4.22%`) | `≥ 10%` | **`-8.79%`** | `-6.37%` | `-13.62%` | `-15.89%` | **FAIL** |
| Max Drawdown (Pure L/S / Total) | `≤ 30%` | **`-49.6%` / `-41.1%`** | `-42.9%` / `-33.4%` | `-61.1%` / `-54.5%` | `-68.0%` / `-62.6%` | **FAIL** |
| Excess Sharpe Ratio (`95% CI`) | `≥ 1.0` | **`-1.01`** (`[-1.90, -0.13]`) | `-0.79` (`[-1.67, +0.10]`) | `-1.48` (`[-2.37, -0.59]`) | `-1.13` (`[-2.01, -0.24]`) | **FAIL** |
| FF7 Alpha (Ann.) & $t$-stat | `≥ +2%`, `t ≥ 2.0` | **`-11.59%` (`t = -2.24`)** | `-8.99%` (`t = -1.74`) | `-17.03%` (`t = -3.27`) | `-18.99%` (`t = -2.52`) | **FAIL** |
| Calmar Ratio (Excess) | `≥ 0.5` | **`-0.23`** | `-0.22` | `-0.27` | `-0.27` | **FAIL** |
| Sortino Ratio (Excess) | `≥ 1.2` | **`-1.36`** | `-1.06` | `-1.95` | `-1.50` | **FAIL** |
| OOS Coverage & Regimes | `≥ 5y`, `≥ 2 regimes` | `4.91 yrs` (2022 bear, 2023–26 bull/AI, Pre/Post T+1) | `4.91 yrs` | `4.91 yrs` | `4.91 yrs` | **PASS** *(coverage)* |

*(Even **Gross** Holdout performance before any commissions, slippage, or borrow was **`-6.99%/yr`** for `N=20` and **`-14.10%/yr`** for `N=10`.)*

---

## 3. In-Sample Selection Summary (`2018–2021`, Before Holdout Unlock)

1. **Stage 1 In-Sample Diagnostics ([`stage1_diagnostics_dashboard.png`](../figures/stage1_diagnostics_dashboard.png)):**
   - Revealed high single-stock concentration in the `N=10` baseline (`BKNG`, `TSLA`, `MRNA` = `65.5%` of 4-year net P&L; `Excl Top-3 Winners` Sharpe dropped `0.90 → 0.33`).
   - Showed negative cycle-to-cycle rank persistence (`Spearman ρ = -0.08`, with `20–28%` of stocks flipping Long ↔ Short every two weeks), ruling out sticky hysteresis buffers.
2. **Stage 2 Parameter Plateau & Cost Stress ([`stage2_optimization_dashboard.png`](../figures/stage2_optimization_dashboard.png)):**
   - Tested a compact `N ∈ {15, 20, 25} × hold ∈ {7, 8, 10} × weighting ∈ {equal, capped_inv_vol}` plateau plus signal/execution checks (`rank_blend_sir_log`, `resid_delta_sir`, `t_pub_p1_close`).
   - Selected **`C_delta_sir_h10_n20`** (`delta_sir`, `N=20/leg`, `hold=10d`, equal-weight, `T_pub+1 Open`) as the single frozen primary candidate: highest full Tune Sharpe (`1.00`), highest `Excl Top-3` Sharpe (`0.57`, symmetric `0.88`), highest FF7 $t$-stat (`2.20`), balanced split-half performance (`2018–19 SR 0.93 | 2020–21 SR 1.08`), and widest cost breakeven (`15.76 bps/side` to 0% CAGR; `5.48 bps/side` to Sharpe 1.0).

---

## 4. Tune vs. Holdout vs. Full 9-Year Performance

| Spec | Sample | Gross CAGR | Net Excess CAGR | Total + Cash | T-Bill | Excess Sharpe | Max DD (Ex.) | FF7 $\alpha$ ($t$) | Long / Short $\alpha$ | Trades / Yr |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C_delta_sir_h10_n20`** | Tune (`2018–21`) | `+14.65%` | `+9.09%` | `+9.68%` | `1.13%` | **`+1.00`** | `-11.1%` | `+9.96%` (`+2.20`) | `+8.40%` / `+4.67%` | `1,568` |
| **`C_delta_sir_h10_n20`** | **Holdout (`2022–26`)** | **`-6.99%`** | **`-11.63%`** | **`-8.79%`** | `4.22%` | **`-1.01`** | **`-49.6%`** | **`-11.59%` (`-2.24`)** | `-2.04%` / `-4.38%` | `1,607` |
| **`C_delta_sir_h10_n20`** | Full 9Y (`2018–26`) | `+2.17%` | `-2.87%` | `-0.92%` | `2.82%` | `-0.22` | `-49.6%` | `-1.96%` (`-0.56`) | `+2.65%` / `-0.32%` | `1,589` |
| `C_delta_sir_h10_n20` *(2.5bp)* | Holdout (`2022–26`) | `-6.99%` | `-9.29%` | `-6.37%` | `4.22%` | `-0.79` | `-42.9%` | `-8.99%` (`-1.74`) | `-2.04%` / `-4.38%` | `1,607` |
| `C_delta_sir_h10_n20` *(2.5bp)* | Full 9Y (`2018–26`) | `+2.17%` | `-0.33%` | `+1.67%` | `2.82%` | `+0.02` | `-42.9%` | `+0.62%` (`+0.18`) | `+2.65%` / `-0.32%` | `1,589` |
| `A_baseline_delta_sir_h10_eq` | Tune (`2018–21`) | `+16.65%` | `+10.90%` | `+11.50%` | `1.13%` | `+0.90` | `-10.4%` | `+12.58%` (`+2.03`) | `+12.72%` / `+2.06%` | `814` |
| `A_baseline_delta_sir_h10_eq` | **Holdout (`2022–26`)** | **`-14.10%`** | **`-18.52%`** | **`-15.89%`** | `4.22%` | **`-1.13`** | **`-68.0%`** | **`-18.99%` (`-2.52`)** | `-2.49%` / `-9.69%` | `852` |
| `A_baseline_delta_sir_h10_eq` | Full 9Y (`2018–26`) | `-1.45%` | `-6.43%` | `-4.55%` | `2.82%` | `-0.37` | `-68.0%` | `-5.14%` (`-1.03`) | `+4.34%` / `-4.42%` | `835` |

---

## 5. Year-by-Year & Settlement-Regime Breakdown (`Net Excess %`)

| Slice | `C_delta_sir_h10_n20` (`5.5 bp`) | `C_delta_sir_h10_n20` (`2.5 bp`) | `A_baseline_delta_sir_h10_eq` (`5.5 bp`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `2018` *(Tune)* | `-0.69%` | `+1.76%` | `+1.24%` | Flat |
| `2019` *(Tune)* | `+14.18%` | `+17.14%` | `+15.32%` | Strong |
| `2020` *(Tune)* | `+7.10%` | `+9.89%` | `+5.61%` | COVID rally |
| `2021` *(Tune)* | `+16.62%` | `+19.65%` | `+22.68%` | Short-squeeze regime |
| **`2022` *(Holdout)*** | **`-17.17%`** | `-14.98%` | **`-23.86%`** | Bear market / rate shock |
| **`2023` *(Holdout)*** | **`-7.80%`** | `-5.37%` | **`-18.05%`** | Mega-cap AI rebound |
| `2024` *(Holdout)* | `+8.28%` | `+11.19%` | `+4.15%` | Only positive Holdout year |
| **`2025` *(Holdout)*** | **`-11.37%`** | `-9.01%` | `-1.27%` | Renewed reversal |
| **`2026` *(Holdout, YTD Dec 8)*** | **`-25.68%`** | `-23.91%` | **`-43.03%`** | Severe breakdown |
| **Pre-T+1 OOS** (`2022-01 → 2024-05-27`) | **`-11.22%`** | `-8.87%` | **`-20.45%`** | Not caused by May 2024 T+1 transition |
| **Post-T+1 OOS** (`2024-05-28 → 2026-12-08`) | **`-12.02%`** | `-9.68%` | **`-16.65%`** | Nearly identical loss rate post-T+1 |

---

## 6. Event-Time Drift & Factor Attribution Diagnostics

### Event-Time Drift: Tune vs. Holdout (`delta_sir`, `N=20`)

| Window | Tune (`2018–2021`, `95` cyc) | Holdout (`2022–2026`, `118` cyc) |
| :--- | :---: | :---: |
| **Pre-Pub (`T_settle → T_pub`, non-tradable)** | `-16.40 bps` ($t = -0.97$, `43%` hit) | **`+41.07 bps` ($t = +2.40$, `60%` hit)** |
| Overnight (`T_pub C → +1 O`) | `+0.99 bps` ($t = +0.23$) | `+2.72 bps` ($t = +0.79$) |
| `Cum Day 1..3` (tradable) | `+14.26 bps` ($t = +1.74$) | `-8.05 bps` ($t = -0.81$) |
| `Cum Day 1..5` (tradable) | `+33.00 bps` ($t = +2.89$, `67%` hit) | `-14.45 bps` ($t = -0.98$, `51%` hit) |
| `Cum Day 1..7` (tradable) | **`+53.69 bps` ($t = +3.60$, `65%` hit)** | `-15.02 bps` ($t = -0.85$, `46%` hit) |
| `Cum Day 1..10` (tradable) | **`+60.06 bps` ($t = +3.37$, `64%` hit)** | **`-32.11 bps` ($t = -1.49$, `47%` hit)** |
| `Day 8..10 Incr` | `+6.37 bps` ($t = +0.68$) | `-17.09 bps` ($t = -1.43$) |

### FF5 + Momentum + Short-Term Reversal Loadings (`C_delta_sir_h10_n20`, `5.5 bp/side`)

| Sample | `n_obs` | FF7 $\alpha$ (Ann.) | `t_alpha` | $R^2$ | `beta_Mkt-RF` (`t`) | `beta_MOM` (`t`) | `beta_ST_Rev` (`t`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tune (`2018–2021`) | `1,008` | `+9.96%` | `+2.20` | `0.031` | `-0.004` (`-0.27`) | `+0.038` (`+1.91`) | **`-0.053` (`-3.28`)** |
| Holdout (`2022–2026`) | `1,212` | **`-11.59%`** | **`-2.24`** | `0.033` | **`-0.056` (`-2.52`)** | `+0.069` (`+3.33`) | **`+0.104` (`+4.78`)** |
| Full 9Y (`2018–2026`) | `2,220` | `-1.96%` | `-0.56` | `0.014` | `-0.026` (`-2.07`) | `+0.040` (`+3.09`) | `+0.014` (`+1.09`) |

---

## 7. Concentration, Sector Attribution & Split Integrity Audit

- **Broad-Based Failure:** `C_delta_sir_h10_n20` Holdout Sharpe remains deeply negative under every trim: **`-1.01`** (Full), **`-0.88`** (Excl Top-1 Loser `MU`), **`-0.64`** (Excl Top-3 Losers `MU, AMD, NFLX`), **`-0.41`** (Excl Top-5 Losers), **`-0.96`** (Symmetric Excl Top-3 Winners & Top-3 Losers).
- **Sector Breakdown (`C_delta_sir_h10_n20`, Holdout):** Information Technology **`-17.02%`** (Long `+22.16%`, **Short `-39.18%`**), Consumer Discretionary **`-13.97%`**, Health Care **`-11.24%`**, Industrials **`-9.98%`**, Utilities **`-4.95%`**, Communication Services **`-4.07%`**. Only Real Estate (`+5.16%`), Energy (`+3.33%`), and Consumer Staples (`+0.90%`) were slightly positive.
- **Data Integrity:** Manual split audits confirmed `AAPL` (4:1), `NVDA` (10:1), `NFLX` (10:1), and `SNDK` (8:1) adjusted cleanly in `si_adj`. Per-stock P&L reconciled to `< 2.1e-17` on every run, and all `4/4` unit tests pass.

---

## 8. Limitations & Takeaways for Future Research

1. **Survivorship Bias:** The underlying S&P 500 price panel reflects modern constituents rather than historical delistings; adding delisted stocks would not reverse a `-11.6%/yr` large-cap failure driven by active mega-cap leaders (`MU`, `AMD`, `NFLX`, `TSLA`, `ABNB`).
2. **Real-Time Borrow & Crowding:** Flat `35–150 bps/yr` borrow ignores hard-to-borrow spikes, and the `2022–2026` `PrePub` price-in indicates daily securities-lending feeds now absorb most mega-cap shorting information days before FINRA's delayed release.
3. **Ken French Cutoff:** Daily Ken French factor files end `2026-10-30` (`1,212` Holdout days vs `1,238` price days); this trailing 26-day gap does not change any conclusion.
4. **No Post-Holdout Sign-Flip:** Inverting the signal ("long rising short interest") would have lost `-14.65%/yr` gross in `2018–2021` (Full 9Y flipped gross ≈ `-2.2%/yr`, deeply negative net of costs). Future work on short interest should move either to **daily securities-lending / borrow-fee data** (eliminating the 7-day lag) or **less-crowded mid/small-cap universes**.

---

## 9. Figures & Result Tables

- **Figures:** [`holdout_forensics_2022_2026.png`](../figures/holdout_forensics_2022_2026.png), [`equity_curves_2018_2026.png`](../figures/equity_curves_2018_2026.png), [`stage2_optimization_dashboard.png`](../figures/stage2_optimization_dashboard.png), [`stage1_diagnostics_dashboard.png`](../figures/stage1_diagnostics_dashboard.png), [`event_decay_curve.png`](../figures/event_decay_curve.png)
- **Tables:** [`holdout_summary.csv`](../results/holdout_summary.csv), [`holdout_yearly_regimes.csv`](../results/holdout_yearly_regimes.csv), [`holdout_stock_concentration.csv`](../results/holdout_stock_concentration.csv), [`holdout_leave_top_out.csv`](../results/holdout_leave_top_out.csv), [`holdout_sector_attribution.csv`](../results/holdout_sector_attribution.csv), [`holdout_event_decay.csv`](../results/holdout_event_decay.csv), [`holdout_factor_loadings.csv`](../results/holdout_factor_loadings.csv), [`stage2_tune_matrix.csv`](../results/stage2_tune_matrix.csv), [`stage2_cost_stress.csv`](../results/stage2_cost_stress.csv), [`experiment_log.csv`](../results/experiment_log.csv)
