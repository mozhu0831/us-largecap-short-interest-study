# Do Delayed Public Short-Interest Releases Still Predict U.S. Mega-Cap Returns?

**An Independent 9-Year Empirical & Out-of-Sample Study (2018–2026)**

> **Headline Finding (`REJECTED` Out of Sample):**  
> A fortnightly dollar-neutral long/short strategy trading FINRA's public short-interest releases on the largest 100 U.S. equities earned **`+14.65%/yr` gross** (`+9.09%/yr` net excess, Sharpe **`+1.00`**, 7-factor $\alpha = +9.96\%$, $t = +2.20$) during the 4-year in-sample Tune window (`2018–2021`), then **completely reversed** during the locked 5-year out-of-sample Holdout (`2022–2026`): **`-6.99%/yr` gross** (`-11.63%/yr` net excess, Sharpe **`-1.01`**, MaxDD **`-49.6%`**, 7-factor $\alpha = -11.59\%$, $t = -2.24$).
>
> **Why it failed:** Event-time decomposition reveals a structural market-microstructure flip. In `2018–2021`, prices drifted **`+60.1 bps` ($t = +3.37$)** *after* FINRA publication. In `2022–2026`, prices moved **`+41.1 bps` ($t = +2.40$)** *before* publication (during the non-tradable 7-trading-day FINRA reporting lag) and then **mean-reverted `-32.1 bps`** after the public release.

![Holdout Forensic Audit](figures/holdout_forensics_2022_2026.png)

---

## 1. Research Question & Economic Hypothesis

Under **FINRA Rule 4560**, broker-dealers report equity short positions twice monthly as of settlement dates (`T_settle`), and FINRA publishes consolidated short interest approximately **7 NYSE trading days later** (`T_pub`, ~4:40 PM ET).

- **Hypothesis:** Short sellers are on average better informed than passive holders, and because FINRA's public release arrives with a delay, prices may adjust gradually over the 10 trading days following publication.
- **Trading Rule (200% Gross, Dollar-Neutral):** On each bi-monthly publication date (`T_pub`), rank the dynamic point-in-time Top-100 U.S. equities (by lagged 20-day mean market cap) by the two-week change in split-adjusted Short Interest Ratio, $\Delta \text{SIR} = \Delta(\text{Short Interest} / \text{Shares Outstanding})$:
  - **Long `+100%`:** Equal-weighted basket of the $N$ stocks with the largest **drop** in $\Delta \text{SIR}$ (short covering).
  - **Short `-100%`:** Equal-weighted basket of the $N$ stocks with the largest **rise** in $\Delta \text{SIR}$ (fresh shorting).
  - **Execution & Holding Period:** Enter on `T_pub + 1 Open` (earliest legal tradable auction after 4:40 PM ET release) and hold for up to `10` trading days (`T_pub + 10 Close` or next rebalance).

---

## 2. Key Results: Tune (`2018–2021`) vs. Locked Holdout (`2022–2026`)

All net returns are modeled at `200%` gross exposure (`+100%` L / `-100%` S) with **`0.5 bps` commission + `5.0 bps` slippage per side** (`5.5 bps/side` default) and **`35 bps/yr` short borrow**, plus realistic mega-cap auction (`2.5 bps/side`) and harsh stress (`10.5 bps/side`, `150 bps` borrow) benchmarks.

| Specification | Sample | Gross CAGR | Net Excess CAGR | Total + Cash Return | Excess Sharpe | Max DD | FF7 $\alpha$ ($t$-stat) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen Primary (`N=20, h=10, eq`)** *(5.5 bp/side)* | Tune (`2018–21`) | `+14.65%` | `+9.09%` | `+9.68%` | **`+1.00`** | `-11.1%` | `+9.96%` (`+2.20`) |
| **Frozen Primary (`N=20, h=10, eq`)** *(5.5 bp/side)* | **Holdout (`2022–26`)** | **`-6.99%`** | **`-11.63%`** | **`-8.79%`** *(T-Bill `4.22%`)* | **`-1.01`** | **`-49.6%`** | **`-11.59%` (`-2.24`)** |
| **Frozen Primary (`N=20, h=10, eq`)** *(5.5 bp/side)* | Full 9Y (`2018–26`) | `+2.17%` | `-2.87%` | `-0.92%` | `-0.22` | `-49.6%` | `-1.96%` (`-0.56`) |
| Frozen Primary *(2.5 bp/side realistic auction)* | **Holdout (`2022–26`)** | `-6.99%` | `-9.29%` | `-6.37%` | `-0.79` | `-42.9%` | `-8.99%` (`-1.74`) |
| Frozen Primary *(10.5 bp/side, 150 bp borrow)* | **Holdout (`2022–26`)** | `-6.99%` | `-16.32%` | `-13.62%` | `-1.48` | `-61.1%` | `-17.03%` (`-3.27`) |
| Baseline (`N=10, h=10, eq`) *(5.5 bp/side)* | Tune (`2018–21`) | `+16.65%` | `+10.90%` | `+11.50%` | `+0.90` | `-10.4%` | `+12.58%` (`+2.03`) |
| Baseline (`N=10, h=10, eq`) *(5.5 bp/side)* | **Holdout (`2022–26`)** | **`-14.10%`** | **`-18.52%`** | `-15.89%` | **`-1.13`** | **`-68.0%`** | **`-18.99%` (`-2.52`)** |

![Full 9-Year Equity Curves](figures/equity_curves_2018_2026.png)

---

## 3. Forensic Diagnosis: Why the Signal Inverted Out of Sample

### A. Pre-Publication Front-Running Replaced Post-Publication Drift
Comparing gross Long-minus-Short spreads (`N=20`, `delta_sir`) across the non-tradable reporting lag (`T_settle → T_pub`) and the tradable post-release window (`T_pub+1 Open → +10 Close`):

| Event Window | Tune (`2018–2021`, `95` cycles) | Holdout (`2022–2026`, `118` cycles) |
| :--- | :---: | :---: |
| **Pre-Publication (`T_settle → T_pub`, non-tradable)** | `-16.40 bps` ($t = -0.97$) | **`+41.07 bps` ($t = +2.40$, `60%` hit)** |
| Overnight (`T_pub Close → +1 Open`) | `+0.99 bps` ($t = +0.23$) | `+2.72 bps` ($t = +0.79$) |
| **Tradable `Cum Day 1..7`** | **`+53.69 bps` ($t = +3.60$, `65%` hit)** | **`-15.02 bps` ($t = -0.85$)** |
| **Tradable `Cum Day 1..10`** | **`+60.06 bps` ($t = +3.37$, `64%` hit)** | **`-32.11 bps` ($t = -1.49$)** |

By `2022–2026`, real-time securities-lending feeds and daily short-interest estimators priced the shorting flow *during* FINRA's 7-trading-day reporting lag, turning the public release into a crowded "buy-the-rumor, sell-the-news" reversal.

### B. Factor-Loading Flip & Broad-Based Failure
- **Short-Term Reversal Flip:** In daily FF5 + Momentum + Short-Term Reversal regressions (`N=20`), `beta_ST_Rev` flipped from **`-0.053` ($t = -3.28$)** in Tune (post-event continuation) to **`+0.104` ($t = +4.78$)** in Holdout (chasing exhausted short-term moves).
- **Not Caused by T+1 Settlement:** Pre-May 2024 OOS (`-11.22%` CAGR) and Post-May 2024 OOS (`-12.02%` CAGR) lost at nearly identical rates.
- **Not a Single Outlier:** Excluding the top-3 Holdout losers (`MU`, `AMD`, `NFLX`) still leaves Holdout Sharpe at **`-0.64`** (Symmetric Excl-3: **`-0.96`**). Losses spanned IT (`-17.0%`, Short leg `-39.2%`), Consumer Discretionary (`-14.0%`), Health Care (`-11.2%`), and Industrials (`-10.0%`).

---

## 4. Methodology & Engineering Safeguards

- **Strict Anti-Overfitting Protocol:** All exploratory event studies, Stage 1 diagnostics, and Stage 2 parameter-plateau/concentration checks (`47` total Tune configurations, fully logged in [`results/experiment_log.csv`](results/experiment_log.csv)) were restricted to `2018-01-01 → 2021-12-31`. One primary specification (`C_delta_sir_h10_n20`) and the untouched baseline (`A_baseline_delta_sir_h10_eq`) were then frozen and evaluated **once** on `2022-01-03 → 2026-12-08`, with zero post-holdout re-tuning or sign-flipping.
- **Split-Safe Share Accounting:** Both raw FINRA short-interest share counts and quarterly shares outstanding are adjusted strictly causally via cumulative future non-spinoff split factors (`AAPL` 4:1, `NVDA` 10:1, `NFLX` 10:1, `SNDK` 8:1 all verified).
- **Exact Open/Close & Per-Stock P&L Reconciliation:** All daily portfolio net returns reconcile to exact per-stock attribution to `< 3e-17`.
- **Automated Unit Tests (`4/4` passing):** Split-adjustment invariance, strict zero-lookahead perturbation tests, 200% gross / 0% net exposure invariants, and capped inverse-volatility weight-bound verification.

---

## 5. Repository Structure

```text
├── README.md                          # Executive summary & key findings
├── docs/
│   └── RESEARCH_REPORT.md             # Full quantitative research report & scorecard
├── figures/
│   ├── event_decay_curve.png          # In-sample event-time drift (2018–2021)
│   ├── stage1_diagnostics_dashboard.png   # Stage 1 yearly, daily drift & Leave-Top-K-Out
│   ├── stage2_optimization_dashboard.png  # Stage 2 parameter plateau & cost breakeven
│   ├── equity_curves_2018_2026.png    # 9-year cumulative equity & drawdown curves
│   └── holdout_forensics_2022_2026.png    # 5-year Holdout forensic audit dashboard
├── results/                           # Summary CSV tables & complete 51-run experiment log
├── src/
│   ├── config.py                      # Paths, FINRA calendar offset, ticker normalization
│   ├── fetch_finra_and_ff.py          # Official FINRA SI API & Ken French factor downloader
│   ├── data_prep.py                   # Split adjustment, share sanitization, PIT Top-100 mask
│   ├── backtest_engine.py             # Dollar-neutral L/S engine, costs, FF7 OLS attribution
│   ├── run_event_study_and_tune.py    # Event study, Tune grid & locked Holdout runner
│   ├── run_stage1_diagnostics.py      # Stage 1 in-sample forensic diagnostics
│   ├── run_stage2_optimization.py     # Stage 2 plateau check & cost stress matrix
│   └── run_holdout_forensics.py       # Post-Holdout forensic decomposition (no re-tuning)
├── tests/
│   └── test_integrity.py              # 4 automated look-ahead, split & accounting unit tests
└── requirements.txt
```

---

## 6. Running Unit Tests & Reproducing

Install dependencies and run the integrity test suite (requires no external market data):

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

To fetch public FINRA short-interest and Ken French daily factor data (once daily equity OHLC, splits, shares outstanding, constituent sectors, and FRED `DGS3MO` rates are placed in `data/raw/`):

```bash
python src/fetch_finra_and_ff.py
python src/run_event_study_and_tune.py
python src/run_stage1_diagnostics.py
python src/run_stage2_optimization.py
python src/run_event_study_and_tune.py --unlock-holdout --frozen-spec C_delta_sir_h10_n20
python src/run_holdout_forensics.py
```

Read the complete technical report in [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md).
