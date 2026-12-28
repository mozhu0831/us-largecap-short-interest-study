"""Automated split-adjustment, zero-look-ahead, and P&L accounting unit tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest_engine import ShortInterestConfig, run_short_interest_backtest
from src.data_prep import prepare_short_interest_dataset


def _make_synth_equity_inputs(n_days: int = 200, inject_split: bool = False):
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    syms = [f"S{i:02d}" for i in range(25)]
    split_date = dates[100]

    ib_rows, yf_rows, sh_rows, si_rows = [], [], [], []
    rng = np.random.default_rng(11)
    for j, s in enumerate(syms):
        rets = rng.normal(0.0003, 0.01, len(dates))
        close = 100.0 * np.cumprod(1.0 + rets)
        opn = close * 0.998  # deterministic +20 bps open->close intraday move for testing
        for i, dt in enumerate(dates):
            ib_rows.append({"date": dt, "symbol": s, "open": opn[i], "high": close[i], "low": opn[i], "close": close[i], "volume": 1e6, "average": close[i]})
            yf_rows.append({"date": dt, "ticker": s, "close": close[i], "volume": 1e6, "stock_splits": 4.0 if (inject_split and s == "S00" and dt == split_date) else 0.0})

        base_sh = 1e9 * (1.0 + 0.02 * j)
        for q_i in (0, 60, 120):
            dt = dates[q_i]
            raw_sh = base_sh * (4.0 if (inject_split and s == "S00" and dt >= split_date) else 1.0)
            sh_rows.append({"symbol": s, "date": dt, "shares_outstanding_basic": raw_sh, "shares_outstanding_diluted": raw_sh})

        base_si = 2e7 + j * 1e6
        for k in range(10, len(dates) - 15, 11):
            dt = dates[k]
            raw_si = base_si * (4.0 if (inject_split and s == "S00" and dt >= split_date) else 1.0)
            if s != "S00":
                raw_si *= (1.0 + 0.005 * (j - 12)) if k > 10 else 1.0
            si_rows.append({"symbol": s, "settlementDate": dt, "currentShortPositionQuantity": raw_si, "daysToCoverQuantity": 2.0 + 0.1 * j})

    splits = [{"symbol": "S00", "effective_date": split_date, "split_factor": 4.0, "is_spin_off_proxy": False}] if inject_split else []
    av_splits = pd.DataFrame(splits, columns=["symbol", "effective_date", "split_factor", "is_spin_off_proxy"])
    cst = pd.DataFrame({"ticker": syms, "sector": ["Tech" if i % 2 == 0 else "Health" for i in range(len(syms))]})
    rates = pd.DataFrame({"date": dates, "series_id": "DGS3MO", "value": 4.0})
    return (
        pd.DataFrame(ib_rows),
        pd.DataFrame(yf_rows),
        av_splits,
        pd.DataFrame(sh_rows),
        pd.DataFrame(si_rows),
        cst,
        rates,
    )


class TestShortInterestIntegrity(unittest.TestCase):
    def test_split_adjustment_eliminates_fake_delta_si(self) -> None:
        ib, yf, sp, sh, si, cst, _ = _make_synth_equity_inputs(n_days=200, inject_split=True)
        data = prepare_short_interest_dataset(ib, yf, sp, sh, si, cst, top_n=25)
        ev = data["si_events"]
        s00 = ev[ev["symbol"] == "S00"].sort_values("settlementDate").dropna(subset=["delta_sir"])
        self.assertGreater(len(s00), 5)
        self.assertLess(s00["delta_sir"].abs().max(), 1e-10)
        self.assertLess(s00["log_si_chg"].abs().max(), 1e-10)

    def test_zero_lookahead_universe_and_pnl(self) -> None:
        ib, yf, sp, sh, si, cst, rates = _make_synth_equity_inputs(n_days=200, inject_split=False)
        cutoff = pd.Timestamp("2020-07-01")

        ib_p = ib.copy()
        ib_p.loc[ib_p["date"] > cutoff, ["open", "high", "low", "close"]] *= 5.0
        yf_p = yf.copy()
        yf_p.loc[yf_p["date"] > cutoff, "close"] *= 5.0
        sh_p = sh.copy()
        sh_p.loc[sh_p["date"] > cutoff, "shares_outstanding_basic"] *= 3.0
        si_p = si.copy()
        si_p.loc[si_p["settlementDate"] > cutoff, "currentShortPositionQuantity"] *= 10.0

        da = prepare_short_interest_dataset(ib, yf, sp, sh, si, cst, top_n=25)
        db = prepare_short_interest_dataset(ib_p, yf_p, sp, sh_p, si_p, cst, top_n=25)

        cfg = ShortInterestConfig(name="pit_check", signal_col="delta_sir", n_per_leg=5, hold_days=10, gross_leverage=2.0)
        ra = run_short_interest_backtest(da, cfg, rates_df=rates)
        rb = run_short_interest_backtest(db, cfg, rates_df=rates)

        le = ra["timeseries"].index <= cutoff
        np.testing.assert_array_equal(da["top100_mask"].loc[le].to_numpy(), db["top100_mask"].loc[le].to_numpy())
        np.testing.assert_allclose(ra["held_weights"].loc[le].to_numpy(), rb["held_weights"].loc[le].to_numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(ra["timeseries"].loc[le, "net_excess"].to_numpy(), rb["timeseries"].loc[le, "net_excess"].to_numpy(), atol=0.0, rtol=0.0)

    def test_200pct_gross_open_entry_and_cost_sensitivity(self) -> None:
        ib, yf, sp, sh, si, cst, rates = _make_synth_equity_inputs(n_days=200, inject_split=False)
        data = prepare_short_interest_dataset(ib, yf, sp, sh, si, cst, top_n=25)

        cfg_lo = ShortInterestConfig(name="lo_cost", n_per_leg=5, hold_days=10, gross_leverage=2.0, comm_bps_per_side=0.5, slippage_bps_per_side=2.0, borrow_bps_ann=35.0)
        cfg_hi = ShortInterestConfig(name="hi_cost", n_per_leg=5, hold_days=10, gross_leverage=2.0, comm_bps_per_side=0.5, slippage_bps_per_side=10.0, borrow_bps_ann=150.0)
        r_lo = run_short_interest_backtest(data, cfg_lo, rates_df=rates)
        r_hi = run_short_interest_backtest(data, cfg_hi, rates_df=rates)

        active = r_lo["timeseries"]["gross_exposure"] > 0.1
        self.assertTrue(active.any())
        np.testing.assert_allclose(r_lo["timeseries"].loc[active, "gross_exposure"].to_numpy(), 2.0, atol=1e-10)
        np.testing.assert_allclose(r_lo["timeseries"].loc[active, "net_exposure"].to_numpy(), 0.0, atol=1e-10)
        self.assertLess(float(r_hi["timeseries"]["net_excess"].sum()), float(r_lo["timeseries"]["net_excess"].sum()))
        expected_b = 1.0 * (35.0 / 10_000.0) / 252.0
        np.testing.assert_allclose(r_lo["timeseries"].loc[active, "borrow_cost"].to_numpy(), expected_b, atol=1e-12)

    def test_rank_blend_and_capped_inv_vol_invariants(self) -> None:
        ib, yf, sp, sh, si, cst, rates = _make_synth_equity_inputs(n_days=200, inject_split=False)
        ib_v = ib.copy()
        rng = np.random.default_rng(7)
        s00_mask = ib_v["symbol"] == "S00"
        s00_rets = rng.normal(0.0, 0.08, s00_mask.sum())
        s00_px = 100.0 * np.cumprod(1.0 + s00_rets)
        ib_v.loc[s00_mask, "close"] = s00_px
        ib_v.loc[s00_mask, "open"] = s00_px * 0.998

        cutoff = pd.Timestamp("2020-07-01")
        ib_vp = ib_v.copy()
        ib_vp.loc[ib_vp["date"] > cutoff, ["open", "high", "low", "close"]] *= 4.0
        si_p = si.copy()
        si_p.loc[si_p["settlementDate"] > cutoff, "currentShortPositionQuantity"] *= 8.0

        da = prepare_short_interest_dataset(ib_v, yf, sp, sh, si, cst, top_n=25)
        db = prepare_short_interest_dataset(ib_vp, yf, sp, sh, si_p, cst, top_n=25)

        n_leg = 5
        cfg = ShortInterestConfig(
            name="blend_civ",
            signal_col="rank_blend_sir_log",
            weighting="capped_inv_vol",
            n_per_leg=n_leg,
            hold_days=8,
            gross_leverage=2.0,
        )
        ra = run_short_interest_backtest(da, cfg, rates_df=rates)
        rb = run_short_interest_backtest(db, cfg, rates_df=rates)

        le = ra["timeseries"].index <= cutoff
        np.testing.assert_allclose(ra["held_weights"].loc[le].to_numpy(), rb["held_weights"].loc[le].to_numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(ra["timeseries"].loc[le, "net_excess"].to_numpy(), rb["timeseries"].loc[le, "net_excess"].to_numpy(), atol=0.0, rtol=0.0)

        active = ra["timeseries"]["gross_exposure"] > 0.1
        self.assertTrue(active.any())
        np.testing.assert_allclose(ra["timeseries"].loc[active, "gross_exposure"].to_numpy(), 2.0, atol=1e-10)
        np.testing.assert_allclose(ra["timeseries"].loc[active, "net_exposure"].to_numpy(), 0.0, atol=1e-10)

        w_act = ra["held_weights"].loc[active].to_numpy()
        nz = np.abs(w_act)[np.abs(w_act) > 1e-12]
        self.assertGreaterEqual(float(nz.min()), 0.5 / n_leg - 1e-10)
        self.assertLessEqual(float(nz.max()), 1.75 / n_leg + 1e-10)


if __name__ == "__main__":
    unittest.main()
