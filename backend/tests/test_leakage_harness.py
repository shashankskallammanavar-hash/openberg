"""Automated Leakage-Detection Harness & Econometric Unit Tests.

Tests run cleanly offline using synthetic/cached frames without reaching Yahoo Finance:
1. Positive look-ahead trap: injecting tomorrow's target return (`shift(-1)`) MUST drive
   Mode 2 OOS R^2_zero > 0.90 (proving the harness catches look-ahead leakage).
2. Temporal shift trap: shuffling/shifting cross-border predictors degrades correlation.
3. Yield unit test: `^TNX` / `DGS2` changes are computed in basis points (`diff * 100`),
   not percentage returns of a yield level.
4. NSE calendar test: non-NSE dates in cross-border feeds do NOT produce 0% return rows.
5. Trailing residual test: altering the final 20% of `^NSEBANK` returns MUST NOT change
   Mode 2 / `d_bank_resid` values in the first 80% of rows.
6. Macro metadata check: `macro_engine` uses MoSPI India IIP / FRED INDEPUINDXM, never US INDPRO.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import macro_engine, market_data
from app.models import capm_apt, factor_discovery


def _make_synthetic_frames(n_nse: int = 240, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    nse_dates = pd.bdate_range("2025-01-01", periods=n_nse)
    # Add extra non-NSE holiday days for US/foreign series (simulating cross-border mismatches)
    us_extra = pd.to_datetime(["2025-01-26", "2025-03-14", "2025-04-14", "2025-08-15", "2025-10-02"])
    us_dates = nse_dates.union(us_extra).sort_values()

    mkt_r = rng.normal(0.0004, 0.01, size=n_nse)
    bank_r = 1.15 * mkt_r + rng.normal(0.0, 0.006, size=n_nse)
    tgt_r = 0.9 * mkt_r + rng.normal(0.0001, 0.012, size=n_nse)
    peer_in_r = 0.6 * mkt_r + rng.normal(0.0, 0.01, size=n_nse)
    us_peer_r = rng.normal(0.0005, 0.015, size=len(us_dates))
    tnx_levels = 4.5 + np.cumsum(rng.normal(0.0, 0.04, size=len(us_dates)))

    def _df(idx, rets, start_p=100.0):
        c = start_p * np.cumprod(1.0 + rets)
        return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1_000_000}, index=idx)

    return {
        "TEST.NS": _df(nse_dates, tgt_r, 1000.0),
        "^NSEI": _df(nse_dates, mkt_r, 24000.0),
        "^NSEBANK": _df(nse_dates, bank_r, 51000.0),
        "^INDIAVIX": pd.DataFrame({"open": 15.0, "high": 16.0, "low": 14.0, "close": 15.0 + np.cumsum(rng.normal(0, 0.3, n_nse)), "volume": 0}, index=nse_dates),
        "PEERIN.NS": _df(nse_dates, peer_in_r, 500.0),
        "NVDA": _df(us_dates, us_peer_r, 120.0),
        "^TNX": pd.DataFrame({"open": tnx_levels, "high": tnx_levels, "low": tnx_levels, "close": tnx_levels, "volume": 0}, index=us_dates),
        "BZ=F": _df(us_dates, rng.normal(0.0, 0.02, len(us_dates)), 80.0),
    }


class TestLeakageHarness(unittest.TestCase):
    def test_no_synthetic_nse_holiday_zeros(self) -> None:
        frames = _make_synthetic_frames()
        rets = market_data.build_return_matrix(frames, nse_calendar_only=True, lag_foreign=True)
        # Index must strictly stay within ^NSEI dates (zero extra foreign holiday rows)
        self.assertTrue(rets.index.isin(frames["^NSEI"].index).all())
        self.assertLessEqual(len(rets), len(frames["^NSEI"]))

    def test_tnx_change_is_basis_points_not_pct(self) -> None:
        dates = pd.bdate_range("2025-01-01", periods=5)
        frames = {
            "^NSEI": pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]}, index=dates),
            "^TNX": pd.DataFrame({"close": [4.00, 4.05, 4.00, 4.10, 4.00]}, index=dates),
        }
        rets = market_data.build_return_matrix(frames, nse_calendar_only=True, lag_foreign=False)
        # Row 0 (2025-01-01) is NaN across both and dropped; index[0] is 2025-01-02 (4.00 -> 4.05 = +5.0 bps)
        self.assertAlmostEqual(float(rets["^TNX"].iloc[0]), 5.0, places=5)
        self.assertAlmostEqual(float(rets["^TNX"].iloc[1]), -5.0, places=5)

    def test_positive_leakage_trap_catches_future_target(self) -> None:
        frames = _make_synthetic_frames(n_nse=240)
        rets = market_data.build_return_matrix(frames, nse_calendar_only=True, lag_foreign=True)
        df = capm_apt.prepare_factor_dataset(
            "TEST.NS",
            frames["TEST.NS"],
            rets,
            inputs=[{"peer_ticker": "PEERIN.NS", "weight": 0.5}, {"peer_ticker": "NVDA", "weight": 0.5}],
            outputs=[],
            news_events=[],
        )
        # Inject forbidden look-ahead signal (future/today target into causal predictor slot)
        df_leaked = df.copy()
        df_leaked["mkt_lag1"] = df_leaked["target_excess"]  # leakage proxy!
        res = capm_apt.run_capm_and_apt(df_leaked, frames=frames, inputs=[{"peer_ticker": "PEERIN.NS", "weight": 0.5}], outputs=[])
        self.assertTrue(res["causal_forecast"]["available"])
        self.assertGreater(res["causal_forecast"]["ridge_oos"]["oos_r2_vs_zero"], 0.90)

    def test_foreign_lag_prevents_same_day_cross_border_leak(self) -> None:
        frames = _make_synthetic_frames(n_nse=240, seed=7)
        # Deliberately tie TEST.NS return on date t to NVDA return on date t (same calendar date, which settles AFTER NSE close!)
        nvda_r = frames["NVDA"]["close"].pct_change().reindex(frames["TEST.NS"].index).fillna(0.0)
        frames["TEST.NS"]["close"] = 1000.0 * np.cumprod(1.0 + 0.85 * nvda_r.values)
        rets_lagged = market_data.build_return_matrix(frames, nse_calendar_only=True, lag_foreign=True)
        df_lagged = capm_apt.prepare_factor_dataset(
            "TEST.NS",
            frames["TEST.NS"],
            rets_lagged,
            inputs=[{"peer_ticker": "NVDA", "weight": 1.0}],
            outputs=[],
            news_events=[],
        )
        # Because NVDA is lagged strictly < t, Mode 1 R^2 must NOT absorb the post-close same-day correlation
        res = capm_apt.run_capm_and_apt(df_lagged, frames=frames, inputs=[{"peer_ticker": "NVDA", "weight": 1.0}], outputs=[])
        self.assertLess(res["apt"]["r2"], 0.25)

    def test_trailing_bank_residual_has_no_future_leak(self) -> None:
        frames1 = _make_synthetic_frames(n_nse=220, seed=11)
        frames2 = {k: v.copy() for k, v in frames1.items()}
        # Drastically perturb final 20% of ^NSEBANK prices
        cutoff = int(len(frames2["^NSEBANK"]) * 0.8)
        frames2["^NSEBANK"].iloc[cutoff:, frames2["^NSEBANK"].columns.get_loc("close")] *= 1.35

        r1 = market_data.build_return_matrix(frames1, nse_calendar_only=True, lag_foreign=True)
        r2 = market_data.build_return_matrix(frames2, nse_calendar_only=True, lag_foreign=True)
        d1 = capm_apt.prepare_factor_dataset("TEST.NS", frames1["TEST.NS"], r1, [], [], [])
        d2 = capm_apt.prepare_factor_dataset("TEST.NS", frames2["TEST.NS"], r2, [], [], [])

        head = cutoff - 5
        np.testing.assert_allclose(d1["d_bank_resid"].iloc[:head].values, d2["d_bank_resid"].iloc[:head].values, atol=1e-12)

    def test_macro_uses_mospi_not_us_indpro(self) -> None:
        self.assertNotIn("INDPRO", macro_engine.FRED_SERIES.values())
        self.assertEqual(macro_engine.FRED_SERIES.get("epu"), "INDEPUINDXM")

    def test_factor_discovery_detects_planted_causal_peer_and_orthogonality(self) -> None:
        frames = _make_synthetic_frames(n_nse=240, seed=19)
        dates = frames["TEST.NS"].index
        rng = np.random.default_rng(19)
        lead_r = rng.normal(0.0002, 0.015, size=len(dates))
        # TEST.NS on day t is strongly driven by LEADPEER.NS on day t-1 (true causal lead)
        tgt_r = 0.85 * pd.Series(lead_r).shift(1).fillna(0.0).values + rng.normal(0.0, 0.004, size=len(dates))

        def _mk_df(r, p0=100.0):
            c = p0 * np.cumprod(1.0 + r)
            return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1_000_000}, index=dates)

        frames["LEADPEER.NS"] = _mk_df(lead_r, 250.0)
        frames["TEST.NS"] = _mk_df(tgt_r, 1000.0)
        rets = market_data.build_return_matrix(frames, nse_calendar_only=True, lag_foreign=True)
        df = capm_apt.prepare_factor_dataset("TEST.NS", frames["TEST.NS"], rets, [], [], [])

        fd = factor_discovery.run_factor_discovery(
            target_ticker="TEST.NS",
            factor_df=df,
            uni_frames={"^NSEI": frames["^NSEI"], "LEADPEER.NS": frames["LEADPEER.NS"], "PEERIN.NS": frames["PEERIN.NS"]},
            fundamentals=[{"ticker": "LEADPEER.NS", "company_name": "Lead Peer Ind", "sector": "Auto Components"}],
            frames=frames,
        )
        self.assertTrue(fd["available"])
        # PCA latent scores must remain strictly orthogonal
        self.assertLess(fd["max_pc_offdiag_corr"], 0.01)
        # Expanding PLS must detect true t-1 causal relationship out-of-sample
        self.assertGreater(fd["pls_oos"]["oos_r2_vs_zero"], 0.45)
        new_feats = [r["feature"] for r in fd["top_new_discoveries"]]
        self.assertIn("peer_LEADPEER_NS_lag1", new_feats)

    def test_factor_discovery_rejects_same_day_non_causal_peer(self) -> None:
        frames = _make_synthetic_frames(n_nse=240, seed=29)
        dates = frames["TEST.NS"].index
        rng = np.random.default_rng(29)
        same_r = rng.normal(0.0, 0.015, size=len(dates))
        # Contemporaneous same-day co-movement only (no t-1 causal signal)
        tgt_r = 0.90 * same_r + rng.normal(0.0, 0.004, size=len(dates))

        def _mk_df(r, p0=100.0):
            c = p0 * np.cumprod(1.0 + r)
            return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1_000_000}, index=dates)

        frames["SAMEPEER.NS"] = _mk_df(same_r, 300.0)
        frames["TEST.NS"] = _mk_df(tgt_r, 1000.0)
        rets = market_data.build_return_matrix(frames, nse_calendar_only=True, lag_foreign=True)
        df = capm_apt.prepare_factor_dataset("TEST.NS", frames["TEST.NS"], rets, [], [], [])

        fd = factor_discovery.run_factor_discovery(
            target_ticker="TEST.NS",
            factor_df=df,
            uni_frames={"^NSEI": frames["^NSEI"], "SAMEPEER.NS": frames["SAMEPEER.NS"]},
            frames=frames,
        )
        self.assertTrue(fd["available"])
        self.assertLess(fd["pls_oos"]["oos_r2_vs_zero"], 0.15)


if __name__ == "__main__":
    unittest.main()
