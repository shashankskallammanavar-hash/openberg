"""Out-of-Sample Walk-Forward Strategy Backtester (Net of NSE Transaction Costs).

Compares a strictly causal T-1 Ridge supply-chain/news/macro/weekday signal (zero look-ahead)
against Buy & Hold and NIFTY 50, using true excess-return Sharpe (`rets - rf_daily`).
Any ex-post same-day attribution replay is separated cleanly into `ex_post_benchmark` so it
cannot be mistaken for a causal equity curve.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler


def _perf_stats(rets: np.ndarray, eq: np.ndarray, n_trades: int, rf_daily: float = 0.0) -> dict[str, Any]:
    if len(rets) < 5:
        return {
            "total_return_pct": 0.0,
            "ann_return_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "trades": 0,
        }
    tot = (eq[-1] / 100.0 - 1.0) * 100.0
    n_years = len(rets) / 252.0
    ann_ret = ((eq[-1] / 100.0) ** (1.0 / max(0.05, n_years)) - 1.0) * 100.0
    ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0) * 100.0)
    excess = rets - rf_daily
    sharpe = float((np.mean(excess) * 252.0) / (np.std(excess, ddof=1) * np.sqrt(252.0) + 1e-9))
    peaks = np.maximum.accumulate(eq)
    dd = (eq / peaks - 1.0) * 100.0
    max_dd = float(np.min(dd))
    active = rets[rets != 0]
    win_rate = float(np.mean(active > 0) * 100.0) if len(active) > 0 else 50.0
    return {
        "total_return_pct": round(float(tot), 2),
        "ann_return_pct": round(float(ann_ret), 2),
        "ann_vol_pct": round(ann_vol, 2),
        "sharpe": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 1),
        "trades": int(n_trades),
    }


def _simulate_long_flat(
    signal_excess: np.ndarray | list[float],
    actual_ret: np.ndarray,
    rf_daily: float,
    cost_bps: float = 10.0,
    threshold_bps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    sig_arr = np.asarray(signal_excess, dtype=float)
    thresh = threshold_bps / 10000.0
    pos = (sig_arr > thresh).astype(float)
    prev_pos = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev_pos)
    n_trades = int(np.sum(turnover > 0))
    cost = turnover * (cost_bps / 10000.0)
    strat_rets = pos * actual_ret + (1.0 - pos) * rf_daily - cost
    eq = 100.0 * np.cumprod(1.0 + strat_rets)
    return strat_rets, eq, n_trades


def run_oos_backtest(
    df: pd.DataFrame,
    ex_post_attr_oos_pred: np.ndarray | None = None,
    rf_annual: float = 0.067,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Run strictly causal 80/20 expanding walk-forward backtest net of NSE costs."""
    if df.empty or len(df) < 80:
        return {"available": False, "reason": "Need >= 80 NSE trading days for OOS strategy backtest."}

    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    split_idx = max(45, int(len(df) * 0.8))
    if split_idx >= len(df) - 10:
        return {"available": False, "reason": "OOS window too short."}

    # Strictly causal pre-open feature set (all NSE predictors lagged t-1; foreign feeds < t)
    lag_df = pd.DataFrame(index=df.index)
    lag_df["mkt_lag1"] = df["mkt_lag1"].fillna(0.0)
    lag_df["in_causal"] = df["input_causal"].fillna(0.0)
    lag_df["out_causal"] = df["output_causal"].fillna(0.0)
    lag_df["own_lag1"] = df["own_lag1"].fillna(0.0)
    lag_df["own_mom5"] = df["own_mom5"].fillna(0.0)
    lag_df["dow_mon"] = df["dow_mon"]
    lag_df["dow_tue"] = df["dow_tue"]
    lag_df["dow_thu"] = df["dow_thu"]
    lag_df["dow_fri"] = df["dow_fri"]
    for mc in (
        "amihud_lag1",
        "realized_vol_20d_lag1",
        "smb_lag1",
        "hml_lag1",
        "wml_lag1",
        "liq_lag1",
        "d_vix_lag1",
        "d_bank_lag1",
        "d_usdinr",
        "d_brent",
        "d_us10y",
        "d_us2y",
        "d_usvix",
        "d_dxy",
        "d_gold",
        "d_copper",
        "d_epu_lag1m",
    ):
        if mc in df.columns:
            lag_df[mc] = df[mc].fillna(0.0)

    train_news_days = int((df["news_raw"].iloc[:split_idx].abs() > 0).sum()) if "news_raw" in df.columns else 0
    if train_news_days >= 8 and "news_causal" in df.columns:
        lag_df["news_causal"] = df["news_causal"].fillna(0.0)

    active_cols = [c for c in lag_df.columns if lag_df[c].iloc[:split_idx].std() > 1e-10]
    if not active_cols:
        active_cols = ["mkt_lag1"]

    X_all = lag_df[active_cols].values
    y_all = df["target_excess"].values
    n = len(df)
    m = n - split_idx

    # Expanding-window daily walk-forward predictions (refit every 5 days for speed)
    causal_pred = np.zeros(m)
    alphas = np.logspace(-1, 4, 15)
    sc = StandardScaler()
    r_model = None
    for k, idx in enumerate(range(split_idx, n)):
        if k % 5 == 0 or r_model is None:
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_all[:idx])
            r_model = RidgeCV(alphas=alphas).fit(X_tr_s, y_all[:idx])
        causal_pred[k] = float(r_model.predict(sc.transform(X_all[idx : idx + 1]))[0])

    oos_dates = df.index[split_idx:]
    actual_ret = df["target_ret"].iloc[split_idx:].values
    mkt_ret = df["mkt_ret"].iloc[split_idx:].values

    causal_rets, causal_eq, causal_trades = _simulate_long_flat(
        causal_pred, actual_ret, rf_daily, cost_bps=cost_bps
    )
    bh_eq = 100.0 * np.cumprod(1.0 + actual_ret)
    mkt_eq = 100.0 * np.cumprod(1.0 + mkt_ret)

    strategies = [
        {"name": "Causal T-1 Signal (Net 10bps)", **_perf_stats(causal_rets, causal_eq, causal_trades, rf_daily)},
        {"name": "Buy & Hold (Target)", **_perf_stats(actual_ret, bh_eq, 1, rf_daily)},
        {"name": "NIFTY 50 Benchmark", **_perf_stats(mkt_ret, mkt_eq, 1, rf_daily)},
    ]

    ex_post_benchmark = None
    apt_eq = None
    if ex_post_attr_oos_pred is not None and len(ex_post_attr_oos_pred) == len(actual_ret):
        apt_rets, apt_eq_arr, apt_trades = _simulate_long_flat(
            ex_post_attr_oos_pred, actual_ret, rf_daily, cost_bps=cost_bps
        )
        apt_eq = apt_eq_arr
        ex_post_benchmark = {
            "name": "APT Same-Day Attribution (Non-Tradeable Ex-Post)",
            **_perf_stats(apt_rets, apt_eq_arr, apt_trades, rf_daily),
        }

    curve = []
    for i, dt in enumerate(oos_dates):
        pt: dict[str, Any] = {
            "date": dt.strftime("%Y-%m-%d"),
            "causal": round(float(causal_eq[i]), 2),
            "buy_hold": round(float(bh_eq[i]), 2),
            "nifty": round(float(mkt_eq[i]), 2),
        }
        if apt_eq is not None:
            pt["apt_ex_post"] = round(float(apt_eq[i]), 2)
        curve.append(pt)

    return {
        "available": True,
        "cost_bps": cost_bps,
        "rf_annual_pct": round(rf_annual * 100.0, 2),
        "start_date": oos_dates[0].strftime("%Y-%m-%d"),
        "end_date": oos_dates[-1].strftime("%Y-%m-%d"),
        "n_days": int(len(oos_dates)),
        "strategies": strategies,
        "ex_post_benchmark": ex_post_benchmark,
        "equity_curve": curve,
    }
