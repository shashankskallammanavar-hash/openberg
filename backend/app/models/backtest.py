"""Out-of-Sample Walk-Forward Strategy Backtester (Net of NSE Transaction Costs).
Compares a strictly causal T-1 Ridge supply-chain/news/weekday signal (zero look-ahead)
and an ex-post APT factor-conditioned strategy against Buy & Hold and NIFTY 50."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler


def _perf_stats(rets: np.ndarray, eq: np.ndarray, n_trades: int) -> dict[str, Any]:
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
    sharpe = float((np.mean(rets) * 252.0) / (np.std(rets, ddof=1) * np.sqrt(252.0) + 1e-9))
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
    apt_oos_pred: np.ndarray | None = None,
    rf_annual: float = 0.067,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Run 80/20 walk-forward equity curve backtest net of NSE transaction costs."""
    if df.empty or len(df) < 60:
        return {"available": False, "reason": "Need >= 60 trading days for OOS strategy backtest."}

    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    split_idx = max(30, int(len(df) * 0.8))
    if split_idx >= len(df) - 10:
        return {"available": False, "reason": "OOS window too short."}

    # Strictly causal T-1 features (known before day t open)
    lag_df = pd.DataFrame(index=df.index)
    lag_df["mkt_lag1"] = df["mkt_excess"].shift(1).fillna(0.0)
    lag_df["in_lag1"] = df["input_ret"].shift(1).fillna(0.0)
    lag_df["out_lag1"] = df["output_ret"].shift(1).fillna(0.0)
    lag_df["own_lag1"] = df["target_excess"].shift(1).fillna(0.0)
    lag_df["own_mom5"] = df["target_excess"].rolling(5).mean().shift(1).fillna(0.0)
    lag_df["dow_mon"] = df["dow_mon"]
    lag_df["dow_tue"] = df["dow_tue"]
    lag_df["dow_thu"] = df["dow_thu"]
    lag_df["dow_fri"] = df["dow_fri"]

    train_news_days = int((df["news_raw"].iloc[:split_idx].abs() > 0).sum()) if "news_raw" in df.columns else 0
    if train_news_days >= 8:
        lag_df["news_lag1"] = df["news_score"].shift(1).fillna(0.0)

    X_tr = lag_df.iloc[:split_idx].values
    y_tr = df["target_excess"].iloc[:split_idx].values
    X_te = lag_df.iloc[split_idx:].values

    scaler = StandardScaler()
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit(scaler.fit_transform(X_tr), y_tr)
    causal_pred = ridge.predict(scaler.transform(X_te))

    oos_dates = df.index[split_idx:]
    actual_ret = df["target_ret"].iloc[split_idx:].values
    mkt_ret = df["mkt_ret"].iloc[split_idx:].values

    causal_rets, causal_eq, causal_trades = _simulate_long_flat(
        causal_pred, actual_ret, rf_daily, cost_bps=cost_bps
    )

    bh_eq = 100.0 * np.cumprod(1.0 + actual_ret)
    mkt_eq = 100.0 * np.cumprod(1.0 + mkt_ret)

    strategies = [
        {"name": "Causal T-1 Signal (Net)", **_perf_stats(causal_rets, causal_eq, causal_trades)},
        {"name": "Buy & Hold (Target)", **_perf_stats(actual_ret, bh_eq, 1)},
        {"name": "NIFTY 50 Benchmark", **_perf_stats(mkt_ret, mkt_eq, 1)},
    ]

    apt_eq = None
    if apt_oos_pred is not None and len(apt_oos_pred) == len(actual_ret):
        apt_rets, apt_eq_arr, apt_trades = _simulate_long_flat(
            apt_oos_pred, actual_ret, rf_daily, cost_bps=cost_bps
        )
        apt_eq = apt_eq_arr
        strategies.insert(
            1,
            {"name": "APT Factor-Timing (Ex-Post)", **_perf_stats(apt_rets, apt_eq_arr, apt_trades)},
        )

    curve = []
    for i, dt in enumerate(oos_dates):
        pt: dict[str, Any] = {
            "date": dt.strftime("%Y-%m-%d"),
            "causal": round(float(causal_eq[i]), 2),
            "buy_hold": round(float(bh_eq[i]), 2),
            "nifty": round(float(mkt_eq[i]), 2),
        }
        if apt_eq is not None:
            pt["apt_factor"] = round(float(apt_eq[i]), 2)
        curve.append(pt)

    return {
        "available": True,
        "cost_bps": cost_bps,
        "start_date": oos_dates[0].strftime("%Y-%m-%d"),
        "end_date": oos_dates[-1].strftime("%Y-%m-%d"),
        "n_days": int(len(oos_dates)),
        "strategies": strategies,
        "equity_curve": curve,
    }
