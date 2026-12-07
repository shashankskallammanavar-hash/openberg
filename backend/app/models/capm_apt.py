"""CAPM and Extended Supply-Chain + News + Weekday + Macro APT econometrics.

Explicitly separates two modes:
1. EXPLAIN TODAY (Contemporaneous Factor Attribution): aligns realized NSE-day t factors
   (with cross-border series lagged strictly prior to NSE day t and post-15:30 IST news
   shifted forward) using Newey-West HAC SEs, VIF diagnostics, Day-of-Week Wald F-test,
   and conditional attribution paths (clearly marked non-predictive).
2. FORECAST TOMORROW (Strictly Causal t-1 -> t Expanding Walk-Forward): uses only
   predictors finalized prior to NSE market open on day t, evaluated via expanding
   walk-forward folds against Zero Excess Return and Expanding Trailing Mean benchmarks,
   with Clark-West nested tests and empirical OOS residual bands.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .. import market_data, news_engine


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def clark_west_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute Clark-West (2007) one-sided statistic comparing `y_pred` vs `y_bench` (default 0)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yb = np.zeros_like(yt) if y_bench is None else np.asarray(y_bench, dtype=float)
    if len(yt) < 10:
        return 0.0, 1.0
    e_b = yt - yb
    e_m = yt - yp
    f_cw = (e_b ** 2) - ((e_m ** 2) - ((yb - yp) ** 2))
    denom = float(np.std(f_cw, ddof=1) / np.sqrt(len(f_cw)))
    if denom <= 1e-14:
        return 0.0, 1.0
    t_stat = float(np.mean(f_cw) / denom)
    p_val = float(1.0 - stats.norm.cdf(t_stat))
    return round(t_stat, 3), round(p_val, 4)


def evaluate_oos_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench_mean: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate out-of-sample forecasts against Zero Excess Return and Trailing Mean."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n < 5:
        return {
            "n_oos": int(n),
            "rmse_bps": 0.0,
            "naive_zero_rmse_bps": 0.0,
            "naive_mean_rmse_bps": 0.0,
            "oos_r2": 0.0,
            "oos_r2_vs_zero": 0.0,
            "hit_rate_pct": 50.0,
            "majority_base_rate_pct": 50.0,
            "accuracy_edge_pct": 0.0,
            "binom_p_value": 1.0,
            "cw_stat_vs_zero": 0.0,
            "cw_p_vs_zero": 1.0,
            "cw_stat_vs_mean": 0.0,
            "cw_p_vs_mean": 1.0,
        }

    err = yt - yp
    rmse = float(np.sqrt(np.mean(err ** 2)))
    yb_mean = np.full(n, float(np.mean(yt))) if y_bench_mean is None else np.asarray(y_bench_mean, dtype=float)
    rmse_zero = float(np.sqrt(np.mean(yt ** 2)))
    rmse_mean = float(np.sqrt(np.mean((yt - yb_mean) ** 2)))

    ss_res = float(np.sum(err ** 2))
    ss_tot_mean = float(np.sum((yt - np.mean(yt)) ** 2))
    ss_tot_zero = float(np.sum(yt ** 2))

    oos_r2_mean = 1.0 - (ss_res / ss_tot_mean) if ss_tot_mean > 1e-14 else 0.0
    oos_r2_zero = 1.0 - (ss_res / ss_tot_zero) if ss_tot_zero > 1e-14 else 0.0

    # Directional hit rate vs non-trivial majority-class base rate
    pred_pos = yp > 0
    actual_pos = yt > 0
    n_hits = int(np.sum(pred_pos == actual_pos))
    hit_rate = float(n_hits / n)
    pos_share = float(np.mean(actual_pos))
    base_rate = float(max(pos_share, 1.0 - pos_share))
    try:
        binom_p = float(stats.binomtest(n_hits, n, p=min(0.99, max(0.01, base_rate)), alternative="greater").pvalue)
    except Exception:
        binom_p = 1.0

    cw_z_t, cw_z_p = clark_west_test(yt, yp, np.zeros_like(yt))
    cw_m_t, cw_m_p = clark_west_test(yt, yp, yb_mean)

    return {
        "n_oos": int(n),
        "rmse_bps": round(rmse * 10000.0, 2),
        "naive_zero_rmse_bps": round(rmse_zero * 10000.0, 2),
        "naive_mean_rmse_bps": round(rmse_mean * 10000.0, 2),
        "oos_r2": round(float(oos_r2_mean), 4),
        "oos_r2_vs_zero": round(float(oos_r2_zero), 4),
        "hit_rate_pct": round(hit_rate * 100.0, 1),
        "majority_base_rate_pct": round(base_rate * 100.0, 1),
        "accuracy_edge_pct": round((hit_rate - base_rate) * 100.0, 1),
        "binom_p_value": round(binom_p, 4),
        "cw_stat_vs_zero": cw_z_t,
        "cw_p_vs_zero": cw_z_p,
        "cw_stat_vs_mean": cw_m_t,
        "cw_p_vs_mean": cw_m_p,
    }


def _oos_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    res = evaluate_oos_predictions(y_true, y_pred)
    return {
        "rmse_bps": res["rmse_bps"],
        "oos_r2": res["oos_r2"],
        "oos_r2_vs_zero": res["oos_r2_vs_zero"],
        "hit_rate_pct": res["hit_rate_pct"],
        "majority_base_rate_pct": res["majority_base_rate_pct"],
        "cw_stat_vs_zero": res["cw_stat_vs_zero"],
        "cw_p_vs_zero": res["cw_p_vs_zero"],
    }


def build_weighted_basket(
    returns_df: pd.DataFrame,
    peers: list[dict[str, Any]],
    lag_nse_days: int = 0,
) -> pd.Series:
    """Compute normalized weighted daily return series for supplier or customer peers.

    When `lag_nse_days > 0` (strictly causal forecast mode), Indian peers are lagged by
    `lag_nse_days`, while cross-border peers in `returns_df` (already mapped to `f_dt < t`)
    remain on the latest settled bar prior to NSE day `t` so they are never double-lagged.
    """
    valid = []
    for p in peers:
        sym = str(p.get("peer_ticker", "")).upper()
        w = float(p.get("weight", 0.0) or 0.0)
        if sym in returns_df.columns and w > 0:
            valid.append((sym, w))
    if not valid:
        return pd.Series(0.0, index=returns_df.index)

    series_map: dict[str, pd.Series] = {}
    weights_map: dict[str, float] = {}
    for sym, w in valid:
        s = returns_df[sym]
        if lag_nse_days > 0 and market_data.is_nse_native(sym):
            s = s.shift(lag_nse_days)
        series_map[sym] = s
        weights_map[sym] = w

    sub = pd.DataFrame(series_map, index=returns_df.index)
    weights = pd.Series(weights_map)
    avail_mask = sub.notna().astype(float)
    weighted_sum = sub.fillna(0.0).mul(weights, axis=1).sum(axis=1)
    weight_denom = avail_mask.mul(weights, axis=1).sum(axis=1)
    out = weighted_sum / weight_denom.replace(0.0, np.nan)
    return out.fillna(0.0)


def align_news_to_trading_days(
    trading_dates: pd.DatetimeIndex, news_events: list[dict[str, Any]]
) -> tuple[pd.Series, pd.Series]:
    """Map news events onto trading days using IST cutoff rules (`effective_nse_event_date`).

    - Pre-15:30 IST headlines map to that day's session.
    - Post-15:30 IST or date-only headlines shift forward +1 calendar day before snapping.
    """
    raw = pd.Series(0.0, index=trading_dates, dtype=float)
    if not news_events or len(trading_dates) == 0:
        return raw, raw.copy()

    buckets: dict[pd.Timestamp, list[float]] = {}
    for ev in news_events:
        try:
            dt = news_engine.effective_nse_event_date(str(ev["published_at"]))
            score = float(ev.get("sentiment_score", 0.0))
        except Exception:
            continue
        pos = int(trading_dates.searchsorted(dt))
        if pos < len(trading_dates):
            td = trading_dates[pos]
            if (td - dt).days <= 5:
                buckets.setdefault(td, []).append(score)

    for td, scores in buckets.items():
        raw.loc[td] = float(np.clip(np.mean(scores), -1.0, 1.0))

    decayed = raw.ewm(halflife=1.0, adjust=False).mean()
    return raw, decayed


def prepare_factor_dataset(
    target_ticker: str,
    target_ohlcv: pd.DataFrame,
    returns_df: pd.DataFrame,
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    news_events: list[dict[str, Any]],
    rf_annual: float = 0.067,
    include_macro: bool = True,
    rf_series: pd.Series | None = None,
    epu_series: pd.Series | None = None,
    india_factors_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble clean NSE-calendar daily modeling DataFrame with both contemporaneous (`t`)
    and causal prior-close (`t-1` / pre-open) columns."""
    sym = target_ticker.upper()
    if sym not in returns_df.columns or "^NSEI" not in returns_df.columns:
        return pd.DataFrame()

    df = pd.DataFrame(index=returns_df.index)
    df["target_ret"] = returns_df[sym]
    df["mkt_ret"] = returns_df["^NSEI"]
    df = df.dropna(subset=["target_ret", "mkt_ret"])

    if rf_series is not None and not rf_series.empty:
        rf_ann_vec = rf_series.reindex(df.index).ffill().bfill().fillna(rf_annual)
        rf_daily_vec = (1.0 + rf_ann_vec) ** (1.0 / 252.0) - 1.0
    else:
        rf_daily_vec = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0

    df["rf_daily"] = rf_daily_vec
    df["target_excess"] = df["target_ret"] - df["rf_daily"]
    df["mkt_excess"] = df["mkt_ret"] - df["rf_daily"]

    aligned_rets = returns_df.reindex(df.index)
    # Contemporaneous baskets (NSE peers at t; foreign peers already at settled f_dt < t)
    df["input_ret"] = build_weighted_basket(aligned_rets, inputs, lag_nse_days=0)
    df["output_ret"] = build_weighted_basket(aligned_rets, outputs, lag_nse_days=0)

    # Strictly causal pre-open baskets (NSE peers shifted t-1; foreign peers settled f_dt < t)
    df["input_causal"] = build_weighted_basket(aligned_rets, inputs, lag_nse_days=1)
    df["output_causal"] = build_weighted_basket(aligned_rets, outputs, lag_nse_days=1)

    news_raw, news_decayed = align_news_to_trading_days(df.index, news_events)
    df["news_raw"] = news_raw
    df["news_score"] = news_decayed
    df["news_causal"] = news_decayed.shift(1).fillna(0.0)

    sc_tickers = {str(p.get("peer_ticker", "")).upper() for p in (inputs + outputs)}
    if include_macro:
        df["d_vix"] = aligned_rets["^INDIAVIX"].fillna(0.0) if "^INDIAVIX" in aligned_rets.columns else 0.0
        df["d_usdinr"] = (
            aligned_rets["INR=X"].fillna(0.0)
            if ("INR=X" in aligned_rets.columns and "INR=X" not in sc_tickers)
            else 0.0
        )
        df["d_brent"] = (
            aligned_rets["BZ=F"].fillna(0.0)
            if ("BZ=F" in aligned_rets.columns and "BZ=F" not in sc_tickers)
            else 0.0
        )
        df["d_us10y"] = aligned_rets["^TNX"].fillna(0.0) if "^TNX" in aligned_rets.columns else 0.0
        df["d_us2y"] = aligned_rets["DGS2"].fillna(0.0) if "DGS2" in aligned_rets.columns else 0.0
        df["d_usvix"] = aligned_rets["^VIX"].fillna(0.0) if "^VIX" in aligned_rets.columns else 0.0
        df["d_dxy"] = aligned_rets["DX-Y.NYB"].fillna(0.0) if "DX-Y.NYB" in aligned_rets.columns else 0.0
        df["d_gold"] = aligned_rets["GC=F"].fillna(0.0) if "GC=F" in aligned_rets.columns else 0.0
        df["d_copper"] = aligned_rets["HG=F"].fillna(0.0) if "HG=F" in aligned_rets.columns else 0.0

        # Strictly trailing 120-day OLS residual so future ^NSEBANK never leaks into past d_bank_resid
        if "^NSEBANK" in aligned_rets.columns and len(df) >= 20:
            bank_r = aligned_rets["^NSEBANK"].fillna(0.0).values
            mkt_v = df["mkt_ret"].values
            resids = np.zeros(len(df), dtype=float)
            for idx_b in range(len(df)):
                if idx_b < 20:
                    resids[idx_b] = bank_r[idx_b] - mkt_v[idx_b]
                    continue
                w0 = max(0, idx_b - 120)
                xm = mkt_v[w0:idx_b]
                yb = bank_r[w0:idx_b]
                var_m = float(np.var(xm))
                if var_m > 1e-12:
                    beta_b = float(np.cov(xm, yb, ddof=0)[0, 1] / var_m)
                    alpha_b = float(np.mean(yb) - beta_b * np.mean(xm))
                    resids[idx_b] = bank_r[idx_b] - (alpha_b + beta_b * mkt_v[idx_b])
                else:
                    resids[idx_b] = bank_r[idx_b] - mkt_v[idx_b]
            df["d_bank_resid"] = resids
        else:
            df["d_bank_resid"] = 0.0

        # Strictly pre-open NSE macro lags (foreign macros in aligned_rets are already f_dt < t)
        df["d_vix_lag1"] = df["d_vix"].shift(1).fillna(0.0)
        df["d_bank_lag1"] = df["d_bank_resid"].shift(1).fillna(0.0)

        # Lagged monthly India EPU change (mapped strictly after 1-month publication lag)
        if epu_series is not None and not epu_series.empty:
            epu_pct = epu_series.sort_index().pct_change()
            lag_map: dict[str, float] = {}
            for m_str, val in epu_pct.dropna().items():
                try:
                    pub_month = (pd.to_datetime(f"{m_str}-01") + pd.DateOffset(months=1)).strftime("%Y-%m")
                    lag_map[pub_month] = float(val)
                except Exception:
                    continue
            df["d_epu_lag1m"] = [lag_map.get(dt.strftime("%Y-%m"), 0.0) for dt in df.index]
        else:
            df["d_epu_lag1m"] = 0.0

    # Strictly causal market/own lags
    df["mkt_lag1"] = df["mkt_excess"].shift(1)
    df["own_lag1"] = df["target_excess"].shift(1)
    df["own_mom5"] = df["target_excess"].rolling(5).mean().shift(1)

    # Gu-Kelly-Xiu (2020) microstructure controls: lagged Amihud illiquidity & 20D volatility
    micro = market_data.compute_amihud_and_vol(target_ohlcv, df.index)
    df["amihud_lag1"] = micro["amihud_lag1"]
    df["amihud_5d_avg"] = micro["amihud_5d_avg"]
    df["realized_vol_20d_lag1"] = micro["realized_vol_20d_lag1"]

    # India cross-sectional factors (SMB, WML, HML_EY, LIQ) lagged strictly t-1
    if india_factors_df is not None and not india_factors_df.empty:
        aligned_fac = india_factors_df.reindex(df.index).fillna(0.0)
        for col in ("smb_lag1", "hml_lag1", "wml_lag1", "liq_lag1"):
            if col in aligned_fac.columns:
                df[col] = aligned_fac[col]
    elif "^NSEMDCP50" in aligned_rets.columns:
        df["smb_lag1"] = (aligned_rets["^NSEMDCP50"].fillna(0.0) - df["mkt_ret"]).shift(1).fillna(0.0)

    dow = df.index.day_of_week
    df["dow_mon"] = (dow == 0).astype(float)
    df["dow_tue"] = (dow == 1).astype(float)
    df["dow_thu"] = (dow == 3).astype(float)
    df["dow_fri"] = (dow == 4).astype(float)
    df["weekday_name"] = df.index.day_name()

    if target_ohlcv is not None and not target_ohlcv.empty and "close" in target_ohlcv.columns:
        df["close"] = target_ohlcv["close"].reindex(df.index).ffill()
    else:
        df["close"] = 100.0 * (1.0 + df["target_ret"]).cumprod()

    return df.dropna(subset=["target_excess", "mkt_excess", "close"])


def build_next_session_causal_row(
    df: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    feature_cols: list[str],
) -> dict[str, float]:
    """Assemble tomorrow's (`t+1`) strictly causal pre-open feature vector using latest closes."""
    last_dt = df.index[-1]
    next_dt = last_dt + pd.Timedelta(days=1)
    while next_dt.day_of_week >= 5:
        next_dt += pd.Timedelta(days=1)

    def _latest_foreign_ret(sym: str) -> float:
        f_df = frames.get(sym)
        if f_df is None or len(f_df) < 2:
            return 0.0
        s = f_df["close"].sort_index()
        f_dates = s.index
        # Any settled foreign close up to last NSE day (`<= last_dt`) precedes tomorrow's NSE open
        valid_pos = int(f_dates.searchsorted(last_dt, side="right")) - 1
        if valid_pos >= 1:
            c1 = float(s.iloc[valid_pos])
            c0 = float(s.iloc[valid_pos - 1])
            if sym.upper() in market_data.YIELD_LEVEL_TICKERS:
                return (c1 - c0) * 100.0
            if c0 > 0:
                return (c1 / c0) - 1.0
        return 0.0

    def _latest_basket(peers: list[dict[str, Any]]) -> float:
        num, den = 0.0, 0.0
        for p in peers:
            pt = str(p.get("peer_ticker", "")).upper()
            w = float(p.get("weight") or 0.0)
            if w <= 0:
                continue
            if market_data.is_nse_native(pt):
                f_df = frames.get(pt)
                if f_df is not None and len(f_df) >= 2:
                    s = f_df["close"].sort_index()
                    if last_dt in s.index:
                        pos = s.index.get_loc(last_dt)
                        if isinstance(pos, (int, np.integer)) and pos >= 1 and s.iloc[pos - 1] > 0:
                            num += w * (float(s.iloc[pos]) / float(s.iloc[pos - 1]) - 1.0)
                            den += w
            else:
                r = _latest_foreign_ret(pt)
                num += w * r
                den += w
        return num / den if den > 0 else 0.0

    sc_tickers = {str(p.get("peer_ticker", "")).upper() for p in (inputs + outputs)}
    row: dict[str, float] = {
        "mkt_lag1": float(df["mkt_excess"].iloc[-1]),
        "input_causal": _latest_basket(inputs),
        "output_causal": _latest_basket(outputs),
        "own_lag1": float(df["target_excess"].iloc[-1]),
        "own_mom5": float(df["target_excess"].tail(5).mean()),
        "news_causal": float(df["news_score"].iloc[-1]) if "news_score" in df.columns else 0.0,
        "d_vix_lag1": float(df["d_vix"].iloc[-1]) if "d_vix" in df.columns else 0.0,
        "d_bank_lag1": float(df["d_bank_resid"].iloc[-1]) if "d_bank_resid" in df.columns else 0.0,
        "d_usdinr": 0.0 if "INR=X" in sc_tickers else _latest_foreign_ret("INR=X"),
        "d_brent": 0.0 if "BZ=F" in sc_tickers else _latest_foreign_ret("BZ=F"),
        "d_us10y": _latest_foreign_ret("^TNX"),
        "d_us2y": _latest_foreign_ret("DGS2"),
        "d_usvix": _latest_foreign_ret("^VIX"),
        "d_dxy": _latest_foreign_ret("DX-Y.NYB"),
        "d_gold": _latest_foreign_ret("GC=F"),
        "d_copper": _latest_foreign_ret("HG=F"),
        "d_epu_lag1m": float(df["d_epu_lag1m"].iloc[-1]) if "d_epu_lag1m" in df.columns else 0.0,
        "amihud_lag1": float(df["amihud_lag1"].iloc[-1]) if "amihud_lag1" in df.columns else 0.0,
        "realized_vol_20d_lag1": float(df["realized_vol_20d_lag1"].iloc[-1]) if "realized_vol_20d_lag1" in df.columns else 20.0,
        "smb_lag1": float(df["smb_lag1"].iloc[-1]) if "smb_lag1" in df.columns else 0.0,
        "hml_lag1": float(df["hml_lag1"].iloc[-1]) if "hml_lag1" in df.columns else 0.0,
        "wml_lag1": float(df["wml_lag1"].iloc[-1]) if "wml_lag1" in df.columns else 0.0,
        "liq_lag1": float(df["liq_lag1"].iloc[-1]) if "liq_lag1" in df.columns else 0.0,
        "dow_mon": 1.0 if next_dt.day_of_week == 0 else 0.0,
        "dow_tue": 1.0 if next_dt.day_of_week == 1 else 0.0,
        "dow_thu": 1.0 if next_dt.day_of_week == 3 else 0.0,
        "dow_fri": 1.0 if next_dt.day_of_week == 4 else 0.0,
    }
    return {c: float(row.get(c, 0.0)) for c in feature_cols}


def _reconstruct_attribution_paths(
    dates: pd.DatetimeIndex,
    actual_close: np.ndarray,
    pred_excess: np.ndarray,
    rf_daily: float,
    split_idx: int,
) -> list[dict[str, Any]]:
    """Build conditional ex-post attribution price paths (explicitly non-predictive)."""
    pred_ret = pred_excess + rf_daily
    n = len(actual_close)
    attr_oos = np.full(n, np.nan)
    if 1 <= split_idx < n:
        attr_oos[split_idx - 1] = actual_close[split_idx - 1]
        for i in range(split_idx, n):
            attr_oos[i] = attr_oos[i - 1] * (1.0 + pred_ret[i])
    attr_step = np.empty(n)
    attr_step[0] = actual_close[0]
    for i in range(1, n):
        attr_step[i] = actual_close[i - 1] * (1.0 + pred_ret[i])

    out = []
    for i, dt in enumerate(dates):
        out.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "actual_close": round(float(actual_close[i]), 2),
                "attr_one_step": round(float(attr_step[i]), 2),
                "attr_oos_path": round(float(attr_oos[i]), 2) if np.isfinite(attr_oos[i]) else None,
            }
        )
    return out


def _run_causal_expanding_forecast(
    df: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    include_macro: bool = True,
) -> dict[str, Any]:
    """Run strictly causal t-1 -> t expanding walk-forward forecasts vs Naive Zero & Mean."""
    base_cols = [
        "mkt_lag1",
        "input_causal",
        "output_causal",
        "own_lag1",
        "own_mom5",
        "amihud_lag1",
        "realized_vol_20d_lag1",
        "smb_lag1",
        "hml_lag1",
        "wml_lag1",
        "liq_lag1",
    ]
    if include_macro:
        base_cols.extend([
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
        ])

    work = df.dropna(subset=["mkt_lag1", "own_lag1", "own_mom5"]).copy()
    if len(work) < 80:
        return {"available": False, "reason": "Need >= 80 NSE trading days for causal walk-forward."}

    # Check weekday significance strictly on initial pre-OOS training block (65%)
    n = len(work)
    init_end = max(60, int(n * 0.65))
    tr_init = work.iloc[:init_end]
    train_news_days = int((tr_init["news_raw"].abs() > 0).sum()) if "news_raw" in tr_init.columns else 0
    cand_cols = [c for c in base_cols if c in work.columns and tr_init[c].std() > 1e-10]
    if train_news_days >= 8 and "news_causal" in work.columns and tr_init["news_causal"].std() > 1e-10:
        cand_cols.append("news_causal")

    dow_cols = ["dow_mon", "dow_tue", "dow_thu", "dow_fri"]
    try:
        dw_fit = sm.OLS(tr_init["target_excess"], sm.add_constant(tr_init[dow_cols], has_constant="add")).fit()
        dw_wald = dw_fit.wald_test(" = 0, ".join(dow_cols) + " = 0", use_f=True, scalar=True)
        if _safe_float(dw_wald.pvalue, 1.0) <= 0.10:
            cand_cols.extend(dow_cols)
    except Exception:
        pass

    if not cand_cols:
        cand_cols = ["mkt_lag1"]

    # Expanding 1-step-ahead walk-forward starting at 65% (also report final 80/20 slice + 3 folds)
    y_all = work["target_excess"].values
    X_all = work[cand_cols].values
    dates_eval = work.index[init_end:]
    y_eval = y_all[init_end:]
    m = len(y_eval)

    ols_preds = np.zeros(m)
    ridge_preds = np.zeros(m)
    ct_preds = np.zeros(m)
    naive_mean_preds = np.zeros(m)
    alphas = np.logspace(-1, 4, 15)

    # Campbell & Thompson (2008) theoretical sign priors for coefficient screening
    ct_sign_priors: dict[str, int] = {
        "mkt_lag1": 1,
        "output_causal": 1,
        "own_mom5": 1,
        "news_causal": 1,
        "amihud_lag1": 1,
        "d_usvix": -1,
        "d_vix_lag1": -1,
        "d_epu_lag1m": -1,
    }

    for k, idx in enumerate(range(init_end, n)):
        y_tr = y_all[:idx]
        X_tr = X_all[:idx]
        X_te = X_all[idx : idx + 1]
        naive_mean_preds[k] = float(np.mean(y_tr))
        try:
            fit_o = sm.OLS(y_tr, sm.add_constant(X_tr, has_constant="add")).fit()
            x_te_c = np.concatenate([[1.0], X_te[0]])
            ols_preds[k] = float(np.dot(fit_o.params, x_te_c))
        except Exception:
            ols_preds[k] = naive_mean_preds[k]

        try:
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)
            if k % 5 == 0 or k == 0:
                rfit = RidgeCV(alphas=alphas).fit(X_tr_s, y_tr)
            raw_r = float(rfit.predict(X_te_s)[0])
            ridge_preds[k] = raw_r

            # Campbell & Thompson (2008): zero out wrong-signed slopes + non-negative equity-premium bound
            coefs = np.copy(rfit.coef_)
            for ci, cname in enumerate(cand_cols):
                prior = ct_sign_priors.get(cname)
                if prior == 1 and coefs[ci] < 0:
                    coefs[ci] = 0.0
                elif prior == -1 and coefs[ci] > 0:
                    coefs[ci] = 0.0
            ct_raw = float(rfit.intercept_ + np.dot(X_te_s[0], coefs))
            ct_preds[k] = max(0.0, ct_raw)
        except Exception:
            ridge_preds[k] = naive_mean_preds[k]
            ct_preds[k] = max(0.0, naive_mean_preds[k])

    ols_stats = evaluate_oos_predictions(y_eval, ols_preds, naive_mean_preds)
    ridge_stats = evaluate_oos_predictions(y_eval, ridge_preds, naive_mean_preds)
    ct_stats = evaluate_oos_predictions(y_eval, ct_preds, naive_mean_preds)
    naive_mean_stats = evaluate_oos_predictions(y_eval, naive_mean_preds, naive_mean_preds)
    naive_zero_stats = evaluate_oos_predictions(y_eval, np.zeros(m), naive_mean_preds)

    # Multi-fold breakdown across 3 equal contiguous expanding folds
    fold_bounds = np.array_split(np.arange(m), 3)
    folds = []
    for fi, f_idx in enumerate(fold_bounds, start=1):
        if len(f_idx) < 5:
            continue
        f_res = evaluate_oos_predictions(y_eval[f_idx], ridge_preds[f_idx], naive_mean_preds[f_idx])
        folds.append(
            {
                "fold": f"Fold {fi}",
                "start_date": dates_eval[f_idx[0]].strftime("%Y-%m-%d"),
                "end_date": dates_eval[f_idx[-1]].strftime("%Y-%m-%d"),
                "n_days": int(len(f_idx)),
                "oos_r2_vs_zero": f_res["oos_r2_vs_zero"],
                "hit_rate_pct": f_res["hit_rate_pct"],
                "base_rate_pct": f_res["majority_base_rate_pct"],
                "cw_stat_vs_zero": f_res["cw_stat_vs_zero"],
            }
        )

    # Empirical OOS residual error distribution (from Causal Expanding Ridge)
    resids_bps = (y_eval - ridge_preds) * 10000.0
    resid_std_bps = float(np.std(resids_bps, ddof=1))
    q10, q90 = np.percentile(resids_bps, [10, 90])
    q025, q975 = np.percentile(resids_bps, [2.5, 97.5])

    # Tomorrow's strictly causal prediction (`t -> t+1`) fit on full finalized sample through `t`
    next_row = build_next_session_causal_row(work, frames, inputs, outputs, cand_cols)
    x_next = np.array([[next_row[c] for c in cand_cols]])
    sc_full = StandardScaler()
    X_all_s = sc_full.fit_transform(X_all)
    ridge_full = RidgeCV(alphas=alphas).fit(X_all_s, y_all)
    x_next_s = sc_full.transform(x_next)
    next_ridge_bps = float(ridge_full.predict(x_next_s)[0] * 10000.0)
    coefs_full = np.copy(ridge_full.coef_)
    for ci, cname in enumerate(cand_cols):
        prior = ct_sign_priors.get(cname)
        if prior == 1 and coefs_full[ci] < 0:
            coefs_full[ci] = 0.0
        elif prior == -1 and coefs_full[ci] > 0:
            coefs_full[ci] = 0.0
    next_ct_bps = float(max(0.0, ridge_full.intercept_ + np.dot(x_next_s[0], coefs_full)) * 10000.0)
    max_abs_t = 0.0
    try:
        ols_full = sm.OLS(y_all, sm.add_constant(X_all, has_constant="add")).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        next_ols_bps = float(np.dot(ols_full.params, np.concatenate([[1.0], x_next[0]])) * 10000.0)
        if len(ols_full.tvalues) > 1:
            max_abs_t = round(float(np.max(np.abs(ols_full.tvalues[1:]))), 3)
    except Exception:
        next_ols_bps = next_ridge_bps

    # 80/20 slice alignment for Leaderboard parity with Backtest
    split_80 = max(30, int(len(df) * 0.8))
    tail_n = max(10, len(df) - split_80)
    tail_slice = slice(-min(m, tail_n), None)

    return {
        "available": True,
        "n_eval": int(m),
        "eval_start_date": dates_eval[0].strftime("%Y-%m-%d"),
        "feature_cols": cand_cols,
        "ols_oos": ols_stats,
        "ridge_oos": ridge_stats,
        "ct_oos": ct_stats,
        "max_abs_t": max_abs_t,
        "ols_80_20": evaluate_oos_predictions(y_eval[tail_slice], ols_preds[tail_slice], naive_mean_preds[tail_slice]),
        "ridge_80_20": evaluate_oos_predictions(y_eval[tail_slice], ridge_preds[tail_slice], naive_mean_preds[tail_slice]),
        "naive_zero_oos": naive_zero_stats,
        "naive_mean_oos": naive_mean_stats,
        "folds": folds,
        "next_day_ridge_bps": round(next_ridge_bps, 2),
        "next_day_ct_bps": round(next_ct_bps, 2),
        "next_day_ols_bps": round(next_ols_bps, 2),
        "residual_distribution": {
            "std_bps": round(resid_std_bps, 1),
            "q10_bps": round(float(q10), 1),
            "q90_bps": round(float(q90), 1),
            "q025_bps": round(float(q025), 1),
            "q975_bps": round(float(q975), 1),
        },
        "eval_dates": [d.strftime("%Y-%m-%d") for d in dates_eval],
        "ridge_preds": ridge_preds.tolist(),
        "ols_preds": ols_preds.tolist(),
    }


def run_capm_and_apt(
    df: pd.DataFrame,
    rf_annual: float = 0.067,
    include_macro: bool = True,
    frames: dict[str, pd.DataFrame] | None = None,
    inputs: list[dict[str, Any]] | None = None,
    outputs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Mode 1 (Explain Today Attribution) and Mode 2 (Forecast Tomorrow Causal Walk-Forward)."""
    if df.empty or len(df) < 40:
        return {"error": "Insufficient aligned NSE trading days (need >= 40 days)."}

    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    y = df["target_excess"]

    # 1. Baseline CAPM (with true alpha t-stat & p-value alongside beta t-stat)
    X_capm = sm.add_constant(df[["mkt_excess"]], has_constant="add")
    capm_fit = sm.OLS(y, X_capm).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    # 2. Mode 1: Contemporaneous Supply-Chain + Pre-Open Foreign Macro Attribution
    candidate_cols = ["mkt_excess", "input_ret", "output_ret", "news_score"]
    if include_macro:
        candidate_cols.extend(["d_vix", "d_usdinr", "d_brent", "d_bank_resid", "d_us10y", "d_us2y", "d_usvix", "d_dxy", "d_gold", "d_copper"])
    dow_cols = ["dow_mon", "dow_tue", "dow_thu", "dow_fri"]
    candidate_cols.extend(dow_cols)

    active_cols = [c for c in candidate_cols if c in df.columns and df[c].std() > 1e-10]
    X_apt = sm.add_constant(df[active_cols], has_constant="add")
    apt_fit = sm.OLS(y, X_apt).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    labels = {
        "const": "Alpha (Daily Intercept)",
        "mkt_excess": "Market Excess (NIFTY 50, t)",
        "input_ret": "Input Suppliers (NSE t / Foreign <t)",
        "output_ret": "Output Customers (NSE t / Foreign <t)",
        "news_score": "News Sentiment (IST Cutoff Aligned)",
        "d_vix": "Macro: India VIX Change (t)",
        "d_usdinr": "Macro: USD/INR Change (<t)",
        "d_brent": "Macro: Brent Crude (<t Overnight)",
        "d_bank_resid": "Macro: Trailing Bank Credit Spread (t)",
        "d_us10y": "Macro: US 10Y Yield Δ (bps, <t)",
        "d_us2y": "Macro: US 2Y Yield Δ (bps, <t)",
        "d_usvix": "Macro: CBOE US VIX (<t)",
        "d_dxy": "Macro: DXY Dollar Index (<t)",
        "d_gold": "Macro: Gold (<t Overnight)",
        "d_copper": "Macro: Copper (<t Overnight)",
        "dow_mon": "Weekday: Monday (vs Wed)",
        "dow_tue": "Weekday: Tuesday (vs Wed)",
        "dow_thu": "Weekday: Thursday (vs Wed)",
        "dow_fri": "Weekday: Friday (vs Wed)",
    }

    cont_cols = [c for c in active_cols if not c.startswith("dow_")]
    vif_map: dict[str, float] = {}
    if len(cont_cols) >= 2:
        X_vif = sm.add_constant(df[cont_cols], has_constant="add").values
        for idx, col in enumerate(cont_cols, start=1):
            try:
                v = variance_inflation_factor(X_vif, idx)
                vif_map[col] = round(float(v), 2) if np.isfinite(v) else 999.0
            except Exception:
                vif_map[col] = 1.0

    coef_rows = []
    for name in X_apt.columns:
        coef_val = _safe_float(apt_fit.params.get(name))
        se_val = _safe_float(apt_fit.bse.get(name))
        t_val = _safe_float(apt_fit.tvalues.get(name))
        p_val = _safe_float(apt_fit.pvalues.get(name), 1.0)
        coef_rows.append(
            {
                "factor": name,
                "label": labels.get(name, name),
                "beta": round(coef_val, 6),
                "std_err": round(se_val, 6),
                "t_stat": round(t_val, 3),
                "p_value": round(p_val, 4),
                "significant_5pct": bool(p_val < 0.05),
                "vif": vif_map.get(name),
            }
        )

    # Day-of-the-Week joint Wald F-test
    active_dow = [c for c in dow_cols if c in active_cols]
    dow_test = {"f_stat": 0.0, "p_value": 1.0, "significant": False, "verdict": "Insufficient weekday variation."}
    if active_dow:
        try:
            hypothesis = " = 0, ".join(active_dow) + " = 0"
            wald = apt_fit.wald_test(hypothesis, use_f=True, scalar=True)
            f_stat = _safe_float(wald.statistic)
            p_val = _safe_float(wald.pvalue, 1.0)
            sig = bool(p_val < 0.05)
            verdict = (
                f"Statistically significant weekday return pattern (p={p_val:.4f} < 0.05)."
                if sig
                else f"No statistically significant mean return difference across weekdays (p={p_val:.4f} >= 0.05)."
            )
            dow_test = {"f_stat": round(f_stat, 3), "p_value": round(p_val, 4), "significant": sig, "verdict": verdict}
        except Exception:
            pass

    weekday_stats = []
    for dow_idx, day_name in [(0, "Monday"), (1, "Tuesday"), (2, "Wednesday"), (3, "Thursday"), (4, "Friday")]:
        sub = df.loc[df.index.day_of_week == dow_idx, "target_ret"]
        if len(sub) > 0:
            weekday_stats.append(
                {
                    "day": day_name,
                    "count": int(len(sub)),
                    "mean_bps": round(float(sub.mean() * 10000.0), 2),
                    "vol_ann_pct": round(float(sub.std() * np.sqrt(252) * 100.0), 2),
                    "pos_pct": round(float((sub > 0).mean() * 100.0), 1),
                }
            )

    # Contemporaneous 80/20 attribution generalization (explicitly marked EX-POST, NOT forecast)
    split_idx = max(30, int(len(df) * 0.8))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    capm_train = sm.OLS(train_df["target_excess"], sm.add_constant(train_df[["mkt_excess"]], has_constant="add")).fit()
    capm_attr_oos_pred = capm_train.predict(sm.add_constant(test_df[["mkt_excess"]], has_constant="add")).values

    apt_train_cols = []
    for c in active_cols:
        if train_df[c].std() <= 1e-10:
            continue
        if c == "news_score" and int((train_df["news_raw"].abs() > 0).sum()) < 8:
            continue
        apt_train_cols.append(c)

    if not apt_train_cols:
        apt_train_cols = ["mkt_excess"]
    apt_train = sm.OLS(train_df["target_excess"], sm.add_constant(train_df[apt_train_cols], has_constant="add")).fit()
    apt_attr_oos_pred = apt_train.predict(sm.add_constant(test_df[apt_train_cols], has_constant="add")).values

    enet_attr_oos = _oos_metrics(test_df["target_excess"].values, apt_attr_oos_pred)
    try:
        scaler_e = StandardScaler()
        enet = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.85], cv=5, random_state=42, max_iter=3000).fit(
            scaler_e.fit_transform(train_df[apt_train_cols].values), train_df["target_excess"].values
        )
        enet_attr_oos = _oos_metrics(test_df["target_excess"].values, enet.predict(scaler_e.transform(test_df[apt_train_cols].values)))
    except Exception:
        pass

    # Rolling 120-day time-varying attribution betas
    roll_win = min(120, max(45, len(df) // 4))
    roll_cols = [c for c in ("mkt_excess", "input_ret", "output_ret") if c in df.columns and df[c].std() > 1e-10]
    rolling_betas: list[dict[str, Any]] = []
    if roll_cols and len(df) > roll_win + 10:
        sample_indices = list(range(roll_win, len(df), 3))
        if (len(df) - 1) not in sample_indices:
            sample_indices.append(len(df) - 1)
        for idx_r in sample_indices:
            win = df.iloc[idx_r - roll_win : idx_r]
            try:
                rfit = sm.OLS(win["target_excess"], sm.add_constant(win[roll_cols], has_constant="add")).fit()
                rolling_betas.append(
                    {
                        "date": df.index[idx_r].strftime("%Y-%m-%d"),
                        "beta_mkt": round(_safe_float(rfit.params.get("mkt_excess"), 1.0), 3),
                        "beta_input": round(_safe_float(rfit.params.get("input_ret"), 0.0), 3),
                        "beta_output": round(_safe_float(rfit.params.get("output_ret"), 0.0), 3),
                    }
                )
            except Exception:
                continue

    rolling_attr_pred = np.copy(apt_attr_oos_pred)
    if roll_cols and split_idx >= roll_win:
        preds_r = []
        for idx_r in range(split_idx, len(df)):
            win = df.iloc[idx_r - roll_win : idx_r]
            try:
                rfit = sm.OLS(win["target_excess"], sm.add_constant(win[roll_cols], has_constant="add")).fit()
                x_row = np.array([1.0] + [float(df.iloc[idx_r][c]) for c in roll_cols])
                preds_r.append(float(np.dot(rfit.params.values, x_row)))
            except Exception:
                preds_r.append(float(apt_attr_oos_pred[idx_r - split_idx]))
        rolling_attr_pred = np.array(preds_r)

    y_test = test_df["target_excess"].values
    capm_oos = _oos_metrics(y_test, capm_attr_oos_pred)
    apt_oos = _oos_metrics(y_test, apt_attr_oos_pred)
    rolling_oos = _oos_metrics(y_test, rolling_attr_pred)

    apt_full_pred = np.concatenate([apt_train.fittedvalues.values, apt_attr_oos_pred])
    rolling_full_pred = np.concatenate([apt_train.fittedvalues.values, rolling_attr_pred])
    capm_full_pred = np.concatenate([capm_train.fittedvalues.values, capm_attr_oos_pred])

    price_series = _reconstruct_attribution_paths(df.index, df["close"].values, apt_full_pred, rf_daily, split_idx)
    rolling_price_series = _reconstruct_attribution_paths(df.index, df["close"].values, rolling_full_pred, rf_daily, split_idx)
    capm_price_series = _reconstruct_attribution_paths(df.index, df["close"].values, capm_full_pred, rf_daily, split_idx)

    last_row = X_apt.iloc[-1]
    latest_attrib = []
    for name in X_apt.columns:
        contrib_bps = _safe_float(apt_fit.params.get(name)) * _safe_float(last_row.get(name)) * 10000.0
        latest_attrib.append({"factor": name, "label": labels.get(name, name), "contrib_bps": round(contrib_bps, 2)})

    # True unconditional APT intercept alpha + linear-combination HAC SE & t-stat
    avg_apt_daily_alpha = _safe_float(apt_fit.params.get("const")) + sum(
        _safe_float(apt_fit.params.get(c)) * float(df[c].mean()) for c in active_dow
    )
    apt_alpha_t_stat = _safe_float(apt_fit.tvalues.get("const"))
    apt_alpha_p_value = _safe_float(apt_fit.pvalues.get("const"), 1.0)
    try:
        w_vec = np.zeros(len(X_apt.columns))
        col_list = list(X_apt.columns)
        w_vec[col_list.index("const")] = 1.0
        for c in active_dow:
            w_vec[col_list.index(c)] = float(df[c].mean())
        cov_mat = apt_fit.cov_params().values
        se_alpha = float(np.sqrt(max(1e-18, float(w_vec @ cov_mat @ w_vec))))
        apt_alpha_t_stat = avg_apt_daily_alpha / se_alpha
        apt_alpha_p_value = float(2.0 * (1.0 - stats.t.cdf(abs(apt_alpha_t_stat), df=max(1, int(apt_fit.df_resid)))))
    except Exception:
        pass

    # 3. Mode 2: Strictly Causal Forecast Engine (t-1 -> t Expanding Walk-Forward)
    causal_forecast = _run_causal_expanding_forecast(
        df=df,
        frames=frames or {},
        inputs=inputs or [],
        outputs=outputs or [],
        include_macro=include_macro,
    )

    return {
        "n_obs": int(len(df)),
        "split_date": df.index[split_idx].strftime("%Y-%m-%d") if split_idx < len(df) else df.index[-1].strftime("%Y-%m-%d"),
        "ex_post_attr_oos_pred": [round(float(x), 7) for x in apt_attr_oos_pred],
        "attribution_mode_note": "Mode 1 (Explain Today): Same-day NSE factors with cross-border feeds lagged < t. Measures factor attribution, not predictive power.",
        "capm": {
            "alpha_ann_pct": round(_safe_float(capm_fit.params.get("const")) * 252 * 100, 2),
            "alpha_t_stat": round(_safe_float(capm_fit.tvalues.get("const")), 3),
            "alpha_p_value": round(_safe_float(capm_fit.pvalues.get("const"), 1.0), 4),
            "beta_market": round(_safe_float(capm_fit.params.get("mkt_excess")), 4),
            "beta_t_stat": round(_safe_float(capm_fit.tvalues.get("mkt_excess")), 3),
            "beta_p_value": round(_safe_float(capm_fit.pvalues.get("mkt_excess"), 1.0), 4),
            "r2": round(_safe_float(capm_fit.rsquared), 4),
            "adj_r2": round(_safe_float(capm_fit.rsquared_adj), 4),
            "oos": capm_oos,
        },
        "apt": {
            "alpha_ann_pct": round(avg_apt_daily_alpha * 252 * 100, 2),
            "alpha_t_stat": round(float(apt_alpha_t_stat), 3),
            "alpha_p_value": round(float(apt_alpha_p_value), 4),
            "r2": round(_safe_float(apt_fit.rsquared), 4),
            "adj_r2": round(_safe_float(apt_fit.rsquared_adj), 4),
            "aic": round(_safe_float(apt_fit.aic), 1),
            "bic": round(_safe_float(apt_fit.bic), 1),
            "f_stat": round(_safe_float(apt_fit.fvalue), 2),
            "f_pvalue": round(_safe_float(apt_fit.f_pvalue, 1.0), 4),
            "oos": apt_oos,
            "elasticnet_oos": enet_attr_oos,
            "rolling_oos": rolling_oos,
            "coefficients": coef_rows,
            "latest_attribution_bps": latest_attrib,
        },
        "causal_forecast": causal_forecast,
        "rolling_window_days": roll_win,
        "rolling_betas": rolling_betas,
        "day_of_week_test": dow_test,
        "weekday_stats": weekday_stats,
        "price_series": [
            {
                **p,
                "capm_attr_one_step": capm_price_series[i]["attr_one_step"],
                "rolling_attr_path": rolling_price_series[i]["attr_oos_path"],
            }
            for i, p in enumerate(price_series)
        ],
    }


def compute_individual_peer_betas(
    df: pd.DataFrame,
    returns_df: pd.DataFrame,
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Estimate partial market-controlled beta for each individual supplier and customer."""
    if df.empty or len(df) < 40:
        return []

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for p in inputs + outputs:
        sym = str(p.get("peer_ticker", "")).upper()
        role = str(p.get("role", "input"))
        if (role, sym) in seen or sym not in returns_df.columns:
            continue
        seen.add((role, sym))
        peer_ret = returns_df[sym].reindex(df.index)
        sub = pd.DataFrame(
            {"y": df["target_excess"], "mkt": df["mkt_excess"], "peer": peer_ret}
        ).dropna()
        if len(sub) < 40 or sub["peer"].std() <= 1e-10:
            continue
        X = sm.add_constant(sub[["mkt", "peer"]], has_constant="add")
        fit = sm.OLS(sub["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        p_beta = _safe_float(fit.params.get("peer"))
        t_val = _safe_float(fit.tvalues.get("peer"))
        p_val = _safe_float(fit.pvalues.get("peer"), 1.0)
        corr = _safe_float(sub["y"].corr(sub["peer"]))
        rows.append(
            {
                "peer_ticker": sym,
                "role": role,
                "label": p.get("label", sym.split(".")[0]),
                "weight": float(p.get("weight", 0.0) or 0.0),
                "weight_basis": p.get("weight_basis", "Curated Benchmark Weight"),
                "relationship": p.get("relationship", ""),
                "partial_beta": round(p_beta, 4),
                "t_stat": round(t_val, 2),
                "p_value": round(p_val, 4),
                "significant_5pct": bool(p_val < 0.05),
                "corr": round(corr, 3),
            }
        )
    return rows


def compute_size_matched_momentum_check(
    df: pd.DataFrame,
    returns_df: pd.DataFrame,
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    fundamentals: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare Cohen & Frazzini (2008) customer/supplier momentum across hand-set weights,
    market-cap value weights, and size-matched peer baskets (arXiv 2301.11394)."""
    cap_map = {str(f["ticker"]).upper(): float(f["market_cap_cr"]) for f in fundamentals if f.get("market_cap_cr")}
    work = df.dropna(subset=["target_excess"]).copy()
    if len(work) < 60:
        return {"available": False, "reason": "Insufficient NSE trading days."}

    def _eval_basket(peers: list[dict[str, Any]], weighting: str) -> dict[str, Any] | None:
        valid = [p for p in peers if str(p.get("peer_ticker", "")).upper() in returns_df.columns]
        if not valid:
            return None
        weighted_peers = []
        for p in valid:
            sym = str(p["peer_ticker"]).upper()
            if weighting == "cap":
                w = cap_map.get(sym, 100000.0)
            elif weighting == "equal":
                w = 1.0
            else:
                w = float(p.get("weight") or 0.1)
            weighted_peers.append({**p, "weight": w})
        b_series = build_weighted_basket(returns_df.reindex(work.index), weighted_peers, lag_nse_days=1)
        if b_series.std() <= 1e-10:
            return None
        X = sm.add_constant(pd.DataFrame({"mkt_lag1": work["mkt_lag1"].fillna(0.0), "basket": b_series}), has_constant="add")
        fit = sm.OLS(work["target_excess"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        return {
            "beta": round(_safe_float(fit.params.get("basket")), 4),
            "t_stat": round(_safe_float(fit.tvalues.get("basket")), 2),
            "p_value": round(_safe_float(fit.pvalues.get("basket"), 1.0), 4),
            "n_peers": len(weighted_peers),
        }

    all_out = outputs
    all_in = inputs
    caps_present = [cap_map[str(p["peer_ticker"]).upper()] for p in (all_in + all_out) if str(p["peer_ticker"]).upper() in cap_map]
    med_cap = float(np.median(caps_present)) if caps_present else 250000.0
    small_peers = [p for p in (all_in + all_out) if cap_map.get(str(p["peer_ticker"]).upper(), med_cap) <= med_cap]
    large_peers = [p for p in (all_in + all_out) if cap_map.get(str(p["peer_ticker"]).upper(), med_cap) > med_cap]

    return {
        "available": True,
        "output_hand_weighted": _eval_basket(all_out, "hand"),
        "output_value_weighted": _eval_basket(all_out, "cap"),
        "output_equal_weighted": _eval_basket(all_out, "equal"),
        "input_hand_weighted": _eval_basket(all_in, "hand"),
        "small_cap_peers": _eval_basket(small_peers, "equal"),
        "large_cap_peers": _eval_basket(large_peers, "equal"),
    }
