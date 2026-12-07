"""CAPM and Extended Supply-Chain + News + Weekday + Macro APT econometrics
with Newey-West HAC standard errors, VIF diagnostics, Day-of-Week Wald F-test,
80/20 walk-forward out-of-sample validation, and implied price reconstruction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def build_weighted_basket(
    returns_df: pd.DataFrame, peers: list[dict[str, Any]]
) -> pd.Series:
    """Compute normalized weighted daily return series for supplier or customer peers."""
    valid = []
    for p in peers:
        sym = str(p.get("peer_ticker", "")).upper()
        w = float(p.get("weight", 0.0) or 0.0)
        if sym in returns_df.columns and w > 0:
            valid.append((sym, w))
    if not valid:
        return pd.Series(0.0, index=returns_df.index)

    sub = pd.DataFrame({sym: returns_df[sym] for sym, _ in valid}, index=returns_df.index)
    weights = pd.Series({sym: w for sym, w in valid})
    # Dynamic re-normalization if one peer has missing holiday dates
    avail_mask = sub.notna().astype(float)
    weighted_sum = sub.fillna(0.0).mul(weights, axis=1).sum(axis=1)
    weight_denom = avail_mask.mul(weights, axis=1).sum(axis=1)
    out = weighted_sum / weight_denom.replace(0.0, np.nan)
    return out.fillna(0.0)


def align_news_to_trading_days(
    trading_dates: pd.DatetimeIndex, news_events: list[dict[str, Any]]
) -> tuple[pd.Series, pd.Series]:
    """Map news events onto trading days (snapping weekend/holiday events forward up to 3 days)
    and return (same_day_score, decayed_3d_score)."""
    raw = pd.Series(0.0, index=trading_dates, dtype=float)
    if not news_events or len(trading_dates) == 0:
        return raw, raw.copy()

    buckets: dict[pd.Timestamp, list[float]] = {}
    for ev in news_events:
        try:
            dt = pd.to_datetime(ev["published_at"])
            score = float(ev.get("sentiment_score", 0.0))
        except Exception:
            continue
        # Snap to same or next trading day within 4 calendar days
        pos = trading_dates.searchsorted(dt)
        if pos < len(trading_dates):
            td = trading_dates[pos]
            if (td - dt).days <= 4:
                buckets.setdefault(td, []).append(score)

    for td, scores in buckets.items():
        raw.loc[td] = float(np.clip(np.mean(scores), -1.0, 1.0))

    # 3-day exponentially decayed carry (halflife ~1 trading day)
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
) -> pd.DataFrame:
    """Assemble clean aligned daily modeling DataFrame."""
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
    df["input_ret"] = build_weighted_basket(returns_df.reindex(df.index), inputs)
    df["output_ret"] = build_weighted_basket(returns_df.reindex(df.index), outputs)

    news_raw, news_decayed = align_news_to_trading_days(df.index, news_events)
    df["news_raw"] = news_raw
    df["news_score"] = news_decayed

    # Macro APT controls (avoid exact duplicate if macro ticker is already in supply-chain links)
    sc_tickers = {str(p.get("peer_ticker", "")).upper() for p in (inputs + outputs)}
    if include_macro:
        df["d_vix"] = returns_df["^INDIAVIX"].reindex(df.index).fillna(0.0) if "^INDIAVIX" in returns_df.columns else 0.0
        df["d_usdinr"] = (
            returns_df["INR=X"].reindex(df.index).fillna(0.0)
            if ("INR=X" in returns_df.columns and "INR=X" not in sc_tickers)
            else 0.0
        )
        df["d_brent"] = (
            returns_df["BZ=F"].reindex(df.index).fillna(0.0)
            if ("BZ=F" in returns_df.columns and "BZ=F" not in sc_tickers)
            else 0.0
        )
        df["d_us10y"] = returns_df["^TNX"].reindex(df.index).fillna(0.0) if "^TNX" in returns_df.columns else 0.0
        df["d_gold"] = returns_df["GC=F"].reindex(df.index).fillna(0.0) if "GC=F" in returns_df.columns else 0.0
        df["d_copper"] = returns_df["HG=F"].reindex(df.index).fillna(0.0) if "HG=F" in returns_df.columns else 0.0

        # Orthogonalized Bank Nifty residual (rate/credit channel stripped of NIFTY 50)
        if "^NSEBANK" in returns_df.columns and len(df) >= 20:
            bank_r = returns_df["^NSEBANK"].reindex(df.index).fillna(0.0)
            try:
                bfit = sm.OLS(bank_r, sm.add_constant(df["mkt_ret"], has_constant="add")).fit()
                df["d_bank_resid"] = bfit.resid
            except Exception:
                df["d_bank_resid"] = 0.0
        else:
            df["d_bank_resid"] = 0.0

    # Weekday dummies (Reference = Wednesday / dayofweek == 2)
    dow = df.index.dayofweek
    df["dow_mon"] = (dow == 0).astype(float)
    df["dow_tue"] = (dow == 1).astype(float)
    df["dow_thu"] = (dow == 3).astype(float)
    df["dow_fri"] = (dow == 4).astype(float)
    df["weekday_name"] = df.index.day_name()

    # Attach close price for implied price curve reconstruction
    if target_ohlcv is not None and not target_ohlcv.empty and "close" in target_ohlcv.columns:
        df["close"] = target_ohlcv["close"].reindex(df.index).ffill()
    else:
        df["close"] = 100.0 * (1.0 + df["target_ret"]).cumprod()

    return df.dropna(subset=["target_excess", "mkt_excess", "close"])


def _oos_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) < 5:
        return {"rmse_bps": 0.0, "oos_r2": 0.0, "hit_rate_pct": 50.0}
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    oos_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-14 else 0.0
    hits = np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0
    return {
        "rmse_bps": round(rmse * 10000.0, 2),
        "oos_r2": round(float(oos_r2), 4),
        "hit_rate_pct": round(float(hits), 1),
    }


def _reconstruct_price_path(
    dates: pd.DatetimeIndex,
    actual_close: np.ndarray,
    pred_excess: np.ndarray,
    rf_daily: float,
    split_idx: int,
) -> list[dict[str, Any]]:
    """Anchor implied price at OOS start (plus one-step-ahead in-sample fitted path)."""
    pred_ret = pred_excess + rf_daily
    n = len(actual_close)
    implied_oos = np.full(n, np.nan)
    if split_idx < n and split_idx >= 1:
        implied_oos[split_idx - 1] = actual_close[split_idx - 1]
        for i in range(split_idx, n):
            implied_oos[i] = implied_oos[i - 1] * (1.0 + pred_ret[i])
    # In-sample 1-step implied next-day price: P_{t-1} * (1 + E[R_t])
    one_step = np.empty(n)
    one_step[0] = actual_close[0]
    for i in range(1, n):
        one_step[i] = actual_close[i - 1] * (1.0 + pred_ret[i])

    out = []
    for i, dt in enumerate(dates):
        out.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "actual_close": round(float(actual_close[i]), 2),
                "one_step_implied": round(float(one_step[i]), 2),
                "oos_cumulative_implied": round(float(implied_oos[i]), 2) if np.isfinite(implied_oos[i]) else None,
            }
        )
    return out


def run_capm_and_apt(
    df: pd.DataFrame,
    rf_annual: float = 0.067,
    include_macro: bool = True,
) -> dict[str, Any]:
    """Fit CAPM and Extended Supply-Chain APT with Newey-West HAC SEs, VIF,
    Day-of-Week Wald F-test, and 80/20 walk-forward validation."""
    if df.empty or len(df) < 40:
        return {"error": "Insufficient aligned trading days (need >= 40 days)."}

    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    y = df["target_excess"]

    # 1. Baseline CAPM
    X_capm = sm.add_constant(df[["mkt_excess"]], has_constant="add")
    capm_fit = sm.OLS(y, X_capm).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    # 2. Extended APT (drop zero-variance columns gracefully)
    candidate_cols = ["mkt_excess", "input_ret", "output_ret", "news_score"]
    if include_macro:
        candidate_cols.extend(["d_vix", "d_usdinr", "d_brent", "d_bank_resid", "d_us10y", "d_gold", "d_copper"])
    dow_cols = ["dow_mon", "dow_tue", "dow_thu", "dow_fri"]
    candidate_cols.extend(dow_cols)

    active_cols = [c for c in candidate_cols if c in df.columns and df[c].std() > 1e-10]
    X_apt = sm.add_constant(df[active_cols], has_constant="add")
    apt_fit = sm.OLS(y, X_apt).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    # Coefficient table
    labels = {
        "const": "Alpha (Daily Intercept)",
        "mkt_excess": "Market Excess (NIFTY 50)",
        "input_ret": "Input Suppliers Basket",
        "output_ret": "Output Customers Basket",
        "news_score": "News Sentiment (3d EWM)",
        "d_vix": "Macro: India VIX Change",
        "d_usdinr": "Macro: USD/INR Change",
        "d_brent": "Macro: Brent Crude Change",
        "d_bank_resid": "Macro: Bank Credit Spread (Residual)",
        "d_us10y": "Macro: US 10Y Yield (^TNX)",
        "d_gold": "Macro: Gold (Inflation Hedge)",
        "d_copper": "Macro: Copper (Industrial Demand)",
        "dow_mon": "Weekday: Monday (vs Wed)",
        "dow_tue": "Weekday: Tuesday (vs Wed)",
        "dow_thu": "Weekday: Thursday (vs Wed)",
        "dow_fri": "Weekday: Friday (vs Wed)",
    }

    # VIF on continuous factors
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
            dow_test = {
                "f_stat": round(f_stat, 3),
                "p_value": round(p_val, 4),
                "significant": sig,
                "verdict": verdict,
            }
        except Exception:
            pass

    # Weekday summary stats (mean return bps + annualized vol % per weekday)
    weekday_stats = []
    for dow_idx, day_name in [(0, "Monday"), (1, "Tuesday"), (2, "Wednesday"), (3, "Thursday"), (4, "Friday")]:
        sub = df.loc[df.index.dayofweek == dow_idx, "target_ret"]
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

    # 80/20 Walk-Forward Out-of-Sample Validation
    split_idx = max(30, int(len(df) * 0.8))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    capm_train = sm.OLS(train_df["target_excess"], sm.add_constant(train_df[["mkt_excess"]], has_constant="add")).fit()
    capm_oos_pred = capm_train.predict(sm.add_constant(test_df[["mkt_excess"]], has_constant="add")).values

    apt_train_cols = []
    for c in active_cols:
        if train_df[c].std() <= 1e-10:
            continue
        # Only include news_score in OOS prediction if training window has >= 8 real news days;
        # recent RSS/Yahoo feeds live predominantly in the trailing test window.
        if c == "news_score" and int((train_df["news_raw"].abs() > 0).sum()) < 8:
            continue
        apt_train_cols.append(c)

    # Upgrade #2: Prune weak weekday dummies (p > 0.10) & noisy macro controls (|t| < 0.85) in OOS split
    pruned_reasons: list[str] = []
    apt_train_raw = sm.OLS(train_df["target_excess"], sm.add_constant(train_df[apt_train_cols], has_constant="add")).fit()
    train_dow_cols = [c for c in dow_cols if c in apt_train_cols]
    keep_dow = True
    if train_dow_cols:
        try:
            tr_wald = apt_train_raw.wald_test(" = 0, ".join(train_dow_cols) + " = 0", use_f=True, scalar=True)
            tr_dow_p = _safe_float(tr_wald.pvalue, 1.0)
            if tr_dow_p > 0.10:
                keep_dow = False
                pruned_reasons.append(f"dropped weekday dummies (train p={tr_dow_p:.2f} > 0.10)")
        except Exception:
            pass

    pruned_macro_count = 0
    pruned_cols: list[str] = []
    for c in apt_train_cols:
        if c.startswith("dow_") and not keep_dow:
            continue
        if c.startswith("d_") and abs(_safe_float(apt_train_raw.tvalues.get(c))) < 0.85:
            pruned_macro_count += 1
            continue
        pruned_cols.append(c)
    if pruned_macro_count > 0:
        pruned_reasons.append(f"dropped {pruned_macro_count} weak macro control(s) (|t| < 0.85)")
    if not pruned_cols:
        pruned_cols = ["mkt_excess"]

    apt_train = sm.OLS(train_df["target_excess"], sm.add_constant(train_df[pruned_cols], has_constant="add")).fit()
    apt_oos_pred = apt_train.predict(sm.add_constant(test_df[pruned_cols], has_constant="add")).values

    # ElasticNetCV OOS APT (L1/L2 shrinkage over all active training features)
    enet_oos = {"rmse_bps": 0.0, "oos_r2": 0.0, "hit_rate_pct": 50.0}
    try:
        scaler_e = StandardScaler()
        X_e_tr = scaler_e.fit_transform(train_df[apt_train_cols].values)
        X_e_te = scaler_e.transform(test_df[apt_train_cols].values)
        enet = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.85], cv=5, random_state=42, max_iter=3000).fit(
            X_e_tr, train_df["target_excess"].values
        )
        enet_pred = enet.predict(X_e_te)
        enet_oos = _oos_metrics(test_df["target_excess"].values, enet_pred)
    except Exception:
        pass

    # Upgrade #3: Rolling 120-Day Time-Varying Betas & Adaptive Rolling OOS APT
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

    rolling_oos_pred = np.copy(apt_oos_pred)
    if roll_cols and split_idx >= roll_win:
        preds_r = []
        for idx_r in range(split_idx, len(df)):
            win = df.iloc[idx_r - roll_win : idx_r]
            try:
                rfit = sm.OLS(win["target_excess"], sm.add_constant(win[roll_cols], has_constant="add")).fit()
                x_row = np.array([1.0] + [float(df.iloc[idx_r][c]) for c in roll_cols])
                preds_r.append(float(np.dot(rfit.params.values, x_row)))
            except Exception:
                preds_r.append(float(apt_oos_pred[idx_r - split_idx]))
        rolling_oos_pred = np.array(preds_r)

    y_test = test_df["target_excess"].values
    capm_oos = _oos_metrics(y_test, capm_oos_pred)
    apt_oos = _oos_metrics(y_test, apt_oos_pred)
    rolling_oos = _oos_metrics(y_test, rolling_oos_pred)

    # Combined in-sample + OOS implied predictions for chart
    capm_full_pred = np.concatenate([capm_train.fittedvalues.values, capm_oos_pred])
    apt_full_pred = np.concatenate([apt_train.fittedvalues.values, apt_oos_pred])
    rolling_full_pred = np.concatenate([apt_train.fittedvalues.values, rolling_oos_pred])

    price_series = _reconstruct_price_path(
        df.index, df["close"].values, apt_full_pred, rf_daily, split_idx
    )
    rolling_price_series = _reconstruct_price_path(
        df.index, df["close"].values, rolling_full_pred, rf_daily, split_idx
    )
    capm_price_series = _reconstruct_price_path(
        df.index, df["close"].values, capm_full_pred, rf_daily, split_idx
    )

    # Return attribution on latest available day & trailing 30D
    last_row = X_apt.iloc[-1]
    latest_attrib = []
    for name in X_apt.columns:
        contrib_bps = _safe_float(apt_fit.params.get(name)) * _safe_float(last_row.get(name)) * 10000.0
        latest_attrib.append(
            {
                "factor": name,
                "label": labels.get(name, name),
                "contrib_bps": round(contrib_bps, 2),
            }
        )

    avg_apt_daily_alpha = _safe_float(apt_fit.params.get("const")) + sum(
        _safe_float(apt_fit.params.get(c)) * float(df[c].mean()) for c in active_dow
    )

    return {
        "n_obs": int(len(df)),
        "split_date": df.index[split_idx].strftime("%Y-%m-%d") if split_idx < len(df) else df.index[-1].strftime("%Y-%m-%d"),
        "oos_pred_series": [round(float(x), 7) for x in apt_oos_pred],
        "capm": {
            "alpha_ann_pct": round(_safe_float(capm_fit.params.get("const")) * 252 * 100, 2),
            "beta_market": round(_safe_float(capm_fit.params.get("mkt_excess")), 4),
            "beta_t_stat": round(_safe_float(capm_fit.tvalues.get("mkt_excess")), 3),
            "beta_p_value": round(_safe_float(capm_fit.pvalues.get("mkt_excess"), 1.0), 4),
            "r2": round(_safe_float(capm_fit.rsquared), 4),
            "adj_r2": round(_safe_float(capm_fit.rsquared_adj), 4),
            "oos": capm_oos,
        },
        "apt": {
            "alpha_ann_pct": round(avg_apt_daily_alpha * 252 * 100, 2),
            "r2": round(_safe_float(apt_fit.rsquared), 4),
            "adj_r2": round(_safe_float(apt_fit.rsquared_adj), 4),
            "aic": round(_safe_float(apt_fit.aic), 1),
            "bic": round(_safe_float(apt_fit.bic), 1),
            "f_stat": round(_safe_float(apt_fit.fvalue), 2),
            "f_pvalue": round(_safe_float(apt_fit.f_pvalue, 1.0), 4),
            "oos": apt_oos,
            "elasticnet_oos": enet_oos,
            "rolling_oos": rolling_oos,
            "pruned_oos_note": "; ".join(pruned_reasons) if pruned_reasons else "Retained all active training factors.",
            "coefficients": coef_rows,
            "latest_attribution_bps": latest_attrib,
        },
        "rolling_window_days": roll_win,
        "rolling_betas": rolling_betas,
        "day_of_week_test": dow_test,
        "weekday_stats": weekday_stats,
        "price_series": [
            {
                **p,
                "capm_one_step_implied": capm_price_series[i]["one_step_implied"],
                "capm_oos_implied": capm_price_series[i]["oos_cumulative_implied"],
                "rolling_oos_implied": rolling_price_series[i]["oos_cumulative_implied"],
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
            {
                "y": df["target_excess"],
                "mkt": df["mkt_excess"],
                "peer": peer_ret,
            }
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
                "relationship": p.get("relationship", ""),
                "partial_beta": round(p_beta, 4),
                "t_stat": round(t_val, 2),
                "p_value": round(p_val, 4),
                "significant_5pct": bool(p_val < 0.05),
                "corr": round(corr, 3),
            }
        )
    return rows
