"""Two-Mode ML + TreeSHAP Engine:
1. Causal Forecast Mode (t-1 -> t Expanding Walk-Forward): uses ONLY predictors known
   prior to NSE open on day t, evaluated against Zero & Trailing Mean + Clark-West test,
   plus tomorrow's (`t+1`) out-of-sample XGBoost & Ridge prediction and causal SHAP waterfall.
2. Contemporaneous Attribution Mode (Day-t SHAP): explains what drove day t's move using
   same-day market/peer/news moves (explicitly tagged Ex-Post Attribution, NOT forecast).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import capm_apt


def run_ml_and_shap(
    df: pd.DataFrame,
    fundamental: dict[str, Any] | None = None,
    include_macro: bool = True,
    frames: dict[str, pd.DataFrame] | None = None,
    inputs: list[dict[str, Any]] | None = None,
    outputs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run strictly causal expanding-window ML forecasts + contemporaneous Day-t SHAP."""
    if df.empty or len(df) < 80:
        return {"available": False, "reason": "Need >= 80 NSE trading days for causal ML + SHAP."}

    # --- MODE 1: Contemporaneous Day-t Attribution Matrix ---
    attr_df = pd.DataFrame(index=df.index)
    attr_df["mkt_excess"] = df["mkt_excess"]
    attr_df["input_ret"] = df["input_ret"]
    attr_df["output_ret"] = df["output_ret"]
    attr_df["input_lag1"] = df["input_causal"]
    attr_df["output_lag1"] = df["output_causal"]
    attr_df["target_lag1"] = df["own_lag1"].fillna(0.0)
    attr_df["news_score"] = df["news_score"]
    attr_df["news_lag1"] = df["news_causal"]
    attr_df["dow_mon"] = df["dow_mon"]
    attr_df["dow_tue"] = df["dow_tue"]
    attr_df["dow_thu"] = df["dow_thu"]
    attr_df["dow_fri"] = df["dow_fri"]
    if include_macro:
        for mc in ("d_vix", "d_usdinr", "d_brent", "d_bank_resid", "d_us10y", "d_us2y", "d_usvix", "d_dxy", "d_gold", "d_copper"):
            if mc in df.columns:
                attr_df[mc] = df[mc]

    attr_labels = {
        "mkt_excess": "Market Excess (NIFTY 50, t)",
        "input_ret": "Input Suppliers (NSE t / Foreign <t)",
        "output_ret": "Output Customers (NSE t / Foreign <t)",
        "input_lag1": "Input Suppliers (Pre-Open Lag)",
        "output_lag1": "Output Customers (Pre-Open Lag)",
        "target_lag1": "Own Momentum (t-1)",
        "news_score": "News Sentiment (IST Aligned)",
        "news_lag1": "Prior-Day News (t-1)",
        "dow_mon": "Monday Dummy",
        "dow_tue": "Tuesday Dummy",
        "dow_thu": "Thursday Dummy",
        "dow_fri": "Friday Dummy",
        "d_vix": "India VIX Change (t)",
        "d_usdinr": "USD/INR Change (<t)",
        "d_brent": "Brent Crude (<t)",
        "d_bank_resid": "Trailing Bank Credit Spread (t)",
        "d_us10y": "US 10Y Yield Δ (bps, <t)",
        "d_us2y": "US 2Y Yield Δ (bps, <t)",
        "d_usvix": "CBOE US VIX (<t)",
        "d_dxy": "DXY Dollar Index (<t)",
        "d_gold": "Gold (<t)",
        "d_copper": "Copper (<t)",
    }

    y_full = df["target_excess"].values
    xgb_attr = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=0.5,
        random_state=42,
        n_jobs=2,
    )
    xgb_attr.fit(attr_df.values, y_full)
    explainer_attr = shap.TreeExplainer(xgb_attr)
    shap_attr_vals = explainer_attr.shap_values(attr_df.values)
    attr_base_val = float(np.atleast_1d(explainer_attr.expected_value)[0])
    mean_abs_attr = np.mean(np.abs(shap_attr_vals), axis=0) * 10000.0
    latest_attr_shap = shap_attr_vals[-1] * 10000.0

    attr_global = sorted(
        [
            {"feature": col, "label": attr_labels.get(col, col), "mean_abs_shap_bps": round(float(mean_abs_attr[i]), 2)}
            for i, col in enumerate(attr_df.columns)
        ],
        key=lambda x: x["mean_abs_shap_bps"],
        reverse=True,
    )
    attr_waterfall = sorted(
        [
            {
                "feature": col,
                "label": attr_labels.get(col, col),
                "shap_bps": round(float(latest_attr_shap[i]), 2),
                "feature_value": round(float(attr_df.iloc[-1, i]), 4),
            }
            for i, col in enumerate(attr_df.columns)
        ],
        key=lambda x: abs(x["shap_bps"]),
        reverse=True,
    )
    attr_pred_bps = round(float(xgb_attr.predict(attr_df.iloc[-1:].values)[0] * 10000.0), 2)

    # --- MODE 2: Strictly Causal t-1 -> t Expanding Walk-Forward Forecast ---
    causal_work = df.dropna(subset=["mkt_lag1", "own_lag1", "own_mom5"]).copy()
    causal_cols = [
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
        causal_cols.extend([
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

    init_end = max(60, int(len(causal_work) * 0.65))
    train_news_days = int((causal_work["news_raw"].iloc[:init_end].abs() > 0).sum()) if "news_raw" in causal_work.columns else 0
    if train_news_days >= 8 and causal_work["news_causal"].iloc[:init_end].std() > 1e-10:
        causal_cols.append("news_causal")
    causal_cols.extend(["dow_mon", "dow_tue", "dow_thu", "dow_fri"])
    causal_cols = [c for c in causal_cols if c in causal_work.columns and causal_work[c].iloc[:init_end].std() > 1e-10]
    if not causal_cols:
        causal_cols = ["mkt_lag1"]

    causal_labels = {
        "mkt_lag1": "NIFTY 50 Excess (t-1)",
        "input_causal": "Input Basket (Pre-Open Lag)",
        "output_causal": "Output Basket (Pre-Open Lag)",
        "own_lag1": "Own Return (t-1)",
        "own_mom5": "Own 5D Mean (t-5..t-1)",
        "amihud_lag1": "Amihud Illiquidity (t-1)",
        "realized_vol_20d_lag1": "20D Realized Vol (t-1)",
        "smb_lag1": "India Size Factor SMB (t-1)",
        "hml_lag1": "India Value Factor HML (t-1)",
        "wml_lag1": "India Momentum WML (t-1)",
        "liq_lag1": "India Illiquidity LIQ (t-1)",
        "news_causal": "News Sentiment (<= t-1)",
        "d_vix_lag1": "India VIX (t-1)",
        "d_bank_lag1": "Trailing Bank Spread (t-1)",
        "d_usdinr": "USD/INR (<t)",
        "d_brent": "Brent Crude (<t)",
        "d_us10y": "US 10Y Δ (bps, <t)",
        "d_us2y": "US 2Y Δ (bps, <t)",
        "d_usvix": "CBOE US VIX (<t)",
        "d_dxy": "DXY Dollar Index (<t)",
        "d_gold": "Gold (<t)",
        "d_copper": "Copper (<t)",
        "d_epu_lag1m": "India EPU Δ (t-1M)",
        "dow_mon": "Next Day: Mon",
        "dow_tue": "Next Day: Tue",
        "dow_thu": "Next Day: Thu",
        "dow_fri": "Next Day: Fri",
    }

    Xc = causal_work[causal_cols].values
    yc = causal_work["target_excess"].values
    n_c = len(causal_work)
    m_c = n_c - init_end
    y_eval = yc[init_end:]

    ridge_preds = np.zeros(m_c)
    xgb_preds = np.zeros(m_c)
    naive_mean = np.zeros(m_c)
    alphas = np.logspace(-1, 4, 15)

    r_model = None
    x_model = None
    sc_r = StandardScaler()

    for k, idx in enumerate(range(init_end, n_c)):
        X_tr, y_tr = Xc[:idx], yc[:idx]
        X_te = Xc[idx : idx + 1]
        naive_mean[k] = float(np.mean(y_tr))
        if k % 5 == 0 or r_model is None:
            sc_r = StandardScaler()
            X_tr_s = sc_r.fit_transform(X_tr)
            r_model = RidgeCV(alphas=alphas).fit(X_tr_s, y_tr)
        ridge_preds[k] = float(r_model.predict(sc_r.transform(X_te))[0])

        # Refit XGBoost every 15 trading days across expanding folds for responsive zero-leakage eval
        if k % 15 == 0 or x_model is None:
            x_model = XGBRegressor(
                n_estimators=90,
                max_depth=2,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=8.0,
                reg_alpha=1.0,
                random_state=42,
                n_jobs=2,
            )
            x_model.fit(X_tr, y_tr)
        xgb_preds[k] = float(x_model.predict(X_te)[0])

    ridge_eval = capm_apt.evaluate_oos_predictions(y_eval, ridge_preds, naive_mean)
    xgb_eval = capm_apt.evaluate_oos_predictions(y_eval, xgb_preds, naive_mean)

    # Fit causal XGBoost & Ridge through today t to forecast TOMORROW (t+1) strictly out-of-sample
    sc_full = StandardScaler()
    ridge_full = RidgeCV(alphas=alphas).fit(sc_full.fit_transform(Xc), yc)
    xgb_causal_full = XGBRegressor(
        n_estimators=90,
        max_depth=2,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=8.0,
        reg_alpha=1.0,
        random_state=42,
        n_jobs=2,
    )
    xgb_causal_full.fit(Xc, yc)

    next_row = capm_apt.build_next_session_causal_row(
        causal_work, frames or {}, inputs or [], outputs or [], causal_cols
    )
    x_next = np.array([[next_row[c] for c in causal_cols]])
    next_ridge_bps = round(float(ridge_full.predict(sc_full.transform(x_next))[0] * 10000.0), 2)
    next_xgb_bps = round(float(xgb_causal_full.predict(x_next)[0] * 10000.0), 2)

    # Exact TreeSHAP explanation of tomorrow's (t+1) causal XGBoost forecast
    explainer_causal = shap.TreeExplainer(xgb_causal_full)
    shap_next = explainer_causal.shap_values(x_next)[0] * 10000.0
    causal_waterfall = sorted(
        [
            {
                "feature": col,
                "label": causal_labels.get(col, col),
                "shap_bps": round(float(shap_next[i]), 2),
                "feature_value": round(float(x_next[0, i]), 4),
            }
            for i, col in enumerate(causal_cols)
        ],
        key=lambda x: abs(x["shap_bps"]),
        reverse=True,
    )

    # Contemporaneous attribute fit benchmark (80/20 static split on attr_df, clearly tagged EX-POST)
    sp = max(40, int(len(attr_df) * 0.8))
    train_news_attr = int((df["news_raw"].iloc[:sp].abs() > 0).sum()) if "news_raw" in df.columns else 0
    attr_oos_cols = [c for c in attr_df.columns if train_news_attr >= 8 or "news" not in c]
    sc_a = StandardScaler()
    r_attr = RidgeCV(alphas=alphas).fit(sc_a.fit_transform(attr_df[attr_oos_cols].iloc[:sp].values), y_full[:sp])
    r_attr_pred = r_attr.predict(sc_a.transform(attr_df[attr_oos_cols].iloc[sp:].values))
    xgb_attr_oos_model = XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.5, random_state=42, n_jobs=2
    )
    xgb_attr_oos_model.fit(attr_df[attr_oos_cols].iloc[:sp].values, y_full[:sp])
    x_attr_pred = xgb_attr_oos_model.predict(attr_df[attr_oos_cols].iloc[sp:].values)

    return {
        "available": True,
        "ridge_oos": ridge_eval,
        "xgboost_oos": xgb_eval,
        "attr_ridge_oos": capm_apt._oos_metrics(y_full[sp:], r_attr_pred),
        "attr_xgboost_oos": capm_apt._oos_metrics(y_full[sp:], x_attr_pred),
        "causal_next_day_ridge_bps": next_ridge_bps,
        "causal_next_day_xgb_bps": next_xgb_bps,
        "causal_waterfall": causal_waterfall,
        "latest_date": df.index[-1].strftime("%Y-%m-%d"),
        "latest_attr_pred_bps": attr_pred_bps,
        "base_value_bps": round(attr_base_val * 10000.0, 2),
        "global_importance": attr_global,
        "latest_waterfall": attr_waterfall,
    }
