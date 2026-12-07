"""Non-linear XGBoost + Ridge + Exact TreeSHAP Feature Attribution Engine
with 80/20 walk-forward validation and basis-point daily SHAP waterfall."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def run_ml_and_shap(
    df: pd.DataFrame,
    fundamental: dict[str, Any] | None = None,
    include_macro: bool = True,
) -> dict[str, Any]:
    """Train walk-forward XGBoost & Ridge models and explain predictions via TreeSHAP."""
    if df.empty or len(df) < 60:
        return {"available": False, "reason": "Need >= 60 trading days for XGBoost + SHAP."}

    feat_df = pd.DataFrame(index=df.index)
    feat_df["mkt_excess"] = df["mkt_excess"]
    feat_df["input_ret"] = df["input_ret"]
    feat_df["output_ret"] = df["output_ret"]
    feat_df["input_lag1"] = df["input_ret"].shift(1).fillna(0.0)
    feat_df["output_lag1"] = df["output_ret"].shift(1).fillna(0.0)
    feat_df["target_lag1"] = df["target_excess"].shift(1).fillna(0.0)
    feat_df["news_score"] = df["news_score"]
    feat_df["news_lag1"] = df["news_raw"].shift(1).fillna(0.0)
    feat_df["dow_mon"] = df["dow_mon"]
    feat_df["dow_tue"] = df["dow_tue"]
    feat_df["dow_thu"] = df["dow_thu"]
    feat_df["dow_fri"] = df["dow_fri"]

    if include_macro:
        for mc in ("d_vix", "d_usdinr", "d_brent", "d_bank_resid", "d_us10y", "d_gold", "d_copper"):
            if mc in df.columns:
                feat_df[mc] = df[mc]

    # Interaction features unique to supply-chain + news
    feat_df["news_x_output"] = feat_df["news_score"] * feat_df["output_ret"]
    feat_df["input_minus_output"] = feat_df["input_ret"] - feat_df["output_ret"]

    feature_labels = {
        "mkt_excess": "Market Excess (NIFTY 50)",
        "input_ret": "Input Suppliers (t)",
        "output_ret": "Output Customers (t)",
        "input_lag1": "Input Suppliers (t-1 Lag)",
        "output_lag1": "Output Customers (t-1 Lag)",
        "target_lag1": "Own Momentum (t-1 Lag)",
        "news_score": "News Sentiment (3d EWM)",
        "news_lag1": "Prior-Day News Shock (t-1)",
        "dow_mon": "Monday Dummy",
        "dow_tue": "Tuesday Dummy",
        "dow_thu": "Thursday Dummy",
        "dow_fri": "Friday Dummy",
        "d_vix": "India VIX Change",
        "d_usdinr": "USD/INR Change",
        "d_brent": "Brent Crude Change",
        "d_bank_resid": "Bank Credit Spread (Residual)",
        "d_us10y": "US 10Y Yield (^TNX)",
        "d_gold": "Gold (Inflation Hedge)",
        "d_copper": "Copper (Industrial Demand)",
        "news_x_output": "Interaction: News x Customer Demand",
        "input_minus_output": "Margin Spread: Input - Output",
    }

    y = df["target_excess"].values
    split_idx = max(40, int(len(feat_df) * 0.8))
    train_news_days = int((df["news_raw"].iloc[:split_idx].abs() > 0).sum()) if "news_raw" in df.columns else 0
    oos_cols = [
        c for c in feat_df.columns
        if train_news_days >= 8 or "news" not in c
    ]
    X_train, X_test = feat_df[oos_cols].iloc[:split_idx], feat_df[oos_cols].iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Ridge baseline
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train.values)
    Xte_s = scaler.transform(X_test.values)
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(Xtr_s, y_train)
    ridge_pred = ridge.predict(Xte_s)

    # XGBoost regularized for noisy daily financial returns
    xgb = XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=0.5,
        random_state=42,
        n_jobs=2,
    )
    xgb.fit(X_train.values, y_train)
    xgb_pred = xgb.predict(X_test.values)

    def _metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
        if len(yt) < 3:
            return {"rmse_bps": 0.0, "oos_r2": 0.0, "hit_rate_pct": 50.0}
        err = yt - yp
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        return {
            "rmse_bps": round(float(np.sqrt(np.mean(err ** 2)) * 10000.0), 2),
            "oos_r2": round(1.0 - ss_res / ss_tot if ss_tot > 1e-14 else 0.0, 4),
            "hit_rate_pct": round(float(np.mean(np.sign(yt) == np.sign(yp)) * 100.0), 1),
        }

    # Exact TreeSHAP on full fitted model for clean global & latest-day attribution
    xgb_full = XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=0.5,
        random_state=42,
        n_jobs=2,
    )
    xgb_full.fit(feat_df.values, y)
    explainer = shap.TreeExplainer(xgb_full)
    shap_vals = explainer.shap_values(feat_df.values)  # shape (N, F)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])

    mean_abs_bps = np.mean(np.abs(shap_vals), axis=0) * 10000.0
    latest_shap_bps = shap_vals[-1] * 10000.0

    global_importance = []
    latest_waterfall = []
    for i, col in enumerate(feat_df.columns):
        global_importance.append(
            {
                "feature": col,
                "label": feature_labels.get(col, col),
                "mean_abs_shap_bps": round(float(mean_abs_bps[i]), 2),
            }
        )
        latest_waterfall.append(
            {
                "feature": col,
                "label": feature_labels.get(col, col),
                "shap_bps": round(float(latest_shap_bps[i]), 2),
                "feature_value": round(float(feat_df.iloc[-1, i]), 4),
            }
        )

    global_importance.sort(key=lambda x: x["mean_abs_shap_bps"], reverse=True)
    latest_waterfall.sort(key=lambda x: abs(x["shap_bps"]), reverse=True)

    return {
        "available": True,
        "ridge_oos": _metrics(y_test, ridge_pred),
        "xgboost_oos": _metrics(y_test, xgb_pred),
        "base_value_bps": round(base_val * 10000.0, 2),
        "latest_pred_bps": round(float(xgb_full.predict(feat_df.iloc[[-1]].values)[0] * 10000.0), 2),
        "latest_date": feat_df.index[-1].strftime("%Y-%m-%d"),
        "global_importance": global_importance[:12],
        "latest_waterfall": latest_waterfall[:12],
        "fundamental_context": {
            "employees": (fundamental or {}).get("employees"),
            "median_age": (fundamental or {}).get("median_age"),
            "effective_tax_rate": (fundamental or {}).get("effective_tax_rate"),
        },
    }
