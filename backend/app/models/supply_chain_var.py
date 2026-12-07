"""Production-Network Vector Autoregression (VAR) for upstream supplier
and downstream customer lead-lag price discovery, Granger causality, and IRF."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR


def run_production_network_var(df: pd.DataFrame, max_lags: int = 5) -> dict[str, Any]:
    """Fit VAR(p) over [target_ret, input_ret, output_ret, news_score]."""
    cols = ["target_ret"]
    labels = {
        "target_ret": "Target Stock",
        "input_ret": "Input Suppliers",
        "output_ret": "Output Customers",
        "news_score": "News Sentiment",
    }
    for c in ("input_ret", "output_ret"):
        if c in df.columns and df[c].std() > 1e-9:
            cols.append(c)
    split_check = max(30, int(len(df) * 0.8))
    if "news_score" in df.columns and int((df["news_raw"].iloc[:split_check].abs() > 0).sum()) >= 8 and df["news_score"].std() > 1e-9:
        cols.append("news_score")

    if len(cols) < 2 or len(df) < 60:
        return {
            "available": False,
            "reason": "Need at least one non-zero supply-chain basket and >= 60 trading days.",
        }

    var_df = df[cols].dropna().reset_index(drop=True)
    # Standardize to percent / z-comparable units for readable IRF while keeping returns in pct
    scaled = var_df.copy()
    for c in cols:
        if c != "news_score":
            scaled[c] = scaled[c] * 100.0  # percent returns

    model = VAR(scaled)
    try:
        sel = model.select_order(maxlags=min(max_lags, len(scaled) // 15))
        lag_order = int(sel.selected_orders.get("bic") or 2)
        lag_order = max(1, min(lag_order, max_lags))
    except Exception:
        lag_order = 2

    try:
        fit = model.fit(lag_order)
    except Exception as exc:
        return {"available": False, "reason": f"VAR estimation failed: {exc}"}

    # Granger causality tests targeting target_ret and reverse spillovers
    causality_rows = []
    pairs = []
    for c in cols:
        if c != "target_ret":
            pairs.append((c, "target_ret", f"{labels[c]} -> Target"))
    for c in ("input_ret", "output_ret"):
        if c in cols:
            pairs.append(("target_ret", c, f"Target -> {labels[c]}"))

    for cause, effect, title in pairs:
        try:
            res = fit.test_causality(caused=effect, causing=[cause], kind="f")
            p_val = float(res.pvalue)
            f_stat = float(res.test_statistic)
            causality_rows.append(
                {
                    "pair": title,
                    "cause": cause,
                    "effect": effect,
                    "f_stat": round(f_stat, 3),
                    "p_value": round(p_val, 4),
                    "significant_5pct": bool(p_val < 0.05),
                    "significant_10pct": bool(p_val < 0.10),
                }
            )
        except Exception:
            continue

    # Orthogonalized Impulse Response Functions (10 days ahead)
    irf_series: list[dict[str, Any]] = []
    try:
        irf = fit.irf(10)
        orth = irf.orth_irfs  # shape (11, k, k): [horizon, response_idx, impulse_idx]
        target_idx = cols.index("target_ret")
        cum_by_col = {c: 0.0 for c in cols if c != "target_ret"}
        for h in range(11):
            row: dict[str, Any] = {"horizon": h}
            for c in cols:
                if c == "target_ret":
                    continue
                imp_idx = cols.index(c)
                resp = float(orth[h, target_idx, imp_idx])
                cum_by_col[c] += resp
                row[f"{c}_irf_bps"] = round(resp * 100.0, 2)  # percent -> bps
                row[f"{c}_cum_bps"] = round(cum_by_col[c] * 100.0, 2)
            irf_series.append(row)
    except Exception:
        irf_series = []

    # Target equation lag coefficients summary
    target_lags = []
    try:
        params = fit.params["target_ret"]
        pvals = fit.pvalues["target_ret"]
        for name, val in params.items():
            target_lags.append(
                {
                    "term": str(name),
                    "coef": round(float(val), 4),
                    "p_value": round(float(pvals.get(name, 1.0)), 4),
                }
            )
    except Exception:
        pass

    # 80/20 Walk-Forward 1-step-ahead OOS RMSE / hit-rate
    split_idx = max(lag_order + 20, int(len(scaled) * 0.8))
    oos_metrics = {"rmse_bps": 0.0, "oos_r2": 0.0, "hit_rate_pct": 50.0}
    if split_idx < len(scaled) - 5:
        try:
            train_fit = VAR(scaled.iloc[:split_idx]).fit(lag_order)
            arr = scaled.values
            preds = []
            trues = []
            target_idx = cols.index("target_ret")
            for i in range(split_idx, len(scaled)):
                history = arr[i - lag_order : i]
                fc = train_fit.forecast(history, steps=1)
                preds.append(float(fc[0, target_idx]) / 100.0)
                trues.append(float(arr[i, target_idx]) / 100.0)
            y_t = np.array(trues)
            y_p = np.array(preds)
            err = y_t - y_p
            ss_res = float(np.sum(err ** 2))
            ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
            oos_metrics = {
                "rmse_bps": round(float(np.sqrt(np.mean(err ** 2)) * 10000.0), 2),
                "oos_r2": round(1.0 - ss_res / ss_tot if ss_tot > 1e-14 else 0.0, 4),
                "hit_rate_pct": round(float(np.mean(np.sign(y_t) == np.sign(y_p)) * 100.0), 1),
            }
        except Exception:
            pass

    return {
        "available": True,
        "lag_order": lag_order,
        "variables": [{"key": c, "label": labels[c]} for c in cols],
        "causality": causality_rows,
        "irf": irf_series,
        "target_equation_lags": target_lags,
        "oos": oos_metrics,
    }
