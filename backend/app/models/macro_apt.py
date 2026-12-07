"""Monthly Chen-Roll-Ross Macroeconomic APT Model for Indian Equities.
Estimates monthly excess return sensitivities to RBI Repo Rate changes (dRepo),
10Y-Repo Term Spread, India CPI Inflation shocks (dCPI), Brent Crude,
USD/INR FX, Gold (inflation hedge), and Copper (industrial demand)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def run_monthly_macro_apt(
    target_ticker: str,
    frames: dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
) -> dict[str, Any]:
    """Fit monthly Chen-Roll-Ross Macro-APT over up to 5 years of monthly data."""
    sym = target_ticker.upper()
    t_df = frames.get(sym)
    mkt_df = frames.get("^NSEI")
    if t_df is None or t_df.empty or mkt_df is None or mkt_df.empty or macro_df.empty:
        return {"available": False, "reason": "Insufficient market or macro monthly series."}

    # Compound daily prices to month-end returns (%)
    price_map: dict[str, pd.Series] = {
        "target": t_df["close"],
        "mkt": mkt_df["close"],
    }
    for k, ticker in (("brent", "BZ=F"), ("usdinr", "INR=X"), ("gold", "GC=F"), ("copper", "HG=F")):
        df_k = frames.get(ticker)
        if df_k is not None and not df_k.empty and "close" in df_k.columns:
            price_map[k] = df_k["close"]

    p_daily = pd.DataFrame(price_map).sort_index().ffill(limit=4)
    m_prices = p_daily.resample("ME").last()
    m_rets = m_prices.pct_change() * 100.0  # percent per month

    # Align monthly macro series
    m_macro = macro_df[["repo_rate", "yield_10y", "cpi_yoy", "term_spread"]].copy()
    m_macro["d_repo_pp"] = m_macro["repo_rate"].diff()
    m_macro["d_cpi_pp"] = m_macro["cpi_yoy"].diff()
    m_macro["d_yield10_pp"] = m_macro["yield_10y"].diff()
    m_macro["rf_monthly_pct"] = ((1.0 + m_macro["repo_rate"] / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0

    merged = m_rets.join(m_macro, how="inner").dropna(subset=["target", "mkt", "d_repo_pp", "d_cpi_pp", "term_spread"])
    if len(merged) < 10:
        return {
            "available": False,
            "reason": f"Need >= 10 monthly observations for Macro-APT (found {len(merged)}).",
        }

    merged["target_excess"] = merged["target"] - merged["rf_monthly_pct"]
    merged["mkt_excess"] = merged["mkt"] - merged["rf_monthly_pct"]

    candidate_cols = [
        "mkt_excess",
        "d_repo_pp",
        "term_spread",
        "d_cpi_pp",
        "brent",
        "usdinr",
        "gold",
        "copper",
    ]
    active_cols = [c for c in candidate_cols if c in merged.columns and merged[c].std() > 1e-8]
    X = sm.add_constant(merged[active_cols], has_constant="add")
    y = merged["target_excess"]
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})

    labels = {
        "const": "Monthly Macro Alpha (%)",
        "mkt_excess": "NIFTY 50 Monthly Excess (%)",
        "d_repo_pp": "RBI Repo Rate Change (Δ%pt)",
        "term_spread": "Term Spread (10Y G-Sec − Repo %)",
        "d_cpi_pp": "India CPI Inflation Change (Δ%pt)",
        "brent": "Brent Crude Monthly Return (%)",
        "usdinr": "USD/INR Monthly Change (%)",
        "gold": "Gold Monthly Return (%)",
        "copper": "Copper Monthly Return (%)",
    }

    vif_map: dict[str, float] = {}
    if len(active_cols) >= 2:
        X_v = X.values
        for idx, col in enumerate(active_cols, start=1):
            try:
                v = variance_inflation_factor(X_v, idx)
                vif_map[col] = round(float(v), 2) if np.isfinite(v) else 999.0
            except Exception:
                vif_map[col] = 1.0

    coef_rows = []
    for col in X.columns:
        b = _safe_float(fit.params.get(col))
        se = _safe_float(fit.bse.get(col))
        t_v = _safe_float(fit.tvalues.get(col))
        p_v = _safe_float(fit.pvalues.get(col), 1.0)
        coef_rows.append(
            {
                "factor": col,
                "label": labels.get(col, col),
                "beta": round(b, 4),
                "std_err": round(se, 4),
                "t_stat": round(t_v, 2),
                "p_value": round(p_v, 4),
                "significant_10pct": bool(p_v < 0.10),
                "significant_5pct": bool(p_v < 0.05),
                "vif": vif_map.get(col),
            }
        )

    # Joint F-test on domestic monetary/inflation factors (d_repo_pp, term_spread, d_cpi_pp)
    macro_f_test = {"f_stat": 0.0, "p_value": 1.0, "significant": False}
    test_terms = [c for c in ("d_repo_pp", "term_spread", "d_cpi_pp") if c in active_cols]
    if test_terms:
        try:
            hyp = " = 0, ".join(test_terms) + " = 0"
            wald = fit.wald_test(hyp, use_f=True, scalar=True)
            p_w = _safe_float(wald.pvalue, 1.0)
            macro_f_test = {
                "f_stat": round(_safe_float(wald.statistic), 3),
                "p_value": round(p_w, 4),
                "significant": bool(p_w < 0.10),
            }
        except Exception:
            pass

    # Macro sensitivity profile summary
    repo_b = _safe_float(fit.params.get("d_repo_pp"))
    cpi_b = _safe_float(fit.params.get("d_cpi_pp"))
    spread_b = _safe_float(fit.params.get("term_spread"))
    active_repo_months = int((merged["d_repo_pp"].abs() > 1e-6).sum())
    n_obs_m = int(len(merged))
    low_dof_warning = (
        f"Structural explanatory fit only ({n_obs_m} monthly obs, {len(active_cols)} regressors, "
        f"and only {active_repo_months} month(s) with non-zero RBI Repo moves); excluded from short-term directional verdicts."
    )

    profile_tags = []
    if repo_b < -1.0:
        profile_tags.append("Rate-Cut Beneficiary / Tightening Sensitive")
    elif repo_b > 1.0:
        profile_tags.append("Rate-Hike Resilient / NIM Beneficiary")
    if cpi_b < -0.5:
        profile_tags.append("Inflation-Squeezed Margins")
    elif cpi_b > 0.5:
        profile_tags.append("Inflation Pass-Through / Hedge")
    if spread_b > 0.5:
        profile_tags.append("Steeper-Curve Cyclical")

    timeline = []
    for dt, row in merged.tail(36).iterrows():
        timeline.append(
            {
                "month": dt.strftime("%Y-%m"),
                "target_ret_pct": round(float(row["target"]), 2),
                "repo_rate_pct": round(float(row["repo_rate"]), 2),
                "yield_10y_pct": round(float(row["yield_10y"]), 2),
                "cpi_yoy_pct": round(float(row["cpi_yoy"]), 2),
                "term_spread_pct": round(float(row["term_spread"]), 2),
            }
        )

    return {
        "available": True,
        "n_months": int(len(merged)),
        "active_repo_change_months": active_repo_months,
        "low_dof_warning": low_dof_warning,
        "start_month": merged.index[0].strftime("%Y-%m"),
        "end_month": merged.index[-1].strftime("%Y-%m"),
        "r2": round(_safe_float(fit.rsquared), 4),
        "adj_r2": round(_safe_float(fit.rsquared_adj), 4),
        "f_stat": round(_safe_float(fit.fvalue), 2),
        "f_pvalue": round(_safe_float(fit.f_pvalue, 1.0), 4),
        "macro_joint_test": macro_f_test,
        "profile_tags": profile_tags or ["Balanced Macro Exposure"],
        "coefficients": coef_rows,
        "timeline": timeline,
    }
