"""Fama-MacBeth Two-Pass Cross-Sectional Asset Pricing across the NSE peer universe.
Tests whether Market Beta, Workforce Scale (log Employees), Employee Median Age,
and Effective Tax Rate carry significant cross-sectional risk premia (lambda)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def run_fama_macbeth(
    fundamentals: list[dict[str, Any]],
    returns_df: pd.DataFrame,
    rf_annual: float = 0.067,
    target_ticker: str = "",
) -> dict[str, Any]:
    """Run Pass-1 time-series betas and Pass-2 monthly Fama-MacBeth regressions."""
    if "^NSEI" not in returns_df.columns or returns_df.empty:
        return {"available": False, "reason": "Benchmark ^NSEI returns unavailable."}

    mkt_daily = returns_df["^NSEI"].dropna()
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    rf_monthly = (1.0 + rf_annual) ** (1.0 / 12.0) - 1.0

    # Pass 1: Firm-level betas & annualized stats
    firm_rows: list[dict[str, Any]] = []
    valid_tickers: list[str] = []

    for f in fundamentals:
        sym = str(f.get("ticker", "")).upper()
        if sym not in returns_df.columns:
            continue
        emp = f.get("employees")
        age = f.get("median_age")
        etr = f.get("effective_tax_rate")
        if emp is None or age is None or etr is None or float(emp) <= 0:
            continue

        aligned = pd.DataFrame({"ri": returns_df[sym], "rm": mkt_daily}).dropna()
        if len(aligned) < 60:
            continue

        xi = sm.add_constant(aligned["rm"] - rf_daily, has_constant="add")
        yi = aligned["ri"] - rf_daily
        fit = sm.OLS(yi, xi).fit()
        beta_mkt = _safe_float(fit.params.get("rm"), 1.0)
        ann_ret = float(aligned["ri"].mean() * 252.0)
        ann_excess = ann_ret - rf_annual
        ann_vol = float(aligned["ri"].std() * np.sqrt(252.0))
        sharpe = ann_excess / ann_vol if ann_vol > 1e-6 else 0.0

        valid_tickers.append(sym)
        firm_rows.append(
            {
                "ticker": sym,
                "company_name": f.get("company_name", sym),
                "sector": f.get("sector", ""),
                "is_target": sym == target_ticker.upper(),
                "beta_mkt": round(beta_mkt, 3),
                "ann_return_pct": round(ann_ret * 100.0, 2),
                "ann_excess_pct": round(ann_excess * 100.0, 2),
                "ann_vol_pct": round(ann_vol * 100.0, 2),
                "sharpe": round(sharpe, 2),
                "employees": int(emp),
                "employees_source": f.get("employees_source", "Benchmark Estimate"),
                "log_employees": float(np.log(max(1, int(emp)))),
                "median_age": round(float(age), 1),
                "age_source": f.get("age_source", "Benchmark Estimate"),
                "effective_tax_rate_pct": round(float(etr) * 100.0, 2),
                "tax_source": f.get("tax_source", "Benchmark Estimate"),
                "pe_ratio": f.get("pe_ratio"),
                "market_cap_cr": f.get("market_cap_cr"),
            }
        )

    if len(firm_rows) < 8:
        return {
            "available": False,
            "reason": f"Need at least 8 NSE peers with complete fundamentals & returns (found {len(firm_rows)}).",
        }

    firm_df = pd.DataFrame(firm_rows).set_index("ticker")

    # Resample daily returns to monthly compounded excess returns for Pass 2
    sub_rets = returns_df[valid_tickers].copy()
    monthly_rets = (1.0 + sub_rets).resample("ME").prod() - 1.0
    monthly_excess = (monthly_rets - rf_monthly) * 100.0  # percent per month

    reg_cols = ["beta_mkt", "log_employees", "median_age", "effective_tax_rate_pct"]
    # Standardize firm traits (except beta_mkt) for clean economic interpretation if desired;
    # keep raw units here so lambda reads per +1 beta, +1 log(emp), +1 yr age, +1% ETR!
    X_base = firm_df[reg_cols].copy()

    lambdas_by_month: list[dict[str, float]] = []
    monthly_r2: list[float] = []
    for dt, row in monthly_excess.iterrows():
        y_m = row.dropna()
        common = y_m.index.intersection(X_base.index)
        if len(common) < len(reg_cols) + 3:
            continue
        Xm = sm.add_constant(X_base.loc[common], has_constant="add")
        ym = y_m.loc[common]
        try:
            cs_fit = sm.OLS(ym, Xm).fit()
            entry = {k: float(cs_fit.params[k]) for k in ["const"] + reg_cols}
            lambdas_by_month.append(entry)
            monthly_r2.append(float(cs_fit.rsquared))
        except Exception:
            continue

    factor_labels = {
        "const": "Cross-Sectional Intercept (%/mo)",
        "beta_mkt": "Market Beta Risk Premium (%/mo per +1.0 Beta)",
        "log_employees": "Workforce Scale Premium (%/mo per +1 log Employees)",
        "median_age": "Employee Age Premium (%/mo per +1 Year Median Age)",
        "effective_tax_rate_pct": "Tax Rate Premium (%/mo per +1% Effective Tax Rate)",
    }

    premia_rows = []
    if len(lambdas_by_month) >= 6:
        lam_df = pd.DataFrame(lambdas_by_month)
        T = len(lam_df)
        for col in ["const"] + reg_cols:
            series = lam_df[col].values
            mean_lam = float(np.mean(series))
            se_fm = float(np.std(series, ddof=1) / np.sqrt(T))
            t_stat = mean_lam / se_fm if se_fm > 1e-9 else 0.0
            p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=T - 1)))
            premia_rows.append(
                {
                    "factor": col,
                    "label": factor_labels.get(col, col),
                    "lambda_monthly_pct": round(mean_lam, 4),
                    "lambda_annual_pct": round(mean_lam * 12.0, 2),
                    "std_err_monthly": round(se_fm, 4),
                    "t_stat": round(t_stat, 3),
                    "p_value": round(p_val, 4),
                    "significant_5pct": bool(p_val < 0.05),
                    "significant_10pct": bool(p_val < 0.10),
                }
            )
    else:
        # Fallback single cross-section on annualized excess returns
        X_cs = sm.add_constant(X_base, has_constant="add")
        cs_fit = sm.OLS(firm_df["ann_excess_pct"], X_cs).fit(cov_type="HC3")
        for col in ["const"] + reg_cols:
            val = _safe_float(cs_fit.params.get(col))
            se = _safe_float(cs_fit.bse.get(col))
            t_v = _safe_float(cs_fit.tvalues.get(col))
            p_v = _safe_float(cs_fit.pvalues.get(col), 1.0)
            premia_rows.append(
                {
                    "factor": col,
                    "label": factor_labels.get(col, col),
                    "lambda_monthly_pct": round(val / 12.0, 4),
                    "lambda_annual_pct": round(val, 2),
                    "std_err_monthly": round(se / 12.0, 4),
                    "t_stat": round(t_v, 3),
                    "p_value": round(p_v, 4),
                    "significant_5pct": bool(p_v < 0.05),
                    "significant_10pct": bool(p_v < 0.10),
                }
            )

    # Also run snapshot cross-section on P/E Ratio for valuation insight
    pe_df = firm_df.dropna(subset=["pe_ratio"])
    pe_df = pe_df[(pe_df["pe_ratio"] > 0) & (pe_df["pe_ratio"] < 150)]
    valuation_fit = None
    if len(pe_df) >= 8:
        try:
            Xp = sm.add_constant(pe_df[["beta_mkt", "log_employees", "median_age", "effective_tax_rate_pct"]], has_constant="add")
            pfit = sm.OLS(pe_df["pe_ratio"], Xp).fit(cov_type="HC3")
            valuation_fit = {
                "n_firms": int(len(pe_df)),
                "r2": round(_safe_float(pfit.rsquared), 4),
                "effects": [
                    {
                        "factor": col,
                        "coef_pe_points": round(_safe_float(pfit.params.get(col)), 3),
                        "p_value": round(_safe_float(pfit.pvalues.get(col), 1.0), 4),
                    }
                    for col in ["beta_mkt", "log_employees", "median_age", "effective_tax_rate_pct"]
                ],
            }
        except Exception:
            valuation_fit = None

    return {
        "available": True,
        "n_firms": int(len(firm_rows)),
        "n_months": int(len(lambdas_by_month)),
        "avg_monthly_r2": round(float(np.mean(monthly_r2)) if monthly_r2 else 0.0, 4),
        "premia": premia_rows,
        "valuation_pe_regression": valuation_fit,
        "peers": firm_rows,
    }
