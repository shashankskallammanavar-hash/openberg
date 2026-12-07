"""Rolling Fama-MacBeth Cross-Sectional Regression & India Factor Builder.

Improvements over baseline:
1. Rolling/Trailing Pass-1 Betas: Pass-1 beta_mkt for month m is estimated ONLY over
   trailing NSE daily returns strictly <= prior month-end (eliminating full-sample beta bias).
2. Live-Filings-Only Filtering (`live_only=True`): excludes synthetic 'Benchmark Estimate'
   headcount/tax values and automatically omits 'median_age' if < 6 firms have live/CSV ages.
3. India Cross-Sectional Factors (Prakash et al. 2023; Tripathi & Singh 2021; Dash & Mahakud 2013):
   constructs strictly lagged (t-1) SMB (Size), HML (Earnings Yield Value), WML (Momentum),
   and Amihud Illiquidity factor returns across cached NSE peers.
"""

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


def compute_nse_cross_sectional_factors(
    fundamentals: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    nse_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build strictly lagged (t-1) India Size (SMB), Value (HML_EY), Momentum (WML),
    and Amihud Illiquidity (LIQ) daily factor spreads from cached NSE universe stocks."""
    out = pd.DataFrame(index=nse_dates)
    if len(nse_dates) < 30:
        return out

    ret_cols: dict[str, pd.Series] = {}
    turn_cols: dict[str, pd.Series] = {}
    cap_map: dict[str, float] = {}
    pe_map: dict[str, float] = {}

    for f in fundamentals:
        sym = str(f.get("ticker", "")).upper()
        df = frames.get(sym)
        if df is None or df.empty or "close" not in df.columns:
            continue
        s = df["close"].sort_index().reindex(nse_dates)
        ret_cols[sym] = s.pct_change()
        if "volume" in df.columns:
            v = df["volume"].sort_index().reindex(nse_dates).replace(0, np.nan)
            turn_cols[sym] = (s * v) / 1e7
        if f.get("market_cap_cr"):
            cap_map[sym] = float(f["market_cap_cr"])
        if f.get("pe_ratio") and 0 < float(f["pe_ratio"]) < 150:
            pe_map[sym] = float(f["pe_ratio"])

    if len(ret_cols) < 8:
        if "^NSEMDCP50" in frames and "^NSEI" in frames:
            mid = frames["^NSEMDCP50"]["close"].sort_index().reindex(nse_dates).pct_change()
            mkt = frames["^NSEI"]["close"].sort_index().reindex(nse_dates).pct_change()
            out["smb_lag1"] = (mid - mkt).shift(1).fillna(0.0)
        return out

    ret_df = pd.DataFrame(ret_cols, index=nse_dates)

    # 1. SMB (Small Cap bottom 40% - Big Cap top 40%)
    cap_syms = [s for s in ret_df.columns if s in cap_map]
    if len(cap_syms) >= 6:
        sorted_cap = sorted(cap_syms, key=lambda s: cap_map[s])
        k = max(2, len(sorted_cap) // 3)
        small_s = sorted_cap[:k]
        big_s = sorted_cap[-k:]
        out["smb_lag1"] = (ret_df[small_s].mean(axis=1) - ret_df[big_s].mean(axis=1)).shift(1).fillna(0.0)

    # 2. HML Value (High Earnings Yield / Low PE minus Low EY / High PE)
    pe_syms = [s for s in ret_df.columns if s in pe_map]
    if len(pe_syms) >= 6:
        sorted_pe = sorted(pe_syms, key=lambda s: pe_map[s])  # ascending P/E = descending E/P
        k = max(2, len(sorted_pe) // 3)
        val_s = sorted_pe[:k]
        gro_s = sorted_pe[-k:]
        out["hml_lag1"] = (ret_df[val_s].mean(axis=1) - ret_df[gro_s].mean(axis=1)).shift(1).fillna(0.0)

    # 3. WML Momentum (rolling 60-day cumulative return excluding most recent 5 days, cross-sectional tertile spread)
    cum60 = ret_df.rolling(60, min_periods=30).sum() - ret_df.rolling(5, min_periods=1).sum()
    wml = pd.Series(0.0, index=nse_dates)
    amihud_df = pd.DataFrame(index=nse_dates, columns=ret_df.columns, dtype=float)
    for sym in ret_df.columns:
        if sym in turn_cols:
            t_cr = turn_cols[sym].replace(0, np.nan)
            amihud_df[sym] = np.log1p((ret_df[sym].abs() / t_cr).fillna(0.0) * 1e4).rolling(20, min_periods=5).mean()

    liq = pd.Series(0.0, index=nse_dates)
    for i in range(35, len(nse_dates)):
        row_m = cum60.iloc[i - 1].dropna()
        if len(row_m) >= 6:
            s_m = row_m.sort_values()
            k = max(2, len(s_m) // 3)
            win = s_m.index[-k:]
            los = s_m.index[:k]
            wml.iloc[i] = float(ret_df.iloc[i][win].mean() - ret_df.iloc[i][los].mean())
        row_l = amihud_df.iloc[i - 1].dropna()
        if len(row_l) >= 6:
            s_l = row_l.sort_values()
            k = max(2, len(s_l) // 3)
            ill = s_l.index[-k:]
            liq_top = s_l.index[:k]
            liq.iloc[i] = float(ret_df.iloc[i][ill].mean() - ret_df.iloc[i][liq_top].mean())

    out["wml_lag1"] = wml.shift(1).fillna(0.0)
    out["liq_lag1"] = liq.shift(1).fillna(0.0)
    return out


def run_fama_macbeth(
    fundamentals: list[dict[str, Any]],
    returns_df: pd.DataFrame,
    rf_annual: float = 0.067,
    target_ticker: str = "",
    live_only: bool = True,
) -> dict[str, Any]:
    """Run Fama-MacBeth regressions with strictly trailing Pass-1 betas & optional live-filings filter."""
    if "^NSEI" not in returns_df.columns or returns_df.empty:
        return {"available": False, "reason": "Benchmark ^NSEI returns unavailable."}

    mkt_daily = returns_df["^NSEI"].dropna()
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    rf_monthly = (1.0 + rf_annual) ** (1.0 / 12.0) - 1.0

    firm_rows: list[dict[str, Any]] = []
    valid_tickers: list[str] = []
    skipped_benchmark = 0

    for f in fundamentals:
        sym = str(f.get("ticker", "")).upper()
        if sym not in returns_df.columns:
            continue
        emp = f.get("employees")
        age = f.get("median_age")
        etr = f.get("effective_tax_rate")
        emp_src = f.get("employees_source", "Benchmark Estimate")
        age_src = f.get("age_source", "Benchmark Estimate")
        tax_src = f.get("tax_source", "Benchmark Estimate")

        if live_only and (emp_src == "Benchmark Estimate" or tax_src == "Benchmark Estimate"):
            skipped_benchmark += 1
            continue
        if emp is None or etr is None or float(emp) <= 0:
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
                "employees_source": emp_src,
                "log_employees": float(np.log(max(1, int(emp)))),
                "median_age": round(float(age), 1) if age is not None else None,
                "age_source": age_src,
                "effective_tax_rate_pct": round(float(etr) * 100.0, 2),
                "tax_source": tax_src,
                "pe_ratio": f.get("pe_ratio"),
                "market_cap_cr": f.get("market_cap_cr"),
            }
        )

    if len(firm_rows) < 6:
        return {
            "available": False,
            "live_only": live_only,
            "skipped_benchmark": skipped_benchmark,
            "reason": f"Need >= 6 NSE peers with live/CSV filings & returns (found {len(firm_rows)}; skipped {skipped_benchmark} benchmark rows). Click 'Refresh Live' in UNIVERSE & CSV or toggle off Live-Only.",
        }

    firm_df = pd.DataFrame(firm_rows).set_index("ticker")

    # Exclude median_age automatically in live_only mode unless >= 6 firms have non-benchmark ages
    live_age_cnt = sum(1 for r in firm_rows if r["age_source"] != "Benchmark Estimate" and r["median_age"] is not None)
    omitted_notes: list[str] = []
    reg_cols = ["beta_mkt", "log_employees", "effective_tax_rate_pct"]
    if not live_only or live_age_cnt >= 6:
        if firm_df["median_age"].notna().sum() >= len(firm_rows):
            reg_cols.insert(2, "median_age")
    else:
        omitted_notes.append(f"Omitted median_age ({live_age_cnt}/{len(firm_rows)} live/CSV filings — upload BRSR HR ages to test)")

    sub_rets = returns_df[valid_tickers].copy()
    monthly_rets = (1.0 + sub_rets).resample("ME").prod() - 1.0
    monthly_excess = (monthly_rets - rf_monthly) * 100.0

    # Strictly trailing 252-day Pass-1 beta ending before each month m (zero full-sample look-ahead!)
    lambdas_by_month: list[dict[str, float]] = []
    monthly_r2: list[float] = []
    for dt, row in monthly_excess.iterrows():
        prev_end = dt - pd.offsets.MonthEnd(1)
        win_mkt = mkt_daily.loc[:prev_end].tail(252)
        if len(win_mkt) < 60:
            continue
        y_m = row.dropna()
        common = y_m.index.intersection(firm_df.index)
        if len(common) < len(reg_cols) + 2:
            continue

        trailing_betas: dict[str, float] = {}
        for sym in common:
            al = pd.DataFrame({"ri": returns_df[sym].loc[:prev_end].tail(252), "rm": win_mkt}).dropna()
            if len(al) >= 50 and al["rm"].var() > 1e-12:
                cov = np.cov(al["ri"] - rf_daily, al["rm"] - rf_daily, ddof=0)
                trailing_betas[sym] = float(cov[0, 1] / cov[1, 1])

        cs_syms = [s for s in common if s in trailing_betas]
        if len(cs_syms) < len(reg_cols) + 2:
            continue

        X_m = firm_df.loc[cs_syms, reg_cols].copy()
        X_m["beta_mkt"] = [trailing_betas[s] for s in cs_syms]
        Xm = sm.add_constant(X_m, has_constant="add")
        ym = y_m.loc[cs_syms]
        try:
            cs_fit = sm.OLS(ym, Xm).fit()
            entry = {k: float(cs_fit.params[k]) for k in ["const"] + reg_cols}
            lambdas_by_month.append(entry)
            monthly_r2.append(float(cs_fit.rsquared))
        except Exception:
            continue

    factor_labels = {
        "const": "Cross-Sectional Intercept (%/mo)",
        "beta_mkt": "Trailing Market Beta Risk Premium (%/mo per +1.0 β)",
        "log_employees": "Workforce Scale Premium (%/mo per +1 log Emp)",
        "median_age": "Employee Age Premium (%/mo per +1 Yr Age)",
        "effective_tax_rate_pct": "Tax Rate Premium (%/mo per +1% ETR)",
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
        X_base = firm_df[reg_cols].copy()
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

    pe_df = firm_df.dropna(subset=["pe_ratio"])
    pe_df = pe_df[(pe_df["pe_ratio"] > 0) & (pe_df["pe_ratio"] < 150)]
    valuation_fit = None
    if len(pe_df) >= 6:
        try:
            Xp = sm.add_constant(pe_df[reg_cols], has_constant="add")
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
                    for col in reg_cols
                ],
            }
        except Exception:
            valuation_fit = None

    return {
        "available": True,
        "live_only": live_only,
        "rolling_pass1_betas": True,
        "skipped_benchmark": skipped_benchmark,
        "omitted_notes": omitted_notes,
        "n_firms": int(len(firm_rows)),
        "n_months": int(len(lambdas_by_month)),
        "avg_monthly_r2": round(float(np.mean(monthly_r2)) if monthly_r2 else 0.0, 4),
        "premia": premia_rows,
        "valuation_pe_regression": valuation_fit,
        "peers": firm_rows,
    }
