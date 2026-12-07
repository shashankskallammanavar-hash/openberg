"""Monthly Chen-Roll-Ross Macro-APT & RBI WP 03/2024 MPC Surprise Event Regression.

Separates:
1. Mode 1 Low-Frequency Macro Attribution: monthly returns vs lagged MoSPI India IIP,
   lagged India EPU (INDEPUINDXM), 10Y-Repo Spread, India CPI YoY, Brent, FX, Gold, Copper
   (explicitly marked explanatory low-DOF attribution).
2. RBI MPC Announcement-Day Policy Surprise Regression (RBI WP 03/2024 / Lakdawala &
   Sengupta 2021): replaces sparse monthly repo diffs with market-based surprises on exact
   MPC announcement dates using CCIL OIS swap CSV if supplied, or orthogonalized Bank Nifty
   rate-surprise proxy when OIS swap history is unavailable.
"""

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


def run_mpc_surprise_study(
    df: pd.DataFrame,
    mpc_events: list[dict[str, Any]],
    ois_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Estimate target stock sensitivity to RBI MPC policy-day surprises (RBI WP 03/2024)."""
    if df.empty or not mpc_events or len(df) < 40:
        return {"available": False, "reason": "Insufficient daily series or MPC events."}

    ois_df = pd.DataFrame()
    if ois_rows:
        ois_df = pd.DataFrame(ois_rows)
        ois_df["dt"] = pd.to_datetime(ois_df["date"])
        ois_df = ois_df.set_index("dt").sort_index()

    event_rows: list[dict[str, Any]] = []
    idx = df.index
    for ev in mpc_events:
        try:
            dt = pd.to_datetime(ev["date"])
        except Exception:
            continue
        pos = int(idx.searchsorted(dt))
        if pos >= len(idx) or (idx[pos] - dt).days > 4 or pos < 1:
            continue
        td = idx[pos]
        stock_ret_pct = float(df["target_excess"].iloc[pos] * 100.0)
        mkt_ret_pct = float(df["mkt_excess"].iloc[pos] * 100.0)

        target_surp_bps = None
        path_surp_bps = None
        surp_source = "^NSEBANK Rate Surprise Proxy"

        # Use uploaded MIBOR OIS swap rates if announcement day & t-1 exist
        if not ois_df.empty and td in ois_df.index:
            o_pos = int(ois_df.index.get_loc(td))
            if o_pos >= 1:
                o_now, o_prev = ois_df.iloc[o_pos], ois_df.iloc[o_pos - 1]
                s_short = o_now.get("ois_3m") if pd.notna(o_now.get("ois_3m")) else o_now.get("ois_1y")
                p_short = o_prev.get("ois_3m") if pd.notna(o_prev.get("ois_3m")) else o_prev.get("ois_1y")
                if pd.notna(s_short) and pd.notna(p_short):
                    target_surp_bps = (float(s_short) - float(p_short)) * 100.0
                    surp_source = "MIBOR OIS CSV (Target/Path)"
                    if pd.notna(o_now.get("ois_5y")) and pd.notna(o_prev.get("ois_5y")):
                        d5 = (float(o_now["ois_5y"]) - float(o_prev["ois_5y"])) * 100.0
                        path_surp_bps = d5 - target_surp_bps

        if target_surp_bps is None:
            # Bank Nifty trailing residual on MPC day reflects domestic rate/policy surprise beyond NIFTY 50
            bank_bps = float(df["d_bank_resid"].iloc[pos] * 10000.0) if "d_bank_resid" in df.columns else 0.0
            target_surp_bps = bank_bps

        event_rows.append(
            {
                "date": td.strftime("%Y-%m-%d"),
                "action": ev.get("action", "Hold"),
                "policy_bps": int(ev.get("bps") or 0),
                "surprise_bps": round(float(target_surp_bps), 2),
                "path_surprise_bps": round(float(path_surp_bps), 2) if path_surp_bps is not None else None,
                "stock_excess_pct": round(stock_ret_pct, 2),
                "mkt_excess_pct": round(mkt_ret_pct, 2),
                "source": surp_source,
            }
        )

    if len(event_rows) < 5:
        return {"available": False, "reason": f"Only {len(event_rows)} MPC days inside sample window."}

    ev_df = pd.DataFrame(event_rows)
    has_ois = bool(ev_df["path_surprise_bps"].notna().sum() >= 5)
    source_mode = "MIBOR OIS CSV (RBI WP 03/2024 Target & Path)" if has_ois else "^NSEBANK MPC Surprise Proxy (upload OIS CSV for true swap surprises)"

    X_cols = ["surprise_bps"] + (["path_surprise_bps"] if has_ois else [])
    X = sm.add_constant(ev_df[X_cols], has_constant="add")
    fit = sm.OLS(ev_df["stock_excess_pct"], X).fit(cov_type="HC1")

    return {
        "available": True,
        "source_mode": source_mode,
        "has_ois_csv": has_ois,
        "n_mpc_days": int(len(ev_df)),
        "r2": round(_safe_float(fit.rsquared), 4),
        "target_beta_per_10bps": round(_safe_float(fit.params.get("surprise_bps")) * 10.0, 3),
        "target_t_stat": round(_safe_float(fit.tvalues.get("surprise_bps")), 2),
        "target_p_value": round(_safe_float(fit.pvalues.get("surprise_bps"), 1.0), 4),
        "path_beta_per_10bps": round(_safe_float(fit.params.get("path_surprise_bps")) * 10.0, 3) if has_ois else None,
        "path_p_value": round(_safe_float(fit.pvalues.get("path_surprise_bps"), 1.0), 4) if has_ois else None,
        "events": list(reversed(event_rows)),
    }


def run_monthly_macro_apt(
    target_ticker: str,
    frames: dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    df_daily: pd.DataFrame | None = None,
    mpc_events: list[dict[str, Any]] | None = None,
    ois_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit monthly Chen-Roll-Ross Macro-APT (lagged MoSPI IIP & EPU) + MPC surprise event study."""
    sym = target_ticker.upper()
    t_df = frames.get(sym)
    mkt_df = frames.get("^NSEI")
    if t_df is None or t_df.empty or mkt_df is None or mkt_df.empty or macro_df.empty:
        return {"available": False, "reason": "Insufficient market or macro monthly series."}

    price_map: dict[str, pd.Series] = {"target": t_df["close"], "mkt": mkt_df["close"]}
    for k, ticker in (("brent", "BZ=F"), ("usdinr", "INR=X"), ("gold", "GC=F"), ("copper", "HG=F")):
        df_k = frames.get(ticker)
        if df_k is not None and not df_k.empty and "close" in df_k.columns:
            price_map[k] = df_k["close"]

    p_daily = pd.DataFrame(price_map).sort_index().ffill(limit=4)
    m_prices = p_daily.resample("ME").last()
    m_rets = m_prices.pct_change() * 100.0

    m_macro = macro_df[["repo_rate", "yield_10y", "cpi_yoy", "term_spread"]].copy()
    m_macro["d_repo_pp"] = m_macro["repo_rate"].diff()
    m_macro["d_cpi_pp"] = m_macro["cpi_yoy"].diff()
    m_macro["d_yield10_pp"] = m_macro["yield_10y"].diff()
    # Strictly lag monthly IIP & EPU by 1 month to respect release lags
    if "indpro" in macro_df.columns and macro_df["indpro"].notna().sum() >= 6:
        m_macro["d_iip_pp_lag1m"] = (macro_df["indpro"].ffill().pct_change() * 100.0).shift(1).fillna(0.0)
    else:
        m_macro["d_iip_pp_lag1m"] = 0.0
    if "epu" in macro_df.columns and macro_df["epu"].notna().sum() >= 6:
        m_macro["d_epu_pct_lag1m"] = (macro_df["epu"].ffill().pct_change() * 100.0).shift(1).fillna(0.0)
    else:
        m_macro["d_epu_pct_lag1m"] = 0.0

    m_macro["rf_monthly_pct"] = ((1.0 + m_macro["repo_rate"] / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0

    merged = m_rets.join(m_macro, how="inner").dropna(subset=["target", "mkt", "d_repo_pp", "d_cpi_pp", "term_spread"])
    if len(merged) < 10:
        return {"available": False, "reason": f"Need >= 10 monthly observations for Macro-APT (found {len(merged)})."}

    merged["target_excess"] = merged["target"] - merged["rf_monthly_pct"]
    merged["mkt_excess"] = merged["mkt"] - merged["rf_monthly_pct"]

    candidate_cols = [
        "mkt_excess",
        "d_repo_pp",
        "term_spread",
        "d_cpi_pp",
        "d_iip_pp_lag1m",
        "d_epu_pct_lag1m",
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
        "d_iip_pp_lag1m": "MoSPI India IIP Growth (%, Lag 1M)",
        "d_epu_pct_lag1m": "India EPU Uncertainty Δ (%, Lag 1M)",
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

    macro_f_test = {"f_stat": 0.0, "p_value": 1.0, "significant": False}
    test_terms = [c for c in ("d_repo_pp", "term_spread", "d_cpi_pp", "d_iip_pp_lag1m", "d_epu_pct_lag1m") if c in active_cols]
    if test_terms:
        try:
            hyp = " = 0, ".join(test_terms) + " = 0"
            wald = fit.wald_test(hyp, use_f=True, scalar=True)
            p_w = _safe_float(wald.pvalue, 1.0)
            macro_f_test = {"f_stat": round(_safe_float(wald.statistic), 3), "p_value": round(p_w, 4), "significant": bool(p_w < 0.10)}
        except Exception:
            pass

    repo_b = _safe_float(fit.params.get("d_repo_pp"))
    cpi_b = _safe_float(fit.params.get("d_cpi_pp"))
    spread_b = _safe_float(fit.params.get("term_spread"))
    active_repo_months = int((merged["d_repo_pp"].abs() > 1e-6).sum())
    n_obs_m = int(len(merged))
    low_dof_warning = (
        f"Mode 1 Low-Frequency Attribution ({n_obs_m} months, {len(active_cols)} regressors, "
        f"{active_repo_months} non-zero repo months). Use MPC Surprise Regression below for monetary shocks."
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

    mpc_surprise = (
        run_mpc_surprise_study(df_daily, mpc_events or [], ois_rows=ois_rows)
        if df_daily is not None
        else {"available": False, "reason": "Daily series not passed."}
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
        "mpc_surprise": mpc_surprise,
    }
