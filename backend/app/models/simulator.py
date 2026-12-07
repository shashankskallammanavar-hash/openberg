"""Interactive What-If Scenario & Stress-Testing Engine.
Combines short-term APT/Supply-Chain/News/Weekday daily return shocks with
structural Tax-Shield, Operating-Leverage (Headcount), and Fama-MacBeth
Employee-Age valuation shifts."""

from __future__ import annotations

from typing import Any


def simulate_scenario(
    current_price: float,
    apt_result: dict[str, Any],
    fama_macbeth_result: dict[str, Any],
    garch_result: dict[str, Any],
    fundamental: dict[str, Any],
    shocks: dict[str, Any],
    macro_apt_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a multi-factor shock and return decomposed daily, macro & structural impact."""
    coef_map: dict[str, float] = {}
    for row in (apt_result.get("apt") or {}).get("coefficients", []):
        coef_map[row["factor"]] = float(row["beta"])

    macro_map: dict[str, float] = {}
    for row in (macro_apt_result or {}).get("coefficients", []):
        macro_map[row["factor"]] = float(row["beta"])

    mkt_shock = float(shocks.get("market_shock_pct", 0.0)) / 100.0
    in_shock = float(shocks.get("input_shock_pct", 0.0)) / 100.0
    out_shock = float(shocks.get("output_shock_pct", 0.0)) / 100.0
    news_score = float(shocks.get("news_score", 0.0))  # -1 to +1
    weekday = str(shocks.get("weekday", "Wednesday"))

    # Macro shocks
    repo_shock_bps = float(shocks.get("repo_shock_bps", 0.0))
    yield_10y_shock_bps = float(shocks.get("yield_10y_shock_bps", 0.0))
    cpi_shock_pp = float(shocks.get("cpi_shock_pp", 0.0))
    brent_shock_pct = float(shocks.get("brent_shock_pct", 0.0))
    usdinr_shock_pct = float(shocks.get("usdinr_shock_pct", 0.0))
    gold_shock_pct = float(shocks.get("gold_shock_pct", 0.0))

    # Fundamental scenario deltas
    headcount_pct = float(shocks.get("headcount_change_pct", 0.0))
    age_delta_yrs = float(shocks.get("median_age_delta_yrs", 0.0))
    tax_delta_pp = float(shocks.get("tax_rate_delta_pp", 0.0))

    # 1. Daily Factor Contributions (in % return)
    c_mkt = coef_map.get("mkt_excess", 1.0) * mkt_shock * 100.0
    c_in = coef_map.get("input_ret", 0.0) * in_shock * 100.0
    c_out = coef_map.get("output_ret", 0.0) * out_shock * 100.0
    c_news = coef_map.get("news_score", 0.0) * news_score * 100.0

    dow_key = {
        "Monday": "dow_mon",
        "Tuesday": "dow_tue",
        "Thursday": "dow_thu",
        "Friday": "dow_fri",
    }.get(weekday)
    c_dow = coef_map.get(dow_key, 0.0) * 100.0 if dow_key else 0.0

    # 2. Macro Chen-Roll-Ross Shocks (Repo Rate, Term Spread, CPI, Brent/FX/Gold)
    d_repo_pp = repo_shock_bps / 100.0
    d_spread_pp = (yield_10y_shock_bps - repo_shock_bps) / 100.0
    c_repo = macro_map.get("d_repo_pp", 0.0) * d_repo_pp + macro_map.get("term_spread", 0.0) * d_spread_pp * 0.4
    c_cpi = macro_map.get("d_cpi_pp", 0.0) * cpi_shock_pp
    c_commod_fx = (
        macro_map.get("brent", 0.0) * brent_shock_pct
        + macro_map.get("usdinr", 0.0) * usdinr_shock_pct
        + macro_map.get("gold", 0.0) * gold_shock_pct
    ) * 0.35

    # 3. Structural Tax Rate & Workforce Impact (Annualized & Implied Fair Value %)
    base_etr = float(fundamental.get("effective_tax_rate") or 0.25)
    new_etr = max(0.0, min(0.65, base_etr + tax_delta_pp / 100.0))
    tax_dcf_impact_pct = (((1.0 - new_etr) / max(0.2, 1.0 - base_etr)) - 1.0) * 100.0

    fm_map: dict[str, float] = {}
    for row in fama_macbeth_result.get("premia", []):
        fm_map[row["factor"]] = float(row["lambda_annual_pct"])

    import math
    d_log_emp = math.log(max(0.2, 1.0 + headcount_pct / 100.0))
    emp_ann_shift = fm_map.get("log_employees", 0.0) * d_log_emp
    age_ann_shift = fm_map.get("median_age", 0.0) * age_delta_yrs
    tax_ann_shift = fm_map.get("effective_tax_rate_pct", 0.0) * tax_delta_pp

    op_leverage_amp = (headcount_pct / 100.0) * 0.25 * c_out

    daily_total_pct = c_mkt + c_in + c_out + c_news + c_dow + op_leverage_amp
    macro_regime_shift_pct = c_repo + c_cpi + c_commod_fx
    fundamental_fair_value_shift_pct = tax_dcf_impact_pct + (emp_ann_shift + age_ann_shift) * 0.25
    combined_price_impact_pct = daily_total_pct + macro_regime_shift_pct + fundamental_fair_value_shift_pct
    projected_price = round(current_price * (1.0 + combined_price_impact_pct / 100.0), 2)

    # Volatility impact from GARCH-X if available
    base_vol = float(garch_result.get("latest_cond_vol_ann_pct") or 22.0)
    exog_map = {r["factor"]: float(r["variance_shift"]) for r in garch_result.get("exog_variance_effects", [])}
    var_shift = 0.0
    if news_score < 0:
        var_shift += exog_map.get("bad_news_shock", 0.0) * abs(news_score)
    elif news_score > 0:
        var_shift += exog_map.get("good_news_shock", 0.0) * news_score
    if dow_key:
        var_shift += exog_map.get(f"{dow_key}_vol", 0.0)

    base_daily_var = (base_vol ** 2) / 252.0
    shocked_daily_var = max(0.05, base_daily_var + var_shift)
    projected_vol = round((shocked_daily_var * 252.0) ** 0.5, 2)

    return {
        "current_price": round(current_price, 2),
        "projected_price": projected_price,
        "daily_shock_return_pct": round(daily_total_pct, 3),
        "macro_regime_shift_pct": round(macro_regime_shift_pct, 3),
        "fundamental_fair_value_shift_pct": round(fundamental_fair_value_shift_pct, 3),
        "combined_price_impact_pct": round(combined_price_impact_pct, 3),
        "baseline_cond_vol_pct": round(base_vol, 2),
        "projected_cond_vol_pct": projected_vol,
        "decomposition": [
            {"driver": "Market Factor (NIFTY 50)", "impact_pct": round(c_mkt, 3)},
            {"driver": "Input Suppliers Shock", "impact_pct": round(c_in, 3)},
            {"driver": "Output Customers Shock", "impact_pct": round(c_out, 3)},
            {"driver": "Operating Leverage (Headcount x Output)", "impact_pct": round(op_leverage_amp, 3)},
            {"driver": "RBI Repo & Yield Curve Shock", "impact_pct": round(c_repo, 3)},
            {"driver": "India CPI Inflation Shock", "impact_pct": round(c_cpi, 3)},
            {"driver": "Brent / USD-INR / Gold Macro Shock", "impact_pct": round(c_commod_fx, 3)},
            {"driver": "News / Corporate Event Shock", "impact_pct": round(c_news, 3)},
            {"driver": f"Day-of-Week ({weekday} vs Wed)", "impact_pct": round(c_dow, 3)},
            {"driver": "After-Tax Cash-Flow Shift (Effective Tax)", "impact_pct": round(tax_dcf_impact_pct, 3)},
            {"driver": "Workforce & Age Risk-Premia Shift", "impact_pct": round((emp_ann_shift + age_ann_shift) * 0.25, 3)},
        ],
        "annual_risk_premium_shift_pct": round(emp_ann_shift + age_ann_shift + tax_ann_shift, 2),
    }
