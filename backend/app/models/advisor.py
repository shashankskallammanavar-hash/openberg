"""Calibrated Causal Forecast & Risk Brief Synthesizer.

Design principles (addressing quantitative audit):
1. Directional forecasts & error bands come STRICTLY from causal t-1 -> t expanding
   walk-forward models (`Causal APT OLS`, `Causal Ridge`, `Causal XGBoost`) and VAR(p).
   Contemporaneous Day-t attribution R^2 and static benchmark characteristics (median age,
   headcount, effective tax rate, GARCH vol) do NOT inflate directional scores or confidence.
2. Confidence is calibrated strictly from causal out-of-sample directional accuracy edge
   above the majority-class base rate + Clark-West nested significance against naive zero.
3. Uncalibrated point sums are replaced by a consensus next-day point forecast (bps) and
   empirical 80% / 95% OOS residual prediction bands.
4. Volatility (GJR-GARCH-X) feeds ONLY position sizing and VaR, never trade direction.
5. Structural/Cross-Sectional panels (Financial Ratios, Macro Regime, Contemporaneous Day-t
   Attribution, Workforce/Tax Provenance) are presented transparently in their own scale.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def generate_investment_suggestion(
    ticker: str,
    quote: dict[str, Any],
    fundamental: dict[str, Any],
    supply_chain: dict[str, list[dict[str, Any]]],
    news: list[dict[str, Any]],
    capm_apt: dict[str, Any],
    var_res: dict[str, Any],
    event_study: dict[str, Any],
    garch_x: dict[str, Any],
    ml_shap: dict[str, Any],
    macro_apt: dict[str, Any] | None = None,
    macro_context: dict[str, Any] | None = None,
    ratios_res: dict[str, Any] | None = None,
    hlz_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spot = float(quote.get("price") or 0.0)

    apt = capm_apt.get("apt") or {}
    capm = capm_apt.get("capm") or {}
    causal = capm_apt.get("causal_forecast") or {}
    ridge_oos = causal.get("ridge_oos") or {}
    ols_oos = causal.get("ols_oos") or {}
    ml_ridge_oos = ml_shap.get("ridge_oos") or {}
    ml_xgb_oos = ml_shap.get("xgboost_oos") or {}
    res_dist = causal.get("residual_distribution") or {}

    # 1. Causal Next-Session Point Forecast (consensus of t-1 causal models only)
    next_ridge = causal.get("next_day_ridge_bps")
    next_ct = causal.get("next_day_ct_bps")
    next_ols = causal.get("next_day_ols_bps")
    next_xgb = ml_shap.get("causal_next_day_xgb_bps") if ml_shap.get("available") else None
    valid_forecasts = [float(x) for x in (next_ridge, next_ct, next_xgb) if x is not None and np.isfinite(x)]
    if not valid_forecasts and next_ols is not None:
        valid_forecasts = [float(next_ols)]
    expected_next_bps = round(float(np.mean(valid_forecasts)), 1) if valid_forecasts else 0.0

    # Empirical OOS error band from causal Ridge expanding walk-forward residuals
    q10_bps = float(res_dist.get("q10_bps") or -140.0)
    q90_bps = float(res_dist.get("q90_bps") or 140.0)
    q025_bps = float(res_dist.get("q025_bps") or -250.0)
    q975_bps = float(res_dist.get("q975_bps") or 250.0)
    resid_std_bps = float(res_dist.get("std_bps") or 130.0)

    band_1d_80_low_bps = round(expected_next_bps + q10_bps, 1)
    band_1d_80_high_bps = round(expected_next_bps + q90_bps, 1)
    band_1d_95_low_bps = round(expected_next_bps + q025_bps, 1)
    band_1d_95_high_bps = round(expected_next_bps + q975_bps, 1)

    # Best causal model OOS calibration vs majority base rate & Clark-West benchmark
    ct_oos = causal.get("ct_oos") or {}
    causal_candidates = [
        ("Causal Expanding Ridge", ridge_oos),
        ("Sign-Restricted (C&T 2008)", ct_oos),
        ("Causal APT OLS (t-1)", ols_oos),
        ("Causal XGBoost (t-1)", ml_xgb_oos),
        ("Causal ML Ridge (t-1)", ml_ridge_oos),
    ]
    available_evals = [(name, d) for name, d in causal_candidates if isinstance(d, dict) and d.get("n_oos", 0) >= 10]
    if available_evals:
        best_name, best_eval = max(available_evals, key=lambda pair: float(pair[1].get("oos_r2_vs_zero") or -9.0))
    else:
        best_name, best_eval = ("Causal Expanding Ridge", ridge_oos)

    causal_r2_zero = float(best_eval.get("oos_r2_vs_zero") or 0.0)
    causal_r2_mean = float(best_eval.get("oos_r2") or 0.0)
    hit_pct = float(best_eval.get("hit_rate_pct") or 50.0)
    base_pct = float(best_eval.get("majority_base_rate_pct") or 50.0)
    acc_edge_pct = round(hit_pct - base_pct, 1)
    cw_stat = float(best_eval.get("cw_stat_vs_zero") or 0.0)
    cw_p = float(best_eval.get("cw_p_vs_zero") or 1.0)
    binom_p = float(best_eval.get("binom_p_value") or 1.0)

    # Calibrated directional confidence (50% = coin flip; requires beating majority base rate + CW edge)
    if acc_edge_pct > 0 and cw_p < 0.25:
        cal_conf = 50.0 + min(26.0, acc_edge_pct * 1.8 + max(0.0, 0.20 - cw_p) * 40.0)
    else:
        cal_conf = max(20.0, 48.0 + min(0.0, acc_edge_pct) * 1.2 - max(0.0, cw_p - 0.5) * 12.0)
    confidence_pct = int(round(_clip(cal_conf, 15.0, 82.0)))

    # Strict gate for issuing a directional tilt vs honest NEUTRAL / NO CAUSAL EDGE
    has_causal_edge = bool(cw_p < 0.10 and acc_edge_pct > 0.0 and abs(expected_next_bps) >= 5.0)
    alpha_ann = float(apt.get("alpha_ann_pct") or 0.0)

    if has_causal_edge and expected_next_bps > 0:
        verdict = "CAUSAL TILT: CONSTRUCTIVE"
        action_tone = "positive"
    elif has_causal_edge and expected_next_bps < 0:
        verdict = "CAUSAL TILT: CAUTIOUS"
        action_tone = "negative"
    else:
        verdict = "NEUTRAL / NO CAUSAL EDGE"
        action_tone = "neutral"

    # Headline strictly states point forecast, residual band, and causal OOS vs naive benchmark
    headline = (
        f"{best_name}: next-session forecast {expected_next_bps:+.1f} bps "
        f"(80% OOS error band: {band_1d_80_low_bps:+.0f} to {band_1d_80_high_bps:+.0f} bps). "
        f"OOS R² vs Zero={causal_r2_zero:+.4f}, Hit {hit_pct:.1f}% vs {base_pct:.1f}% majority base rate (CW t={cw_stat:+.2f}, p={cw_p:.3f}). "
        + (
            "Causal predictors show modest statistical edge above naive."
            if has_causal_edge
            else "No statistically significant causal t-1 edge over naive benchmarks — treat direction as uncertain."
        )
    )

    # Volatility-Adjusted Sizing (GARCH-X affects ONLY position sizing & 20D risk band, never direction)
    cond_vol = float(garch_x.get("latest_cond_vol_ann_pct") or (resid_std_bps / 100.0 * np.sqrt(252.0)))
    if cond_vol < 20.0:
        alloc_tier = "Standard (100% Core Size)"
    elif cond_vol < 26.0:
        alloc_tier = "Moderate (75% Scaled Size)"
    elif cond_vol < 34.0:
        alloc_tier = "Reduced (50% Volatility-Capped)"
    else:
        alloc_tier = "Defensive (25% Max Tactical)"

    daily_var_95_pct = round(-1.645 * (cond_vol / np.sqrt(252.0)), 2)
    band_mult_20d = 1.645 * (cond_vol / 100.0) * np.sqrt(20.0 / 252.0)
    band_20d_low = round(spot * (1.0 - band_mult_20d), 2) if spot > 0 else 0.0
    band_20d_high = round(spot * (1.0 + band_mult_20d), 2) if spot > 0 else 0.0

    # Structured Research Dimensions (separate scales; NOT summed together as uncalibrated points)
    granger_hits = [
        c["pair"]
        for c in (var_res.get("causality") or [])
        if c.get("effect") == "target_ret" and c.get("significant_10pct")
    ]
    irf_list = var_res.get("irf") or []
    irf_5d = 0.0
    if len(irf_list) > 5:
        irf_5d = float(irf_list[5].get("input_ret_cum_bps", 0.0)) + float(irf_list[5].get("output_ret_cum_bps", 0.0))

    dow_mean = capm_apt.get("day_of_week_test") or {}
    dow_vol = garch_x.get("dow_volatility_lr_test") or {}
    vol_by_day = garch_x.get("weekday_cond_vol") or []
    calmest_day = min(vol_by_day, key=lambda x: x["cond_vol_ann_pct"])["day"] if vol_by_day else "Wednesday"
    spikiest_day = max(vol_by_day, key=lambda x: x["cond_vol_ann_pct"])["day"] if vol_by_day else "Monday"

    r_info = ratios_res or {}
    h_score = float(r_info.get("health_score") or 50.0)
    m_ctx = macro_context or {}
    m_apt = macro_apt or {}
    repo_now = float(m_ctx.get("repo_rate_pct") or 6.0)
    cpi_now = float(m_ctx.get("cpi_yoy_pct") or 6.0)
    spread_now = float(m_ctx.get("term_spread_pct") or 1.38)
    repo_chg_months = int(m_apt.get("active_repo_change_months") or 0)

    attr_r2 = float((apt.get("oos") or {}).get("oos_r2") or 0.0)
    alpha_t = float(apt.get("alpha_t_stat") or 0.0)

    pillars: list[dict[str, Any]] = [
        {
            "name": "Causal Forecast (t-1 -> t Expanding)",
            "signal": "Bullish" if (has_causal_edge and expected_next_bps > 0) else ("Bearish" if (has_causal_edge and expected_next_bps < 0) else "Neutral"),
            "score": expected_next_bps,
            "unit": "bps",
            "mode": "Causal Forecast",
            "rationale": (
                f"Point forecast {expected_next_bps:+.1f} bps (80% residual band {band_1d_80_low_bps:+.0f}..{band_1d_80_high_bps:+.0f} bps). "
                f"Ridge={next_ridge if next_ridge is not None else '--'}, C&T={next_ct if next_ct is not None else '--'}, XGB={next_xgb if next_xgb is not None else '--'} bps; "
                f"best OOS R² vs Zero={causal_r2_zero:+.4f}, Hit={hit_pct:.1f}% vs Base={base_pct:.1f}% (CW p={cw_p:.3f})."
            ),
        },
        {
            "name": "VAR(p) Supply-Chain Lead-Lag",
            "signal": "Bullish" if (granger_hits and irf_5d > 5) else ("Bearish" if (granger_hits and irf_5d < -5) else "Neutral"),
            "score": round(irf_5d, 1),
            "unit": "5D IRF bps",
            "mode": "Causal Lead-Lag",
            "rationale": (
                f"VAR({var_res.get('lag_order', '-')}) OOS R²={float((var_res.get('oos') or {}).get('oos_r2') or 0.0):+.4f}. "
                + (
                    f"Significant Granger spillover ({', '.join(granger_hits)}, 5D cum IRF {irf_5d:+.1f} bps)."
                    if granger_hits
                    else "No statistically significant multi-day Granger spillover (shocks clear mostly intraday)."
                )
            ),
        },
        {
            "name": "Volatility Risk Sizing (GJR-GARCH-X)",
            "signal": "Neutral",
            "score": round(cond_vol, 1),
            "unit": "% ann vol",
            "mode": "Risk Sizing Only",
            "rationale": (
                f"GARCH conditional volatility is {cond_vol:.1f}% ann (daily 95% VaR {daily_var_95_pct:.2f}%) -> {alloc_tier}. "
                + (
                    f"Weekday volatility LR-test p={dow_vol.get('p_value')} (calmest {calmest_day}, spikiest {spikiest_day})."
                    if dow_vol.get("significant")
                    else "Volatility used purely for position sizing, not directional tilt."
                )
            ),
        },
        {
            "name": "Financial Ratios & Capital Health",
            "signal": "Bullish" if (r_info.get("available") and h_score >= 68) else ("Bearish" if (r_info.get("available") and h_score < 45) else "Neutral"),
            "score": round(h_score, 1) if r_info.get("available") else 0.0,
            "unit": "/100 health",
            "mode": "Fundamental Screen",
            "rationale": (
                f"{r_info.get('health_grade')} ({h_score:.0f}/100; {r_info.get('strong_count', 0)} Strong, {r_info.get('watch_weak_count', 0)} Watch/Weak) — cross-sectional quality check, excluded from daily timing."
                if r_info.get("available")
                else "Statement ratios unavailable."
            ),
        },
        {
            "name": "Contemporaneous Day-t Attribution",
            "signal": "Neutral",
            "score": round(alpha_ann, 1),
            "unit": "% ann α (ex-post)",
            "mode": "Explain Today (Non-Predictive)",
            "rationale": (
                f"Trailing unconditional APT α={alpha_ann:+.2f}%/yr (t={alpha_t:+.2f}); same-day NSE attribution OOS R²={attr_r2:.3f}. "
                f"Measures co-movement with realized NIFTY & peers (not a future price forecast)."
            ),
        },
        {
            "name": "Macro & Fundamental Provenance",
            "signal": "Neutral",
            "score": repo_chg_months,
            "unit": "policy moves",
            "mode": "Context / Low-DOF",
            "rationale": (
                f"RBI Repo {repo_now:.2f}%, CPI {cpi_now:.2f}%, Spread {spread_now:+.2f}% ({repo_chg_months} non-zero repo months — low DOF, excluded from timing). "
                f"Workforce/Tax: Emp ({fundamental.get('employees_source', '--')}), Age ({fundamental.get('age_source', '--')}), Tax ({fundamental.get('tax_source', '--')})."
            ),
        },
    ]

    hlz_info = hlz_audit or {}
    playbook = [
        f"Causal Forecast & Error Band: Expected next-day excess return {expected_next_bps:+.1f} bps; empirical 80% OOS interval is {band_1d_80_low_bps:+.0f} to {band_1d_80_high_bps:+.0f} bps (95%: {band_1d_95_low_bps:+.0f} to {band_1d_95_high_bps:+.0f} bps).",
        f"Statistical Benchmark Check: {best_name} achieves {hit_pct:.1f}% hit rate vs {base_pct:.1f}% majority base rate (binomial p={binom_p:.3f}, Clark-West p={cw_p:.3f}).",
        f"Harvey–Liu–Zhu (2016) Audit: {hlz_info.get('trial_count', 0)} causal specification trials logged across sessions ({hlz_info.get('trials_clearing_3', 0)} clearing |t| >= {hlz_info.get('hlz_t_hurdle', 3.0):.1f} data-mining hurdle).",
        f"Position Sizing Only (Not Direction): Conditional volatility {cond_vol:.1f}% implies {alloc_tier} and an illustrative 20D 90% price envelope of ₹{band_20d_low:,.1f}–₹{band_20d_high:,.1f}.",
        f"Day-of-Week Timing: Mean weekday F-test p={dow_mean.get('p_value', '--')}; GARCH weekday vol LR-test p={dow_vol.get('p_value', '--')}."
        + (f" Prefer staging execution near {calmest_day}." if dow_vol.get("significant") else " Prioritize fundamentals over weekday effects."),
        f"Data Provenance: Cross-sectional characteristics ({fundamental.get('employees_source')}, {fundamental.get('age_source')}, {fundamental.get('tax_source')}) are kept outside directional timing.",
    ]

    return {
        "verdict": verdict,
        "action_tone": action_tone,
        "has_causal_edge": has_causal_edge,
        "composite_score": expected_next_bps,
        "confidence_pct": confidence_pct,
        "headline": headline,
        "forecast": {
            "model_name": best_name,
            "expected_next_day_bps": expected_next_bps,
            "band_1d_80_low_bps": band_1d_80_low_bps,
            "band_1d_80_high_bps": band_1d_80_high_bps,
            "band_1d_95_low_bps": band_1d_95_low_bps,
            "band_1d_95_high_bps": band_1d_95_high_bps,
            "oos_r2_vs_zero": causal_r2_zero,
            "oos_r2_vs_mean": causal_r2_mean,
            "hit_rate_pct": hit_pct,
            "majority_base_rate_pct": base_pct,
            "accuracy_edge_pct": acc_edge_pct,
            "cw_stat_vs_zero": cw_stat,
            "cw_p_vs_zero": cw_p,
            "binom_p_value": binom_p,
        },
        "sizing": {
            "allocation_tier": alloc_tier,
            "cond_vol_ann_pct": round(cond_vol, 2),
            "daily_var_95_pct": daily_var_95_pct,
            "band_20d_low": band_20d_low,
            "band_20d_high": band_20d_high,
        },
        "pillars": pillars,
        "playbook": playbook,
        "disclaimer": "Quantitative research dashboard: daily causal R^2 on liquid equities is typically near zero; OOS error bands & benchmark comparisons are shown for transparency and are not investment advice.",
    }
