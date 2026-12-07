"""Quantitative Investment Signal & Decision Brief Synthesizer.
Evaluates Extended APT valuation vs spot, Supply-Chain lead-lag spillover (VAR),
XGBoost/SHAP near-term return forecast, News & Event-Study CAR momentum,
GJR-GARCH-X volatility/weekday timing, and Tax/Workforce fundamentals to produce
a transparent, model-grounded investment stance (for research only)."""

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
) -> dict[str, Any]:
    spot = float(quote.get("price") or 0.0)
    pillars: list[dict[str, Any]] = []

    # 1. Factor Valuation & Alpha (CAPM / Extended APT)
    apt = capm_apt.get("apt") or {}
    capm = capm_apt.get("capm") or {}
    apt_oos = apt.get("oos") or {}
    capm_oos = capm.get("oos") or {}
    price_series = capm_apt.get("price_series") or []
    oos_fair = None
    if price_series:
        oos_fair = price_series[-1].get("oos_cumulative_implied")

    alpha_ann = float(apt.get("alpha_ann_pct") or 0.0)
    oos_gap_pct = ((float(oos_fair) / spot) - 1.0) * 100.0 if (oos_fair and spot > 0) else 0.0
    apt_r2_oos = float(apt_oos.get("oos_r2") or 0.0)

    # Positive alpha + model fair value above spot (or not wildly overextended)
    val_score = _clip(alpha_ann * 1.1 + _clip(oos_gap_pct, -15.0, 15.0) * 1.4, -25.0, 25.0)
    if val_score >= 7:
        val_sig = "Bullish"
    elif val_score <= -7:
        val_sig = "Bearish"
    else:
        val_sig = "Neutral"
    pillars.append(
        {
            "name": "APT Factor Valuation & Alpha",
            "signal": val_sig,
            "score": round(val_score, 1),
            "rationale": (
                f"Annualized APT alpha is {alpha_ann:+.1f}% (CAPM β={capm.get('beta_market', '--')}). "
                + (
                    f"APT OOS implied path sits at ₹{float(oos_fair):,.1f} ({oos_gap_pct:+.1f}% vs spot ₹{spot:,.1f})."
                    if oos_fair
                    else "Insufficient OOS price path."
                )
            ),
        }
    )

    # 2. Supply-Chain Spillover (Inputs + Outputs + VAR Granger Causality)
    coef_map = {c["factor"]: c for c in apt.get("coefficients", [])}
    beta_in = float((coef_map.get("input_ret") or {}).get("beta") or 0.0)
    beta_out = float((coef_map.get("output_ret") or {}).get("beta") or 0.0)

    inputs = supply_chain.get("inputs") or []
    outputs = supply_chain.get("outputs") or []

    def _wavg_1m(peers: list[dict[str, Any]]) -> float:
        vals = [(float(p["chg_1m_pct"]), float(p.get("weight") or 1.0)) for p in peers if p.get("chg_1m_pct") is not None]
        if not vals:
            return 0.0
        wsum = sum(w for _, w in vals)
        return sum(v * w for v, w in vals) / wsum if wsum > 0 else 0.0

    in_1m = _wavg_1m(inputs)
    out_1m = _wavg_1m(outputs)
    sc_implied_momentum = beta_in * in_1m + beta_out * out_1m

    granger_hits = [
        c["pair"]
        for c in (var_res.get("causality") or [])
        if c.get("effect") == "target_ret" and c.get("significant_10pct")
    ]
    irf_list = var_res.get("irf") or []
    irf_5d = 0.0
    if len(irf_list) > 5:
        irf_5d = float(irf_list[5].get("input_ret_cum_bps", 0.0)) + float(irf_list[5].get("output_ret_cum_bps", 0.0))

    sc_score = _clip(sc_implied_momentum * 4.5 + np.sign(irf_5d) * min(5.0, abs(irf_5d) / 15.0), -25.0, 25.0)
    sc_sig = "Bullish" if sc_score >= 5 else ("Bearish" if sc_score <= -5 else "Neutral")
    pillars.append(
        {
            "name": "Supply-Chain Momentum (Inputs & Outputs)",
            "signal": sc_sig,
            "score": round(sc_score, 1),
            "rationale": (
                f"1M Input basket {in_1m:+.1f}% (β={beta_in:+.2f}), Output basket {out_1m:+.1f}% (β={beta_out:+.2f}); "
                + (
                    f"VAR Granger spillover detected ({', '.join(granger_hits)})."
                    if granger_hits
                    else "No strong multi-day VAR Granger lag (priced largely same-day)."
                )
            ),
        }
    )

    # 3. ML / XGBoost Forecast & Out-of-Sample Model Quality
    ml_pred_bps = float(ml_shap.get("latest_pred_bps") or 0.0) if ml_shap.get("available") else 0.0
    apt_hit = float(apt_oos.get("hit_rate_pct") or 50.0)
    beats_capm = apt_r2_oos > float(capm_oos.get("oos_r2") or 0.0)
    ml_score = _clip(ml_pred_bps * 0.45 + (apt_hit - 50.0) * 0.35, -20.0, 20.0)
    ml_sig = "Bullish" if ml_score >= 5 else ("Bearish" if ml_score <= -5 else "Neutral")
    pillars.append(
        {
            "name": "Out-of-Sample & XGBoost Signal",
            "signal": ml_sig,
            "score": round(ml_score, 1),
            "rationale": (
                f"APT OOS R²={apt_r2_oos:.3f} ({apt_hit:.1f}% directional hit rate; "
                f"{'outperforms' if beats_capm else 'trails'} CAPM OOS R²={float(capm_oos.get('oos_r2') or 0.0):.3f}). "
                f"Latest XGBoost next-day tilt: {ml_pred_bps:+.1f} bps."
            ),
        }
    )

    # 4. News Sentiment & Event-Study Drift
    recent_news = news[:20]
    if recent_news:
        avg_sent = float(np.mean([float(n.get("sentiment_score") or 0.0) for n in recent_news]))
        good_n = sum(1 for n in recent_news if n.get("sentiment_label") == "Good")
        bad_n = sum(1 for n in recent_news if n.get("sentiment_label") == "Bad")
    else:
        avg_sent, good_n, bad_n = 0.0, 0, 0

    buckets = (event_study or {}).get("buckets") or {}
    good_car = (buckets.get("Good News") or {}).get("car_0_3_pct")
    bad_car = (buckets.get("Bad News") or {}).get("car_0_3_pct")

    news_score_pts = _clip(avg_sent * 45.0, -20.0, 20.0)
    news_sig = "Bullish" if news_score_pts >= 5 else ("Bearish" if news_score_pts <= -5 else "Neutral")
    car_note = ""
    if good_car is not None or bad_car is not None:
        car_note = f" Historical 3D post-event CAR: Good {good_car if good_car is not None else '--'}%, Bad {bad_car if bad_car is not None else '--'}%."
    pillars.append(
        {
            "name": "News Sentiment & Event-Study Drift",
            "signal": news_sig,
            "score": round(news_score_pts, 1),
            "rationale": f"Latest 20 headlines: {good_n} Good vs {bad_n} Bad (avg score {avg_sent:+.2f}).{car_note}",
        }
    )

    # 5. Volatility Regime & Day-of-Week Timing (GJR-GARCH-X)
    cond_vol = float(garch_x.get("latest_cond_vol_ann_pct") or 22.0)
    dow_mean = capm_apt.get("day_of_week_test") or {}
    dow_vol = garch_x.get("dow_volatility_lr_test") or {}
    vol_by_day = garch_x.get("weekday_cond_vol") or []
    calmest_day = min(vol_by_day, key=lambda x: x["cond_vol_ann_pct"])["day"] if vol_by_day else "Wednesday"
    spikiest_day = max(vol_by_day, key=lambda x: x["cond_vol_ann_pct"])["day"] if vol_by_day else "Monday"

    # Penalize high risk/volatility (>28% annualized) slightly
    vol_score = _clip((24.0 - cond_vol) * 0.7, -12.0, 10.0)
    vol_sig = "Bullish" if cond_vol < 19.0 else ("Bearish" if cond_vol > 28.0 else "Neutral")
    pillars.append(
        {
            "name": "GARCH Volatility & Weekday Timing",
            "signal": vol_sig,
            "score": round(vol_score, 1),
            "rationale": (
                f"GJR-GARCH conditional vol is {cond_vol:.1f}% ann. "
                + (
                    f"Weekday volatility differs significantly (p={dow_vol.get('p_value')}): calmest on {calmest_day}, highest on {spikiest_day}."
                    if dow_vol.get("significant")
                    else f"No significant weekday mean (p={dow_mean.get('p_value')}) or vol shift."
                )
            ),
        }
    )

    # 6. Tax Efficiency & Workforce Scale
    etr = fundamental.get("effective_tax_rate")
    emp = fundamental.get("employees")
    age = fundamental.get("median_age")
    tax_score = 0.0
    if etr is not None:
        etr_pct = float(etr) * 100.0
        # Reward lower effective tax burden vs 25% statutory benchmark
        tax_score = _clip((25.5 - etr_pct) * 0.8, -8.0, 8.0)
        tax_txt = f"Effective tax rate {etr_pct:.1f}% ({fundamental.get('tax_source', 'Estimate')})."
    else:
        tax_txt = "Effective tax rate unavailable."
    tax_sig = "Bullish" if tax_score >= 2.5 else ("Bearish" if tax_score <= -2.5 else "Neutral")
    pillars.append(
        {
            "name": "Corporate Tax & Workforce Structure",
            "signal": tax_sig,
            "score": round(tax_score, 1),
            "rationale": (
                f"{tax_txt} Workforce: {int(emp):,} employees" if emp else f"{tax_txt} Workforce unavailable"
            )
            + (f", median age {float(age):.1f} yrs ({fundamental.get('age_source', 'Estimate')})." if age else "."),
        }
    )

    # 7. Monetary Policy & Macro Regime (RBI Repo Rate, Yield Curve & CPI)
    m_ctx = macro_context or {}
    repo_now = float(m_ctx.get("repo_rate_pct") or 6.0)
    repo_chg_bps = float(m_ctx.get("repo_change_bps") or 0.0)
    cpi_now = float(m_ctx.get("cpi_yoy_pct") or 6.0)
    spread_now = float(m_ctx.get("term_spread_pct") or 1.38)
    mpc_regime = str(m_ctx.get("mpc_regime") or "Neutral")

    m_coefs = {c["factor"]: float(c["beta"]) for c in (macro_apt or {}).get("coefficients", [])}
    repo_beta = m_coefs.get("d_repo_pp", 0.0)
    cpi_beta = m_coefs.get("d_cpi_pp", 0.0)
    spread_beta = m_coefs.get("term_spread", 0.0)

    macro_score = 0.0
    if m_coefs:
        # Tightening / high inflation penalizes rate-negative & inflation-squeezed stocks
        if repo_chg_bps > 0 or mpc_regime == "Tightening":
            macro_score += _clip(repo_beta * 1.2, -7.0, 5.0)
        elif repo_chg_bps < 0 or mpc_regime == "Easing":
            macro_score += _clip(-repo_beta * 1.2, -5.0, 7.0)
        if cpi_now > 5.5:
            macro_score += _clip(cpi_beta * 1.1, -5.0, 4.0)
        macro_score += _clip(spread_beta * (spread_now - 1.0) * 0.5, -3.0, 3.0)
        macro_score = _clip(macro_score, -12.0, 10.0)

    macro_sig = "Bullish" if macro_score >= 3.0 else ("Bearish" if macro_score <= -3.0 else "Neutral")
    pillars.append(
        {
            "name": "RBI Repo & Inflation Macro Regime",
            "signal": macro_sig,
            "score": round(macro_score, 1),
            "rationale": (
                f"RBI Repo {repo_now:.2f}% ({mpc_regime}), CPI {cpi_now:.2f}%, 10Y-Repo spread {spread_now:+.2f}%. "
                f"Monthly sensitivities: ΔRepo β={repo_beta:+.2f}, ΔCPI β={cpi_beta:+.2f}."
            ),
        }
    )

    # 8. Financial Ratios & Balance-Sheet Health
    r_info = ratios_res or {}
    if r_info.get("available"):
        h_score = float(r_info.get("health_score") or 50.0)
        ratio_pts = _clip((h_score - 55.0) * 0.45, -18.0, 18.0)
        ratio_sig = "Bullish" if h_score >= 68.0 else ("Bearish" if h_score < 45.0 else "Neutral")
        key_items = {x["key"]: x["formatted"] for x in r_info.get("items", [])}
        snippet = ", ".join(
            f"{lbl} {key_items[k]}"
            for k, lbl in (("current_ratio", "CR"), ("debt_to_equity", "D/E"), ("roce_pct", "ROCE"), ("roe_pct", "ROE"), ("trailing_pe", "P/E"))
            if k in key_items
        )
        pillars.append(
            {
                "name": "Financial Ratios & Capital Health",
                "signal": ratio_sig,
                "score": round(ratio_pts, 1),
                "rationale": (
                    f"{r_info.get('health_grade')} (score {h_score:.0f}/100; {r_info.get('strong_count', 0)} Strong, {r_info.get('watch_weak_count', 0)} Watch/Weak). {snippet}."
                ),
            }
        )

    total_score = round(_clip(sum(p["score"] for p in pillars), -100.0, 100.0), 1)

    # Confidence based on OOS explanatory power, sample size, and data provenance
    base_conf = 42.0
    base_conf += _clip(apt_r2_oos * 60.0, 0.0, 28.0)
    base_conf += _clip((apt_hit - 50.0) * 0.6, 0.0, 15.0)
    if fundamental.get("tax_source") == "Live Filing":
        base_conf += 5.0
    if fundamental.get("employees_source") == "Live Filing":
        base_conf += 5.0
    if fundamental.get("age_source") == "User CSV":
        base_conf += 5.0
    confidence_pct = int(round(_clip(base_conf, 25.0, 95.0)))

    # Upgrade #5: Gate structural BULLISH / ACCUMULATE on non-negative trailing alpha (>= -2%)
    if total_score >= 28 and alpha_ann >= -2.0:
        verdict = "BULLISH / ACCUMULATE"
        action_tone = "positive"
    elif total_score >= 10 and alpha_ann < -2.0:
        verdict = "TACTICAL CATCH-UP (NEG. ALPHA)"
        action_tone = "neutral"
    elif total_score >= 10:
        verdict = "MILDLY BULLISH / ACCUMULATE ON DIPS"
        action_tone = "positive"
    elif total_score > -10:
        verdict = "NEUTRAL / HOLD"
        action_tone = "neutral"
    elif total_score > -28:
        verdict = "CAUTIOUS / TRIM ON STRENGTH"
        action_tone = "negative"
    else:
        verdict = "BEARISH / AVOID"
        action_tone = "negative"

    # High-level 1-sentence executive summary distinguishing Tactical Mean-Reversion vs Structural Alpha
    top_pos = max(pillars, key=lambda x: x["score"])
    top_neg = min(pillars, key=lambda x: x["score"])
    alpha_caveat = ""
    if total_score >= 10 and alpha_ann < -3.0:
        alpha_caveat = f" Note: trailing APT alpha is negative ({alpha_ann:+.1f}%/yr), so this is a tactical factor/catch-up signal rather than structural alpha."
    if total_score >= 10:
        headline = (
            f"Models lean constructive on {ticker} ({verdict}, score {total_score:+.1f}): "
            f"led by {top_pos['name']} ({top_pos['score']:+.1f}), while watching {top_neg['name']} ({top_neg['score']:+.1f}).{alpha_caveat}"
        )
    elif total_score <= -10:
        headline = (
            f"Models advise caution on {ticker} ({verdict}, score {total_score:+.1f}): "
            f"weighed down by {top_neg['name']} ({top_neg['score']:+.1f}); consider waiting for factor stabilization."
        )
    else:
        headline = (
            f"Mixed/balanced factor picture for {ticker} ({verdict}, score {total_score:+.1f}): "
            f"{top_pos['name']} ({top_pos['score']:+.1f}) is offset by {top_neg['name']} ({top_neg['score']:+.1f})."
        )

    # Volatility-Adjusted Sizing & 20-Day 90% Risk Band
    if cond_vol < 20.0:
        alloc_tier = "Standard (100% Core Size)"
    elif cond_vol < 26.0:
        alloc_tier = "Moderate (75% Scaled Size)"
    elif cond_vol < 34.0:
        alloc_tier = "Reduced (50% Volatility-Capped)"
    else:
        alloc_tier = "Defensive (25% Max Tactical)"

    daily_var_95_pct = round(-1.645 * (cond_vol / np.sqrt(252.0)), 2)
    band_mult = 1.645 * (cond_vol / 100.0) * np.sqrt(20.0 / 252.0)
    band_20d_low = round(spot * (1.0 - band_mult), 2) if spot > 0 else 0.0
    band_20d_high = round(spot * (1.0 + band_mult), 2) if spot > 0 else 0.0

    # Actionable Playbook Bullets
    playbook: list[str] = []
    if oos_fair and oos_gap_pct < -5.0:
        playbook.append(
            f"Valuation Cushion: Spot ₹{spot:,.1f} trades {abs(oos_gap_pct):.1f}% above the APT OOS implied path (₹{float(oos_fair):,.1f}) — prefer staggered entry on pullbacks rather than chasing."
        )
    elif oos_fair and oos_gap_pct > 5.0:
        playbook.append(
            f"Tactical Factor Catch-Up: Spot ₹{spot:,.1f} lags the APT OOS implied path (₹{float(oos_fair):,.1f}, {oos_gap_pct:+.1f}%) while trailing annual alpha is {alpha_ann:+.1f}% — stage entries only if supply-chain momentum holds."
        )
    else:
        playbook.append(
            f"Fairly Priced vs Factors: Spot ₹{spot:,.1f} tracks closely with current Market + Supply-Chain factor expectations."
        )

    if inputs or outputs:
        lead_watch = inputs[0]["label"] if abs(beta_in) >= abs(beta_out) and inputs else (outputs[0]["label"] if outputs else "key peers")
        playbook.append(
            f"Supply-Chain Monitor: Track {lead_watch} closely — upstream 1M basket is {in_1m:+.1f}% and downstream customers are {out_1m:+.1f}%."
        )

    if dow_vol.get("significant"):
        playbook.append(
            f"Execution Timing (Weekday Volatility): GARCH-X confirms significant weekday risk clustering (p={dow_vol.get('p_value')}); prefer executing staged orders on {calmest_day} and avoid market orders into {spikiest_day} spikes."
        )
    else:
        playbook.append(
            f"Execution Timing: Day-of-the-week effects are statistically weak here — prioritize news catalysts & NIFTY trend over calendar day."
        )

    if fundamental.get("age_source") == "Benchmark Estimate":
        playbook.append(
            "Data Caveat: Employee median age uses sector Benchmark Estimates; upload BRSR/HR figures in UNIVERSE & CSV for exact cross-sectional calibration."
        )

    playbook.append(
        f"Macro Policy Watch: RBI Repo sits at {repo_now:.2f}% ({mpc_regime}) with CPI at {cpi_now:.2f}% — monitor next MPC announcement (CAR tracked in Event Study) as ΔRepo β is {repo_beta:+.2f}."
    )

    return {
        "verdict": verdict,
        "action_tone": action_tone,
        "composite_score": total_score,
        "confidence_pct": confidence_pct,
        "headline": headline,
        "sizing": {
            "allocation_tier": alloc_tier,
            "cond_vol_ann_pct": round(cond_vol, 2),
            "daily_var_95_pct": daily_var_95_pct,
            "band_20d_low": band_20d_low,
            "band_20d_high": band_20d_high,
        },
        "pillars": pillars,
        "playbook": playbook,
        "disclaimer": "Quantitative research signal derived from historical factor, supply-chain, news, and volatility models — not personalized SEBI-registered financial advice.",
    }
