"""Corporate Financial Ratios & Sector-Aware Health Scorecard.
Computes Liquidity (Current/Quick/Working Capital), Capital & Solvency
(Debt/Equity, Net Debt, Invested Capital, Interest Coverage), Capital Efficiency
(ROCE, ROE, Operating Margin, Free Cash Flow), Earnings Momentum, and Peer Valuation
(Trailing/Forward P/E, P/B, EV/EBITDA) with STRONG/HEALTHY/WATCH/WEAK badges."""

from __future__ import annotations

from typing import Any

import numpy as np


def _is_financial(sector: str) -> bool:
    s = (sector or "").lower()
    return any(k in s for k in ("bank", "financial", "nbfc", "insurance", "lending"))


def _score_band(status: str) -> float:
    return {"STRONG": 100.0, "HEALTHY": 75.0, "WATCH": 45.0, "WEAK": 15.0}.get(status, 60.0)


def _ratio_entry(
    key: str,
    category: str,
    label: str,
    value: float | None,
    formatted: str,
    status: str,
    benchmark: str,
    note: str,
) -> dict[str, Any]:
    return {
        "key": key,
        "category": category,
        "label": label,
        "value": round(float(value), 3) if value is not None and np.isfinite(value) else None,
        "formatted": formatted,
        "status": status,
        "benchmark": benchmark,
        "note": note,
    }


def evaluate_financial_ratios(
    raw: dict[str, Any],
    sector: str = "",
    peer_median_pe: float | None = None,
) -> dict[str, Any]:
    """Classify raw financial statement & valuation metrics into scored health badges."""
    if not raw:
        return {"available": False, "reason": "Live financial statement ratios unavailable."}

    fin_sector = _is_financial(sector)
    items: list[dict[str, Any]] = []

    # 1. Liquidity & Working Capital
    cr = raw.get("current_ratio")
    if fin_sector:
        items.append(_ratio_entry("current_ratio", "Liquidity", "Current Ratio", cr, "N/A (Bank)", "INFO", "N/A", "Current ratio is not meaningful for banks/NBFCs."))
    elif cr is not None:
        st = "STRONG" if cr >= 1.5 else ("HEALTHY" if cr >= 1.1 else ("WATCH" if cr >= 0.8 else "WEAK"))
        items.append(_ratio_entry("current_ratio", "Liquidity", "Current Ratio", cr, f"{cr:.2f}x", st, ">= 1.2x", "Short-term assets vs liabilities (<1.0x common in negative-WC OEMs)."))

    qr = raw.get("quick_ratio")
    if not fin_sector and qr is not None:
        st = "STRONG" if qr >= 1.2 else ("HEALTHY" if qr >= 0.8 else ("WATCH" if qr >= 0.5 else "WEAK"))
        items.append(_ratio_entry("quick_ratio", "Liquidity", "Quick Ratio", qr, f"{qr:.2f}x", st, ">= 0.8x", "Liquid assets ex-inventory vs current liabilities."))

    wc_cr = raw.get("working_capital_cr")
    if not fin_sector and wc_cr is not None:
        st = "HEALTHY" if wc_cr > 0 else "WATCH"
        items.append(_ratio_entry("working_capital_cr", "Liquidity", "Working Capital", wc_cr, f"₹{wc_cr:,.0f} Cr", st, "> ₹0 Cr", "Net operating liquidity cushion."))

    # 2. Capital & Solvency
    dte = raw.get("debt_to_equity_pct")
    if dte is not None:
        if fin_sector:
            items.append(_ratio_entry("debt_to_equity", "Capital", "Debt / Equity", dte, f"{dte:.1f}%", "INFO", "Regulated", "Bank/NBFC funding structure relies on deposits/borrowings."))
        else:
            st = "STRONG" if dte < 25 else ("HEALTHY" if dte < 75 else ("WATCH" if dte < 150 else "WEAK"))
            items.append(_ratio_entry("debt_to_equity", "Capital", "Debt / Equity", dte, f"{dte:.1f}%", st, "< 75%", "Total debt as % of shareholders' equity."))

    ic = raw.get("invested_capital_cr")
    if ic is not None:
        items.append(_ratio_entry("invested_capital_cr", "Capital", "Invested Capital", ic, f"₹{ic:,.0f} Cr", "INFO", "Scale", "Total equity + debt deployed in core operations."))

    nd = raw.get("net_debt_cr")
    if not fin_sector and nd is not None:
        st = "STRONG" if nd < 0 else ("HEALTHY" if (ic and nd / max(1.0, ic) < 0.35) else "WATCH")
        lbl_nd = f"-₹{abs(nd):,.0f} Cr (Net Cash)" if nd < 0 else f"₹{nd:,.0f} Cr"
        items.append(_ratio_entry("net_debt_cr", "Capital", "Net Debt", nd, lbl_nd, st, "< 0 (Cash)", "Total debt minus cash & equivalents."))

    icov = raw.get("interest_coverage")
    if not fin_sector and icov is not None:
        st = "STRONG" if icov >= 8.0 else ("HEALTHY" if icov >= 3.0 else ("WATCH" if icov >= 1.5 else "WEAK"))
        items.append(_ratio_entry("interest_coverage", "Capital", "Interest Coverage", icov, f"{icov:.1f}x", st, ">= 3.0x", "EBIT / Interest Expense cushion."))

    # 3. Capital Efficiency & Profitability
    roce = raw.get("roce_pct")
    if not fin_sector and roce is not None:
        st = "STRONG" if roce >= 20.0 else ("HEALTHY" if roce >= 12.0 else ("WATCH" if roce >= 7.0 else "WEAK"))
        items.append(_ratio_entry("roce_pct", "Efficiency", "ROCE", roce, f"{roce:.1f}%", st, ">= 15%", "Pre-tax EBIT return on Invested Capital."))

    roe = raw.get("roe_pct")
    if roe is not None:
        st = "STRONG" if roe >= 18.0 else ("HEALTHY" if roe >= 12.0 else ("WATCH" if roe >= 8.0 else "WEAK"))
        items.append(_ratio_entry("roe_pct", "Efficiency", "Return on Equity (ROE)", roe, f"{roe:.1f}%", st, ">= 14%", "Net profit generated per ₹ of equity."))

    opm = raw.get("operating_margin_pct")
    if opm is not None:
        st = "STRONG" if opm >= 18.0 else ("HEALTHY" if opm >= 10.0 else ("WATCH" if opm >= 5.0 else "WEAK"))
        items.append(_ratio_entry("operating_margin_pct", "Efficiency", "Operating Margin", opm, f"{opm:.1f}%", st, ">= 10%", "Core operating profit margin."))

    fcf = raw.get("free_cashflow_cr")
    if not fin_sector and fcf is not None:
        st = "STRONG" if fcf > 500 else ("HEALTHY" if fcf > 0 else "WEAK")
        items.append(_ratio_entry("free_cashflow_cr", "Efficiency", "Free Cash Flow", fcf, f"₹{fcf:,.0f} Cr", st, "> ₹0 Cr", "Cash generated after capex."))

    # 4. Valuation & Implied Earnings Momentum
    pe = raw.get("trailing_pe")
    fpe = raw.get("forward_pe")
    bench_pe = peer_median_pe or 25.0
    if pe is not None and pe > 0:
        rel = pe / bench_pe
        st = "STRONG" if rel < 0.85 else ("HEALTHY" if rel <= 1.20 else ("WATCH" if rel <= 1.50 else "WEAK"))
        items.append(_ratio_entry("trailing_pe", "Valuation", "Trailing P/E", pe, f"{pe:.1f}x", st, f"Peer ~{bench_pe:.1f}x", "Market price vs trailing 12M earnings."))

    if fpe is not None and fpe > 0:
        st = "STRONG" if (pe and fpe < pe * 0.88) else ("HEALTHY" if fpe <= bench_pe * 1.15 else "WATCH")
        items.append(_ratio_entry("forward_pe", "Valuation", "Forward P/E", fpe, f"{fpe:.1f}x", st, "< Trailing P/E", "Lower Forward P/E implies expected EPS growth."))

    pb = raw.get("price_to_book")
    if pb is not None and pb > 0:
        st = "STRONG" if pb < 2.0 else ("HEALTHY" if pb <= 4.5 else ("WATCH" if pb <= 8.0 else "WEAK"))
        items.append(_ratio_entry("price_to_book", "Valuation", "Price / Book (P/B)", pb, f"{pb:.2f}x", st, "< 4.5x", "Share price vs accounting book value."))

    ev_eb = raw.get("ev_ebitda")
    if not fin_sector and ev_eb is not None and ev_eb > 0:
        st = "STRONG" if ev_eb < 11.0 else ("HEALTHY" if ev_eb <= 18.0 else ("WATCH" if ev_eb <= 26.0 else "WEAK"))
        items.append(_ratio_entry("ev_ebitda", "Valuation", "EV / EBITDA", ev_eb, f"{ev_eb:.1f}x", st, "< 18x", "Enterprise value multiple of EBITDA."))

    # Earnings Momentum / Surprise Proxy (Quarterly Net Income YoY + Forward P/E Compression)
    earn_yoy = raw.get("earnings_yoy_pct")
    fwd_growth = ((pe / fpe - 1.0) * 100.0) if (pe and fpe and fpe > 0) else None
    if earn_yoy is not None:
        st = "STRONG" if earn_yoy >= 15.0 else ("HEALTHY" if earn_yoy >= 3.0 else ("WATCH" if earn_yoy >= -8.0 else "WEAK"))
        items.append(_ratio_entry("earnings_yoy_pct", "Momentum", "Quarterly Profit YoY", earn_yoy, f"{earn_yoy:+.1f}%", st, "> +5%", "Latest reported quarterly net income YoY growth."))
    elif fwd_growth is not None:
        st = "STRONG" if fwd_growth >= 15.0 else ("HEALTHY" if fwd_growth >= 5.0 else "WATCH")
        items.append(_ratio_entry("implied_eps_growth_pct", "Momentum", "Forward EPS Implied Growth", fwd_growth, f"{fwd_growth:+.1f}%", st, "> +5%", "Earnings expansion implied by Trailing vs Forward P/E."))

    # Aggregate Financial Health Score (0-100 excluding INFO items)
    scorable = [x for x in items if x["status"] != "INFO"]
    health_score = round(float(np.mean([_score_band(x["status"]) for x in scorable])), 1) if scorable else 50.0
    if health_score >= 72:
        health_grade = "STRONG FUNDAMENTALS"
    elif health_score >= 56:
        health_grade = "HEALTHY / SOLID"
    elif health_score >= 42:
        health_grade = "MIXED / WATCH"
    else:
        health_grade = "WEAK FUNDAMENTALS"

    strong_count = sum(1 for x in scorable if x["status"] == "STRONG")
    watch_weak_count = sum(1 for x in scorable if x["status"] in ("WATCH", "WEAK"))

    return {
        "available": True,
        "health_score": health_score,
        "health_grade": health_grade,
        "strong_count": strong_count,
        "watch_weak_count": watch_weak_count,
        "peer_median_pe": round(float(peer_median_pe), 1) if peer_median_pe else None,
        "items": items,
    }
