"""Curated Indian NSE/BSE Peer Universe and Input/Output Supply-Chain Presets.
Benchmark employee age and fallback headcount/tax entries are explicitly labeled
'Benchmark Estimate' until refreshed from Yahoo Finance ('Live Filing') or
overridden via CSV ('User CSV')."""

from __future__ import annotations

from typing import Any

from . import db

TICKER_ALIASES: dict[str, str] = {
    "TATAMOTORS.NS": "TMPV.NS",
    "TATAMOTORS": "TMPV.NS",
    "ZOMATO.NS": "ETERNAL.NS",
    "ZOMATO": "ETERNAL.NS",
}


def normalize_ticker(raw: str) -> str:
    s = (raw or "").strip().upper()
    if not s:
        return "MARUTI.NS"
    if s in TICKER_ALIASES:
        return TICKER_ALIASES[s]
    if not s.startswith("^") and "=" not in s and "." not in s:
        # Assume NSE unless explicitly US cross-border ticker
        if s in {"NVDA", "MSFT", "AAPL", "META", "AMZN", "GOOGL", "JPM", "C", "WMT", "TSLA"}:
            return s
        return f"{s}.NS"
    return s


# 22-firm NSE peer universe for Fama-MacBeth cross-sectional regressions
NSE_PEER_UNIVERSE: list[dict[str, Any]] = [
    {"ticker": "RELIANCE.NS", "company_name": "Reliance Industries Ltd", "sector": "Energy", "employees": 419911, "median_age": 33.5, "effective_tax_rate": 0.252, "market_cap_cr": 1950000},
    {"ticker": "TCS.NS", "company_name": "Tata Consultancy Services", "sector": "IT Services", "employees": 584519, "median_age": 29.2, "effective_tax_rate": 0.255, "market_cap_cr": 1350000},
    {"ticker": "INFY.NS", "company_name": "Infosys Ltd", "sector": "IT Services", "employees": 323000, "median_age": 29.8, "effective_tax_rate": 0.278, "market_cap_cr": 700000},
    {"ticker": "WIPRO.NS", "company_name": "Wipro Ltd", "sector": "IT Services", "employees": 234000, "median_age": 30.4, "effective_tax_rate": 0.245, "market_cap_cr": 280000},
    {"ticker": "MARUTI.NS", "company_name": "Maruti Suzuki India Ltd", "sector": "Automobiles", "employees": 25831, "median_age": 35.8, "effective_tax_rate": 0.232, "market_cap_cr": 390000},
    {"ticker": "TMPV.NS", "company_name": "Tata Motors Passenger Vehicles", "sector": "Automobiles", "employees": 60332, "median_age": 35.2, "effective_tax_rate": 0.240, "market_cap_cr": 280000},
    {"ticker": "M&M.NS", "company_name": "Mahindra & Mahindra Ltd", "sector": "Automobiles", "employees": 68000, "median_age": 34.6, "effective_tax_rate": 0.235, "market_cap_cr": 360000},
    {"ticker": "TATASTEEL.NS", "company_name": "Tata Steel Ltd", "sector": "Metals & Mining", "employees": 112262, "median_age": 39.4, "effective_tax_rate": 0.285, "market_cap_cr": 185000},
    {"ticker": "HINDALCO.NS", "company_name": "Hindalco Industries Ltd", "sector": "Metals & Mining", "employees": 41000, "median_age": 38.1, "effective_tax_rate": 0.265, "market_cap_cr": 150000},
    {"ticker": "MOTHERSON.NS", "company_name": "Samvardhana Motherson Intl", "sector": "Auto Ancillaries", "employees": 190000, "median_age": 32.8, "effective_tax_rate": 0.260, "market_cap_cr": 110000},
    {"ticker": "BOSCHLTD.NS", "company_name": "Bosch Ltd", "sector": "Auto Ancillaries", "employees": 9500, "median_age": 36.7, "effective_tax_rate": 0.251, "market_cap_cr": 90000},
    {"ticker": "EXIDEIND.NS", "company_name": "Exide Industries Ltd", "sector": "Auto Ancillaries", "employees": 5300, "median_age": 37.2, "effective_tax_rate": 0.254, "market_cap_cr": 36000},
    {"ticker": "APOLLOTYRE.NS", "company_name": "Apollo Tyres Ltd", "sector": "Auto Ancillaries", "employees": 18500, "median_age": 35.5, "effective_tax_rate": 0.258, "market_cap_cr": 31000},
    {"ticker": "HDFCBANK.NS", "company_name": "HDFC Bank Ltd", "sector": "Banking", "employees": 213000, "median_age": 30.8, "effective_tax_rate": 0.248, "market_cap_cr": 1320000},
    {"ticker": "ICICIBANK.NS", "company_name": "ICICI Bank Ltd", "sector": "Banking", "employees": 141000, "median_age": 30.2, "effective_tax_rate": 0.252, "market_cap_cr": 910000},
    {"ticker": "BAJFINANCE.NS", "company_name": "Bajaj Finance Ltd", "sector": "NBFC / Lending", "employees": 53000, "median_age": 28.9, "effective_tax_rate": 0.256, "market_cap_cr": 450000},
    {"ticker": "BHARTIARTL.NS", "company_name": "Bharti Airtel Ltd", "sector": "Telecom", "employees": 28000, "median_age": 32.4, "effective_tax_rate": 0.280, "market_cap_cr": 950000},
    {"ticker": "SUNPHARMA.NS", "company_name": "Sun Pharmaceutical Industries", "sector": "Pharma", "employees": 41000, "median_age": 33.9, "effective_tax_rate": 0.195, "market_cap_cr": 420000},
    {"ticker": "DRREDDY.NS", "company_name": "Dr. Reddy's Laboratories", "sector": "Pharma", "employees": 26000, "median_age": 33.4, "effective_tax_rate": 0.228, "market_cap_cr": 105000},
    {"ticker": "HINDUNILVR.NS", "company_name": "Hindustan Unilever Ltd", "sector": "FMCG", "employees": 21000, "median_age": 34.1, "effective_tax_rate": 0.256, "market_cap_cr": 560000},
    {"ticker": "ASIANPAINT.NS", "company_name": "Asian Paints Ltd", "sector": "Consumer / Coatings", "employees": 11000, "median_age": 33.2, "effective_tax_rate": 0.253, "market_cap_cr": 240000},
    {"ticker": "LT.NS", "company_name": "Larsen & Toubro Ltd", "sector": "Infrastructure", "employees": 55000, "median_age": 36.5, "effective_tax_rate": 0.262, "market_cap_cr": 490000},
    {"ticker": "ONGC.NS", "company_name": "Oil & Natural Gas Corp", "sector": "Oil & Gas", "employees": 26000, "median_age": 41.2, "effective_tax_rate": 0.250, "market_cap_cr": 320000},
    {"ticker": "TRENT.NS", "company_name": "Trent Ltd", "sector": "Retail", "employees": 24000, "median_age": 27.6, "effective_tax_rate": 0.249, "market_cap_cr": 210000},
]

# Rich curated supply-chain presets (Inputs = upstream suppliers, Outputs = downstream customers/channels)
SUPPLY_CHAIN_PRESETS: dict[str, list[dict[str, Any]]] = {
    "MARUTI.NS": [
        {"peer_ticker": "TATASTEEL.NS", "role": "input", "weight": 0.25, "label": "Tata Steel", "relationship": "Automotive flat steel & chassis input"},
        {"peer_ticker": "MOTHERSON.NS", "role": "input", "weight": 0.24, "label": "Motherson", "relationship": "Wiring harnesses, mirrors & bumpers"},
        {"peer_ticker": "BOSCHLTD.NS", "role": "input", "weight": 0.18, "label": "Bosch India", "relationship": "Powertrain & electronics modules"},
        {"peer_ticker": "APOLLOTYRE.NS", "role": "input", "weight": 0.13, "label": "Apollo Tyres", "relationship": "OEM tyre supply"},
        {"peer_ticker": "EXIDEIND.NS", "role": "input", "weight": 0.10, "label": "Exide Ind", "relationship": "Starter & EV battery packs"},
        {"peer_ticker": "ALI=F", "role": "input", "weight": 0.10, "label": "Aluminum Fut", "relationship": "Lightweight alloy & EV casting metal"},
        {"peer_ticker": "BAJFINANCE.NS", "role": "output", "weight": 0.45, "label": "Bajaj Finance", "relationship": "Downstream retail auto financing"},
        {"peer_ticker": "HDFCBANK.NS", "role": "output", "weight": 0.35, "label": "HDFC Bank", "relationship": "Dealer inventory & retail auto loans"},
        {"peer_ticker": "ETERNAL.NS", "role": "output", "weight": 0.20, "label": "Eternal (Fleet)", "relationship": "Commercial/last-mile fleet demand"},
    ],
    "TMPV.NS": [
        {"peer_ticker": "TATASTEEL.NS", "role": "input", "weight": 0.27, "label": "Tata Steel", "relationship": "Body-in-white & structural steel"},
        {"peer_ticker": "MOTHERSON.NS", "role": "input", "weight": 0.23, "label": "Motherson", "relationship": "Cockpit, polymer & wiring systems"},
        {"peer_ticker": "EXIDEIND.NS", "role": "input", "weight": 0.18, "label": "Exide Ind", "relationship": "SLI & EV cell pack supply"},
        {"peer_ticker": "HINDALCO.NS", "role": "input", "weight": 0.12, "label": "Hindalco", "relationship": "JLR aluminum body sheets"},
        {"peer_ticker": "ALI=F", "role": "input", "weight": 0.10, "label": "Aluminum Fut", "relationship": "JLR aluminum & EV battery housing input"},
        {"peer_ticker": "BOSCHLTD.NS", "role": "input", "weight": 0.10, "label": "Bosch India", "relationship": "ADAS & powertrain control"},
        {"peer_ticker": "HDFCBANK.NS", "role": "output", "weight": 0.40, "label": "HDFC Bank", "relationship": "Passenger vehicle loan origination"},
        {"peer_ticker": "ICICIBANK.NS", "role": "output", "weight": 0.35, "label": "ICICI Bank", "relationship": "Retail & dealer auto financing"},
        {"peer_ticker": "BAJFINANCE.NS", "role": "output", "weight": 0.25, "label": "Bajaj Finance", "relationship": "Consumer vehicle credit channel"},
    ],
    "RELIANCE.NS": [
        {"peer_ticker": "BZ=F", "role": "input", "weight": 0.45, "label": "Brent Crude", "relationship": "Refinery & O2C crude feedstock"},
        {"peer_ticker": "ONGC.NS", "role": "input", "weight": 0.25, "label": "ONGC", "relationship": "Domestic crude & natural gas input"},
        {"peer_ticker": "LT.NS", "role": "input", "weight": 0.15, "label": "L&T", "relationship": "Refinery & green-energy EPC capex"},
        {"peer_ticker": "NVDA", "role": "input", "weight": 0.15, "label": "NVIDIA (AI)", "relationship": "Jio AI cloud compute infrastructure"},
        {"peer_ticker": "ASIANPAINT.NS", "role": "output", "weight": 0.30, "label": "Asian Paints", "relationship": "Downstream petrochemical/monomer buyer"},
        {"peer_ticker": "PIDILITIND.NS", "role": "output", "weight": 0.25, "label": "Pidilite Ind", "relationship": "Polymers & adhesive feedstock buyer"},
        {"peer_ticker": "TRENT.NS", "role": "output", "weight": 0.25, "label": "Trent Retail", "relationship": "Consumer retail & discretionary demand"},
        {"peer_ticker": "BHARTIARTL.NS", "role": "output", "weight": 0.20, "label": "Bharti Airtel", "relationship": "Telecom ARPU & data pricing benchmark"},
    ],
    "TCS.NS": [
        {"peer_ticker": "MSFT", "role": "input", "weight": 0.35, "label": "Microsoft", "relationship": "Enterprise cloud & AI Copilot stack"},
        {"peer_ticker": "NVDA", "role": "input", "weight": 0.25, "label": "NVIDIA", "relationship": "AI factory & GPU infrastructure"},
        {"peer_ticker": "BHARTIARTL.NS", "role": "input", "weight": 0.20, "label": "Bharti Airtel", "relationship": "Enterprise connectivity & data centers"},
        {"peer_ticker": "INR=X", "role": "input", "weight": 0.20, "label": "USD/INR FX", "relationship": "Export realization & onshore cost mix"},
        {"peer_ticker": "JPM", "role": "output", "weight": 0.40, "label": "JPMorgan", "relationship": "Global BFSI IT spend client proxy"},
        {"peer_ticker": "WMT", "role": "output", "weight": 0.30, "label": "Walmart", "relationship": "US Retail modernization client proxy"},
        {"peer_ticker": "HDFCBANK.NS", "role": "output", "weight": 0.30, "label": "HDFC Bank", "relationship": "Domestic banking core-IT demand"},
    ],
    "INFY.NS": [
        {"peer_ticker": "MSFT", "role": "input", "weight": 0.40, "label": "Microsoft", "relationship": "Azure & enterprise SaaS partner"},
        {"peer_ticker": "NVDA", "role": "input", "weight": 0.30, "label": "NVIDIA", "relationship": "Topaz AI platform compute input"},
        {"peer_ticker": "INR=X", "role": "input", "weight": 0.30, "label": "USD/INR FX", "relationship": "Export revenue FX pass-through"},
        {"peer_ticker": "JPM", "role": "output", "weight": 0.45, "label": "JPMorgan", "relationship": "Global BFSI tech budget customer"},
        {"peer_ticker": "WMT", "role": "output", "weight": 0.30, "label": "Walmart", "relationship": "US enterprise retail IT buyer"},
        {"peer_ticker": "ICICIBANK.NS", "role": "output", "weight": 0.25, "label": "ICICI Bank", "relationship": "Finacle domestic banking client"},
    ],
    "TATASTEEL.NS": [
        {"peer_ticker": "ONGC.NS", "role": "input", "weight": 0.35, "label": "ONGC", "relationship": "Energy & thermal/gas input"},
        {"peer_ticker": "NTPC.NS", "role": "input", "weight": 0.35, "label": "NTPC", "relationship": "Industrial power cost benchmark"},
        {"peer_ticker": "BZ=F", "role": "input", "weight": 0.30, "label": "Brent Crude", "relationship": "Bulk shipping & freight fuel cost"},
        {"peer_ticker": "MARUTI.NS", "role": "output", "weight": 0.35, "label": "Maruti Suzuki", "relationship": "Automotive sheet-steel buyer"},
        {"peer_ticker": "TMPV.NS", "role": "output", "weight": 0.30, "label": "Tata Motors PV", "relationship": "Group automotive steel customer"},
        {"peer_ticker": "LT.NS", "role": "output", "weight": 0.35, "label": "L&T", "relationship": "Structural & infra steel demand"},
    ],
    "ASIANPAINT.NS": [
        {"peer_ticker": "RELIANCE.NS", "role": "input", "weight": 0.50, "label": "Reliance Ind", "relationship": "Petrochemical monomer & solvent supplier"},
        {"peer_ticker": "BZ=F", "role": "input", "weight": 0.50, "label": "Brent Crude", "relationship": "TiO2 & crude-linked resin feedstock"},
        {"peer_ticker": "LT.NS", "role": "output", "weight": 0.40, "label": "L&T", "relationship": "Real estate & commercial construction demand"},
        {"peer_ticker": "MARUTI.NS", "role": "output", "weight": 0.30, "label": "Maruti Suzuki", "relationship": "Industrial & automotive coatings buyer"},
        {"peer_ticker": "HINDUNILVR.NS", "role": "output", "weight": 0.30, "label": "HUL", "relationship": "Urban/rural household consumption proxy"},
    ],
    "SUNPHARMA.NS": [
        {"peer_ticker": "RELIANCE.NS", "role": "input", "weight": 0.45, "label": "Reliance Ind", "relationship": "Bulk chemical & packaging feedstock"},
        {"peer_ticker": "INR=X", "role": "input", "weight": 0.55, "label": "USD/INR FX", "relationship": "US specialty & generic export realization"},
        {"peer_ticker": "WMT", "role": "output", "weight": 0.50, "label": "Walmart", "relationship": "US retail pharmacy & generics channel"},
        {"peer_ticker": "CIPLA.NS", "role": "output", "weight": 0.25, "label": "Cipla", "relationship": "Domestic formulation market demand"},
        {"peer_ticker": "DRREDDY.NS", "role": "output", "weight": 0.25, "label": "Dr. Reddy's", "relationship": "US/India specialty pharma benchmark"},
    ],
}


def seed_initial_data() -> None:
    """Populate database with benchmark NSE peer fundamentals and preset supply chains
    only if missing (never overwriting live Yahoo Finance or User CSV records)."""
    existing_map = {r["ticker"]: r for r in db.list_fundamentals()}
    for item in NSE_PEER_UNIVERSE:
        if item["ticker"] not in existing_map:
            db.upsert_fundamental(
                {
                    **item,
                    "employees_source": "Benchmark Estimate",
                    "age_source": "Benchmark Estimate",
                    "tax_source": "Benchmark Estimate",
                    "tax_history": [],
                }
            )

    for target, links in SUPPLY_CHAIN_PRESETS.items():
        current = db.get_supply_chain(target)
        existing_links = current["inputs"] + current["outputs"]
        if not existing_links:
            db.replace_supply_chain(
                target,
                [{**lnk, "source": "Preset", "weight_basis": "Curated Benchmark Weight"} for lnk in links],
            )
        elif all(x.get("source") == "Preset" for x in existing_links):
            existing_peers = {(x["role"], x["peer_ticker"]) for x in existing_links}
            preset_peers = {(x["role"], x["peer_ticker"]) for x in links}
            if existing_peers != preset_peers:
                db.replace_supply_chain(
                    target,
                    [{**lnk, "source": "Preset", "weight_basis": "Curated Benchmark Weight"} for lnk in links],
                )


def ensure_supply_chain(target_ticker: str) -> dict[str, list[dict[str, Any]]]:
    t = normalize_ticker(target_ticker)
    sc = db.get_supply_chain(t)
    if sc["inputs"] or sc["outputs"]:
        return sc
    # Generic sector-aware fallback if user enters any custom NSE stock
    default_links = [
        {"peer_ticker": "TATASTEEL.NS", "role": "input", "weight": 0.35, "label": "Tata Steel", "relationship": "Industrial material input proxy", "source": "Auto-Default"},
        {"peer_ticker": "BZ=F", "role": "input", "weight": 0.35, "label": "Brent Crude", "relationship": "Energy & freight cost proxy", "source": "Auto-Default"},
        {"peer_ticker": "LT.NS", "role": "input", "weight": 0.30, "label": "L&T", "relationship": "Industrial capex supplier proxy", "source": "Auto-Default"},
        {"peer_ticker": "HDFCBANK.NS", "role": "output", "weight": 0.50, "label": "HDFC Bank", "relationship": "Corporate/retail credit demand channel", "source": "Auto-Default"},
        {"peer_ticker": "HINDUNILVR.NS", "role": "output", "weight": 0.50, "label": "HUL", "relationship": "Domestic end-consumer demand proxy", "source": "Auto-Default"},
    ]
    db.replace_supply_chain(t, default_links)
    return db.get_supply_chain(t)
