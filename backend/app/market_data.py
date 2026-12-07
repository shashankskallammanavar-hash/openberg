"""Live Yahoo Finance OHLCV, macro factor, and corporate fundamental loader
with parallel fetching and SQLite WAL caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

from . import db

DEFAULT_BENCHMARK = "^NSEI"
DEFAULT_INDIA_RF_ANNUAL = 0.067  # ~6.7% India 91D/364D T-Bill annualized proxy

# Yield-level symbols quoted in % points; daily delta must be in basis points (diff * 100), not pct_change!
YIELD_LEVEL_TICKERS: set[str] = {"^TNX", "^IRX", "DGS2"}

MACRO_TICKERS: dict[str, str] = {
    "market": "^NSEI",
    "vix": "^INDIAVIX",
    "usvix": "^VIX",
    "usdinr": "INR=X",
    "dxy": "DX-Y.NYB",
    "brent": "BZ=F",
    "bank": "^NSEBANK",
    "us10y": "^TNX",
    "us2y": "DGS2",
    "gold": "GC=F",
    "copper": "HG=F",
    "midcap": "^NSEMDCP50",
}


def is_nse_native(ticker: str) -> bool:
    """Return True for Indian NSE/BSE equities and indices closing at 15:30 IST."""
    sym = ticker.strip().upper()
    return sym.endswith(".NS") or sym.endswith(".BO") or sym in {
        "^NSEI",
        "^NSEBANK",
        "^CNXIT",
        "^INDIAVIX",
        "^BSESN",
        "^NSEMDCP50",
        "^CRSLDX",
    }


def fetch_ohlcv(
    ticker: str,
    period: str = "3y",
    force_refresh: bool = False,
    max_age_seconds: int = 3600,
    snapshot_only: bool = False,
) -> pd.DataFrame:
    """Fetch daily OHLCV for a ticker, returning a DataFrame indexed by YYYY-MM-DD."""
    sym = ticker.strip().upper()
    effective_age = 86400 * 365 if snapshot_only else max_age_seconds
    if not force_refresh:
        cached = db.get_cached_prices(sym, period, max_age_seconds=effective_age)
        if cached and cached.get("rows"):
            df = pd.DataFrame(cached["rows"])
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
            return df
    if snapshot_only:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    # Daily FRED series support (e.g., DGS2 US 2-Year Treasury Yield)
    if sym == "DGS2":
        try:
            url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2"
            with httpx.Client(timeout=8.0, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "OpenBergTerminal/1.0"})
            if r.status_code == 200 and "<html" not in r.text[:200].lower():
                rows_f = []
                reader = csv.reader(io.StringIO(r.text))
                next(reader, None)
                cutoff = (pd.Timestamp.utcnow() - pd.Timedelta(days=365 * 6)).strftime("%Y-%m-%d")
                for row in reader:
                    if len(row) < 2 or not row[0] or row[1].strip() in ("", ".") or row[0] < cutoff:
                        continue
                    v = round(float(row[1]), 4)
                    rows_f.append({"date": row[0].strip(), "open": v, "high": v, "low": v, "close": v, "volume": 0})
                if rows_f:
                    db.set_cached_prices(sym, period, {"rows": rows_f})
                    df_f = pd.DataFrame(rows_f)
                    df_f["date"] = pd.to_datetime(df_f["date"])
                    return df_f.set_index("date").sort_index()
        except Exception:
            pass
        stale = db.get_cached_prices(sym, period, max_age_seconds=86400 * 30)
        if stale and stale.get("rows"):
            df_f = pd.DataFrame(stale["rows"])
            df_f["date"] = pd.to_datetime(df_f["date"])
            return df_f.set_index("date").sort_index()
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    try:
        t = yf.Ticker(sym)
        hist = t.history(period=period, interval="1d", auto_adjust=True)
    except Exception:
        hist = pd.DataFrame()

    if hist is None or hist.empty:
        # Fall back to stale cache if live request failed
        stale = db.get_cached_prices(sym, period, max_age_seconds=86400 * 30)
        if stale and stale.get("rows"):
            df = pd.DataFrame(stale["rows"])
            df["date"] = pd.to_datetime(df["date"])
            return df.set_index("date").sort_index()
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    hist = hist.copy()
    if getattr(hist.index, "tz", None) is not None:
        hist.index = hist.index.tz_localize(None)
    hist.index = pd.to_datetime(hist.index.strftime("%Y-%m-%d"))
    hist = hist[~hist.index.duplicated(keep="last")].sort_index()

    rows = []
    for dt, r in hist.iterrows():
        c = r.get("Close")
        if pd.isna(c) or float(c) <= 0:
            continue
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": round(float(r.get("Open", c) if not pd.isna(r.get("Open", c)) else c), 4),
                "high": round(float(r.get("High", c) if not pd.isna(r.get("High", c)) else c), 4),
                "low": round(float(r.get("Low", c) if not pd.isna(r.get("Low", c)) else c), 4),
                "close": round(float(c), 4),
                "volume": int(r.get("Volume", 0) if not pd.isna(r.get("Volume", 0)) else 0),
            }
        )

    if rows:
        db.set_cached_prices(sym, period, {"rows": rows})

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def fetch_many_ohlcv(
    tickers: list[str],
    period: str = "3y",
    force_refresh: bool = False,
    snapshot_only: bool = False,
) -> dict[str, pd.DataFrame]:
    unique = list(dict.fromkeys([t.strip().upper() for t in tickers if t and t.strip()]))
    results: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(unique)))) as pool:
        futs = {
            pool.submit(fetch_ohlcv, sym, period, force_refresh, 3600, snapshot_only): sym
            for sym in unique
        }
        for fut in as_completed(futs):
            sym = futs[fut]
            try:
                results[sym] = fut.result()
            except Exception:
                results[sym] = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return results


def build_return_matrix(
    frames: dict[str, pd.DataFrame],
    use_log: bool = False,
    nse_calendar_only: bool = True,
    lag_foreign: bool = True,
) -> pd.DataFrame:
    """Build daily returns matrix strictly on the NSE trading calendar.

    - Computes returns on each ticker's own native trading calendar (never forward-filling
      across NSE holidays, avoiding synthetic 0% return rows).
    - When `lag_foreign=True`, non-NSE/cross-border series (US stocks, Brent, Gold,
      Copper, ALI=F, US 10Y, INR=X) are mapped using their most recent close strictly
      prior to NSE trading date `t` (`f_dt < t`) so post-15:30 IST moves never leak into day `t`.
    """
    native_rets: dict[str, pd.Series] = {}
    for sym, df in frames.items():
        if df is None or df.empty or "close" not in df.columns:
            continue
        s = df["close"].sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if sym.upper() in YIELD_LEVEL_TICKERS:
            # Yield series are quoted in % points (e.g. 5.02%); track daily move in basis points (diff * 100)
            r = (s - s.shift(1)) * 100.0
        else:
            r = np.log(s / s.shift(1)) if use_log else s.pct_change()
        native_rets[sym] = r.dropna()

    if not native_rets:
        return pd.DataFrame()

    if not nse_calendar_only:
        closes = {
            sym: df["close"].sort_index()
            for sym, df in frames.items()
            if df is not None and not df.empty and "close" in df.columns
        }
        price_df = pd.DataFrame(closes).sort_index().ffill(limit=3)
        ret_df = np.log(price_df / price_df.shift(1)) if use_log else price_df.pct_change()
        return ret_df.dropna(how="all")

    nse_cal = None
    if "^NSEI" in frames and frames["^NSEI"] is not None and not frames["^NSEI"].empty:
        nse_cal = frames["^NSEI"].index.sort_values().unique()
    else:
        for sym, df in frames.items():
            if is_nse_native(sym) and df is not None and not df.empty:
                nse_cal = df.index.sort_values().unique()
                break
    if nse_cal is None or len(nse_cal) == 0:
        return pd.DataFrame()

    aligned: dict[str, pd.Series] = {}
    for sym, r_nat in native_rets.items():
        if is_nse_native(sym) or not lag_foreign:
            aligned[sym] = r_nat.reindex(nse_cal)
        else:
            mapped = pd.Series(np.nan, index=nse_cal, dtype=float)
            f_dates = r_nat.index.sort_values()
            for dt in nse_cal:
                pos = int(f_dates.searchsorted(dt, side="left")) - 1
                if pos >= 0:
                    f_dt = f_dates[pos]
                    if (dt - f_dt).days <= 5:
                        mapped.loc[dt] = float(r_nat.loc[f_dt])
            aligned[sym] = mapped

    return pd.DataFrame(aligned, index=nse_cal).dropna(how="all")


def compute_amihud_and_vol(target_ohlcv: pd.DataFrame, nse_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute strictly lagged (t-1) Amihud illiquidity & trailing 20D volatility."""
    out = pd.DataFrame(index=nse_dates)
    if target_ohlcv is None or target_ohlcv.empty or "close" not in target_ohlcv.columns:
        out["amihud_lag1"] = 0.0
        out["amihud_5d_avg"] = 0.0
        out["realized_vol_20d_lag1"] = 0.0
        return out

    df = target_ohlcv.sort_index().reindex(nse_dates)
    ret = df["close"].pct_change().abs()
    vol = df["volume"].replace(0, np.nan) if "volume" in df.columns else pd.Series(np.nan, index=nse_dates)
    turnover_cr = (df["close"] * vol) / 1e7  # INR Crores
    amihud_raw = (ret / turnover_cr.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    amihud_log = np.log1p(amihud_raw.fillna(0.0) * 1e4)

    signed_ret = df["close"].pct_change()
    rvol_20d = signed_ret.rolling(20, min_periods=10).std() * np.sqrt(252.0) * 100.0

    # Lag strictly by 1 NSE trading day so values at row t are known prior to day t open
    out["amihud_lag1"] = amihud_log.shift(1).fillna(0.0)
    out["amihud_5d_avg"] = amihud_log.rolling(5, min_periods=1).mean().shift(1).fillna(0.0)
    out["realized_vol_20d_lag1"] = rvol_20d.shift(1).bfill().fillna(20.0)
    return out


def _extract_stmt_value(df: pd.DataFrame, col: Any, candidates: tuple[str, ...]) -> float | None:
    if df is None or df.empty:
        return None
    idx_map = {str(i).strip().lower(): i for i in df.index}
    for name in candidates:
        key = name.lower()
        if key in idx_map:
            val = df.loc[idx_map[key], col]
            if pd.notna(val):
                return float(val)
    return None


def enrich_fundamental_from_yfinance(ticker: str) -> dict[str, Any]:
    """Fetch latest live headcount, market cap, P/E, and tax history from Yahoo Finance."""
    sym = ticker.strip().upper()
    record: dict[str, Any] = {"ticker": sym}
    try:
        t = yf.Ticker(sym)
        info = {}
        try:
            info = t.info or {}
        except Exception:
            info = {}

        name = info.get("longName") or info.get("shortName")
        if name:
            record["company_name"] = str(name)
        sector = info.get("sector")
        if sector:
            record["sector"] = str(sector)

        currency = info.get("currency", "INR")
        divisor = 1e7 if currency == "INR" else 1e6  # Crores for INR
        mkt_cap = info.get("marketCap")
        if mkt_cap and isinstance(mkt_cap, (int, float)) and mkt_cap > 0:
            record["market_cap_cr"] = round(float(mkt_cap) / divisor, 2)

        pe = info.get("trailingPE")
        if pe and isinstance(pe, (int, float)) and np.isfinite(pe):
            record["pe_ratio"] = round(float(pe), 2)

        emp = info.get("fullTimeEmployees")
        if emp and isinstance(emp, (int, float)) and int(emp) > 0:
            record["employees"] = int(emp)
            record["employees_source"] = "Live Filing"

        # Parse annual & quarterly financials for tax paid / effective tax rate
        tax_history: list[dict[str, Any]] = []
        for stmt_attr, freq in (("income_stmt", "Annual"), ("quarterly_income_stmt", "Quarterly")):
            try:
                stmt = getattr(t, stmt_attr, None)
            except Exception:
                stmt = None
            if stmt is None or stmt.empty:
                continue
            for col in list(stmt.columns)[:6]:
                tax_val = _extract_stmt_value(stmt, col, ("Tax Provision", "Income Tax Expense"))
                pretax_val = _extract_stmt_value(stmt, col, ("Pretax Income", "Income Before Tax"))
                rev_val = _extract_stmt_value(stmt, col, ("Total Revenue", "Operating Revenue"))
                if tax_val is not None or pretax_val is not None:
                    etr = None
                    if tax_val is not None and pretax_val is not None and pretax_val > 0:
                        etr = round(max(0.0, min(0.85, tax_val / pretax_val)), 4)
                    period_str = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)[:10]
                    tax_history.append(
                        {
                            "period": period_str,
                            "frequency": freq,
                            "tax_paid_cr": round(tax_val / divisor, 2) if tax_val is not None else None,
                            "pretax_income_cr": round(pretax_val / divisor, 2) if pretax_val is not None else None,
                            "revenue_cr": round(rev_val / divisor, 2) if rev_val is not None else None,
                            "effective_tax_rate": etr,
                        }
                    )

        # Pick most recent annual (or quarterly if annual missing) with valid ETR
        annual_valid = [h for h in tax_history if h["frequency"] == "Annual" and h["effective_tax_rate"] is not None]
        any_valid = annual_valid or [h for h in tax_history if h["effective_tax_rate"] is not None]
        if any_valid:
            latest = sorted(any_valid, key=lambda x: x["period"], reverse=True)[0]
            record["tax_paid_cr"] = latest["tax_paid_cr"]
            record["pretax_income_cr"] = latest["pretax_income_cr"]
            record["revenue_cr"] = latest["revenue_cr"]
            record["effective_tax_rate"] = latest["effective_tax_rate"]
            record["tax_source"] = "Live Filing"
        if tax_history:
            tax_history.sort(key=lambda x: x["period"], reverse=True)
            record["tax_history"] = tax_history

        db.upsert_fundamental(record)
    except Exception:
        pass
    return db.get_fundamental(sym) or record


def fetch_financial_ratios(
    ticker: str,
    force_refresh: bool = False,
    snapshot_only: bool = False,
) -> dict[str, Any]:
    """Fetch raw liquidity, capital, profitability, valuation & earnings momentum ratios."""
    sym = ticker.strip().upper()
    if not force_refresh:
        max_age = 86400 * 365 if snapshot_only else 21600
        cached = db.get_cached_prices(sym, "ratios", max_age_seconds=max_age)
        if cached:
            return cached
    if snapshot_only:
        return {}

    raw: dict[str, Any] = {}
    try:
        t = yf.Ticker(sym)
        info = {}
        try:
            info = t.info or {}
        except Exception:
            info = {}

        currency = info.get("currency", "INR")
        divisor = 1e7 if currency == "INR" else 1e6

        def _num(val: Any) -> float | None:
            if val is not None and isinstance(val, (int, float)) and np.isfinite(val):
                return float(val)
            return None

        raw["current_ratio"] = _num(info.get("currentRatio"))
        raw["quick_ratio"] = _num(info.get("quickRatio"))
        raw["debt_to_equity_pct"] = _num(info.get("debtToEquity"))
        roe = _num(info.get("returnOnEquity"))
        raw["roe_pct"] = round(roe * 100.0, 2) if roe is not None else None
        opm = _num(info.get("operatingMargins"))
        raw["operating_margin_pct"] = round(opm * 100.0, 2) if opm is not None else None
        fcf = _num(info.get("freeCashflow"))
        raw["free_cashflow_cr"] = round(fcf / divisor, 2) if fcf is not None else None
        raw["trailing_pe"] = _num(info.get("trailingPE"))
        raw["forward_pe"] = _num(info.get("forwardPE"))
        raw["price_to_book"] = _num(info.get("priceToBook"))
        raw["ev_ebitda"] = _num(info.get("enterpriseToEbitda"))

        # Balance sheet & income statement extractions (Working Capital, Invested Capital, Net Debt, ROCE, Interest Cov)
        try:
            bs = t.balance_sheet
        except Exception:
            bs = None
        try:
            inc = t.income_stmt
        except Exception:
            inc = None

        if bs is not None and not bs.empty:
            col0 = bs.columns[0]
            wc = _extract_stmt_value(bs, col0, ("Working Capital",))
            ic = _extract_stmt_value(bs, col0, ("Invested Capital",))
            nd = _extract_stmt_value(bs, col0, ("Net Debt",))
            ca = _extract_stmt_value(bs, col0, ("Current Assets",))
            cl = _extract_stmt_value(bs, col0, ("Current Liabilities",))
            if raw["current_ratio"] is None and ca is not None and cl is not None and cl > 0:
                raw["current_ratio"] = round(ca / cl, 3)
            if wc is not None:
                raw["working_capital_cr"] = round(wc / divisor, 2)
            if ic is not None:
                raw["invested_capital_cr"] = round(ic / divisor, 2)
            if nd is not None:
                raw["net_debt_cr"] = round(nd / divisor, 2)
            elif info.get("totalDebt") is not None and info.get("totalCash") is not None:
                raw["net_debt_cr"] = round((float(info["totalDebt"]) - float(info["totalCash"])) / divisor, 2)

        if inc is not None and not inc.empty:
            col0 = inc.columns[0]
            ebit = _extract_stmt_value(inc, col0, ("EBIT", "Operating Income"))
            int_exp = _extract_stmt_value(inc, col0, ("Interest Expense",))
            if ebit is not None and int_exp is not None and abs(int_exp) > 0:
                raw["interest_coverage"] = round(ebit / abs(int_exp), 2)
            if ebit is not None and raw.get("invested_capital_cr") and raw["invested_capital_cr"] > 0:
                raw["roce_pct"] = round((ebit / (raw["invested_capital_cr"] * divisor)) * 100.0, 2)

        # Latest quarterly net income YoY growth if >= 5 quarters available
        try:
            q_inc = t.quarterly_income_stmt
            if q_inc is not None and not q_inc.empty and len(q_inc.columns) >= 5:
                ni_now = _extract_stmt_value(q_inc, q_inc.columns[0], ("Net Income Common Stockholders", "Net Income"))
                ni_prev = _extract_stmt_value(q_inc, q_inc.columns[4], ("Net Income Common Stockholders", "Net Income"))
                if ni_now is not None and ni_prev is not None and abs(ni_prev) > 0:
                    raw["earnings_yoy_pct"] = round(((ni_now - ni_prev) / abs(ni_prev)) * 100.0, 2)
        except Exception:
            pass

        if raw:
            db.set_cached_prices(sym, "ratios", raw)
    except Exception:
        pass
    return raw


def get_macro_tape(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Return latest quote & daily change for NIFTY 50, INDIA VIX, USD/INR, Brent, Gold, Copper, US 10Y."""
    labels = {
        "^NSEI": "NIFTY 50",
        "^INDIAVIX": "INDIA VIX",
        "INR=X": "USD / INR",
        "BZ=F": "BRENT",
        "GC=F": "GOLD",
        "HG=F": "COPPER",
        "^TNX": "US 10Y %",
    }
    frames = fetch_many_ohlcv(list(labels.keys()), period="1mo", force_refresh=force_refresh)
    tape = []
    for sym, label in labels.items():
        df = frames.get(sym)
        if df is None or len(df) < 2:
            tape.append({"ticker": sym, "label": label, "price": None, "change_pct": None})
            continue
        last_c = float(df["close"].iloc[-1])
        prev_c = float(df["close"].iloc[-2])
        chg = ((last_c / prev_c) - 1.0) * 100.0 if prev_c else 0.0
        tape.append(
            {
                "ticker": sym,
                "label": label,
                "price": round(last_c, 2),
                "change_pct": round(chg, 2),
            }
        )
    return tape
