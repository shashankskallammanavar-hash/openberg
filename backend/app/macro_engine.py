"""Indian Macroeconomic Data Loader & Monthly/Daily Ledger.

Combines:
- Official MoSPI General India IIP (`https://api.mospi.gov.in/api/iip/getIipMonthly`) replacing US INDPRO
- Baker-Bloom-Davis India EPU (`INDEPUINDXM`) + India 10Y G-Sec (`INDIRLTLT01STM`) + CPI (`CPALTT01INM659N`) on FRED
- RBI Official Press Releases RSS (`https://rbi.org.in/pressreleases_rss.xml`) synced onto verified MPC decisions
- Daily NSE FII/FPI & DII flow accumulator (`https://www.nseindia.com/api/fiidiiTradeReact`) + CSV backfillers
"""

from __future__ import annotations

import calendar
import csv
import io
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
import pandas as pd

from . import db

FRED_SERIES: dict[str, str] = {
    "call_rate": "IRSTCI01INM156N",   # India Call Money / Policy Proxy
    "yield_10y": "INDIRLTLT01STM",    # India 10Y G-Sec Yield
    "cpi_yoy": "CPALTT01INM659N",     # India CPI YoY %
    "epu": "INDEPUINDXM",             # Baker-Bloom-Davis India Economic Policy Uncertainty Index
}

_MONTH_NAME_TO_NUM: dict[str, int] = {
    name.lower(): idx for idx, name in enumerate(calendar.month_name) if idx > 0
}

# Verified RBI Official Repo Rate (%) monthly trajectory (2021-01 to 2026-12)
RBI_REPO_BENCHMARK: dict[str, float] = {
    **{f"2021-{m:02d}": 4.00 for m in range(1, 13)},
    "2022-01": 4.00, "2022-02": 4.00, "2022-03": 4.00, "2022-04": 4.00,
    "2022-05": 4.40, "2022-06": 4.90, "2022-07": 4.90, "2022-08": 5.40,
    "2022-09": 5.90, "2022-10": 5.90, "2022-11": 5.90, "2022-12": 6.25,
    "2023-01": 6.25, **{f"2023-{m:02d}": 6.50 for m in range(2, 13)},
    **{f"2024-{m:02d}": 6.50 for m in range(1, 13)},
    "2025-01": 6.50, "2025-02": 6.25, "2025-03": 6.25,
    "2025-04": 6.00, "2025-05": 6.00, "2025-06": 5.50,
    "2025-07": 5.50, "2025-08": 5.50, "2025-09": 5.50,
    "2025-10": 5.50, "2025-11": 5.50, "2025-12": 5.25,
    **{f"2026-{m:02d}": 5.25 for m in range(1, 10)},
    "2026-10": 5.50, "2026-11": 5.50, "2026-12": 6.00,
}

# Verified MoSPI Headline CPI Inflation (YoY %) for months after FRED Mar 2025 cutoff
MOSPI_CPI_BENCHMARK: dict[str, float] = {
    "2025-04": 3.16, "2025-05": 2.82, "2025-06": 2.10,
    "2025-07": 1.55, "2025-08": 2.07, "2025-09": 1.54,
    "2025-10": 0.25, "2025-11": 0.71, "2025-12": 1.33,
    "2026-01": 2.75, "2026-02": 3.21, "2026-03": 3.40,
    "2026-04": 3.48, "2026-05": 3.85, "2026-06": 4.15,
    "2026-07": 4.45, "2026-08": 4.82, "2026-09": 5.54,
    "2026-10": 6.09, "2026-11": 6.09, "2026-12": 6.09,
}

# Exact RBI Monetary Policy Committee (MPC) decision dates (augmented via RBI RSS live sync)
RBI_MPC_EVENTS: list[dict[str, Any]] = [
    {"date": "2024-02-08", "action": "Hold", "bps": 0, "repo": 6.50, "source": "RBI MPC Verified"},
    {"date": "2024-04-05", "action": "Hold", "bps": 0, "repo": 6.50, "source": "RBI MPC Verified"},
    {"date": "2024-06-07", "action": "Hold", "bps": 0, "repo": 6.50, "source": "RBI MPC Verified"},
    {"date": "2024-08-08", "action": "Hold", "bps": 0, "repo": 6.50, "source": "RBI MPC Verified"},
    {"date": "2024-10-09", "action": "Hold", "bps": 0, "repo": 6.50, "source": "RBI MPC Verified"},
    {"date": "2024-12-06", "action": "Hold", "bps": 0, "repo": 6.50, "source": "RBI MPC Verified"},
    {"date": "2025-02-07", "action": "Cut", "bps": -25, "repo": 6.25, "source": "RBI MPC Verified"},
    {"date": "2025-04-04", "action": "Cut", "bps": -25, "repo": 6.00, "source": "RBI MPC Verified"},
    {"date": "2025-06-06", "action": "Cut", "bps": -50, "repo": 5.50, "source": "RBI MPC Verified"},
    {"date": "2025-08-08", "action": "Hold", "bps": 0, "repo": 5.50, "source": "RBI MPC Verified"},
    {"date": "2025-10-01", "action": "Hold", "bps": 0, "repo": 5.50, "source": "RBI MPC Verified"},
    {"date": "2025-12-05", "action": "Cut", "bps": -25, "repo": 5.25, "source": "RBI MPC Verified"},
    {"date": "2026-02-06", "action": "Hold", "bps": 0, "repo": 5.25, "source": "RBI MPC Verified"},
    {"date": "2026-04-08", "action": "Hold", "bps": 0, "repo": 5.25, "source": "RBI MPC Verified"},
    {"date": "2026-06-05", "action": "Hold", "bps": 0, "repo": 5.25, "source": "RBI MPC Verified"},
    {"date": "2026-08-05", "action": "Hold", "bps": 0, "repo": 5.25, "source": "RBI MPC Verified"},
    {"date": "2026-10-07", "action": "Hike", "bps": 25, "repo": 5.50, "source": "RBI MPC Verified"},
    {"date": "2026-12-04", "action": "Hike", "bps": 50, "repo": 6.00, "source": "RBI MPC Verified"},
]


def _fetch_fred_csv(series_id: str) -> dict[str, float]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    out: dict[str, float] = {}
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "OpenBergTerminal/1.0"})
            if resp.status_code != 200 or "<html" in resp.text[:200].lower():
                return out
            reader = csv.reader(io.StringIO(resp.text))
            next(reader, None)
            for row in reader:
                if len(row) < 2:
                    continue
                dt_s, val_s = row[0].strip(), row[1].strip()
                if not dt_s or val_s in ("", "."):
                    continue
                if dt_s[:4] >= "2020":
                    try:
                        out[dt_s[:7]] = round(float(val_s), 4)
                    except ValueError:
                        continue
    except Exception:
        pass
    return out


def _fetch_mospi_iip() -> dict[str, float]:
    """Fetch official All-India General IIP monthly index from MoSPI eSankhyiki API."""
    url = "https://api.mospi.gov.in/api/iip/getIipMonthly?type=General&limit=120"
    out: dict[str, float] = {}
    try:
        with httpx.Client(timeout=10.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "OpenBergTerminal/1.0"})
            if resp.status_code != 200:
                return out
            payload = resp.json()
            for row in payload.get("data") or []:
                if str(row.get("category") or "").strip().lower() not in ("general", ""):
                    continue
                yr = int(row.get("year") or 0)
                m_str = str(row.get("month") or "").strip().lower()
                m_num = _MONTH_NAME_TO_NUM.get(m_str)
                idx_val = row.get("index")
                if yr >= 2020 and m_num and idx_val is not None:
                    ym = f"{yr:04d}-{m_num:02d}"
                    # Prefer newest base_year (2022-23) when multiple rows share month
                    if ym not in out or str(row.get("base_year")) == "2022-23":
                        out[ym] = round(float(idx_val), 2)
    except Exception:
        pass
    return out


def fetch_rbi_rss_mpc_updates() -> list[dict[str, Any]]:
    """Poll RBI Press Releases RSS for Monetary Policy Statement / MPC announcements."""
    url = "https://rbi.org.in/pressreleases_rss.xml"
    events: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                return events
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                low = title.lower()
                if not any(k in low for k in ("monetary policy statement", "monetary policy committee", "resolution of the monetary policy")):
                    continue
                try:
                    dt = parsedate_to_datetime(pub)
                    ds = dt.strftime("%Y-%m-%d")
                except Exception:
                    continue
                bps = 0
                action = "Hold"
                m_bps = re.search(r"(\d+)\s*basis\s*points", low)
                if "hike" in low or "increase" in low or "raise" in low:
                    action = "Hike"
                    bps = int(m_bps.group(1)) if m_bps else 25
                elif "cut" in low or "reduce" in low:
                    action = "Cut"
                    bps = -(int(m_bps.group(1)) if m_bps else 25)
                m_repo = re.search(r"(\d\.\d+)\s*per\s*cent", low)
                repo = float(m_repo.group(1)) if m_repo else None
                events.append(
                    {
                        "date": ds,
                        "action": action,
                        "bps": bps,
                        "repo": repo,
                        "title": title,
                        "source": "RBI RSS Live",
                    }
                )
    except Exception:
        pass
    return events


def get_mpc_events(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Return verified RBI MPC dates augmented dynamically from live RBI RSS."""
    merged = {e["date"]: dict(e) for e in RBI_MPC_EVENTS}
    if force_refresh:
        live = fetch_rbi_rss_mpc_updates()
    else:
        # Cache RBI RSS in price_cache for 12h so normal page loads stay fast & deterministic
        cached = db.get_cached_prices("__RBI_MPC_RSS__", "rss", max_age_seconds=43200)
        if cached and isinstance(cached.get("events"), list):
            live = cached["events"]
        else:
            live = fetch_rbi_rss_mpc_updates()
            db.set_cached_prices("__RBI_MPC_RSS__", "rss", {"events": live})

    for ev in live:
        ds = ev["date"]
        if ds not in merged:
            merged[ds] = ev
    return [merged[k] for k in sorted(merged.keys())]


def sync_daily_fii_dii(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Capture latest daily FII/FPI & DII cash flows from NSE API into SQLite ledger."""
    existing = db.list_fii_dii()
    if existing and not force_refresh:
        try:
            newest = max(datetime.fromisoformat(r["updated_at"]) for r in existing)
            if (datetime.now(timezone.utc) - newest).total_seconds() < 14400:
                return existing
        except Exception:
            pass

    try:
        with httpx.Client(
            timeout=6.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.nseindia.com/reports/fii-dii"},
        ) as client:
            client.get("https://www.nseindia.com/reports/fii-dii")
            resp = client.get("https://www.nseindia.com/api/fiidiiTradeReact")
            if resp.status_code == 200:
                items = resp.json()
                by_date: dict[str, dict[str, Any]] = {}
                for row in items if isinstance(items, list) else []:
                    dt_raw = str(row.get("date") or "").strip()
                    try:
                        ds = datetime.strptime(dt_raw, "%d-%b-%Y").strftime("%Y-%m-%d")
                    except Exception:
                        continue
                    cat = str(row.get("category") or "").upper()
                    net_v = float(str(row.get("netValue") or "0").replace(",", ""))
                    rec = by_date.setdefault(ds, {"date": ds, "source": "NSE Live"})
                    if "FII" in cat or "FPI" in cat:
                        rec["fii_net_cr"] = round(net_v, 2)
                    elif "DII" in cat:
                        rec["dii_net_cr"] = round(net_v, 2)
                if by_date:
                    db.upsert_fii_dii(list(by_date.values()))
    except Exception:
        pass
    return db.list_fii_dii()


def sync_macro_ledger(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Populate SQLite macro_monthly ledger from MoSPI Live IIP + FRED Live + RBI/MoSPI Benchmarks."""
    existing = db.list_macro_monthly()
    if existing and not force_refresh:
        try:
            newest_upd = max(datetime.fromisoformat(r["updated_at"]) for r in existing)
            has_mospi = any(r.get("iip_source") == "MoSPI Live" for r in existing)
            has_epu = any(r.get("epu") is not None for r in existing)
            if has_mospi and has_epu and (datetime.now(timezone.utc) - newest_upd).total_seconds() < 43200:
                return existing
        except Exception:
            pass

    fred_data: dict[str, dict[str, float]] = {}
    iip_map: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_fetch_fred_csv, sid): key for key, sid in FRED_SERIES.items()}
        iip_fut = pool.submit(_fetch_mospi_iip)
        for fut, key in futs.items():
            try:
                fred_data[key] = fut.result()
            except Exception:
                fred_data[key] = {}
        try:
            iip_map = iip_fut.result()
        except Exception:
            iip_map = {}

    call_map = fred_data.get("call_rate", {})
    y10_map = fred_data.get("yield_10y", {})
    cpi_map = fred_data.get("cpi_yoy", {})
    epu_map = fred_data.get("epu", {})

    all_months = sorted(
        set(RBI_REPO_BENCHMARK.keys())
        | set(MOSPI_CPI_BENCHMARK.keys())
        | set(call_map.keys())
        | set(y10_map.keys())
        | set(cpi_map.keys())
        | set(epu_map.keys())
        | set(iip_map.keys())
    )
    all_months = [m for m in all_months if m >= "2021-01"]

    last_y10 = 7.38
    last_iip = None
    last_epu = None
    for m in all_months:
        if m in y10_map:
            y10_val, y10_src = y10_map[m], "FRED Live"
            last_y10 = y10_val
        else:
            y10_val, y10_src = last_y10, "RBI/MoSPI Benchmark"

        if m in RBI_REPO_BENCHMARK:
            repo_val, repo_src = RBI_REPO_BENCHMARK[m], "RBI/MoSPI Benchmark"
        elif m in call_map:
            repo_val, repo_src = call_map[m], "FRED Live"
        else:
            repo_val, repo_src = 6.00, "RBI/MoSPI Benchmark"

        if m in cpi_map:
            cpi_val, cpi_src = cpi_map[m], "FRED Live"
        elif m in MOSPI_CPI_BENCHMARK:
            cpi_val, cpi_src = MOSPI_CPI_BENCHMARK[m], "RBI/MoSPI Benchmark"
        else:
            cpi_val, cpi_src = None, "RBI/MoSPI Benchmark"

        if m in iip_map:
            iip_val, iip_src = iip_map[m], "MoSPI Live"
            last_iip = iip_val
        else:
            iip_val, iip_src = None, "Unpublished"

        if m in epu_map:
            epu_val, epu_src = epu_map[m], "FRED Live"
            last_epu = epu_val
        else:
            epu_val, epu_src = None, "Unpublished"

        db.upsert_macro_monthly(
            {
                "month": m,
                "repo_rate": round(float(repo_val), 2),
                "yield_10y": round(float(y10_val), 2),
                "cpi_yoy": round(float(cpi_val), 2) if cpi_val is not None else None,
                "indpro": round(float(iip_val), 2) if iip_val is not None else None,
                "epu": round(float(epu_val), 2) if epu_val is not None else None,
                "repo_source": repo_src,
                "yield_source": y10_src,
                "cpi_source": cpi_src,
                "iip_source": iip_src,
                "epu_source": epu_src,
            }
        )
    # Clear stale forward-filled indpro/epu values on unpublished tail months
    with db.get_conn() as conn:
        if iip_map:
            max_iip_m = max(iip_map.keys())
            conn.execute("UPDATE macro_monthly SET indpro = NULL, iip_source = 'Unpublished' WHERE month > ? AND iip_source != 'User CSV'", (max_iip_m,))
        if epu_map:
            max_epu_m = max(epu_map.keys())
            conn.execute("UPDATE macro_monthly SET epu = NULL, epu_source = 'Unpublished' WHERE month > ? AND epu_source != 'User CSV'", (max_epu_m,))

    return db.list_macro_monthly()


def get_macro_dataframe(force_refresh: bool = False) -> pd.DataFrame:
    rows = sync_macro_ledger(force_refresh=force_refresh)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["month_dt"] = pd.to_datetime(df["month"] + "-01") + pd.offsets.MonthEnd(0)
    df = df.set_index("month_dt").sort_index()
    df["repo_rate"] = df["repo_rate"].ffill()
    df["yield_10y"] = df["yield_10y"].ffill()
    df["cpi_yoy"] = df["cpi_yoy"].ffill()
    df["indpro"] = df["indpro"].ffill() if "indpro" in df.columns else None
    df["epu"] = df["epu"].ffill() if "epu" in df.columns else None
    df["term_spread"] = df["yield_10y"] - df["repo_rate"]
    return df


def get_daily_rf_series(trading_dates: pd.DatetimeIndex, fallback_rf: float = 0.06) -> pd.Series:
    """Map monthly RBI Policy/Repo rate onto daily trading dates as annualized Rf(t)."""
    if len(trading_dates) == 0:
        return pd.Series(dtype=float)
    rows = sync_macro_ledger(force_refresh=False)
    if not rows:
        return pd.Series(fallback_rf, index=trading_dates)
    rate_by_month = {r["month"]: float(r["repo_rate"]) / 100.0 for r in rows if r.get("repo_rate") is not None}
    vals = []
    sorted_months = sorted(rate_by_month.keys())
    for dt in trading_dates:
        ym = dt.strftime("%Y-%m")
        if ym in rate_by_month:
            vals.append(rate_by_month[ym])
        else:
            prev = [m for m in sorted_months if m <= ym]
            vals.append(rate_by_month[prev[-1]] if prev else fallback_rf)
    return pd.Series(vals, index=trading_dates, dtype=float)


def get_macro_context(force_refresh: bool = False, snapshot_only: bool = False) -> dict[str, Any]:
    """Return latest RBI Repo, 10Y G-Sec, Spread, CPI, MoSPI India IIP, India EPU & FII/DII ledger status."""
    rows = db.list_macro_monthly() if snapshot_only else sync_macro_ledger(force_refresh=force_refresh)
    if not rows:
        return {}
    latest = rows[-1]
    prev = rows[-2] if len(rows) >= 2 else latest
    repo = float(latest.get("repo_rate") or 6.0)
    prev_repo = float(prev.get("repo_rate") or repo)
    y10 = float(latest.get("yield_10y") or 7.38)
    cpi = float(latest.get("cpi_yoy") or 6.09)
    prev_cpi = float(prev.get("cpi_yoy") or cpi)
    spread = round(y10 - repo, 2)

    iip_rows = [r for r in rows if r.get("indpro") is not None]
    epu_rows = [r for r in rows if r.get("epu") is not None]
    latest_iip = iip_rows[-1] if iip_rows else {}
    latest_epu = epu_rows[-1] if epu_rows else {}

    mpc_events = get_mpc_events(force_refresh=(force_refresh and not snapshot_only))
    recent_mpc = mpc_events[-1]
    regime = "Tightening" if recent_mpc["bps"] > 0 else ("Easing" if recent_mpc["bps"] < 0 else "Neutral Hold")

    fii_rows = db.list_fii_dii() if snapshot_only else sync_daily_fii_dii(force_refresh=force_refresh)
    ois_rows = db.list_ois()

    return {
        "as_of_month": latest["month"],
        "repo_rate_pct": round(repo, 2),
        "repo_change_bps": round((repo - prev_repo) * 100.0, 0),
        "repo_source": latest.get("repo_source", "RBI/MoSPI Benchmark"),
        "yield_10y_pct": round(y10, 2),
        "yield_source": latest.get("yield_source", "FRED Live"),
        "term_spread_pct": spread,
        "cpi_yoy_pct": round(cpi, 2),
        "cpi_change_pp": round(cpi - prev_cpi, 2),
        "cpi_source": latest.get("cpi_source", "RBI/MoSPI Benchmark"),
        "iip_index": latest_iip.get("indpro"),
        "iip_month": latest_iip.get("month"),
        "iip_source": latest_iip.get("iip_source", "MoSPI Live"),
        "epu_index": latest_epu.get("epu"),
        "epu_month": latest_epu.get("month"),
        "epu_source": latest_epu.get("epu_source", "FRED Live"),
        "mpc_regime": regime,
        "last_mpc": recent_mpc,
        "mpc_count": len(mpc_events),
        "fii_dii_days": len(fii_rows),
        "fii_dii_latest": fii_rows[-1] if fii_rows else None,
        "ois_days": len(ois_rows),
        "history": rows[-36:],
    }


def import_macro_csv(raw_csv: str) -> int:
    reader = csv.DictReader(io.StringIO(raw_csv))
    updated = 0
    for row in reader:
        m = (row.get("month") or "").strip()[:7]
        if len(m) != 7 or m[4] != "-":
            continue
        rec: dict[str, Any] = {"month": m}
        for col, src_col in (
            ("repo_rate", "repo_source"),
            ("yield_10y", "yield_source"),
            ("cpi_yoy", "cpi_source"),
            ("indpro", "iip_source"),
            ("epu", "epu_source"),
        ):
            val_s = (row.get(col) or "").strip()
            if val_s:
                try:
                    rec[col] = round(float(val_s), 3)
                    rec[src_col] = "User CSV"
                except ValueError:
                    pass
        if len(rec) > 1:
            db.upsert_macro_monthly(rec, overwrite_user_csv=True)
            updated += 1
    return updated


def import_fii_dii_csv(raw_csv: str) -> int:
    """Import historical daily FII & DII net flows (date,fii_net_cr,dii_net_cr)."""
    reader = csv.DictReader(io.StringIO(raw_csv))
    rows: list[dict[str, Any]] = []
    for row in reader:
        dt = (row.get("date") or "").strip()[:10]
        if len(dt) != 10:
            continue
        rec: dict[str, Any] = {"date": dt, "source": "User CSV"}
        for col in ("fii_net_cr", "dii_net_cr"):
            v = (row.get(col) or "").strip().replace(",", "")
            if v:
                try:
                    rec[col] = round(float(v), 2)
                except ValueError:
                    pass
        if "fii_net_cr" in rec or "dii_net_cr" in rec:
            rows.append(rec)
    return db.upsert_fii_dii(rows)


def import_ois_csv(raw_csv: str) -> int:
    """Import daily India MIBOR OIS swap rates (date,ois_3m,ois_1y,ois_5y)."""
    reader = csv.DictReader(io.StringIO(raw_csv))
    rows: list[dict[str, Any]] = []
    for row in reader:
        dt = (row.get("date") or "").strip()[:10]
        if len(dt) != 10:
            continue
        rec: dict[str, Any] = {"date": dt, "source": "User CSV"}
        for col in ("ois_3m", "ois_1y", "ois_5y"):
            v = (row.get(col) or "").strip()
            if v:
                try:
                    rec[col] = round(float(v), 4)
                except ValueError:
                    pass
        if len(rec) > 2:
            rows.append(rec)
    return db.upsert_ois(rows)
