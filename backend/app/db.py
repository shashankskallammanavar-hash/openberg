"""SQLite persistence layer (WAL mode) for market caches, supply chains,
firm fundamentals (headcount, age, taxes with provenance), news events,
and workspace layouts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "openterminal.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS price_cache (
                ticker TEXT NOT NULL,
                period TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (ticker, period)
            );

            CREATE TABLE IF NOT EXISTS supply_chains (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_ticker TEXT NOT NULL,
                peer_ticker TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('input', 'output')),
                weight REAL NOT NULL DEFAULT 0.25,
                label TEXT NOT NULL DEFAULT '',
                relationship TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'Preset',
                UNIQUE (target_ticker, peer_ticker, role)
            );

            CREATE TABLE IF NOT EXISTS firm_fundamentals (
                ticker TEXT PRIMARY KEY,
                company_name TEXT NOT NULL,
                sector TEXT NOT NULL DEFAULT '',
                market_cap_cr REAL,
                pe_ratio REAL,
                employees INTEGER,
                employees_source TEXT NOT NULL DEFAULT 'Benchmark Estimate',
                median_age REAL,
                age_source TEXT NOT NULL DEFAULT 'Benchmark Estimate',
                effective_tax_rate REAL,
                tax_paid_cr REAL,
                pretax_income_cr REAL,
                revenue_cr REAL,
                tax_source TEXT NOT NULL DEFAULT 'Benchmark Estimate',
                tax_history_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS news_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                published_at TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'RSS',
                sentiment_label TEXT NOT NULL DEFAULT 'Neutral',
                sentiment_score REAL NOT NULL DEFAULT 0.0,
                event_type TEXT NOT NULL DEFAULT 'General',
                manual_override INTEGER NOT NULL DEFAULT 0,
                UNIQUE (ticker, published_at, title)
            );

            CREATE TABLE IF NOT EXISTS saved_layouts (
                name TEXT PRIMARY KEY,
                layout_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS macro_monthly (
                month TEXT PRIMARY KEY,
                repo_rate REAL,
                yield_10y REAL,
                cpi_yoy REAL,
                indpro REAL,
                epu REAL,
                repo_source TEXT NOT NULL DEFAULT 'RBI/MoSPI Benchmark',
                yield_source TEXT NOT NULL DEFAULT 'FRED Live',
                cpi_source TEXT NOT NULL DEFAULT 'FRED Live',
                iip_source TEXT NOT NULL DEFAULT 'MoSPI Live',
                epu_source TEXT NOT NULL DEFAULT 'FRED Live',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fii_dii_daily (
                date TEXT PRIMARY KEY,
                fii_net_cr REAL,
                dii_net_cr REAL,
                source TEXT NOT NULL DEFAULT 'NSE Live',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ois_daily (
                date TEXT PRIMARY KEY,
                ois_3m REAL,
                ois_1y REAL,
                ois_5y REAL,
                source TEXT NOT NULL DEFAULT 'User CSV',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_trials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                snapshot_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                max_abs_t REAL,
                cw_t REAL,
                oos_r2_zero REAL,
                n_features INTEGER,
                created_at TEXT NOT NULL
            );
            """
        )
        # Safe additive schema migrations for existing SQLite databases
        sc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(supply_chains)").fetchall()}
        if "weight_basis" not in sc_cols:
            conn.execute("ALTER TABLE supply_chains ADD COLUMN weight_basis TEXT NOT NULL DEFAULT 'Curated Benchmark Weight'")
        mm_cols = {r["name"] for r in conn.execute("PRAGMA table_info(macro_monthly)").fetchall()}
        if "epu" not in mm_cols:
            conn.execute("ALTER TABLE macro_monthly ADD COLUMN epu REAL")
        if "iip_source" not in mm_cols:
            conn.execute("ALTER TABLE macro_monthly ADD COLUMN iip_source TEXT NOT NULL DEFAULT 'MoSPI Live'")
        if "epu_source" not in mm_cols:
            conn.execute("ALTER TABLE macro_monthly ADD COLUMN epu_source TEXT NOT NULL DEFAULT 'FRED Live'")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_cached_prices(ticker: str, period: str, max_age_seconds: int = 3600) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT fetched_at, payload_json FROM price_cache WHERE ticker = ? AND period = ?",
            (ticker.upper(), period),
        ).fetchone()
        if not row:
            return None
        fetched = datetime.fromisoformat(row["fetched_at"])
        if (datetime.now(timezone.utc) - fetched).total_seconds() > max_age_seconds:
            return None
        return json.loads(row["payload_json"])


def set_cached_prices(ticker: str, period: str, payload: dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO price_cache (ticker, period, fetched_at, payload_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(ticker, period) DO UPDATE SET
                fetched_at = excluded.fetched_at,
                payload_json = excluded.payload_json
            """,
            (ticker.upper(), period, utc_now_iso(), json.dumps(payload)),
        )


def upsert_fundamental(record: dict[str, Any], overwrite_user_csv: bool = False) -> None:
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT employees_source, age_source, tax_source FROM firm_fundamentals WHERE ticker = ?",
            (record["ticker"].upper(),),
        ).fetchone()

        if existing and not overwrite_user_csv:
            # Preserve User CSV entries if live refresh runs
            if existing["employees_source"] == "User CSV" and record.get("employees_source") != "User CSV":
                record.pop("employees", None)
                record.pop("employees_source", None)
            if existing["age_source"] == "User CSV" and record.get("age_source") != "User CSV":
                record.pop("median_age", None)
                record.pop("age_source", None)
            if existing["tax_source"] == "User CSV" and record.get("tax_source") != "User CSV":
                record.pop("effective_tax_rate", None)
                record.pop("tax_paid_cr", None)
                record.pop("pretax_income_cr", None)
                record.pop("tax_source", None)

        ticker = record["ticker"].upper()
        if not existing:
            conn.execute(
                """
                INSERT INTO firm_fundamentals (
                    ticker, company_name, sector, market_cap_cr, pe_ratio,
                    employees, employees_source, median_age, age_source,
                    effective_tax_rate, tax_paid_cr, pretax_income_cr, revenue_cr,
                    tax_source, tax_history_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker,
                    record.get("company_name", ticker),
                    record.get("sector", ""),
                    record.get("market_cap_cr"),
                    record.get("pe_ratio"),
                    record.get("employees"),
                    record.get("employees_source", "Benchmark Estimate"),
                    record.get("median_age"),
                    record.get("age_source", "Benchmark Estimate"),
                    record.get("effective_tax_rate"),
                    record.get("tax_paid_cr"),
                    record.get("pretax_income_cr"),
                    record.get("revenue_cr"),
                    record.get("tax_source", "Benchmark Estimate"),
                    json.dumps(record.get("tax_history", [])),
                    utc_now_iso(),
                ),
            )
        else:
            allowed_cols = [
                "company_name", "sector", "market_cap_cr", "pe_ratio",
                "employees", "employees_source", "median_age", "age_source",
                "effective_tax_rate", "tax_paid_cr", "pretax_income_cr", "revenue_cr",
                "tax_source",
            ]
            updates = []
            vals: list[Any] = []
            for col in allowed_cols:
                if col in record and record[col] is not None:
                    updates.append(f"{col} = ?")
                    vals.append(record[col])
            if "tax_history" in record and record["tax_history"] is not None:
                updates.append("tax_history_json = ?")
                vals.append(json.dumps(record["tax_history"]))
            if updates:
                updates.append("updated_at = ?")
                vals.append(utc_now_iso())
                vals.append(ticker)
                conn.execute(
                    f"UPDATE firm_fundamentals SET {', '.join(updates)} WHERE ticker = ?",
                    vals,
                )


def list_fundamentals() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM firm_fundamentals ORDER BY market_cap_cr DESC NULLS LAST, ticker ASC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tax_history"] = json.loads(d.pop("tax_history_json", "[]"))
            out.append(d)
        return out


def get_fundamental(ticker: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM firm_fundamentals WHERE ticker = ?", (ticker.upper(),)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["tax_history"] = json.loads(d.pop("tax_history_json", "[]"))
        return d


def get_supply_chain(target_ticker: str) -> dict[str, list[dict[str, Any]]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM supply_chains WHERE target_ticker = ? ORDER BY role ASC, weight DESC",
            (target_ticker.upper(),),
        ).fetchall()
        inputs = [dict(r) for r in rows if r["role"] == "input"]
        outputs = [dict(r) for r in rows if r["role"] == "output"]
        return {"inputs": inputs, "outputs": outputs}


def replace_supply_chain(target_ticker: str, links: list[dict[str, Any]]) -> None:
    t = target_ticker.upper()
    with get_conn() as conn:
        conn.execute("DELETE FROM supply_chains WHERE target_ticker = ?", (t,))
        for link in links:
            conn.execute(
                """
                INSERT INTO supply_chains (target_ticker, peer_ticker, role, weight, label, relationship, source, weight_basis)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(target_ticker, peer_ticker, role) DO UPDATE SET
                    weight = excluded.weight,
                    label = excluded.label,
                    relationship = excluded.relationship,
                    source = excluded.source,
                    weight_basis = excluded.weight_basis
                """,
                (
                    t,
                    link["peer_ticker"].upper(),
                    link["role"],
                    float(link.get("weight", 0.25)),
                    link.get("label", link["peer_ticker"].upper()),
                    link.get("relationship", ""),
                    link.get("source", "User"),
                    link.get("weight_basis", "Curated Benchmark Weight"),
                ),
            )


def upsert_news_events(events: list[dict[str, Any]]) -> None:
    with get_conn() as conn:
        for ev in events:
            conn.execute(
                """
                INSERT INTO news_events (
                    ticker, published_at, title, url, source,
                    sentiment_label, sentiment_score, event_type, manual_override
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, published_at, title) DO UPDATE SET
                    url = CASE WHEN excluded.url != '' THEN excluded.url ELSE news_events.url END,
                    sentiment_label = CASE WHEN news_events.manual_override = 1 THEN news_events.sentiment_label ELSE excluded.sentiment_label END,
                    sentiment_score = CASE WHEN news_events.manual_override = 1 THEN news_events.sentiment_score ELSE excluded.sentiment_score END,
                    event_type = CASE WHEN news_events.manual_override = 1 THEN news_events.event_type ELSE excluded.event_type END
                """,
                (
                    ev["ticker"].upper(),
                    ev["published_at"],
                    ev["title"],
                    ev.get("url", ""),
                    ev.get("source", "RSS"),
                    ev.get("sentiment_label", "Neutral"),
                    float(ev.get("sentiment_score", 0.0)),
                    ev.get("event_type", "General"),
                    int(ev.get("manual_override", 0)),
                ),
            )


def clear_auto_news_events(ticker: str) -> None:
    """Remove auto-fetched news events on explicit refresh while preserving manual overrides."""
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM news_events WHERE ticker = ? AND manual_override = 0",
            (ticker.upper(),),
        )


def list_news_events(ticker: str, limit: int = 200) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM news_events
            WHERE ticker = ?
            ORDER BY published_at DESC
            LIMIT ?
            """,
            (ticker.upper(), limit),
        ).fetchall()
        return [dict(r) for r in rows]


def update_news_override(
    event_id: int, sentiment_label: str, sentiment_score: float, event_type: str
) -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            """
            UPDATE news_events
            SET sentiment_label = ?, sentiment_score = ?, event_type = ?, manual_override = 1
            WHERE id = ?
            """,
            (sentiment_label, sentiment_score, event_type, event_id),
        )
        return cur.rowcount > 0


def list_macro_monthly() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM macro_monthly ORDER BY month ASC").fetchall()
        return [dict(r) for r in rows]


def upsert_macro_monthly(record: dict[str, Any], overwrite_user_csv: bool = False) -> None:
    m = str(record["month"])[:7]
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT repo_source, yield_source, cpi_source FROM macro_monthly WHERE month = ?",
            (m,),
        ).fetchone()

        rec = dict(record)
        if existing and not overwrite_user_csv:
            if existing["repo_source"] == "User CSV" and rec.get("repo_source") != "User CSV":
                rec.pop("repo_rate", None)
                rec.pop("repo_source", None)
            if existing["yield_source"] == "User CSV" and rec.get("yield_source") != "User CSV":
                rec.pop("yield_10y", None)
                rec.pop("yield_source", None)
            if existing["cpi_source"] == "User CSV" and rec.get("cpi_source") != "User CSV":
                rec.pop("cpi_yoy", None)
                rec.pop("cpi_source", None)

        if not existing:
            conn.execute(
                """
                INSERT INTO macro_monthly (
                    month, repo_rate, yield_10y, cpi_yoy, indpro, epu,
                    repo_source, yield_source, cpi_source, iip_source, epu_source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    m,
                    rec.get("repo_rate"),
                    rec.get("yield_10y"),
                    rec.get("cpi_yoy"),
                    rec.get("indpro"),
                    rec.get("epu"),
                    rec.get("repo_source", "RBI/MoSPI Benchmark"),
                    rec.get("yield_source", "FRED Live"),
                    rec.get("cpi_source", "RBI/MoSPI Benchmark"),
                    rec.get("iip_source", "MoSPI Live"),
                    rec.get("epu_source", "FRED Live"),
                    utc_now_iso(),
                ),
            )
        else:
            allowed = (
                "repo_rate", "yield_10y", "cpi_yoy", "indpro", "epu",
                "repo_source", "yield_source", "cpi_source", "iip_source", "epu_source",
            )
            updates = []
            vals: list[Any] = []
            for col in allowed:
                if col in rec and rec[col] is not None:
                    updates.append(f"{col} = ?")
                    vals.append(rec[col])
            if updates:
                updates.append("updated_at = ?")
                vals.append(utc_now_iso())
                vals.append(m)
                conn.execute(
                    f"UPDATE macro_monthly SET {', '.join(updates)} WHERE month = ?",
                    vals,
                )


def upsert_fii_dii(rows: list[dict[str, Any]]) -> int:
    count = 0
    with get_conn() as conn:
        for r in rows:
            dt = str(r.get("date") or "")[:10]
            if len(dt) != 10:
                continue
            conn.execute(
                """
                INSERT INTO fii_dii_daily (date, fii_net_cr, dii_net_cr, source, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    fii_net_cr = COALESCE(excluded.fii_net_cr, fii_dii_daily.fii_net_cr),
                    dii_net_cr = COALESCE(excluded.dii_net_cr, fii_dii_daily.dii_net_cr),
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (dt, r.get("fii_net_cr"), r.get("dii_net_cr"), r.get("source", "NSE Live"), utc_now_iso()),
            )
            count += 1
    return count


def list_fii_dii() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM fii_dii_daily ORDER BY date ASC").fetchall()
        return [dict(r) for r in rows]


def upsert_ois(rows: list[dict[str, Any]]) -> int:
    count = 0
    with get_conn() as conn:
        for r in rows:
            dt = str(r.get("date") or "")[:10]
            if len(dt) != 10:
                continue
            conn.execute(
                """
                INSERT INTO ois_daily (date, ois_3m, ois_1y, ois_5y, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    ois_3m = COALESCE(excluded.ois_3m, ois_daily.ois_3m),
                    ois_1y = COALESCE(excluded.ois_1y, ois_daily.ois_1y),
                    ois_5y = COALESCE(excluded.ois_5y, ois_daily.ois_5y),
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (dt, r.get("ois_3m"), r.get("ois_1y"), r.get("ois_5y"), r.get("source", "User CSV"), utc_now_iso()),
            )
            count += 1
    return count


def list_ois() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM ois_daily ORDER BY date ASC").fetchall()
        return [dict(r) for r in rows]


def log_model_trial(
    ticker: str,
    snapshot_id: str,
    model_name: str,
    max_abs_t: float,
    cw_t: float,
    oos_r2_zero: float,
    n_features: int,
) -> None:
    """Persist evaluated model specification to audit multiple-testing trials (Harvey, Liu & Zhu 2016)."""
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM model_trials WHERE ticker = ? AND snapshot_id = ? AND model_name = ?",
            (ticker.upper(), snapshot_id, model_name),
        ).fetchone()
        if existing:
            return
        conn.execute(
            """
            INSERT INTO model_trials (ticker, snapshot_id, model_name, max_abs_t, cw_t, oos_r2_zero, n_features, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ticker.upper(), snapshot_id, model_name, float(max_abs_t), float(cw_t), float(oos_r2_zero), int(n_features), utc_now_iso()),
        )


def list_model_trials(ticker: str | None = None, limit: int = 120) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if ticker:
            rows = conn.execute(
                "SELECT * FROM model_trials WHERE ticker = ? ORDER BY id DESC LIMIT ?",
                (ticker.upper(), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM model_trials ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
