"""OpenBerg Terminal FastAPI Backend.
Serves live Indian equity (NSE/BSE) prices, macro factors, supply-chain networks,
multi-source news sentiment, firm fundamentals (employees, median age, taxes),
and the Full Quant Suite (CAPM, Extended APT, Production-Network VAR,
Fama-MacBeth Two-Pass, Event-Study CAR, GJR-GARCH-X, XGBoost + SHAP, Simulator)."""

from __future__ import annotations

import csv
import hashlib
import io
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

import pandas as pd

from . import db, macro_engine, market_data, news_engine, presets
from .models import advisor, backtest, capm_apt, event_garch, fama_macbeth, macro_apt, ml_shap, ratios, simulator, supply_chain_var


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    presets.seed_initial_data()
    macro_engine.sync_macro_ledger()
    yield


app = FastAPI(title="OpenBerg Terminal API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SupplyChainLinkIn(BaseModel):
    peer_ticker: str
    role: str = Field(pattern="^(input|output)$")
    weight: float = Field(gt=0.0, le=10.0)
    label: str = ""
    relationship: str = ""


class SupplyChainUpdateIn(BaseModel):
    links: list[SupplyChainLinkIn]


class FundamentalUpdateIn(BaseModel):
    company_name: str | None = None
    sector: str | None = None
    employees: int | None = None
    median_age: float | None = None
    effective_tax_rate: float | None = None
    tax_paid_cr: float | None = None
    pretax_income_cr: float | None = None


class NewsOverrideIn(BaseModel):
    sentiment_label: str = Field(pattern="^(Good|Neutral|Bad)$")
    event_type: str = "General"


class CustomNewsIn(BaseModel):
    title: str
    published_at: str
    sentiment_label: str = Field(pattern="^(Good|Neutral|Bad)$")
    event_type: str = "General"


class MacroMonthlyUpdateIn(BaseModel):
    repo_rate: float | None = None
    yield_10y: float | None = None
    cpi_yoy: float | None = None


class SimulationIn(BaseModel):
    ticker: str
    period: str = "3y"
    rf_annual: float = 0.067
    include_macro: bool = True
    market_shock_pct: float = 0.0
    input_shock_pct: float = 0.0
    output_shock_pct: float = 0.0
    news_score: float = 0.0
    weekday: str = "Wednesday"
    headcount_change_pct: float = 0.0
    median_age_delta_yrs: float = 0.0
    tax_rate_delta_pp: float = 0.0
    repo_shock_bps: float = 0.0
    yield_10y_shock_bps: float = 0.0
    cpi_shock_pp: float = 0.0
    brent_shock_pct: float = 0.0
    usdinr_shock_pct: float = 0.0
    gold_shock_pct: float = 0.0


def _sentiment_score_from_label(lbl: str) -> float:
    return {"Good": 0.65, "Bad": -0.65}.get(lbl, 0.0)


def _compute_peer_metrics(
    target_sym: str,
    links: list[dict[str, Any]],
    frames: dict[str, Any],
    returns_df: Any,
) -> list[dict[str, Any]]:
    out = []
    target_ret = returns_df[target_sym] if target_sym in returns_df.columns else None
    for lnk in links:
        peer = lnk["peer_ticker"].upper()
        df = frames.get(peer)
        price = None
        chg_1d = None
        chg_1m = None
        chg_3m = None
        corr = None
        if df is not None and not df.empty:
            c = df["close"]
            price = round(float(c.iloc[-1]), 2)
            if len(c) >= 2 and c.iloc[-2] > 0:
                chg_1d = round(float((c.iloc[-1] / c.iloc[-2] - 1.0) * 100.0), 2)
            if len(c) >= 22 and c.iloc[-22] > 0:
                chg_1m = round(float((c.iloc[-1] / c.iloc[-22] - 1.0) * 100.0), 2)
            if len(c) >= 64 and c.iloc[-64] > 0:
                chg_3m = round(float((c.iloc[-1] / c.iloc[-64] - 1.0) * 100.0), 2)
        if target_ret is not None and peer in returns_df.columns:
            val = target_ret.corr(returns_df[peer])
            if val == val:  # not NaN
                corr = round(float(val), 3)
        out.append(
            {
                **lnk,
                "price": price,
                "chg_1d_pct": chg_1d,
                "chg_1m_pct": chg_1m,
                "chg_3m_pct": chg_3m,
                "corr_with_target": corr,
            }
        )
    return out


def _assemble_terminal_bundle(
    raw_ticker: str,
    period: str = "3y",
    rf_annual: float = 0.067,
    include_macro: bool = True,
    force_refresh: bool = False,
    snapshot_only: bool = False,
) -> dict[str, Any]:
    sym = presets.normalize_ticker(raw_ticker)
    alias_notice = None
    if raw_ticker.strip().upper() != sym and raw_ticker.strip().upper() in presets.TICKER_ALIASES:
        alias_notice = f"Mapped {raw_ticker.strip().upper()} -> {sym}"

    sc = presets.ensure_supply_chain(sym)
    peer_tickers = [x["peer_ticker"] for x in sc["inputs"] + sc["outputs"]]
    macro_list = ["^NSEI", "^INDIAVIX", "INR=X", "BZ=F", "^NSEBANK", "^TNX", "GC=F", "HG=F"]
    all_tickers = [sym] + macro_list + peer_tickers

    frames = market_data.fetch_many_ohlcv(
        all_tickers,
        period=period,
        force_refresh=force_refresh,
        snapshot_only=snapshot_only,
    )
    target_df = frames.get(sym)
    if target_df is None or target_df.empty:
        raise HTTPException(status_code=404, detail=f"No price data found for ticker '{sym}'.")

    # Enrich fundamental if missing live data or force_refresh
    fund = db.get_fundamental(sym)
    if (
        not snapshot_only
        and (
            not fund
            or force_refresh
            or (fund.get("employees_source") == "Benchmark Estimate" and fund.get("tax_source") == "Benchmark Estimate")
        )
    ):
        fund = market_data.enrich_fundamental_from_yfinance(sym)
    if not fund:
        fund = {
            "ticker": sym,
            "company_name": sym,
            "sector": "Equities",
            "employees": None,
            "employees_source": "Missing",
            "median_age": None,
            "age_source": "Missing",
            "effective_tax_rate": None,
            "tax_source": "Missing",
            "tax_history": [],
        }

    news = news_engine.get_news_for_ticker(
        sym,
        company_name=fund.get("company_name", sym),
        force_refresh=force_refresh,
        snapshot_only=snapshot_only,
    )

    macro_ctx = macro_engine.get_macro_context(force_refresh=(force_refresh and not snapshot_only))
    macro_df = macro_engine.get_macro_dataframe(force_refresh=False)
    rf_series = macro_engine.get_daily_rf_series(target_df.index, fallback_rf=rf_annual)

    returns_df = market_data.build_return_matrix(
        frames,
        nse_calendar_only=True,
        lag_foreign=True,
    )
    factor_df = capm_apt.prepare_factor_dataset(
        target_ticker=sym,
        target_ohlcv=target_df,
        returns_df=returns_df,
        inputs=sc["inputs"],
        outputs=sc["outputs"],
        news_events=news,
        rf_annual=rf_annual,
        include_macro=include_macro,
        rf_series=rf_series,
    )

    raw_ratios = market_data.fetch_financial_ratios(
        sym,
        force_refresh=force_refresh,
        snapshot_only=snapshot_only,
    )
    all_funds = db.list_fundamentals()
    peer_pes = [float(f["pe_ratio"]) for f in all_funds if f.get("pe_ratio") and 0 < float(f["pe_ratio"]) < 150]
    peer_median_pe = float(sorted(peer_pes)[len(peer_pes) // 2]) if peer_pes else None
    ratios_res = ratios.evaluate_financial_ratios(
        raw_ratios,
        sector=fund.get("sector", ""),
        peer_median_pe=peer_median_pe,
    )

    apt_res = capm_apt.run_capm_and_apt(
        factor_df,
        rf_annual=rf_annual,
        include_macro=include_macro,
        frames=frames,
        inputs=sc["inputs"],
        outputs=sc["outputs"],
    )
    peer_betas = capm_apt.compute_individual_peer_betas(factor_df, returns_df, sc["inputs"], sc["outputs"])
    var_res = supply_chain_var.run_production_network_var(factor_df)
    ev_res = event_garch.run_event_study(factor_df, news, mpc_events=macro_engine.RBI_MPC_EVENTS)
    garch_res = event_garch.run_garch_x(factor_df)
    ml_res = ml_shap.run_ml_and_shap(
        factor_df,
        fundamental=fund,
        include_macro=include_macro,
        frames=frames,
        inputs=sc["inputs"],
        outputs=sc["outputs"],
    )
    macro_apt_res = macro_apt.run_monthly_macro_apt(sym, frames, macro_df)
    bt_res = backtest.run_oos_backtest(
        factor_df,
        ex_post_attr_oos_pred=apt_res.get("ex_post_attr_oos_pred"),
        rf_annual=rf_annual,
        cost_bps=10.0,
    )

    # Candles + explicit non-predictive ex-post attribution paths
    implied_map = {p["date"]: p for p in apt_res.get("price_series", [])}
    candles = []
    for dt, row in target_df.iterrows():
        ds = dt.strftime("%Y-%m-%d")
        imp = implied_map.get(ds, {})
        candles.append(
            {
                "time": ds,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": int(row["volume"]),
                "attr_one_step": imp.get("attr_one_step"),
                "attr_oos_path": imp.get("attr_oos_path"),
                "rolling_attr_path": imp.get("rolling_attr_path"),
                "capm_attr_one_step": imp.get("capm_attr_one_step"),
            }
        )

    last_close = float(target_df["close"].iloc[-1])
    prev_close = float(target_df["close"].iloc[-2]) if len(target_df) >= 2 else last_close
    chg_1d_pct = ((last_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0
    high_52w = float(target_df["high"].tail(252).max())
    low_52w = float(target_df["low"].tail(252).min())

    # Causal Forecasting Leaderboard (STRICT t-1 -> t, benchmarked vs Naive Zero & Mean)
    cf = apt_res.get("causal_forecast") or {}
    causal_leaderboard = []
    if cf.get("available"):
        causal_leaderboard.extend(
            [
                {"model": "Causal Expanding Ridge (t-1)", **(cf.get("ridge_oos") or {})},
                {"model": "Causal APT OLS (t-1)", **(cf.get("ols_oos") or {})},
            ]
        )
    if ml_res.get("available"):
        causal_leaderboard.extend(
            [
                {"model": "Causal XGBoost (t-1)", **(ml_res.get("xgboost_oos") or {})},
                {"model": "Causal ML Ridge (t-1)", **(ml_res.get("ridge_oos") or {})},
            ]
        )
    if var_res.get("available"):
        causal_leaderboard.append({"model": f"Production-Network VAR({var_res.get('lag_order')})", **(var_res.get("oos") or {})})
    if cf.get("available"):
        causal_leaderboard.extend(
            [
                {"model": "Naive: Trailing Expanding Mean", **(cf.get("naive_mean_oos") or {})},
                {"model": "Naive: Zero Excess Return", **(cf.get("naive_zero_oos") or {})},
            ]
        )

    # Mode 1 Attribution Leaderboard (Contemporaneous Day-t NSE Explainability)
    attribution_leaderboard = [
        {"model": "CAPM Day-t Attribution", **((apt_res.get("capm") or {}).get("oos") or {})},
        {"model": "Extended APT Attribution (t)", **((apt_res.get("apt") or {}).get("oos") or {})},
        {"model": "ElasticNet Attribution (t)", **((apt_res.get("apt") or {}).get("elasticnet_oos") or {})},
        {"model": f"Rolling {apt_res.get('rolling_window_days', 120)}D Attribution", **((apt_res.get("apt") or {}).get("rolling_oos") or {})},
    ]
    if ml_res.get("available"):
        attribution_leaderboard.extend(
            [
                {"model": "Ridge Day-t Attribution", **(ml_res.get("attr_ridge_oos") or {})},
                {"model": "XGBoost Day-t Attribution", **(ml_res.get("attr_xgboost_oos") or {})},
            ]
        )

    quote_obj = {
        "price": round(last_close, 2),
        "change_pct": round(chg_1d_pct, 2),
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "last_date": target_df.index[-1].strftime("%Y-%m-%d"),
    }
    all_sc_links = sc["inputs"] + sc["outputs"]
    is_auto_default = bool(all_sc_links) and all(x.get("source") == "Auto-Default" for x in all_sc_links)
    sc_metrics = {
        "inputs": _compute_peer_metrics(sym, sc["inputs"], frames, returns_df),
        "outputs": _compute_peer_metrics(sym, sc["outputs"], frames, returns_df),
        "individual_betas": peer_betas,
        "is_auto_default": is_auto_default,
        "is_curated_preset": sym in presets.SUPPLY_CHAIN_PRESETS,
    }
    advisor_res = advisor.generate_investment_suggestion(
        ticker=sym,
        quote=quote_obj,
        fundamental=fund,
        supply_chain=sc_metrics,
        news=news,
        capm_apt=apt_res,
        var_res=var_res,
        event_study=ev_res,
        garch_x=garch_res,
        ml_shap=ml_res,
        macro_apt=macro_apt_res,
        macro_context=macro_ctx,
        ratios_res=ratios_res,
    )

    snap_key = "|".join(
        [
            sym,
            period,
            target_df.index[-1].strftime("%Y-%m-%d"),
            str(len(factor_df)),
            str(len(news)),
            news[0]["published_at"] if news else "none",
            macro_ctx.get("as_of_month", ""),
        ]
    )
    snapshot_meta = {
        "id": hashlib.sha256(snap_key.encode()).hexdigest()[:12],
        "locked": snapshot_only,
        "nse_bars": int(len(factor_df)),
        "last_nse_date": factor_df.index[-1].strftime("%Y-%m-%d") if not factor_df.empty else quote_obj["last_date"],
        "news_count": int(len(news)),
        "macro_month": macro_ctx.get("as_of_month", ""),
        "calendar_mode": "NSE-only (^NSEI); cross-border lagged < t; >=15:30 IST news shifted +1d",
    }

    return {
        "ticker": sym,
        "alias_notice": alias_notice,
        "period": period,
        "rf_annual": rf_annual,
        "include_macro": include_macro,
        "snapshot": snapshot_meta,
        "quote": quote_obj,
        "fundamental": fund,
        "ratios": ratios_res,
        "supply_chain": sc_metrics,
        "macro_context": macro_ctx,
        "candles": candles,
        "news": news[:80],
        "models": {
            "leaderboard": causal_leaderboard,
            "causal_leaderboard": causal_leaderboard,
            "attribution_leaderboard": attribution_leaderboard,
            "advisor": advisor_res,
            "capm_apt": apt_res,
            "macro_apt": macro_apt_res,
            "var": var_res,
            "event_study": ev_res,
            "garch_x": garch_res,
            "ml_shap": ml_res,
            "backtest": bt_res,
        },
    }


@app.get("/api/status")
def status() -> dict[str, Any]:
    return {
        "status": "ok",
        "market": "NSE / BSE (India)",
        "benchmark": market_data.DEFAULT_BENCHMARK,
        "presets": list(presets.SUPPLY_CHAIN_PRESETS.keys()),
        "universe_count": len(db.list_fundamentals()),
    }


@app.get("/api/macro-tape")
def macro_tape(refresh: bool = False) -> dict[str, Any]:
    return {"items": market_data.get_macro_tape(force_refresh=refresh)}


@app.get("/api/search")
def search_tickers(q: str = "") -> dict[str, Any]:
    query = q.strip().upper()
    peers = db.list_fundamentals()
    results = []
    for p in peers:
        if not query or query in p["ticker"] or query in (p.get("company_name") or "").upper() or query in (p.get("sector") or "").upper():
            results.append(
                {
                    "ticker": p["ticker"],
                    "company_name": p.get("company_name", p["ticker"]),
                    "sector": p.get("sector", ""),
                    "has_preset": p["ticker"] in presets.SUPPLY_CHAIN_PRESETS,
                }
            )
    if query and not any(r["ticker"] == presets.normalize_ticker(query) for r in results):
        norm = presets.normalize_ticker(query)
        results.append(
            {
                "ticker": norm,
                "company_name": f"Custom Lookup ({norm})",
                "sector": "Custom",
                "has_preset": norm in presets.SUPPLY_CHAIN_PRESETS,
            }
        )
    return {"results": results[:20]}


@app.get("/api/terminal/{ticker}")
def get_terminal(
    ticker: str,
    period: str = Query(default="3y", pattern="^(1y|2y|3y|5y)$"),
    rf: float = Query(default=0.067, ge=0.0, le=0.25),
    include_macro: bool = True,
    refresh: bool = False,
    snapshot_only: bool = False,
) -> dict[str, Any]:
    return _assemble_terminal_bundle(
        raw_ticker=ticker,
        period=period,
        rf_annual=rf,
        include_macro=include_macro,
        force_refresh=refresh,
        snapshot_only=snapshot_only,
    )


@app.get("/api/export/prices/{ticker}")
def export_cached_prices_csv(
    ticker: str,
    period: str = Query(default="3y", pattern="^(1y|2y|3y|5y)$"),
) -> Response:
    sym = presets.normalize_ticker(ticker)
    sc = presets.ensure_supply_chain(sym)
    peer_tickers = [x["peer_ticker"] for x in sc["inputs"] + sc["outputs"]]
    macro_list = ["^NSEI", "^INDIAVIX", "INR=X", "BZ=F", "^NSEBANK", "^TNX", "GC=F", "HG=F"]
    all_tickers = [sym] + macro_list + peer_tickers
    frames = market_data.fetch_many_ohlcv(all_tickers, period=period, snapshot_only=True)
    closes = {k: df["close"] for k, df in sorted(frames.items()) if df is not None and not df.empty}
    if not closes:
        raise HTTPException(status_code=404, detail=f"No cached prices for {sym}.")
    wide = pd.DataFrame(closes).sort_index()
    wide.index.name = "date"
    csv_text = wide.to_csv()
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="prices_{sym.replace(".", "_")}_{period}.csv"'},
    )


@app.get("/api/export/factor-panel/{ticker}")
def export_factor_panel_csv(
    ticker: str,
    period: str = Query(default="3y", pattern="^(1y|2y|3y|5y)$"),
    rf: float = Query(default=0.067, ge=0.0, le=0.25),
    include_macro: bool = True,
) -> Response:
    sym = presets.normalize_ticker(ticker)
    sc = presets.ensure_supply_chain(sym)
    peer_tickers = [x["peer_ticker"] for x in sc["inputs"] + sc["outputs"]]
    macro_list = ["^NSEI", "^INDIAVIX", "INR=X", "BZ=F", "^NSEBANK", "^TNX", "GC=F", "HG=F"]
    all_tickers = [sym] + macro_list + peer_tickers
    frames = market_data.fetch_many_ohlcv(all_tickers, period=period, snapshot_only=True)
    target_df = frames.get(sym)
    if target_df is None or target_df.empty:
        raise HTTPException(status_code=404, detail=f"No cached prices for {sym}.")
    news = news_engine.get_news_for_ticker(sym, snapshot_only=True)
    rf_series = macro_engine.get_daily_rf_series(target_df.index, fallback_rf=rf)
    returns_df = market_data.build_return_matrix(frames, nse_calendar_only=True, lag_foreign=True)
    factor_df = capm_apt.prepare_factor_dataset(
        target_ticker=sym,
        target_ohlcv=target_df,
        returns_df=returns_df,
        inputs=sc["inputs"],
        outputs=sc["outputs"],
        news_events=news,
        rf_annual=rf,
        include_macro=include_macro,
        rf_series=rf_series,
    )
    if factor_df.empty:
        raise HTTPException(status_code=404, detail=f"Insufficient aligned rows for {sym}.")
    factor_df.index.name = "nse_date"
    return Response(
        content=factor_df.to_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="factor_panel_{sym.replace(".", "_")}_{period}.csv"'},
    )


@app.put("/api/supply-chain/{ticker}")
def update_supply_chain(ticker: str, body: SupplyChainUpdateIn) -> dict[str, Any]:
    sym = presets.normalize_ticker(ticker)
    links = [
        {
            "peer_ticker": presets.normalize_ticker(lnk.peer_ticker),
            "role": lnk.role,
            "weight": lnk.weight,
            "label": lnk.label or lnk.peer_ticker.upper().split(".")[0],
            "relationship": lnk.relationship or ("Upstream input supplier" if lnk.role == "input" else "Downstream customer"),
            "source": "User",
        }
        for lnk in body.links
    ]
    db.replace_supply_chain(sym, links)
    return {"ticker": sym, "supply_chain": db.get_supply_chain(sym)}


@app.post("/api/supply-chain/{ticker}/upload-csv")
async def upload_supply_chain_csv(ticker: str, file: UploadFile = File(...)) -> dict[str, Any]:
    sym = presets.normalize_ticker(ticker)
    raw = (await file.read()).decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    links = []
    for row in reader:
        role = (row.get("role") or "").strip().lower()
        peer = presets.normalize_ticker(row.get("peer_ticker") or "")
        if role not in ("input", "output") or not peer:
            continue
        try:
            w = float(row.get("weight") or 0.25)
        except ValueError:
            w = 0.25
        links.append(
            {
                "peer_ticker": peer,
                "role": role,
                "weight": max(0.01, w),
                "label": (row.get("label") or peer.split(".")[0]).strip(),
                "relationship": (row.get("relationship") or "").strip(),
                "source": "User CSV",
            }
        )
    if not links:
        raise HTTPException(status_code=400, detail="No valid rows found. Expected columns: role,peer_ticker,weight,label,relationship")
    db.replace_supply_chain(sym, links)
    return {"ticker": sym, "count": len(links), "supply_chain": db.get_supply_chain(sym)}


@app.get("/api/fama-macbeth")
def get_fama_macbeth(
    period: str = Query(default="3y", pattern="^(1y|2y|3y|5y)$"),
    rf: float = Query(default=0.067, ge=0.0, le=0.25),
    target: str = "MARUTI.NS",
    refresh: bool = False,
) -> dict[str, Any]:
    funds = db.list_fundamentals()
    tickers = ["^NSEI"] + [f["ticker"] for f in funds]
    frames = market_data.fetch_many_ohlcv(tickers, period=period, force_refresh=refresh)
    returns_df = market_data.build_return_matrix(frames)
    return fama_macbeth.run_fama_macbeth(
        fundamentals=funds,
        returns_df=returns_df,
        rf_annual=rf,
        target_ticker=presets.normalize_ticker(target),
    )


@app.get("/api/universe")
def list_universe() -> dict[str, Any]:
    return {"items": db.list_fundamentals()}


@app.put("/api/universe/{ticker}")
def update_fundamental(ticker: str, body: FundamentalUpdateIn) -> dict[str, Any]:
    sym = presets.normalize_ticker(ticker)
    rec: dict[str, Any] = {"ticker": sym}
    if body.company_name is not None:
        rec["company_name"] = body.company_name
    if body.sector is not None:
        rec["sector"] = body.sector
    if body.employees is not None:
        rec["employees"] = int(body.employees)
        rec["employees_source"] = "User CSV"
    if body.median_age is not None:
        rec["median_age"] = float(body.median_age)
        rec["age_source"] = "User CSV"
    if body.effective_tax_rate is not None:
        val = float(body.effective_tax_rate)
        # Accept either 0.25 or 25.0 gracefully
        rec["effective_tax_rate"] = val / 100.0 if val > 1.0 else val
        rec["tax_source"] = "User CSV"
    if body.tax_paid_cr is not None:
        rec["tax_paid_cr"] = float(body.tax_paid_cr)
        rec["tax_source"] = "User CSV"
    if body.pretax_income_cr is not None:
        rec["pretax_income_cr"] = float(body.pretax_income_cr)
        rec["tax_source"] = "User CSV"
    db.upsert_fundamental(rec, overwrite_user_csv=True)
    return {"item": db.get_fundamental(sym)}


@app.post("/api/universe/refresh-live")
def refresh_universe_live() -> dict[str, Any]:
    funds = db.list_fundamentals()
    for f in funds:
        market_data.enrich_fundamental_from_yfinance(f["ticker"])
    return {"items": db.list_fundamentals()}


@app.post("/api/universe/upload-csv")
async def upload_universe_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = (await file.read()).decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    updated = 0
    for row in reader:
        t = presets.normalize_ticker(row.get("ticker") or "")
        if not t:
            continue
        rec: dict[str, Any] = {"ticker": t}
        if row.get("company_name"):
            rec["company_name"] = row["company_name"].strip()
        if row.get("sector"):
            rec["sector"] = row["sector"].strip()
        if row.get("employees"):
            try:
                rec["employees"] = int(float(row["employees"]))
                rec["employees_source"] = "User CSV"
            except ValueError:
                pass
        if row.get("median_age"):
            try:
                rec["median_age"] = float(row["median_age"])
                rec["age_source"] = "User CSV"
            except ValueError:
                pass
        if row.get("effective_tax_rate"):
            try:
                v = float(row["effective_tax_rate"])
                rec["effective_tax_rate"] = v / 100.0 if v > 1.0 else v
                rec["tax_source"] = "User CSV"
            except ValueError:
                pass
        if row.get("tax_paid_cr"):
            try:
                rec["tax_paid_cr"] = float(row["tax_paid_cr"])
                rec["tax_source"] = "User CSV"
            except ValueError:
                pass
        if row.get("pretax_income_cr"):
            try:
                rec["pretax_income_cr"] = float(row["pretax_income_cr"])
            except ValueError:
                pass
        db.upsert_fundamental(rec, overwrite_user_csv=True)
        updated += 1
    if updated == 0:
        raise HTTPException(status_code=400, detail="No valid rows parsed from CSV.")
    return {"updated": updated, "items": db.list_fundamentals()}


@app.get("/api/universe/template-csv", response_class=PlainTextResponse)
def universe_csv_template() -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ticker", "company_name", "sector", "employees", "median_age", "effective_tax_rate", "tax_paid_cr", "pretax_income_cr"])
    for f in db.list_fundamentals()[:10]:
        writer.writerow([
            f["ticker"],
            f.get("company_name", ""),
            f.get("sector", ""),
            f.get("employees", ""),
            f.get("median_age", ""),
            f.get("effective_tax_rate", ""),
            f.get("tax_paid_cr", ""),
            f.get("pretax_income_cr", ""),
        ])
    return buf.getvalue()


@app.post("/api/news/{ticker}/refresh")
def refresh_news(ticker: str) -> dict[str, Any]:
    sym = presets.normalize_ticker(ticker)
    fund = db.get_fundamental(sym) or {}
    items = news_engine.refresh_news_for_ticker(sym, company_name=fund.get("company_name", sym))
    return {"ticker": sym, "news": items}


@app.post("/api/news/{ticker}/upload-csv")
async def upload_news_csv(ticker: str, file: UploadFile = File(...)) -> dict[str, Any]:
    sym = presets.normalize_ticker(ticker)
    raw = (await file.read()).decode("utf-8", errors="ignore")
    added = news_engine.import_news_csv(sym, raw)
    if added == 0:
        raise HTTPException(status_code=400, detail="No valid news rows found. Expected columns: published_at,title[,sentiment_label,event_type]")
    return {"ticker": sym, "added": added, "news": db.list_news_events(sym)}


@app.get("/api/news/template-csv", response_class=PlainTextResponse)
def news_csv_template() -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["published_at", "title", "sentiment_label", "event_type"])
    writer.writerow(["2025-07-15", "Company announces strategic battery joint venture", "Good", "Merger"])
    writer.writerow(["2025-10-08", "Management flags margin pressure from steel input costs", "Bad", "Earnings"])
    return buf.getvalue()


@app.post("/api/news/{ticker}/event")
def add_custom_news_event(ticker: str, body: CustomNewsIn) -> dict[str, Any]:
    sym = presets.normalize_ticker(ticker)
    db.upsert_news_events(
        [
            {
                "ticker": sym,
                "published_at": body.published_at[:10],
                "title": body.title.strip(),
                "url": "",
                "source": "Manual Event",
                "sentiment_label": body.sentiment_label,
                "sentiment_score": _sentiment_score_from_label(body.sentiment_label),
                "event_type": body.event_type,
                "manual_override": 1,
            }
        ]
    )
    return {"ticker": sym, "news": db.list_news_events(sym)}


@app.patch("/api/news/item/{event_id}")
def override_news_item(event_id: int, body: NewsOverrideIn) -> dict[str, Any]:
    ok = db.update_news_override(
        event_id=event_id,
        sentiment_label=body.sentiment_label,
        sentiment_score=_sentiment_score_from_label(body.sentiment_label),
        event_type=body.event_type,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="News item not found.")
    return {"updated": True, "id": event_id}


@app.post("/api/simulate")
def run_simulation(body: SimulationIn) -> dict[str, Any]:
    sym = presets.normalize_ticker(body.ticker)
    bundle = _assemble_terminal_bundle(
        raw_ticker=sym,
        period=body.period,
        rf_annual=body.rf_annual,
        include_macro=body.include_macro,
        force_refresh=False,
    )
    funds = db.list_fundamentals()
    tickers = ["^NSEI"] + [f["ticker"] for f in funds]
    frames = market_data.fetch_many_ohlcv(tickers, period=body.period, force_refresh=False)
    returns_df = market_data.build_return_matrix(frames)
    fm_res = fama_macbeth.run_fama_macbeth(
        fundamentals=funds,
        returns_df=returns_df,
        rf_annual=body.rf_annual,
        target_ticker=sym,
    )
    return simulator.simulate_scenario(
        current_price=bundle["quote"]["price"],
        apt_result=bundle["models"]["capm_apt"],
        fama_macbeth_result=fm_res,
        garch_result=bundle["models"]["garch_x"],
        fundamental=bundle["fundamental"],
        shocks=body.model_dump(),
        macro_apt_result=bundle["models"].get("macro_apt"),
    )


@app.get("/api/macro-ledger")
def get_macro_ledger() -> dict[str, Any]:
    rows = macro_engine.sync_macro_ledger(force_refresh=False)
    return {
        "context": macro_engine.get_macro_context(force_refresh=False),
        "items": list(reversed(rows)),
    }


@app.post("/api/macro-ledger/refresh-fred")
def refresh_macro_fred() -> dict[str, Any]:
    rows = macro_engine.sync_macro_ledger(force_refresh=True)
    return {
        "context": macro_engine.get_macro_context(force_refresh=False),
        "items": list(reversed(rows)),
    }


@app.put("/api/macro-ledger/{month}")
def update_macro_month(month: str, body: MacroMonthlyUpdateIn) -> dict[str, Any]:
    rec: dict[str, Any] = {"month": month[:7]}
    if body.repo_rate is not None:
        rec["repo_rate"] = round(float(body.repo_rate), 2)
        rec["repo_source"] = "User CSV"
    if body.yield_10y is not None:
        rec["yield_10y"] = round(float(body.yield_10y), 2)
        rec["yield_source"] = "User CSV"
    if body.cpi_yoy is not None:
        rec["cpi_yoy"] = round(float(body.cpi_yoy), 2)
        rec["cpi_source"] = "User CSV"
    db.upsert_macro_monthly(rec, overwrite_user_csv=True)
    return {"updated": True, "context": macro_engine.get_macro_context(force_refresh=False)}


@app.post("/api/macro-ledger/upload-csv")
async def upload_macro_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = (await file.read()).decode("utf-8", errors="ignore")
    updated = macro_engine.import_macro_csv(raw)
    if updated == 0:
        raise HTTPException(status_code=400, detail="No valid macro rows parsed. Expected columns: month,repo_rate,yield_10y,cpi_yoy")
    return {
        "updated": updated,
        "context": macro_engine.get_macro_context(force_refresh=False),
        "items": list(reversed(db.list_macro_monthly())),
    }


@app.get("/api/macro-ledger/template-csv", response_class=PlainTextResponse)
def macro_csv_template() -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["month", "repo_rate", "yield_10y", "cpi_yoy"])
    for r in db.list_macro_monthly()[-12:]:
        writer.writerow([r["month"], r.get("repo_rate", ""), r.get("yield_10y", ""), r.get("cpi_yoy", "")])
    return buf.getvalue()
