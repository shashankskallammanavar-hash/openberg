# OpenQuant Terminal (NSE India)

Bloomberg-inspired local financial research terminal modeled on `ErTasselli/OpenTerminal`, built with **Next.js 16 + Lightweight Charts + React Grid Layout + Tailwind CSS** on the frontend and **Python FastAPI + SQLite (WAL) + Statsmodels + Scikit-Learn + XGBoost + TreeSHAP** on the backend.

## Implemented Quantitative Models & Analytics
- **CAPM & Extended Supply-Chain APT (`backend/app/models/capm_apt.py`):** Prices a stock using market excess returns (`NIFTY 50`), weighted upstream Input Suppliers + Commodity Futures (e.g., Crude, Aluminum `ALI=F`), downstream Output Buyers, Firm Headcount, Median Age, Effective Tax Rate, News Sentiment, and Monday–Friday Weekday Dummies (`Newey-West HAC` SEs, `VIF` multicollinearity, and `Wald F-Test`). Includes automatic OOS weak-factor pruning (`weekday p > 0.10`, macro `|t| < 0.85`), **ElasticNetCV (`L1/L2`)**, and **Adaptive Rolling 120-Day Betas**.
- **Monthly Chen–Roll–Ross Macro-APT (`backend/app/models/macro_apt.py`, `backend/app/macro_engine.py`):** Models monthly stock sensitivity to **RBI Repo Rate**, **India 10Y G-Sec Yield**, **Term Spread (10Y − Repo)**, **India CPI YoY Inflation**, **USD/INR**, **Brent Crude**, **Gold**, **Copper**, and **Bank Credit Residual** (`FRED` live + `RBI/MoSPI` history).
- **Corporate Financial Ratios & Capital Health (`backend/app/models/ratios.py`):** Evaluates Liquidity (`Current Ratio`, `Quick Ratio`, `Working Capital`), Capital & Leverage (`Debt/Equity`, `Invested Capital`, `Net Debt`, `Interest Coverage`), Efficiency (`ROCE`, `ROE`, `Operating Margin`, `Free Cash Flow`), Valuation (`Trailing P/E` vs NSE universe median, `Forward P/E`, `P/B`, `EV/EBITDA`), and Earnings Momentum with `STRONG` / `HEALTHY` / `WATCH` / `WEAK` / `INFO` badges and Banking/NBFC-aware filtering.
- **Production-Network VAR(p) (`backend/app/models/supply_chain_var.py`):** Lead-lag spillover across upstream inputs, downstream outputs, and target stock with Granger causality F-tests and 10-day Orthogonalized Impulse Response Functions.
- **Fama–MacBeth Two-Pass Cross-Sectional Regression (`backend/app/models/fama_macbeth.py`):** Tests monthly risk premia ($\lambda$) across a 24-firm NSE peer universe for Market Beta, `log(Employees)`, `Median Employee Age`, and `Effective Tax Rate`, alongside cross-sectional P/E valuation regression.
- **Event Study (`CAR[-5, +10]`) & GJR-GARCH(1,1)-X (`backend/app/models/event_garch.py`):** Measures cumulative abnormal returns around corporate news (Good/Bad, Mergers, Layoffs, Earnings, Tax/Regulatory) and **RBI MPC Rate Decisions**, plus asymmetric volatility persistence and Likelihood Ratio day-of-week volatility tests.
- **XGBoost + Ridge + Exact TreeSHAP (`backend/app/models/ml_shap.py`):** Non-linear daily return model with basis-point SHAP attribution waterfall and feature importance.
- **Walk-Forward OOS Backtest & 8-Pillar Investment Advisor (`backend/app/models/backtest.py`, `backend/app/models/advisor.py`):** 80/20 OOS long/short/long-flat evaluation net of 10 bps costs and an **8-Pillar Investment Verdict** combining valuation, supply-chain momentum, OOS model consensus, event drift, GARCH/weekday timing, tax/workforce structure, RBI/CPI macro regime, and Financial Ratios—gating negative-alpha rebounds explicitly as `TACTICAL CATCH-UP (NEG. ALPHA)`.
- **What-If Scenario Simulator & CSV Importer (`backend/app/models/simulator.py`):** Stress-test supplier/buyer shocks, RBI Repo bps moves, CPI/Crude/USDINR shocks, sentiment flips, and workforce/tax overrides with explicit provenance tracking (`Live Filing`, `Benchmark Estimate`, `User CSV`, `FRED Live`, `RBI/MoSPI Benchmark`).

## Architecture & Key Paths
- `backend/` — FastAPI server (`app/main.py`), SQLite WAL cache (`app/db.py`), Yahoo Finance + FRED + RSS market/macro/news ingestion (`app/market_data.py`, `app/macro_engine.py`, `app/news_engine.py`), NSE peer & supply-chain presets (`app/presets.py`), and quantitative engines (`app/models/`).
- `frontend/` — Next.js 16 TypeScript workspace (`src/app/page.tsx`) with TradingView Lightweight Charts overlays (`PriceImpliedChart.tsx`), draggable React Grid Layout dashboard, `QuantLabView.tsx`, `SupplyChainFullView.tsx`, `WhatIfSimulatorView.tsx`, and `UniverseDataView.tsx`.

## Running Locally

### Backend (`http://127.0.0.1:8000`)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend (`http://localhost:3000`)
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Or run both together via PowerShell:
```powershell
.\start-terminal.ps1
```
