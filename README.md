# OpenBerg Terminal (NSE India)

Bloomberg-inspired local financial research terminal modeled on `ErTasselli/OpenTerminal`, built with **Next.js 16 + Lightweight Charts + React Grid Layout + Tailwind CSS** on the frontend and **Python FastAPI + SQLite (WAL) + Statsmodels + Scikit-Learn + XGBoost + TreeSHAP** on the backend.

## Implemented Quantitative Models & Discipline (Two-Mode Architecture)
OpenBerg strictly separates **Mode 1: Explain Today (Contemporaneous Factor Attribution)** from **Mode 2: Forecast Tomorrow (Strictly Causal `t-1 -> t` Expanding Walk-Forward)**:

- **Calendar, Cross-Border & Headline Clock Discipline (`backend/app/market_data.py`, `backend/app/news_engine.py`):** Reindexes returns strictly to the NSE (`^NSEI`) trading calendar (dropping non-NSE holidays so synthetic `0%` holiday rows never occur). Non-NSE feeds settling after `15:30 IST` (`BZ=F`, `ALI=F`, `GC=F`, `HG=F`, `^TNX`, `INR=X`, US equities) map to their latest settled bar strictly prior to NSE day `t` (`f_dt < t`). Headlines timestamped `>= 15:30 IST` or date-only shift forward `+1` day before snapping.
- **CAPM & Extended Supply-Chain APT (`backend/app/models/capm_apt.py`):**
  - *Mode 1 (Explain Today):* Computes contemporaneous `Newey-West HAC` betas, unconditional alpha & linear-combination `t-stat`, `VIF`, `Wald` weekday F-test, and rolling 120-day betas (clearly marked non-predictive).
  - *Mode 2 (Forecast Tomorrow):* Evaluates strictly lagged (`t-1 -> t`) expanding walk-forward OLS & `RidgeCV` against **Zero Excess Return** and **Expanding Trailing Mean** naive baselines across 3 expanding folds using **Clark–West nested tests** and **empirical OOS residual quantiles**.
- **Two-Mode XGBoost + TreeSHAP (`backend/app/models/ml_shap.py`):** Separates Day-`t` contemporaneous SHAP explainability from strictly causal (`t-1 -> t`) expanding walk-forward Ridge/XGBoost next-session forecasts.
- **Calibrated Forecast & Risk Brief (`backend/app/models/advisor.py`):** Emits a causal next-session point forecast (bps), 80%/95% OOS residual error bands, and confidence calibrated strictly on OOS directional accuracy vs majority-class base rate + Clark–West p-value (gating tilts strictly on beating naive benchmarks; keeping GARCH volatility in risk sizing and financial ratios/macro/workforce in non-directional research dimensions).
- **Walk-Forward OOS Backtest (`backend/app/models/backtest.py`):** Evaluates strictly causal `t-1` signals net of 10 bps transaction costs with excess-of-`Rf` Sharpe ratio, isolating ex-post attribution replay separately.
- **Monthly Chen–Roll–Ross Macro-APT, Production-Network VAR(p), Fama–MacBeth, Event Study CAR[-5,+10] + GJR-GARCH-X, Financial Ratios & Snapshot CSV Exports (`/api/export/prices/{ticker}`, `/api/export/factor-panel/{ticker}`).**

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
