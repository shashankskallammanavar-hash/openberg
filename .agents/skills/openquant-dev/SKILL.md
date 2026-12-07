---
name: openquant-dev
description: >-
  Run, verify, and test the OpenQuant Terminal backend (FastAPI + Python quant
  models) and frontend (Next.js). Use when modifying econometric models, NSE
  presets, supply-chain logic, or UI panels in open-quant-terminal.
---

# OpenQuant Terminal Development & Verification

## 1. Verify Live NSE Tickers Before Modifying Presets
Corporate actions and demergers change Yahoo Finance symbols (for example, `TATAMOTORS.NS` migrated to `TMPV.NS` / `TMCV.NS`, and `ZOMATO.NS` to `ETERNAL.NS`). Verify any new preset ticker returns full history:

```powershell
Set-Location "C:\Users\Shashank\.gemini\antigravity\scratch\open-quant-terminal\backend"
.\.venv\Scripts\python.exe -c "import yfinance as yf; s='MARUTI.NS'; print(s, len(yf.Ticker(s).history(period='3y')))"
```

## 2. Smoke-Test FastAPI Quant Endpoints
Verify `/api/terminal/{ticker}`, `/api/fama-macbeth`, and `/api/simulate` via FastAPI `TestClient` after backend changes:

```powershell
Set-Location "C:\Users\Shashank\.gemini\antigravity\scratch\open-quant-terminal\backend"
.\.venv\Scripts\python.exe -c "from fastapi.testclient import TestClient; from app.main import app; c = TestClient(app); print(c.get('/api/terminal/MARUTI.NS').json()['models']['leaderboard'])"
```

## 3. Lint & Build Frontend (`npm.cmd`)
```powershell
Set-Location "C:\Users\Shashank\.gemini\antigravity\scratch\open-quant-terminal\frontend"
npm.cmd run lint; if ($LASTEXITCODE -eq 0) { npm.cmd run build }
```

## 4. Launch Local Servers
Run `.\start-terminal.ps1` from the project root, or launch backend (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) and frontend (`npm.cmd run start` on `:3000`).
