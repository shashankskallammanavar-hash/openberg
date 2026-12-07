---
description: Financial modeling standards, econometric guardrails, and React/Next.js conventions for OpenQuant Terminal.
---

# OpenQuant Terminal Project Rules

## Financial Modeling & UX Expectations
- **Multi-Model Ensembles**: Treat CAPM and APT as baselines, not limits. Pair them with complementary models suited to mixed-frequency corporate data: Production-Network VAR (lead-lag supply chain), Fama-MacBeth two-pass cross-sectional pricing, Event-Study CAR + GJR-GARCH-X, and XGBoost + TreeSHAP.
- **Decision Synthesis**: Always surface an explicit model-grounded investment verdict (`BULLISH` / `NEUTRAL` / `BEARISH` with confidence, multi-pillar breakdown, actionable timing/risk playbook, and a clear non-advisory disclaimer).
- **Transparent Data Provenance**: Never disguise benchmark or synthetic estimates as filings. Keep explicit `Live Filing`, `Benchmark Estimate`, and `User CSV` provenance badges intact.

## Econometric Guardrails
- **OOS Sparse-News Guard**: Live RSS/Yahoo news predominantly populates the trailing 1–3 months. Exclude `news` regressors from 80/20 walk-forward OOS training splits when the training window has `< 8` non-zero news days so OLS and `StandardScaler` + Ridge do not extrapolate wildly out-of-sample.
- **Unconditional Intercept Alpha**: When including weekday dummy variables (`Mon`, `Tue`, `Thu`, `Fri` with `Wed` omitted), compute annualized Jensen's alpha from the weighted average intercept `const + sum(beta_d * mean(D_d))`, not `const * 252` alone.
- **No Duplicate Macro Regressors**: Omit macro APT controls (`BZ=F`, `INR=X`) if that exact ticker is already included in the stock's supply-chain inputs or outputs.

## Frontend & Tooling
- **React 19 Effects**: Never call `setState` synchronously inside `useEffect` (triggers `react-hooks/set-state-in-effect` ESLint errors). Update state inside async `.then(...)` callbacks, derive flags from existing state, or reset child state with React `key` props.
- **PowerShell Node Commands**: Use `npm.cmd` and `npx.cmd` instead of `npm`/`npx` when running in Windows PowerShell (`npm.ps1` is blocked by execution policy).
