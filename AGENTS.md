---
description: Financial modeling standards, econometric guardrails, and React/Next.js conventions for OpenBerg Terminal.
---

# OpenBerg Terminal Project Rules

## Financial Modeling & UX Expectations
- **Two-Mode Separation:** Explicitly isolate **Mode 1: Explain Today** (contemporaneous `t` factor attribution, clearly marked non-predictive) from **Mode 2: Forecast Tomorrow** (strictly causal `t-1 -> t` expanding walk-forward forecasts benchmarked against Zero Excess Return & Expanding Mean with Clark–West nested tests).
- **Verdict & Calibration:** Directional verdicts (`CAUSAL TILT: CONSTRUCTIVE`, `CAUSAL TILT: CAUTIOUS`, or `NEUTRAL / NO CAUSAL EDGE`) may only come from Mode 2 causal `t-1 -> t` forecasts. Report point forecasts (bps), empirical 80%/95% OOS residual error bands, and confidence calibrated strictly on OOS directional accuracy vs majority-class base rate + Clark–West significance. Keep volatility in risk sizing and static benchmark traits / ratios out of directional timing.
- **Multiple-Testing Audit:** Log evaluated model specifications to SQLite (`model_trials`) and benchmark against the Harvey, Liu & Zhu (2016) `|t| >= 3.0` hurdle alongside Campbell & Thompson (2008) sign-restricted forecasts.
- **Transparent Data Provenance:** Preserve explicit `Live Filing`, `Benchmark Estimate`, `User CSV`, `MoSPI Live`, `FRED Live`, `RBI MPC Verified`, and `RBI RSS Live` provenance tags intact.

## Econometric Guardrails
- **Calendar & Clock Alignment:** Index daily returns strictly on the NSE trading calendar (`^NSEI`), dropping non-NSE holidays without synthetic `0%` rows. Map cross-border feeds (`BZ=F`, `ALI=F`, `GC=F`, `HG=F`, `^TNX`, `DGS2`, `^VIX`, `DX-Y.NYB`, `INR=X`, US equities) exclusively to settled bars strictly prior to NSE day `t` (`f_dt < t`). Shift headlines timestamped `>= 15:30 IST` or lacking intraday timestamps `+1` calendar day before snapping.
- **Rate Units & Trailing Residuals:** Express yield-level series (`^TNX`, `DGS2`) as daily basis-point differences (`(y_t - y_{t-1}) * 100`), never percentage returns. Construct `d_bank_resid` from a trailing/expanding OLS window rather than full-sample residuals. Use official MoSPI India IIP (`api.mospi.gov.in`) instead of US `INDPRO`.
- **OOS Sparse-News Guard:** Exclude `news` regressors from OOS splits when the initial training window has `< 8` non-zero news days.
- **Unconditional Intercept Alpha & True t-stat:** Compute annualized APT alpha from the weekday-mean-weighted intercept and linear-combination HAC standard error; always display `alpha`'s own `t-stat`, never `beta_t_stat`.
- **No Duplicate Macro Regressors:** Omit macro APT controls (`BZ=F`, `INR=X`) if already in the stock's supply-chain links.

## Frontend & Tooling
- **React 19 Effects:** Never call `setState` synchronously inside `useEffect`; update state in async callbacks, derive flags, or reset child state via React `key`.
- **PowerShell Node Commands:** Always use `npm.cmd` and `npx.cmd` in Windows PowerShell.
