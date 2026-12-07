"""Event Study (Cumulative Abnormal Returns around Good/Bad News, Mergers,
Layoffs, Earnings, Tax shocks) and GJR-GARCH(1,1)-X Volatility model testing
asymmetric news shocks and Day-of-the-Week volatility effects."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from .. import news_engine


def _compute_car_bucket(
    ar_series: pd.Series, event_dates: list[pd.Timestamp], pre: int = 5, post: int = 10
) -> dict[str, Any] | None:
    if not event_dates or len(ar_series) < pre + post + 5:
        return None
    idx = ar_series.index
    windows: list[np.ndarray] = []
    seen_pos: set[int] = set()
    for dt in event_dates:
        pos = int(idx.searchsorted(dt))
        if pos >= len(idx) or (idx[pos] - dt).days > 4:
            continue
        if pos in seen_pos:
            continue
        if pos - pre < 0 or pos + post >= len(idx):
            continue
        seen_pos.add(pos)
        win = ar_series.iloc[pos - pre : pos + post + 1].values
        if np.all(np.isfinite(win)):
            windows.append(win)

    if not windows:
        return None

    mat = np.vstack(windows)  # shape (N_events, pre + post + 1)
    n_ev = mat.shape[0]
    aar = np.mean(mat, axis=0) * 100.0  # percent
    car = np.cumsum(aar)
    # Cross-sectional SE when N>=2, else historical std proxy
    if n_ev >= 2:
        cum_mat = np.cumsum(mat * 100.0, axis=1)
        car_se = np.std(cum_mat, axis=0, ddof=1) / np.sqrt(n_ev)
        final_t = float(car[-1] / car_se[-1]) if car_se[-1] > 1e-8 else 0.0
    else:
        hist_sd = float(ar_series.std() * 100.0)
        final_t = float(car[-1] / (hist_sd * np.sqrt(len(car)) + 1e-8))

    curve = []
    for k, tau in enumerate(range(-pre, post + 1)):
        curve.append(
            {
                "tau": int(tau),
                "aar_pct": round(float(aar[k]), 3),
                "car_pct": round(float(car[k]), 3),
            }
        )

    return {
        "n_events": int(n_ev),
        "car_0_pct": round(float(aar[pre]), 3),
        "car_0_3_pct": round(float(np.sum(aar[pre : min(len(aar), pre + 4)])), 3),
        "car_full_pct": round(float(car[-1]), 3),
        "t_stat": round(final_t, 3),
        "curve": curve,
    }


def run_event_study(
    df: pd.DataFrame,
    news_events: list[dict[str, Any]],
    mpc_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute abnormal returns vs CAPM normal return and CAR across news and RBI MPC buckets."""
    if df.empty or len(df) < 40:
        return {"available": False, "reason": "Insufficient trading days for Event Study."}

    # Normal return benchmark via CAPM
    X = sm.add_constant(df[["mkt_excess"]], has_constant="add")
    capm = sm.OLS(df["target_excess"], X).fit()
    ar = df["target_excess"] - capm.fittedvalues

    buckets: dict[str, list[pd.Timestamp]] = {
        "Good News": [],
        "Bad News": [],
        "Merger": [],
        "Layoff": [],
        "Earnings": [],
        "Tax/Reg": [],
        "Disruption": [],
        "RBI MPC": [],
    }
    if mpc_events:
        for m in mpc_events:
            try:
                buckets["RBI MPC"].append(pd.to_datetime(m["date"]))
            except Exception:
                continue

    markers: list[dict[str, Any]] = []
    idx = ar.index
    for ev in news_events:
        try:
            dt = news_engine.effective_nse_event_date(ev["published_at"])
        except Exception:
            continue
        lbl = ev.get("sentiment_label", "Neutral")
        etype = ev.get("event_type", "General")
        if lbl == "Good":
            buckets["Good News"].append(dt)
        elif lbl == "Bad":
            buckets["Bad News"].append(dt)
        if etype in buckets:
            buckets[etype].append(dt)

        pos = int(idx.searchsorted(dt))
        if pos < len(idx) and (idx[pos] - dt).days <= 4:
            td = idx[pos]
            end_pos = min(len(idx) - 1, pos + 3)
            car_3d = float(ar.iloc[pos : end_pos + 1].sum() * 100.0)
            markers.append(
                {
                    "date": td.strftime("%Y-%m-%d"),
                    "title": ev.get("title", ""),
                    "sentiment_label": lbl,
                    "sentiment_score": float(ev.get("sentiment_score", 0.0)),
                    "event_type": etype,
                    "car_3d_pct": round(car_3d, 2),
                }
            )

    results = {}
    for name, dates in buckets.items():
        res = _compute_car_bucket(ar, dates)
        if res is not None:
            results[name] = res

    return {
        "available": True,
        "buckets": results,
        "markers": markers[:60],
    }


def _gjr_garch_x_nll(
    params: np.ndarray,
    eps: np.ndarray,
    exog: np.ndarray | None,
) -> tuple[float, np.ndarray]:
    """Negative Gaussian log-likelihood for GJR-GARCH(1,1)-X.
    params = [omega, alpha, gamma_asym, beta, *psi_exog]"""
    omega, alpha, gamma, beta = params[:4]
    psi = params[4:] if exog is not None and exog.shape[1] > 0 else np.empty(0)

    T = len(eps)
    h = np.empty(T)
    init_var = max(float(np.var(eps)), 1e-4)
    h[0] = init_var

    exog_term = exog @ psi if exog is not None and len(psi) > 0 else np.zeros(T)
    eps2 = eps * eps
    neg_ind = (eps < 0.0).astype(float)

    for t in range(1, T):
        val = (
            omega
            + (alpha + gamma * neg_ind[t - 1]) * eps2[t - 1]
            + beta * h[t - 1]
            + exog_term[t]
        )
        h[t] = max(val, 1e-5)

    nll = 0.5 * np.sum(np.log(2.0 * np.pi) + np.log(h) + eps2 / h)
    return float(nll), h


def run_garch_x(df: pd.DataFrame) -> dict[str, Any]:
    """Estimate GJR-GARCH(1,1)-X with Bad/Good News and Weekday volatility terms,
    plus Likelihood Ratio test for Day-of-the-Week volatility effects."""
    if df.empty or len(df) < 80:
        return {"available": False, "reason": "Need >= 80 trading days for GARCH-X volatility estimation."}

    # Residual returns in percent after removing market effect
    X_m = sm.add_constant(df[["mkt_excess"]], has_constant="add")
    resid = sm.OLS(df["target_excess"], X_m).fit().resid.values * 100.0
    resid = resid - np.mean(resid)
    var0 = max(float(np.var(resid)), 0.05)

    # Exogenous variance regressors: bad_news, good_news, mon, tue, thu, fri
    news_raw = df["news_raw"].values if "news_raw" in df.columns else np.zeros(len(df))
    bad_ind = np.clip(-news_raw, 0.0, 1.0)
    good_ind = np.clip(news_raw, 0.0, 1.0)
    dow_mat = df[["dow_mon", "dow_tue", "dow_thu", "dow_fri"]].values

    # Restricted model (no weekday variance dummies; keep news shocks if active)
    news_cols = []
    news_names = []
    if np.std(bad_ind) > 1e-6:
        news_cols.append(bad_ind)
        news_names.append("bad_news_shock")
    if np.std(good_ind) > 1e-6:
        news_cols.append(good_ind)
        news_names.append("good_news_shock")

    exog_rest = np.column_stack(news_cols) if news_cols else None
    k_news = len(news_cols)
    exog_full = np.column_stack(news_cols + [dow_mat]) if news_cols else dow_mat
    full_names = news_names + ["dow_mon_vol", "dow_tue_vol", "dow_thu_vol", "dow_fri_vol"]

    def fit_model(exog_mat: np.ndarray | None) -> tuple[optimize.OptimizeResult, np.ndarray]:
        k_ex = exog_mat.shape[1] if exog_mat is not None else 0
        x0 = np.array([0.05 * var0, 0.06, 0.06, 0.85] + [0.0] * k_ex)
        bounds = [(1e-5, 5.0 * var0), (0.0, 0.45), (-0.2, 0.45), (0.0, 0.96)] + [(-0.5 * var0, 2.0 * var0)] * k_ex
        cons = [{"type": "ineq", "fun": lambda p: 0.99 - (p[1] + 0.5 * max(0.0, p[2]) + p[3])}]
        res = optimize.minimize(
            lambda p: _gjr_garch_x_nll(p, resid, exog_mat)[0],
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 250, "ftol": 1e-7},
        )
        _, h_path = _gjr_garch_x_nll(res.x, resid, exog_mat)
        return res, h_path

    res_rest, _ = fit_model(exog_rest)
    res_full, h_full = fit_model(exog_full)

    ll_rest = -float(res_rest.fun)
    ll_full = -float(res_full.fun)
    lr_stat = max(0.0, 2.0 * (ll_full - ll_rest))
    lr_pval = float(1.0 - stats.chi2.cdf(lr_stat, df=4))

    params = res_full.x
    ann_vol_series = np.sqrt(h_full * 252.0)

    # Conditional volatility profile by day of week from GARCH-X
    vol_by_day = []
    dow_arr = df.index.dayofweek.values
    for idx_d, name in [(0, "Monday"), (1, "Tuesday"), (2, "Wednesday"), (3, "Thursday"), (4, "Friday")]:
        mask = dow_arr == idx_d
        if np.any(mask):
            vol_by_day.append(
                {
                    "day": name,
                    "cond_vol_ann_pct": round(float(np.mean(ann_vol_series[mask])), 2),
                }
            )

    exog_effects = []
    for j, name in enumerate(full_names):
        exog_effects.append(
            {
                "factor": name,
                "variance_shift": round(float(params[4 + j]), 5),
            }
        )

    tail_n = min(180, len(df))
    tail_dates = df.index[-tail_n:]
    tail_vols = ann_vol_series[-tail_n:]
    vol_series = [
        {"date": dt.strftime("%Y-%m-%d"), "cond_vol_ann_pct": round(float(tail_vols[i]), 2)}
        for i, dt in enumerate(tail_dates)
    ]

    return {
        "available": True,
        "omega": round(float(params[0]), 5),
        "alpha_arch": round(float(params[1]), 4),
        "gamma_asymmetry": round(float(params[2]), 4),
        "beta_garch": round(float(params[3]), 4),
        "persistence": round(float(params[1] + 0.5 * max(0.0, params[2]) + params[3]), 4),
        "latest_cond_vol_ann_pct": round(float(ann_vol_series[-1]), 2),
        "dow_volatility_lr_test": {
            "lr_stat": round(lr_stat, 3),
            "p_value": round(lr_pval, 4),
            "significant": bool(lr_pval < 0.05),
            "verdict": (
                f"Weekday volatility differences are significant (LR={lr_stat:.2f}, p={lr_pval:.4f} < 0.05)."
                if lr_pval < 0.05
                else f"No significant weekday variance shift in GARCH-X (LR={lr_stat:.2f}, p={lr_pval:.4f} >= 0.05)."
            ),
        },
        "exog_variance_effects": exog_effects,
        "weekday_cond_vol": vol_by_day,
        "volatility_series": vol_series,
    }
