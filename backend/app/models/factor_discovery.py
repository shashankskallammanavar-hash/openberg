"""Expanding-Window Statistical Factor Embeddings & Variable Discovery Engine.

Implements leakage-free latent factor discovery grounded in empirical asset pricing:
1. Expanding-window PCA Diffusion Indices (Stock & Watson 2002 / Bai & Ng 2002):
   Compresses correlated lagged macro, commodity, global rate/FX, microstructure,
   cross-sectional style, and NSE sector peer returns into K <= 5 orthogonal latent
   factors fit strictly inside each expanding window (<= t-1), then predicts excess
   returns via RidgeCV.
2. Expanding-window Target-Supervised PLS Embeddings (Kelly & Pruitt 2015 style):
   Extracts orthogonal latent directions aligned to predict `target_excess` strictly
   out-of-sample and benchmarks against Zero Excess Return & Expanding Trailing Mean
   using Clark-West nested tests.
3. Empirical Variable Locator (`candidate_rankings`):
   Identifies which raw macro series or lagged NSE peers load most heavily on the
   predictive PLS & PCA embeddings, reporting both initial-window t-stats and strict
   holdout OOS t-stats, plus flags distinguishing `Core Mode 2` variables from newly
   discovered `New Candidate` drivers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from .. import market_data
from .capm_apt import build_next_session_causal_row, evaluate_oos_predictions

# Explicit metadata & domain classification for known causal predictors
CORE_FACTOR_META: dict[str, tuple[str, str, bool]] = {
    "mkt_lag1": ("NIFTY 50 Excess Return (t-1)", "Market & Supply Chain", True),
    "input_causal": ("Upstream Supply-Chain Basket (Causal)", "Market & Supply Chain", True),
    "output_causal": ("Downstream Customer Basket (Causal)", "Market & Supply Chain", True),
    "own_lag1": ("Target Reversal Return (t-1)", "Target Microstructure", True),
    "own_mom5": ("Target 5D Momentum (t-1)", "Target Microstructure", True),
    "news_causal": ("Sentiment Score (Post-15:30 Shifted)", "News & Events", True),
    "amihud_lag1": ("Amihud Illiquidity (t-1)", "Target Microstructure", True),
    "realized_vol_20d_lag1": ("20D Realized Volatility (t-1)", "Target Microstructure", True),
    "smb_lag1": ("India SMB Size Factor (t-1)", "India Style Factors", True),
    "hml_lag1": ("India HML Value Factor (t-1)", "India Style Factors", True),
    "wml_lag1": ("India WML Momentum Factor (t-1)", "India Style Factors", True),
    "liq_lag1": ("India Liquidity Factor (t-1)", "India Style Factors", True),
    "d_vix_lag1": ("India VIX Change (t-1)", "India Macro & Credit", True),
    "d_bank_lag1": ("Trailing ^NSEBANK Residual (t-1)", "India Macro & Credit", True),
    "d_epu_lag1m": ("India EPU Policy Uncertainty % (1M Lag)", "India Macro & Credit", True),
    "d_iip_lag1m": ("MoSPI India IIP Growth % (1M Lag)", "India Macro & Credit", False),
    "d_cpi_lag1m": ("India CPI YoY Change pp (1M Lag)", "India Macro & Credit", False),
    "d_repo_lag1m": ("RBI Repo Rate Change bps (1M Lag)", "India Macro & Credit", False),
    "term_spread_lag1m": ("India 10Y-Repo Term Spread (1M Lag)", "India Macro & Credit", False),
    "d_usdinr": ("USD/INR Return (< t)", "Global FX & Rates", True),
    "d_us10y": ("US 10Y Yield Δ bps (< t)", "Global FX & Rates", True),
    "d_us2y": ("US 2Y Treasury Δ bps (< t)", "Global FX & Rates", True),
    "d_usvix": ("US CBOE VIX Return (< t)", "Global FX & Rates", True),
    "d_dxy": ("US Dollar Index DXY (< t)", "Global FX & Rates", True),
    "d_brent": ("Brent Crude Oil (< t)", "Commodities", True),
    "d_gold": ("Gold Futures (< t)", "Commodities", True),
    "d_copper": ("Copper Futures (< t)", "Commodities", True),
}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def _map_lagged_monthly_feature(
    trading_dates: pd.DatetimeIndex,
    rows: list[dict[str, Any]],
    col: str,
    mode: str = "diff",
) -> pd.Series:
    """Map monthly macro levels/changes onto NSE days strictly after a +1 month publication lag."""
    if not rows or len(trading_dates) == 0:
        return pd.Series(0.0, index=trading_dates)

    pts: list[tuple[pd.Timestamp, float]] = []
    for r in rows:
        m = str(r.get("month") or "")
        val = r.get(col)
        if len(m) == 7 and val is not None:
            try:
                pts.append((pd.to_datetime(f"{m}-01"), float(val)))
            except Exception:
                continue
    if len(pts) < 2:
        return pd.Series(0.0, index=trading_dates)

    s = pd.Series({dt: v for dt, v in pts}).sort_index()
    if mode == "pct":
        transformed = s.pct_change().dropna()
    elif mode == "diff_bps":
        transformed = (s.diff() * 100.0).dropna()
    elif mode == "diff":
        transformed = s.diff().dropna()
    else:
        transformed = s.dropna()

    pub_map: dict[str, float] = {}
    for dt, v in transformed.items():
        if np.isfinite(v):
            pub_month = (dt + pd.DateOffset(months=1)).strftime("%Y-%m")
            pub_map[pub_month] = float(v)

    return pd.Series([pub_map.get(dt.strftime("%Y-%m"), 0.0) for dt in trading_dates], index=trading_dates)


def _pair_t_stat(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute Pearson correlation and two-sided Student t-statistic."""
    if len(x) < 12 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0, 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(r):
        return 0.0, 0.0
    r_clip = max(-0.999, min(0.999, r))
    t_val = r_clip * np.sqrt((len(x) - 2) / max(1e-9, 1.0 - r_clip * r_clip))
    return float(r), float(t_val)


def _auto_factor_label(top_loadings: list[dict[str, Any]], idx: int) -> str:
    """Create readable theme label from dominant category & top variables in a principal component."""
    if not top_loadings:
        return f"Latent Factor {idx}"
    top = top_loadings[:2]
    cats = [str(x.get("category", "")) for x in top]
    names = [str(x.get("short_label", x.get("feature", ""))) for x in top]
    primary_cat = cats[0].split(" ")[0] if cats[0] else "Macro"
    return f"PC{idx} ({primary_cat}): {', '.join(names)}"


def _short_label(feature: str, label: str) -> str:
    if feature.startswith("peer_") and feature.endswith("_lag1"):
        return feature[len("peer_") : -len("_lag1")].replace("_", ".") + " (t-1)"
    clean = label.split("(")[0].strip()
    return clean if len(clean) <= 28 else clean[:27].rstrip() + "…"


def run_factor_discovery(
    target_ticker: str,
    factor_df: pd.DataFrame,
    macro_rows: list[dict[str, Any]] | None = None,
    uni_frames: dict[str, pd.DataFrame] | None = None,
    fundamentals: list[dict[str, Any]] | None = None,
    frames: dict[str, pd.DataFrame] | None = None,
    inputs: list[dict[str, Any]] | None = None,
    outputs: list[dict[str, Any]] | None = None,
    exclude_peers: list[str] | None = None,
    include_macro: bool = True,
) -> dict[str, Any]:
    """Discover orthogonal PCA & supervised PLS latent factor embeddings and rank candidate variables."""
    sym = target_ticker.upper()
    if factor_df.empty or len(factor_df) < 90 or "target_excess" not in factor_df.columns:
        return {
            "available": False,
            "reason": "Need >= 90 aligned NSE sessions to run expanding PCA & PLS factor discovery.",
        }

    # Build strict causal candidate panel indexed on factor_df.index
    cand_df = pd.DataFrame(index=factor_df.index)
    meta_map: dict[str, tuple[str, str, bool]] = dict(CORE_FACTOR_META)

    core_cols = [
        "mkt_lag1",
        "input_causal",
        "output_causal",
        "own_lag1",
        "own_mom5",
        "amihud_lag1",
        "realized_vol_20d_lag1",
        "smb_lag1",
        "hml_lag1",
        "wml_lag1",
        "liq_lag1",
    ]
    if include_macro:
        core_cols.extend(
            [
                "d_vix_lag1",
                "d_bank_lag1",
                "d_usdinr",
                "d_brent",
                "d_us10y",
                "d_us2y",
                "d_usvix",
                "d_dxy",
                "d_gold",
                "d_copper",
                "d_epu_lag1m",
            ]
        )

    for col in core_cols:
        if col in factor_df.columns:
            cand_df[col] = factor_df[col].astype(float)

    # Map published monthly Indian macro diffs (1-month lag) beyond current daily Mode 2 set
    if include_macro and macro_rows:
        cand_df["d_iip_lag1m"] = _map_lagged_monthly_feature(cand_df.index, macro_rows, "indpro", mode="pct")
        cand_df["d_cpi_lag1m"] = _map_lagged_monthly_feature(cand_df.index, macro_rows, "cpi_yoy", mode="diff")
        cand_df["d_repo_lag1m"] = _map_lagged_monthly_feature(cand_df.index, macro_rows, "repo_rate", mode="diff_bps")

        # 10Y - Repo spread with strict 1-month lag
        spread_rows = [
            {
                "month": r.get("month"),
                "spread": (float(r["yield_10y"]) - float(r["repo_rate"]))
                if (r.get("yield_10y") is not None and r.get("repo_rate") is not None)
                else None,
            }
            for r in macro_rows
        ]
        cand_df["term_spread_lag1m"] = _map_lagged_monthly_feature(cand_df.index, spread_rows, "spread", mode="level")

    # Add strictly t-1 lagged NSE universe sector peers not already in target or supply-chain links
    next_peer_vals: dict[str, float] = {}
    if uni_frames:
        excluded = {sym, "^NSEI", "^NSEMDCP50"} | {p.upper() for p in (exclude_peers or [])}
        fund_map = {str(f.get("ticker", "")).upper(): f for f in (fundamentals or [])}
        nse_ret_mat = market_data.build_return_matrix(uni_frames, nse_calendar_only=True, lag_foreign=True)
        last_dt = factor_df.index[-1]
        for p_sym in sorted(nse_ret_mat.columns):
            if p_sym in excluded:
                continue
            if not market_data.is_nse_native(p_sym):
                continue
            aligned_p = nse_ret_mat[p_sym].reindex(cand_df.index)
            lag_s = aligned_p.shift(1)
            # Only keep peers with dense coverage (>= 85% non-null) so sample stays clean
            if lag_s.notna().mean() >= 0.85:
                safe_name = f"peer_{p_sym.replace('.', '_')}_lag1"
                cand_df[safe_name] = lag_s.fillna(0.0).astype(float)
                # Tomorrow's t+1 lagged peer return is today's (last_dt) close-to-close return
                today_val = aligned_p.loc[last_dt] if last_dt in aligned_p.index else 0.0
                next_peer_vals[safe_name] = float(today_val) if pd.notna(today_val) else 0.0
                sector = str((fund_map.get(p_sym) or {}).get("sector") or "NSE Peer")
                cname = str((fund_map.get(p_sym) or {}).get("company_name") or p_sym).split(" Limited")[0]
                meta_map[safe_name] = (
                    f"{cname} [{p_sym}] (t-1)",
                    f"NSE Peer ({sector})",
                    False,
                )

    work = pd.DataFrame({"target_excess": factor_df["target_excess"].astype(float)}, index=factor_df.index).join(cand_df, how="inner")
    work = work.dropna(subset=["target_excess", "mkt_lag1", "own_lag1"])
    if len(work) < 90:
        return {
            "available": False,
            "reason": f"Only {len(work)} aligned observations after candidate assembly (need >= 90).",
        }

    n = len(work)
    init_end = max(65, int(n * 0.65))
    tr_init = work.iloc[:init_end]

    # Screen zero-variance predictors using strictly the initial training window (<= init_end)
    cand_cols = [c for c in cand_df.columns if c in work.columns and tr_init[c].fillna(0.0).std() > 1e-10]
    if len(cand_cols) < 4:
        return {
            "available": False,
            "reason": "Too few non-constant causal candidates to construct factor embeddings.",
        }

    X_all = work[cand_cols].fillna(0.0).values
    y_all = work["target_excess"].values
    dates_eval = work.index[init_end:]
    y_eval = y_all[init_end:]
    m = len(y_eval)

    k_pca = max(2, min(5, len(cand_cols) // 3, init_end // 20))
    k_pls = max(1, min(3, k_pca))
    alphas = np.logspace(0, 4, 15)

    pca_preds = np.zeros(m)
    pls_preds = np.zeros(m)
    naive_mean_preds = np.zeros(m)

    sc_cur: StandardScaler | None = None
    pca_cur: PCA | None = None
    ridge_pca_cur: RidgeCV | None = None
    pls_cur: PLSRegression | None = None

    for k, idx in enumerate(range(init_end, n)):
        y_tr = y_all[:idx]
        X_tr = X_all[:idx]
        X_te = X_all[idx : idx + 1]
        naive_mean_preds[k] = float(np.mean(y_tr))

        if k % 5 == 0 or k == 0 or sc_cur is None:
            sc_cur = StandardScaler()
            X_tr_s = sc_cur.fit_transform(X_tr)
            pca_cur = PCA(n_components=k_pca, svd_solver="full").fit(X_tr_s)
            Z_tr = pca_cur.transform(X_tr_s)
            ridge_pca_cur = RidgeCV(alphas=alphas).fit(Z_tr, y_tr)
            pls_cur = PLSRegression(n_components=k_pls, scale=False).fit(X_tr_s, y_tr)

        try:
            X_te_s = sc_cur.transform(X_te)
            Z_te = pca_cur.transform(X_te_s)
            pca_preds[k] = float(ridge_pca_cur.predict(Z_te)[0])
        except Exception:
            pca_preds[k] = naive_mean_preds[k]

        try:
            X_te_s = sc_cur.transform(X_te)
            pls_preds[k] = float(np.asarray(pls_cur.predict(X_te_s)).reshape(-1)[0])
        except Exception:
            pls_preds[k] = naive_mean_preds[k]

    pca_oos = evaluate_oos_predictions(y_eval, pca_preds, naive_mean_preds)
    pls_oos = evaluate_oos_predictions(y_eval, pls_preds, naive_mean_preds)

    # Fit initial-window (0..init_end) PLS strictly on training set so discovery rankings avoid OOS peeking
    sc_init = StandardScaler()
    X_init_s = sc_init.fit_transform(X_all[:init_end])
    pls_init = PLSRegression(n_components=k_pls, scale=False).fit(X_init_s, y_all[:init_end])

    # Fit final expanding snapshot (0..n) strictly up to last close for tomorrow's (t+1) pre-open projection
    sc_full = StandardScaler()
    X_full_s = sc_full.fit_transform(X_all)
    pca_full = PCA(n_components=k_pca, svd_solver="full").fit(X_full_s)
    Z_full = pca_full.transform(X_full_s)
    ridge_pca_full = RidgeCV(alphas=alphas).fit(Z_full, y_all)
    pls_full = PLSRegression(n_components=k_pls, scale=False).fit(X_full_s, y_all)

    # Assemble genuine next-session (t+1) pre-open candidate vector settled at latest close
    core_next = build_next_session_causal_row(
        factor_df,
        frames=frames or {},
        inputs=inputs or [],
        outputs=outputs or [],
        feature_cols=[c for c in cand_cols if not c.startswith("peer_")],
    )
    next_dt = factor_df.index[-1] + pd.Timedelta(days=1)
    while next_dt.day_of_week >= 5:
        next_dt += pd.Timedelta(days=1)
    next_idx_dt = pd.DatetimeIndex([next_dt])
    if include_macro and macro_rows:
        for m_col, mode_k, cname_m in [
            ("indpro", "pct", "d_iip_lag1m"),
            ("cpi_yoy", "diff", "d_cpi_lag1m"),
            ("repo_rate", "diff_bps", "d_repo_lag1m"),
        ]:
            if cname_m in cand_cols:
                core_next[cname_m] = float(_map_lagged_monthly_feature(next_idx_dt, macro_rows, m_col, mode=mode_k).iloc[0])
        if "term_spread_lag1m" in cand_cols:
            spread_rows = [
                {
                    "month": r.get("month"),
                    "spread": (float(r["yield_10y"]) - float(r["repo_rate"]))
                    if (r.get("yield_10y") is not None and r.get("repo_rate") is not None)
                    else None,
                }
                for r in macro_rows
            ]
            core_next["term_spread_lag1m"] = float(_map_lagged_monthly_feature(next_idx_dt, spread_rows, "spread", mode="level").iloc[0])

    x_next_vec = np.array(
        [[next_peer_vals.get(c, 0.0) if c.startswith("peer_") else core_next.get(c, 0.0) for c in cand_cols]],
        dtype=float,
    )
    x_next_s = sc_full.transform(x_next_vec)
    z_next = pca_full.transform(x_next_s)[0]

    # Enforce deterministic sign convention (largest absolute loading positive) per PC
    comps = pca_full.components_.copy()
    z_latest = z_next.copy()
    pca_slopes = ridge_pca_full.coef_.copy()
    for i in range(k_pca):
        max_idx = int(np.argmax(np.abs(comps[i])))
        if comps[i, max_idx] < 0:
            comps[i] *= -1.0
            z_latest[i] *= -1.0
            pca_slopes[i] *= -1.0

    # Check orthogonality of PCA latent scores
    max_pc_offdiag_corr = 0.0
    if k_pca >= 2:
        cmat = np.corrcoef(Z_full, rowvar=False)
        off = np.abs(cmat - np.eye(k_pca))
        max_pc_offdiag_corr = round(float(np.max(off)), 5)

    next_pca_bps = round(float(ridge_pca_full.intercept_ + np.dot(pca_slopes, z_latest)) * 10000.0, 2)
    next_pls_bps = round(float(np.asarray(pls_full.predict(x_next_s)).reshape(-1)[0]) * 10000.0, 2)

    # Describe each orthogonal latent PCA factor via its top contributing variables
    latent_factors: list[dict[str, Any]] = []
    for i in range(k_pca):
        vec = comps[i]
        order = np.argsort(np.abs(vec))[::-1]
        top_vars = []
        for j in order[:5]:
            fname = cand_cols[int(j)]
            label, cat, in_core = meta_map.get(fname, (fname, "NSE Universe", False))
            top_vars.append(
                {
                    "feature": fname,
                    "label": label,
                    "short_label": _short_label(fname, label),
                    "category": cat,
                    "loading": round(float(vec[int(j)]), 4),
                    "abs_loading": round(float(abs(vec[int(j)])), 4),
                    "in_current_apt": in_core,
                }
            )
        z_col = Z_full[:, i]
        r_full, t_full = _pair_t_stat(z_col, y_all)
        latent_factors.append(
            {
                "id": f"PC{i + 1}",
                "name": _auto_factor_label(top_vars, i + 1),
                "variance_explained_pct": round(float(pca_full.explained_variance_ratio_[i] * 100.0), 2),
                "latest_z_score": round(float(z_latest[i]), 2),
                "ridge_beta_bps": round(float(pca_slopes[i]) * 10000.0, 2),
                "target_corr": round(r_full, 4),
                "target_t_stat": round(t_full, 2),
                "top_variables": top_vars,
            }
        )

    # Candidate Variable Importance Leaderboard (train-only PLS/t-stat vs strict holdout OOS t-stat)
    pls_w0 = np.asarray(pls_init.x_weights_[:, 0], dtype=float)
    pls_coef = np.asarray(pls_init.coef_, dtype=float).reshape(-1)
    max_abs_pls = max(1e-9, float(np.max(np.abs(pls_coef))))

    candidate_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(cand_cols):
        label, cat, in_core = meta_map.get(fname, (fname, "NSE Universe", False))
        x_tr_j = X_all[:init_end, j]
        y_tr_j = y_all[:init_end]
        x_ev_j = X_all[init_end:, j]
        y_ev_j = y_eval

        r_tr, t_tr = _pair_t_stat(x_tr_j, y_tr_j)
        r_ev, t_ev = _pair_t_stat(x_ev_j, y_ev_j)

        # Primary PC this variable loads onto most strongly
        pc_loads = [float(comps[p_i, j]) for p_i in range(k_pca)]
        dom_pc_idx = int(np.argmax(np.abs(pc_loads)))

        candidate_rows.append(
            {
                "feature": fname,
                "label": label,
                "category": cat,
                "in_current_apt": in_core,
                "train_corr": round(r_tr, 4),
                "train_t_stat": round(t_tr, 2),
                "oos_corr": round(r_ev, 4),
                "oos_t_stat": round(t_ev, 2),
                "pls_weight": round(float(pls_w0[j]), 4),
                "pls_norm_importance": round(float(abs(pls_coef[j]) / max_abs_pls) * 100.0, 1),
                "dominant_pc": f"PC{dom_pc_idx + 1}",
                "dominant_pc_loading": round(float(pc_loads[dom_pc_idx]), 4),
                "sign_consistent_oos": bool(r_tr * r_ev > 0 and abs(t_tr) >= 1.2),
            }
        )

    candidate_rows.sort(key=lambda r: (r["pls_norm_importance"], abs(r["oos_t_stat"])), reverse=True)
    new_discoveries = [r for r in candidate_rows if not r["in_current_apt"]]
    new_discoveries.sort(key=lambda r: (abs(r["oos_t_stat"]) + r["pls_norm_importance"] / 50.0), reverse=True)

    # Track max causal |t| across PLS / PCA fits for HLZ trial accounting
    max_abs_t = round(
        max(
            [abs(float(pls_oos.get("cw_stat_vs_zero") or 0.0)), abs(float(pca_oos.get("cw_stat_vs_zero") or 0.0))]
            + [abs(r["train_t_stat"]) for r in candidate_rows]
        ),
        3,
    )

    return {
        "available": True,
        "ticker": sym,
        "n_obs": int(n),
        "n_candidates": int(len(cand_cols)),
        "n_new_candidates": int(len(new_discoveries)),
        "eval_start_date": dates_eval[0].strftime("%Y-%m-%d"),
        "n_eval": int(m),
        "k_pca": int(k_pca),
        "k_pls": int(k_pls),
        "pca_cum_var_pct": round(float(np.sum(pca_full.explained_variance_ratio_) * 100.0), 1),
        "max_pc_offdiag_corr": max_pc_offdiag_corr,
        "max_abs_t": max_abs_t,
        "next_day_pca_bps": next_pca_bps,
        "next_day_pls_bps": next_pls_bps,
        "pca_oos": pca_oos,
        "pls_oos": pls_oos,
        "latent_factors": latent_factors,
        "candidate_rankings": candidate_rows[:30],
        "top_new_discoveries": new_discoveries[:8],
        "method_note": (
            f"Strictly causal t-1 -> t expanding PCA (K={k_pca}, {np.sum(pca_full.explained_variance_ratio_) * 100:.1f}% variance explained) "
            f"& Supervised PLS (K={k_pls}) evaluated across {len(cand_cols)} candidate macro, style, commodity, and lagged NSE peer series."
        ),
    }
