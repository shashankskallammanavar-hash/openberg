"use client";

import React from "react";
import { ArrowUpRight, Award, Calendar, Users, Percent } from "lucide-react";
import type { TerminalBundle } from "@/lib/types";

interface QuantSummaryWidgetProps {
  bundle: TerminalBundle;
  onOpenQuantLab: () => void;
}

function sourceBadge(src: string) {
  if (src === "Live Filing") {
    return "bg-emerald-500/15 text-emerald-300 border-emerald-500/40";
  }
  if (src === "User CSV") {
    return "bg-sky-500/15 text-sky-300 border-sky-500/40";
  }
  return "bg-amber-500/15 text-amber-300 border-amber-500/40";
}

function ratioStatusClass(status: string) {
  switch (status) {
    case "STRONG":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "HEALTHY":
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
    case "WATCH":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    case "WEAK":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    default:
      return "border-slate-600/50 bg-slate-500/10 text-slate-300";
  }
}

export default function QuantSummaryWidget({
  bundle,
  onOpenQuantLab,
}: QuantSummaryWidgetProps) {
  const { fundamental, ratios, models } = bundle;
  const { capm_apt, garch_x, ml_shap, leaderboard, attribution_leaderboard } = models;
  const dowMean = capm_apt.day_of_week_test;
  const dowVol = garch_x.dow_volatility_lr_test;
  const headlineRatioKeys = ["current_ratio", "debt_to_equity", "roce_pct", "roe_pct", "forward_pe", "trailing_pe", "ev_ebitda", "price_to_book"];
  const keyRatios = (ratios?.items ?? [])
    .filter((item) => headlineRatioKeys.includes(item.key))
    .slice(0, 6);

  return (
    <div className="flex h-full flex-col overflow-y-auto p-3 space-y-3 text-xs font-mono">
      {/* Workforce & Tax Fundamentals Scorecard */}
      <div className="grid grid-cols-3 gap-2">
        <div className="rounded border border-[#1C273A] bg-[#0E1522] p-2">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <Users className="h-3 w-3 text-amber-400" /> EMPLOYEES
            </span>
            <span className={`rounded border px-1 py-0.2 text-[9px] ${sourceBadge(fundamental.employees_source)}`}>
              {fundamental.employees_source}
            </span>
          </div>
          <div className="mt-1 text-sm font-bold text-white tabular-nums">
            {fundamental.employees ? fundamental.employees.toLocaleString("en-IN") : "--"}
          </div>
        </div>

        <div className="rounded border border-[#1C273A] bg-[#0E1522] p-2">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span>MEDIAN AGE</span>
            <span className={`rounded border px-1 py-0.2 text-[9px] ${sourceBadge(fundamental.age_source)}`}>
              {fundamental.age_source}
            </span>
          </div>
          <div className="mt-1 text-sm font-bold text-white tabular-nums">
            {fundamental.median_age ? `${fundamental.median_age.toFixed(1)} yrs` : "--"}
          </div>
        </div>

        <div className="rounded border border-[#1C273A] bg-[#0E1522] p-2">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <Percent className="h-3 w-3 text-sky-400" /> EFF. TAX
            </span>
            <span className={`rounded border px-1 py-0.2 text-[9px] ${sourceBadge(fundamental.tax_source)}`}>
              {fundamental.tax_source}
            </span>
          </div>
          <div className="mt-1 flex items-baseline justify-between">
            <span className="text-sm font-bold text-white tabular-nums">
              {fundamental.effective_tax_rate !== null && fundamental.effective_tax_rate !== undefined
                ? `${(fundamental.effective_tax_rate * 100).toFixed(1)}%`
                : "--"}
            </span>
            {fundamental.tax_paid_cr !== null && fundamental.tax_paid_cr !== undefined && (
              <span className="text-[10px] text-slate-400 tabular-nums">
                ₹{fundamental.tax_paid_cr.toLocaleString("en-IN")}Cr
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Financial Ratios & Capital Health Scorecard */}
      {ratios?.available && keyRatios.length > 0 && (
        <div className="rounded border border-[#1C273A] bg-[#0E1522] p-2.5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-[10px]">
            <span className="font-semibold text-amber-300">
              FINANCIAL RATIOS & CAPITAL HEALTH
            </span>
            <div className="flex items-center gap-2">
              <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300 font-semibold tabular-nums">
                {ratios.health_score?.toFixed(0)}/100 · {ratios.health_grade}
              </span>
              <button
                onClick={onOpenQuantLab}
                className="text-sky-400 hover:text-sky-300 flex items-center gap-0.5"
              >
                ALL <ArrowUpRight className="h-3 w-3" />
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
            {keyRatios.map((r) => (
              <div key={r.key} className="rounded border border-[#192335] bg-[#0A101B] px-2 py-1.5">
                <div className="flex items-center justify-between gap-1 text-[9px] text-slate-400">
                  <span className="truncate">{r.label}</span>
                  <span className={`rounded border px-1 py-0 text-[8px] font-semibold ${ratioStatusClass(r.status)}`}>
                    {r.status}
                  </span>
                </div>
                <div className="mt-0.5 text-xs font-bold text-white tabular-nums">
                  {r.formatted}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* MODE 2: Causal Expanding Walk-Forward Forecasts (t-1 -> t vs Naive) */}
      <div className="rounded border border-emerald-500/30 bg-[#0E1522] p-2.5">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-300">
            <Award className="h-3.5 w-3.5" />
            CAUSAL FORECAST VS NAIVE (STRICT t-1 EXPANDING)
          </span>
          <div className="flex items-center gap-2">
            {bundle.models.hlz_audit && (
              <span
                title="Harvey, Liu & Zhu (2016) multiple-testing registry: |t| >= 3.0 hurdle"
                className="rounded border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 text-[9px] text-amber-300 tabular-nums"
              >
                HLZ Trials: {bundle.models.hlz_audit.trial_count} ({bundle.models.hlz_audit.trials_clearing_3} ≥3t)
              </span>
            )}
            <button
              onClick={onOpenQuantLab}
              className="flex items-center gap-0.5 text-[10px] text-sky-400 hover:text-sky-300"
            >
              FULL QUANT LAB <ArrowUpRight className="h-3 w-3" />
            </button>
          </div>
        </div>
        <table className="w-full text-left text-[10px] tabular-nums">
          <thead>
            <tr className="border-b border-[#1C273A] text-slate-500">
              <th className="py-1">MODEL (t-1)</th>
              <th className="py-1 text-right">R² vs 0</th>
              <th className="py-1 text-right">HIT / BASE</th>
              <th className="py-1 text-right">CW p</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#151E2E]">
            {leaderboard.map((row) => {
              const r2z = row.oos_r2_vs_zero ?? row.oos_r2;
              return (
                <tr key={row.model} className="hover:bg-[#131C2D]">
                  <td className="py-1 font-medium text-slate-200">{row.model}</td>
                  <td className={`py-1 text-right font-semibold ${typeof r2z === "number" && r2z > 0 ? "text-emerald-400" : "text-rose-400"}`}>
                    {typeof r2z === "number" ? `${r2z >= 0 ? "+" : ""}${r2z.toFixed(4)}` : "--"}
                  </td>
                  <td className="py-1 text-right text-amber-300">
                    {typeof row.hit_rate_pct === "number"
                      ? `${row.hit_rate_pct.toFixed(1)}/${(row.majority_base_rate_pct ?? 50).toFixed(1)}%`
                      : "--"}
                  </td>
                  <td className="py-1 text-right text-slate-400">
                    {typeof row.cw_p_vs_zero === "number" ? row.cw_p_vs_zero.toFixed(3) : "--"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* MODE 1: Contemporaneous Attribution Fit (Explain Today - Ex-Post) */}
      {attribution_leaderboard && attribution_leaderboard.length > 0 && (
        <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
          <div className="mb-1 flex items-center justify-between text-[10px] text-slate-400">
            <span className="font-semibold text-slate-300">
              EXPLAIN TODAY: DAY-t ATTRIBUTION FIT (EX-POST, NOT FORECAST)
            </span>
          </div>
          <div className="grid grid-cols-2 gap-1.5 text-[10px] tabular-nums">
            {attribution_leaderboard.slice(0, 4).map((row) => (
              <div key={row.model} className="flex items-center justify-between rounded bg-[#0E1522] px-2 py-1">
                <span className="truncate text-slate-400">{row.model}</span>
                <span className="font-semibold text-sky-300">R² {row.oos_r2.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Day of Week Empirical Verdict */}
      <div className="rounded border border-[#1C273A] bg-[#0E1522] p-2.5">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
          <Calendar className="h-3.5 w-3.5 text-amber-400" />
          DOES DAY OF THE WEEK MATTER? (EMPIRICAL TEST)
        </div>
        <div className="mt-1.5 grid grid-cols-1 sm:grid-cols-2 gap-2 text-[10px]">
          <div className="rounded border border-[#192335] bg-[#0A101B] p-2">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">MEAN RETURN F-TEST</span>
              <span className={dowMean?.significant ? "text-emerald-400 font-bold" : "text-slate-400"}>
                p = {dowMean?.p_value?.toFixed(4) ?? "--"}
              </span>
            </div>
            <p className="mt-1 text-slate-300 leading-relaxed">{dowMean?.verdict}</p>
          </div>
          <div className="rounded border border-[#192335] bg-[#0A101B] p-2">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">GARCH VOLATILITY LR-TEST</span>
              <span className={dowVol?.significant ? "text-amber-300 font-bold" : "text-slate-400"}>
                p = {dowVol?.p_value?.toFixed(4) ?? "--"}
              </span>
            </div>
            <p className="mt-1 text-slate-300 leading-relaxed">
              {dowVol?.verdict ?? "Insufficient sample for GARCH LR test."}
            </p>
          </div>
        </div>
      </div>

      {/* Causal Next-Session XGBoost Drivers */}
      {ml_shap.available && (ml_shap.causal_waterfall || ml_shap.latest_waterfall) && (
        <div className="rounded border border-[#1C273A] bg-[#0E1522] p-2.5">
          <div className="mb-1.5 flex items-center justify-between text-[11px]">
            <span className="font-semibold text-violet-300">
              NEXT-SESSION CAUSAL XGBOOST SHAP (t+1 FROM t)
            </span>
            <span className="text-slate-300 tabular-nums">
              E[R_t+1] = {(ml_shap.causal_next_day_xgb_bps ?? 0) >= 0 ? "+" : ""}
              {(ml_shap.causal_next_day_xgb_bps ?? 0).toFixed(1)} bps
            </span>
          </div>
          <div className="space-y-1">
            {(ml_shap.causal_waterfall ?? ml_shap.latest_waterfall ?? []).slice(0, 5).map((item) => {
              const pos = item.shap_bps >= 0;
              const widthPct = Math.min(100, Math.abs(item.shap_bps) * 4.0);
              return (
                <div key={item.feature} className="grid grid-cols-12 items-center gap-2 text-[10px]">
                  <span className="col-span-5 truncate text-slate-300">{item.label}</span>
                  <div className="col-span-5 h-2 rounded bg-[#080D16] overflow-hidden">
                    <div
                      className={`h-full ${pos ? "bg-emerald-500" : "bg-rose-500"}`}
                      style={{ width: `${Math.max(3, widthPct)}%` }}
                    />
                  </div>
                  <span
                    className={`col-span-2 text-right tabular-nums ${
                      pos ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {pos ? "+" : ""}
                    {item.shap_bps.toFixed(1)}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
