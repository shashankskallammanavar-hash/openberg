"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Compass,
  ShieldAlert,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import type { AdvisorResult } from "@/lib/types";

export function AdvisorFullPanel({ advisor }: { advisor: AdvisorResult }) {
  const toneBorder =
    advisor.action_tone === "positive"
      ? "border-emerald-500/40 bg-emerald-500/5"
      : advisor.action_tone === "negative"
      ? "border-rose-500/40 bg-rose-500/5"
      : "border-amber-500/40 bg-amber-500/5";

  const toneBadge =
    advisor.action_tone === "positive"
      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/50"
      : advisor.action_tone === "negative"
      ? "bg-rose-500/20 text-rose-300 border-rose-500/50"
      : "bg-amber-500/20 text-amber-300 border-amber-500/50";

  const fc = advisor.forecast;

  return (
    <div className={`rounded-lg border p-4 font-mono text-xs space-y-4 ${toneBorder}`}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <span className={`rounded border px-2.5 py-1 text-xs font-bold ${toneBadge}`}>
            {advisor.verdict}
          </span>
          {fc ? (
            <span className="text-slate-200 font-semibold tabular-nums">
              Causal Forecast ({fc.model_name}): {fc.expected_next_day_bps >= 0 ? "+" : ""}
              {fc.expected_next_day_bps.toFixed(1)} bps · 80% Error Band:{" "}
              {fc.band_1d_80_low_bps >= 0 ? "+" : ""}
              {fc.band_1d_80_low_bps.toFixed(0)} to {fc.band_1d_80_high_bps >= 0 ? "+" : ""}
              {fc.band_1d_80_high_bps.toFixed(0)} bps
            </span>
          ) : (
            <span className="text-slate-200 font-semibold tabular-nums">
              Point Forecast: {advisor.composite_score >= 0 ? "+" : ""}
              {advisor.composite_score.toFixed(1)} bps
            </span>
          )}
          <span className="text-slate-400 tabular-nums">
            Calibrated Confidence: {advisor.confidence_pct}%
          </span>
        </div>
      </div>

      <p className="text-slate-200 leading-relaxed">{advisor.headline}</p>

      {fc && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 tabular-nums">
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">CAUSAL OOS R² VS ZERO</div>
            <div className={`mt-0.5 font-bold ${fc.oos_r2_vs_zero > 0 ? "text-emerald-400" : "text-rose-400"}`}>
              {fc.oos_r2_vs_zero >= 0 ? "+" : ""}
              {fc.oos_r2_vs_zero.toFixed(4)}
            </div>
          </div>
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">HIT RATE VS MAJORITY BASE</div>
            <div className={`mt-0.5 font-bold ${fc.accuracy_edge_pct > 0 ? "text-emerald-400" : "text-amber-300"}`}>
              {fc.hit_rate_pct.toFixed(1)}% vs {fc.majority_base_rate_pct.toFixed(1)}% ({fc.accuracy_edge_pct >= 0 ? "+" : ""}
              {fc.accuracy_edge_pct.toFixed(1)}%)
            </div>
          </div>
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">CLARK-WEST NESTED TEST</div>
            <div className={`mt-0.5 font-bold ${fc.cw_p_vs_zero < 0.05 ? "text-emerald-400" : "text-slate-200"}`}>
              t = {fc.cw_stat_vs_zero >= 0 ? "+" : ""}
              {fc.cw_stat_vs_zero.toFixed(2)} (p = {fc.cw_p_vs_zero.toFixed(3)})
            </div>
          </div>
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">95% EMPIRICAL OOS BAND</div>
            <div className="mt-0.5 font-bold text-slate-200">
              {fc.band_1d_95_low_bps >= 0 ? "+" : ""}
              {fc.band_1d_95_low_bps.toFixed(0)} to {fc.band_1d_95_high_bps >= 0 ? "+" : ""}
              {fc.band_1d_95_high_bps.toFixed(0)} bps
            </div>
          </div>
        </div>
      )}

      {advisor.sizing && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 tabular-nums">
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">VOL-ADJUSTED SIZING (NON-DIRECTIONAL)</div>
            <div className="mt-0.5 font-bold text-amber-300">{advisor.sizing.allocation_tier}</div>
          </div>
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">GARCH COND. VOL</div>
            <div className="mt-0.5 font-bold text-violet-300">{advisor.sizing.cond_vol_ann_pct.toFixed(1)}% ann.</div>
          </div>
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">1-DAY 95% VaR</div>
            <div className="mt-0.5 font-bold text-rose-400">{advisor.sizing.daily_var_95_pct.toFixed(2)}%</div>
          </div>
          <div className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5">
            <div className="text-[10px] text-slate-400">20-DAY 90% VOL ENVELOPE</div>
            <div className="mt-0.5 font-bold text-slate-200">
              ₹{advisor.sizing.band_20d_low.toLocaleString("en-IN")} – ₹{advisor.sizing.band_20d_high.toLocaleString("en-IN")}
            </div>
          </div>
        </div>
      )}

      {/* Uncoupled Research Dimensions */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
        {advisor.pillars.map((p) => {
          const pillCls =
            p.signal === "Bullish"
              ? "text-emerald-300 border-emerald-500/40 bg-emerald-500/15"
              : p.signal === "Bearish"
              ? "text-rose-300 border-rose-500/40 bg-rose-500/15"
              : "text-slate-300 border-slate-600/40 bg-slate-700/30";
          return (
            <div
              key={p.name}
              className="rounded border border-[#1C273A] bg-[#0B111B] p-2.5 space-y-1.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-slate-200 truncate">{p.name}</span>
                <span className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] tabular-nums ${pillCls}`}>
                  {p.score >= 0 && !p.unit?.includes("/") ? "+" : ""}
                  {p.score.toFixed(1)} {p.unit ?? ""}
                </span>
              </div>
              {p.mode && (
                <div className="text-[9px] uppercase tracking-wider text-amber-400/80">
                  MODE: {p.mode}
                </div>
              )}
              <p className="text-[11px] text-slate-400 leading-snug">{p.rationale}</p>
            </div>
          );
        })}
      </div>

      {/* Playbook & Risk Controls */}
      <div className="rounded border border-[#1C273A] bg-[#0B111B] p-3 space-y-1.5">
        <div className="text-[11px] font-semibold text-amber-300">
          CAUSAL DIAGNOSTICS & RISK CONTROLS
        </div>
        <ul className="space-y-1 text-[11px] text-slate-300 list-disc list-inside">
          {advisor.playbook.map((line, i) => (
            <li key={i} className="leading-snug">
              {line}
            </li>
          ))}
        </ul>
      </div>

      <div className="flex items-center gap-2 text-[10px] text-slate-500">
        <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-slate-400" />
        <span>{advisor.disclaimer}</span>
      </div>
    </div>
  );
}

export default function AdvisorBanner({ advisor }: { advisor: AdvisorResult }) {
  const [expanded, setExpanded] = useState(false);

  const toneBar =
    advisor.action_tone === "positive"
      ? "border-emerald-500/35 bg-emerald-950/20"
      : advisor.action_tone === "negative"
      ? "border-rose-500/35 bg-rose-950/20"
      : "border-amber-500/35 bg-amber-950/20";

  const toneBadge =
    advisor.action_tone === "positive"
      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
      : advisor.action_tone === "negative"
      ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
      : "bg-amber-500/20 text-amber-300 border-amber-500/40";

  const Icon =
    advisor.action_tone === "positive"
      ? TrendingUp
      : advisor.action_tone === "negative"
      ? TrendingDown
      : AlertTriangle;

  const fc = advisor.forecast;

  return (
    <div className={`border-b px-4 py-2 font-mono text-xs ${toneBar}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2.5 min-w-0 flex-1">
          <span className="flex items-center gap-1 text-[11px] font-semibold text-slate-300 shrink-0">
            <Compass className="h-3.5 w-3.5 text-amber-400" />
            CAUSAL SIGNAL:
          </span>
          <span className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-bold shrink-0 ${toneBadge}`}>
            <Icon className="h-3 w-3" />
            {advisor.verdict}
          </span>
          <span className="rounded bg-[#111927] px-1.5 py-0.5 text-[11px] text-slate-200 tabular-nums shrink-0">
            {fc
              ? `Next-Day ${fc.expected_next_day_bps >= 0 ? "+" : ""}${fc.expected_next_day_bps.toFixed(1)} bps (${fc.band_1d_80_low_bps.toFixed(0)}..${fc.band_1d_80_high_bps.toFixed(0)}) · Conf ${advisor.confidence_pct}%`
              : `Fcst ${advisor.composite_score.toFixed(1)} bps · Conf ${advisor.confidence_pct}%`}
          </span>
          <span className="hidden lg:inline truncate text-[11px] text-slate-300">
            {advisor.headline}
          </span>
        </div>

        <button
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-1 rounded border border-[#26344C] bg-[#0B111B] px-2.5 py-1 text-[11px] text-amber-300 hover:border-amber-500/50 shrink-0"
        >
          <span>{expanded ? "HIDE AUDIT" : `WHY? ${advisor.pillars.length}-AXIS AUDIT`}</span>
          {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </button>
      </div>

      {expanded && (
        <div className="mt-3">
          <AdvisorFullPanel advisor={advisor} />
        </div>
      )}
    </div>
  );
}
