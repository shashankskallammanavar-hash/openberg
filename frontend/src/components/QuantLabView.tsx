"use client";

import React, { useEffect, useState } from "react";
import { Activity, Award, BarChart3, Calendar, Compass, GitBranch, Landmark, Layers, LineChart, Sparkles } from "lucide-react";
import type { BacktestResult, FamaMacBethResult, MacroAptResult, TerminalBundle } from "@/lib/types";
import { fetchFamaMacBeth } from "@/lib/api";
import { AdvisorFullPanel } from "@/components/AdvisorBanner";

interface QuantLabViewProps {
  bundle: TerminalBundle;
  onJumpTicker: (t: string) => void;
}

type SubTab = "verdict" | "apt" | "ratios" | "macro" | "var" | "fama" | "event" | "shap" | "backtest";

export default function QuantLabView({ bundle, onJumpTicker }: QuantLabViewProps) {
  const [tab, setTab] = useState<SubTab>("apt");
  const [fm, setFm] = useState<FamaMacBethResult | null>(null);
  const [fmError, setFmError] = useState<string | null>(null);
  const [scatterX, setScatterX] = useState<"median_age" | "employees" | "effective_tax_rate_pct" | "beta_mkt">("median_age");
  const [scatterY, setScatterY] = useState<"ann_return_pct" | "pe_ratio">("ann_return_pct");

  const fmLoading = tab === "fama" && fm === null && fmError === null;

  useEffect(() => {
    if (tab !== "fama" || fm !== null || fmError !== null) return;
    let cancelled = false;
    fetchFamaMacBeth({
      period: bundle.period,
      rf: bundle.rf_annual,
      target: bundle.ticker,
    })
      .then((res) => {
        if (!cancelled) setFm(res);
      })
      .catch((err) => {
        if (!cancelled) setFmError(err instanceof Error ? err.message : "Failed to load Fama-MacBeth.");
      });
    return () => {
      cancelled = true;
    };
  }, [tab, fm, fmError, bundle.period, bundle.rf_annual, bundle.ticker]);

  const { capm_apt, macro_apt, var: varRes, event_study, garch_x, ml_shap, leaderboard, backtest } = bundle.models;
  const ratios = bundle.ratios;

  return (
    <div className="p-4 max-w-7xl mx-auto space-y-4 font-mono text-xs">
      {/* Model Leaderboard Strip */}
      <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-bold text-amber-300">
            <Award className="h-4 w-4" />
            80/20 WALK-FORWARD OUT-OF-SAMPLE MODEL COMPARISON ({bundle.ticker})
          </span>
          <span className="text-[11px] text-slate-400">
            N = {capm_apt.n_obs ?? "--"} trading days · OOS split {capm_apt.split_date ?? "--"}
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 tabular-nums">
          {leaderboard.map((m) => (
            <div
              key={m.model}
              className="rounded border border-[#1D283A] bg-[#0E1522] p-2.5"
            >
              <div className="truncate text-[10px] text-slate-400" title={m.model}>
                {m.model}
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span
                  className={`text-sm font-bold ${
                    m.oos_r2 > 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  R² {m.oos_r2.toFixed(3)}
                </span>
                <span className="text-[11px] text-amber-300">{m.hit_rate_pct.toFixed(1)}% hit</span>
              </div>
              <div className="mt-0.5 text-[10px] text-slate-500">
                RMSE {m.rmse_bps.toFixed(1)} bps
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-[#1C273A] bg-[#0B111B] p-1.5">
        {[
          { id: "verdict", label: "Investment Verdict & Thesis", icon: Compass },
          { id: "apt", label: "CAPM vs Extended APT & Weekday", icon: BarChart3 },
          { id: "ratios", label: "Financial Ratios & Health", icon: Layers },
          { id: "macro", label: "Monthly Macro-APT (Repo & CPI)", icon: Landmark },
          { id: "var", label: "Production-Network VAR (Lead-Lag)", icon: GitBranch },
          { id: "fama", label: "Fama-MacBeth (Employees / Age / Tax)", icon: Layers },
          { id: "event", label: "Event Study CAR & GJR-GARCH-X", icon: Activity },
          { id: "shap", label: "XGBoost + TreeSHAP Attribution", icon: Sparkles },
          { id: "backtest", label: "OOS Strategy Backtest (Net 10bps)", icon: LineChart },
        ].map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setTab(item.id as SubTab)}
              className={`flex items-center gap-1.5 rounded px-3 py-1.5 transition ${
                active
                  ? "bg-amber-500/20 text-amber-300 border border-amber-500/40 font-bold"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {item.label}
            </button>
          );
        })}
      </div>

      {/* TAB 0: INVESTMENT VERDICT & THESIS */}
      {tab === "verdict" && bundle.models.advisor && (
        <AdvisorFullPanel advisor={bundle.models.advisor} />
      )}

      {/* TAB 1: CAPM vs Extended APT & Weekday */}
      {tab === "apt" && capm_apt.apt && capm_apt.capm && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
              <div className="text-[10px] text-slate-400">CLASSICAL CAPM</div>
              <div className="mt-1 flex items-baseline gap-3 tabular-nums">
                <span className="text-lg font-bold text-sky-300">
                  β = {capm_apt.capm.beta_market.toFixed(3)}
                </span>
                <span className="text-slate-400">
                  R² = {(capm_apt.capm.r2 * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
                α (Ann.) = {capm_apt.capm.alpha_ann_pct.toFixed(2)}% · t = {capm_apt.capm.beta_t_stat}
              </div>
            </div>

            <div className="rounded-lg border border-amber-500/40 bg-[#0B111B] p-3">
              <div className="text-[10px] text-amber-400">EXTENDED SUPPLY-CHAIN APT</div>
              <div className="mt-1 flex items-baseline gap-3 tabular-nums">
                <span className="text-lg font-bold text-emerald-400">
                  R² = {(capm_apt.apt.r2 * 100).toFixed(1)}%
                </span>
                <span className="text-slate-300">
                  Adj R² = {(capm_apt.apt.adj_r2 * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
                α (Ann.) = {capm_apt.apt.alpha_ann_pct.toFixed(2)}% · F = {capm_apt.apt.f_stat} (p={capm_apt.apt.f_pvalue})
              </div>
              {capm_apt.apt.pruned_oos_note && (
                <div className="mt-1 text-[10px] text-amber-200/80">
                  OOS Pruner: {capm_apt.apt.pruned_oos_note}
                </div>
              )}
            </div>

            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
              <div className="flex items-center gap-1.5 text-[10px] text-slate-400">
                <Calendar className="h-3.5 w-3.5 text-amber-400" />
                WEEKDAY MEAN RETURN F-TEST
              </div>
              <div className="mt-1 text-sm font-bold text-slate-200 tabular-nums">
                F = {capm_apt.day_of_week_test?.f_stat} · p = {capm_apt.day_of_week_test?.p_value}
              </div>
              <p className="mt-1 text-[10px] text-slate-400 leading-snug">
                {capm_apt.day_of_week_test?.verdict}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Coefficients Table */}
            <div className="lg:col-span-8 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 overflow-x-auto">
              <div className="mb-2 font-semibold text-amber-300">
                EXTENDED APT PARAMETERS (NEWEY-WEST HAC ROBUST SE, MAXLAGS=5)
              </div>
              <table className="w-full text-left text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-[#1C273A] text-slate-400">
                    <th className="py-1.5">FACTOR</th>
                    <th className="py-1.5 text-right">BETA / COEF</th>
                    <th className="py-1.5 text-right">HAC SE</th>
                    <th className="py-1.5 text-right">t-STAT</th>
                    <th className="py-1.5 text-right">p-VALUE</th>
                    <th className="py-1.5 text-right">VIF</th>
                    <th className="py-1.5 text-center">SIG</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#141D2D]">
                  {capm_apt.apt.coefficients.map((c) => (
                    <tr key={c.factor} className="hover:bg-[#101827]">
                      <td className="py-1.5 text-slate-200">{c.label}</td>
                      <td
                        className={`py-1.5 text-right font-semibold ${
                          c.beta >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {c.beta.toFixed(4)}
                      </td>
                      <td className="py-1.5 text-right text-slate-400">{c.std_err.toFixed(4)}</td>
                      <td className="py-1.5 text-right text-slate-200">{c.t_stat.toFixed(2)}</td>
                      <td
                        className={`py-1.5 text-right ${
                          c.p_value < 0.05 ? "text-amber-300 font-bold" : "text-slate-400"
                        }`}
                      >
                        {c.p_value.toFixed(4)}
                      </td>
                      <td className="py-1.5 text-right text-slate-400">
                        {c.vif !== null && c.vif !== undefined ? c.vif.toFixed(2) : "--"}
                      </td>
                      <td className="py-1.5 text-center">
                        {c.significant_5pct ? (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                            5%
                          </span>
                        ) : (
                          <span className="text-slate-600">-</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Weekday Profile */}
            <div className="lg:col-span-4 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-3">
              <div className="font-semibold text-amber-300">
                MONDAY–FRIDAY RETURN & VOL PROFILE
              </div>
              <div className="space-y-2 tabular-nums">
                {(capm_apt.weekday_stats ?? []).map((w) => {
                  const pos = w.mean_bps >= 0;
                  const bar = Math.min(100, Math.abs(w.mean_bps) * 4);
                  return (
                    <div key={w.day} className="rounded border border-[#192335] bg-[#0E1522] p-2">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-bold text-slate-200">{w.day}</span>
                        <span className={pos ? "text-emerald-400" : "text-rose-400"}>
                          {pos ? "+" : ""}
                          {w.mean_bps.toFixed(1)} bps/day
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 rounded bg-[#070B12] overflow-hidden">
                        <div
                          className={`h-full ${pos ? "bg-emerald-500" : "bg-rose-500"}`}
                          style={{ width: `${Math.max(4, bar)}%` }}
                        />
                      </div>
                      <div className="mt-1 flex justify-between text-[10px] text-slate-400">
                        <span>Ann Vol: {w.vol_ann_pct.toFixed(1)}%</span>
                        <span>Win: {w.pos_pct.toFixed(0)}% (n={w.count})</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Rolling 120-Day Betas & Regularized OOS Comparison */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-8 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
              <div className="mb-2 font-semibold text-amber-300">
                TIME-VARYING ROLLING {capm_apt.rolling_window_days ?? 120}-DAY FACTOR BETAS
              </div>
              <RollingBetasSvgChart
                betas={capm_apt.rolling_betas ?? []}
                windowDays={capm_apt.rolling_window_days ?? 120}
              />
            </div>
            <div className="lg:col-span-4 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2.5">
              <div className="font-semibold text-amber-300">
                OOS GENERALIZATION UPGRADES (80/20 SPLIT)
              </div>
              {[
                { label: "Pruned Supply-Chain APT", oos: capm_apt.apt.oos, accent: "text-violet-300" },
                { label: "ElasticNet APT (L1/L2)", oos: capm_apt.apt.elasticnet_oos, accent: "text-sky-300" },
                { label: `Adaptive Rolling APT (${capm_apt.rolling_window_days ?? 120}D)`, oos: capm_apt.apt.rolling_oos, accent: "text-teal-300" },
                { label: "CAPM Baseline", oos: capm_apt.capm.oos, accent: "text-slate-300" },
              ]
                .filter((row) => row.oos != null)
                .map((row) => (
                  <div key={row.label} className="rounded border border-[#192335] bg-[#0E1522] p-2 tabular-nums">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className={`font-semibold ${row.accent}`}>{row.label}</span>
                      <span className={row.oos!.oos_r2 > 0 ? "text-emerald-400 font-bold" : "text-rose-400 font-bold"}>
                        R² {row.oos!.oos_r2.toFixed(4)}
                      </span>
                    </div>
                    <div className="mt-1 flex justify-between text-[10px] text-slate-400">
                      <span>RMSE: {row.oos!.rmse_bps.toFixed(1)} bps</span>
                      <span>Hit Rate: {row.oos!.hit_rate_pct.toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB: FINANCIAL RATIOS & CAPITAL HEALTH */}
      {tab === "ratios" && (
        <div className="space-y-4">
          {!ratios?.available ? (
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-6 text-center text-slate-400">
              {ratios?.reason ?? "Financial statement ratios unavailable for this ticker."}
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
                <div className="rounded-lg border border-amber-500/40 bg-[#0B111B] p-3">
                  <div className="text-[10px] text-amber-400">FUNDAMENTAL HEALTH SCORE</div>
                  <div className="mt-1 text-xl font-bold text-white tabular-nums">
                    {ratios.health_score?.toFixed(1)} <span className="text-xs font-normal text-slate-400">/ 100</span>
                  </div>
                  <div className="mt-1 text-[11px] font-semibold text-emerald-300">
                    {ratios.health_grade}
                  </div>
                </div>
                <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
                  <div className="text-[10px] text-slate-400">STRONG SIGNALS</div>
                  <div className="mt-1 text-xl font-bold text-emerald-400 tabular-nums">
                    {ratios.strong_count ?? 0}
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    Metrics beating institutional threshold
                  </div>
                </div>
                <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
                  <div className="text-[10px] text-slate-400">WATCH / WEAK FLAGS</div>
                  <div className="mt-1 text-xl font-bold text-amber-300 tabular-nums">
                    {ratios.watch_weak_count ?? 0}
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    Valuation or balance-sheet cautions
                  </div>
                </div>
                <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
                  <div className="text-[10px] text-slate-400">NSE UNIVERSE MEDIAN P/E</div>
                  <div className="mt-1 text-xl font-bold text-sky-300 tabular-nums">
                    {ratios.peer_median_pe ? `${ratios.peer_median_pe.toFixed(1)}x` : "--"}
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    Relative valuation benchmark
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 overflow-x-auto">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-semibold text-amber-300">
                    CORPORATE LIQUIDITY, CAPITAL, EFFICIENCY & VALUATION SCORECARD
                  </span>
                  <span className="text-[10px] text-slate-400">
                    Banks/NBFCs mark non-applicable working-capital / EV metrics as INFO
                  </span>
                </div>
                <table className="w-full text-left text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-[#1C273A] text-slate-400">
                      <th className="py-1.5">CATEGORY</th>
                      <th className="py-1.5">RATIO</th>
                      <th className="py-1.5 text-right">VALUE</th>
                      <th className="py-1.5 text-center">STATUS</th>
                      <th className="py-1.5">BENCHMARK RULE</th>
                      <th className="py-1.5">INTERPRETATION</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#141D2D]">
                    {ratios.items.map((item) => {
                      const badge =
                        item.status === "STRONG"
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                          : item.status === "HEALTHY"
                          ? "border-sky-500/40 bg-sky-500/15 text-sky-300"
                          : item.status === "WATCH"
                          ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
                          : item.status === "WEAK"
                          ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                          : "border-slate-600/50 bg-slate-500/10 text-slate-300";
                      return (
                        <tr key={item.key} className="hover:bg-[#101827]">
                          <td className="py-2 text-slate-400">{item.category}</td>
                          <td className="py-2 font-medium text-slate-200">{item.label}</td>
                          <td className="py-2 text-right font-bold text-white">{item.formatted}</td>
                          <td className="py-2 text-center">
                            <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${badge}`}>
                              {item.status}
                            </span>
                          </td>
                          <td className="py-2 text-slate-400">{item.benchmark}</td>
                          <td className="py-2 text-slate-300">{item.note}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 2: PRODUCTION-NETWORK VAR */}
      {tab === "var" && (
        <div className="space-y-4">
          {!varRes.available ? (
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-6 text-center text-slate-400">
              {varRes.reason}
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-5 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
                <div className="mb-2 font-semibold text-amber-300">
                  GRANGER CAUSALITY F-TESTS (VAR LAG ORDER = {varRes.lag_order})
                </div>
                <table className="w-full text-left text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-[#1C273A] text-slate-400">
                      <th className="py-1.5">DIRECTION</th>
                      <th className="py-1.5 text-right">F-STAT</th>
                      <th className="py-1.5 text-right">p-VAL</th>
                      <th className="py-1.5 text-center">VERDICT</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#141D2D]">
                    {(varRes.causality ?? []).map((c) => (
                      <tr key={c.pair} className="hover:bg-[#101827]">
                        <td className="py-1.5 text-slate-200">{c.pair}</td>
                        <td className="py-1.5 text-right text-slate-300">{c.f_stat.toFixed(2)}</td>
                        <td
                          className={`py-1.5 text-right ${
                            c.significant_5pct ? "text-emerald-400 font-bold" : "text-slate-400"
                          }`}
                        >
                          {c.p_value.toFixed(4)}
                        </td>
                        <td className="py-1.5 text-center">
                          {c.significant_5pct ? (
                            <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                              CAUSES (5%)
                            </span>
                          ) : c.significant_10pct ? (
                            <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                              10%
                            </span>
                          ) : (
                            <span className="text-slate-600">NO</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="lg:col-span-7 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-semibold text-amber-300">
                    10-DAY CUMULATIVE IMPULSE RESPONSE TO 1-SD SHOCK (BPS)
                  </span>
                  <div className="flex items-center gap-3 text-[10px]">
                    <span className="text-emerald-400">● Inputs</span>
                    <span className="text-sky-400">● Outputs</span>
                    <span className="text-amber-400">● News</span>
                  </div>
                </div>
                <IrfSvgChart data={varRes.irf ?? []} />
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: FAMA-MACBETH */}
      {tab === "fama" && (
        <div className="space-y-4">
          {fmLoading ? (
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-8 text-center text-amber-300">
              Estimating Pass-1 betas & Pass-2 monthly cross-sectional regressions across 24 NSE firms...
            </div>
          ) : !fm || !fm.available ? (
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-6 text-center text-slate-400">
              {fm?.reason ?? "Unavailable"}
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-6 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-amber-300">
                    FAMA-MACBETH TWO-PASS RISK PREMIA (λ)
                  </span>
                  <span className="text-[10px] text-slate-400">
                    {fm.n_firms} NSE firms · {fm.n_months} months · Avg R² {((fm.avg_monthly_r2 ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <table className="w-full text-left text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-[#1C273A] text-slate-400">
                      <th className="py-1.5">CHARACTERISTIC</th>
                      <th className="py-1.5 text-right">λ (%/MO)</th>
                      <th className="py-1.5 text-right">λ (%/YR)</th>
                      <th className="py-1.5 text-right">t-STAT</th>
                      <th className="py-1.5 text-right">p-VAL</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#141D2D]">
                    {(fm.premia ?? []).map((p) => (
                      <tr key={p.factor} className="hover:bg-[#101827]">
                        <td className="py-1.5 text-slate-200">{p.label}</td>
                        <td
                          className={`py-1.5 text-right font-semibold ${
                            p.lambda_monthly_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {p.lambda_monthly_pct.toFixed(3)}%
                        </td>
                        <td className="py-1.5 text-right text-slate-300">
                          {p.lambda_annual_pct.toFixed(2)}%
                        </td>
                        <td className="py-1.5 text-right text-slate-300">{p.t_stat.toFixed(2)}</td>
                        <td
                          className={`py-1.5 text-right ${
                            p.significant_10pct ? "text-amber-300 font-bold" : "text-slate-400"
                          }`}
                        >
                          {p.p_value.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                {fm.valuation_pe_regression && (
                  <div className="rounded border border-[#192335] bg-[#0E1522] p-2.5 text-[11px]">
                    <div className="font-semibold text-sky-300 mb-1">
                      CROSS-SECTIONAL P/E VALUATION MULTIPLE FIT (R² = {(fm.valuation_pe_regression.r2 * 100).toFixed(1)}%, n={fm.valuation_pe_regression.n_firms})
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                      {fm.valuation_pe_regression.effects.map((ef) => (
                        <div key={ef.factor} className="flex justify-between text-slate-300">
                          <span>{ef.factor}:</span>
                          <span className="tabular-nums">
                            {ef.coef_pe_points >= 0 ? "+" : ""}
                            {ef.coef_pe_points.toFixed(2)}x (p={ef.p_value.toFixed(2)})
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="lg:col-span-6 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-amber-300">
                    PEER UNIVERSE SCATTER ({bundle.ticker} HIGHLIGHTED)
                  </span>
                  <div className="flex items-center gap-1.5 text-[10px]">
                    <select
                      value={scatterX}
                      onChange={(e) => setScatterX(e.target.value as typeof scatterX)}
                      className="rounded border border-[#243248] bg-[#070B12] px-1.5 py-0.5 text-slate-200"
                    >
                      <option value="median_age">X: Median Age</option>
                      <option value="employees">X: Employees</option>
                      <option value="effective_tax_rate_pct">X: Eff. Tax %</option>
                      <option value="beta_mkt">X: Market Beta</option>
                    </select>
                    <select
                      value={scatterY}
                      onChange={(e) => setScatterY(e.target.value as typeof scatterY)}
                      className="rounded border border-[#243248] bg-[#070B12] px-1.5 py-0.5 text-slate-200"
                    >
                      <option value="ann_return_pct">Y: Ann Return %</option>
                      <option value="pe_ratio">Y: P/E Ratio</option>
                    </select>
                  </div>
                </div>
                <PeerScatterSvg
                  peers={fm.peers ?? []}
                  xKey={scatterX}
                  yKey={scatterY}
                  onPick={onJumpTicker}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 4: EVENT STUDY & GARCH-X */}
      {tab === "event" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-6 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-3">
            <div className="font-semibold text-amber-300">
              EVENT STUDY: CUMULATIVE ABNORMAL RETURN CAR[-5, +10] (%)
            </div>
            {event_study.available && event_study.buckets ? (
              <>
                <CarSvgChart buckets={event_study.buckets} />
                <table className="w-full text-left text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-[#1C273A] text-slate-400">
                      <th className="py-1">EVENT CATEGORY</th>
                      <th className="py-1 text-right">EVENTS</th>
                      <th className="py-1 text-right">DAY 0 AR</th>
                      <th className="py-1 text-right">CAR [0,+3]</th>
                      <th className="py-1 text-right">CAR [-5,+10]</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#141D2D]">
                    {Object.entries(event_study.buckets).map(([k, b]) => (
                      <tr key={k}>
                        <td className="py-1 text-slate-200">{k}</td>
                        <td className="py-1 text-right text-slate-400">{b.n_events}</td>
                        <td className={`py-1 text-right ${b.car_0_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                          {b.car_0_pct.toFixed(2)}%
                        </td>
                        <td className={`py-1 text-right ${b.car_0_3_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                          {b.car_0_3_pct.toFixed(2)}%
                        </td>
                        <td className={`py-1 text-right font-bold ${b.car_full_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                          {b.car_full_pct.toFixed(2)}% (t={b.t_stat.toFixed(1)})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            ) : (
              <div className="p-4 text-slate-400">{event_study.reason ?? "No aligned events."}</div>
            )}
          </div>

          <div className="lg:col-span-6 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-3">
            <div className="font-semibold text-amber-300">
              GJR-GARCH(1,1)-X: NEWS ASYMMETRY & WEEKDAY VOLATILITY
            </div>
            {garch_x.available ? (
              <>
                <div className="grid grid-cols-4 gap-2 text-center tabular-nums">
                  <div className="rounded border border-[#192335] bg-[#0E1522] p-2">
                    <div className="text-[10px] text-slate-400">ARCH α</div>
                    <div className="text-sm font-bold text-slate-100">{garch_x.alpha_arch}</div>
                  </div>
                  <div className="rounded border border-[#192335] bg-[#0E1522] p-2">
                    <div className="text-[10px] text-slate-400">ASYMMETRY γ</div>
                    <div className="text-sm font-bold text-rose-300">{garch_x.gamma_asymmetry}</div>
                  </div>
                  <div className="rounded border border-[#192335] bg-[#0E1522] p-2">
                    <div className="text-[10px] text-slate-400">GARCH β</div>
                    <div className="text-sm font-bold text-slate-100">{garch_x.beta_garch}</div>
                  </div>
                  <div className="rounded border border-[#192335] bg-[#0E1522] p-2">
                    <div className="text-[10px] text-slate-400">COND VOL</div>
                    <div className="text-sm font-bold text-violet-300">{garch_x.latest_cond_vol_ann_pct}%</div>
                  </div>
                </div>

                <div className="rounded border border-amber-500/30 bg-amber-500/10 p-2 text-[11px] text-amber-200">
                  {garch_x.dow_volatility_lr_test?.verdict}
                </div>

                <div className="grid grid-cols-5 gap-2 tabular-nums">
                  {(garch_x.weekday_cond_vol ?? []).map((w) => (
                    <div key={w.day} className="rounded border border-[#192335] bg-[#0E1522] p-2 text-center">
                      <div className="text-[10px] text-slate-400">{w.day.slice(0, 3).toUpperCase()}</div>
                      <div className="mt-0.5 font-bold text-violet-300">{w.cond_vol_ann_pct}%</div>
                    </div>
                  ))}
                </div>

                <div className="space-y-1">
                  <div className="text-[10px] text-slate-400">EXOGENOUS VARIANCE SHIFTERS (DAILY %²)</div>
                  <div className="grid grid-cols-2 gap-1.5 text-[11px] tabular-nums">
                    {(garch_x.exog_variance_effects ?? []).map((e) => (
                      <div key={e.factor} className="flex justify-between rounded bg-[#0E1522] px-2 py-1">
                        <span className="text-slate-300">{e.factor}</span>
                        <span className={e.variance_shift >= 0 ? "text-amber-300" : "text-emerald-400"}>
                          {e.variance_shift >= 0 ? "+" : ""}
                          {e.variance_shift.toFixed(4)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <div className="p-4 text-slate-400">{garch_x.reason}</div>
            )}
          </div>
        </div>
      )}

      {/* TAB 5: XGBOOST + SHAP */}
      {tab === "shap" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {!ml_shap.available ? (
            <div className="lg:col-span-12 rounded-lg border border-[#1C273A] bg-[#0B111B] p-6 text-center text-slate-400">
              {ml_shap.reason}
            </div>
          ) : (
            <>
              <div className="lg:col-span-6 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2.5">
                <div className="font-semibold text-amber-300">
                  GLOBAL TREESHAP FEATURE IMPORTANCE (MEAN |SHAP| IN BPS)
                </div>
                <div className="space-y-1.5 tabular-nums">
                  {(ml_shap.global_importance ?? []).map((f) => {
                    const maxVal = Math.max(1, ml_shap.global_importance?.[0]?.mean_abs_shap_bps ?? 1);
                    const pct = (f.mean_abs_shap_bps / maxVal) * 100;
                    return (
                      <div key={f.feature} className="grid grid-cols-12 items-center gap-2 text-[11px]">
                        <span className="col-span-6 truncate text-slate-300">{f.label}</span>
                        <div className="col-span-4 h-2.5 rounded bg-[#070B12] overflow-hidden">
                          <div className="h-full bg-amber-400" style={{ width: `${Math.max(3, pct)}%` }} />
                        </div>
                        <span className="col-span-2 text-right text-amber-300">
                          {f.mean_abs_shap_bps.toFixed(1)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="lg:col-span-6 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-violet-300">
                    LATEST DAY WATERFALL ({ml_shap.latest_date})
                  </span>
                  <span className="text-slate-300 tabular-nums">
                    Base {ml_shap.base_value_bps?.toFixed(1)} → Pred{" "}
                    <strong className="text-white">{ml_shap.latest_pred_bps?.toFixed(1)} bps</strong>
                  </span>
                </div>
                <div className="space-y-1.5 tabular-nums">
                  {(ml_shap.latest_waterfall ?? []).map((w) => {
                    const pos = w.shap_bps >= 0;
                    const pct = Math.min(100, Math.abs(w.shap_bps) * 2.5);
                    return (
                      <div key={w.feature} className="grid grid-cols-12 items-center gap-2 text-[11px]">
                        <span className="col-span-6 truncate text-slate-300">{w.label}</span>
                        <div className="col-span-4 h-2.5 rounded bg-[#070B12] overflow-hidden">
                          <div
                            className={`h-full ${pos ? "bg-emerald-500" : "bg-rose-500"}`}
                            style={{ width: `${Math.max(3, pct)}%` }}
                          />
                        </div>
                        <span className={`col-span-2 text-right ${pos ? "text-emerald-400" : "text-rose-400"}`}>
                          {pos ? "+" : ""}
                          {w.shap_bps.toFixed(1)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      )}
      {/* TAB: MONTHLY CHEN-ROLL-ROSS MACRO-APT */}
      {tab === "macro" && (
        <div className="space-y-4">
          {!macro_apt || !macro_apt.available ? (
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-6 text-center text-slate-400">
              {macro_apt?.reason ?? "Monthly Macro-APT unavailable."}
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
                <div className="rounded-lg border border-amber-500/40 bg-[#0B111B] p-3">
                  <div className="text-[10px] text-amber-400">CHEN-ROLL-ROSS MONTHLY FIT</div>
                  <div className="mt-1 flex items-baseline gap-3 tabular-nums">
                    <span className="text-lg font-bold text-emerald-400">
                      R² = {((macro_apt.r2 ?? 0) * 100).toFixed(1)}%
                    </span>
                    <span className="text-slate-400">
                      Adj {((macro_apt.adj_r2 ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    {macro_apt.n_months} months ({macro_apt.start_month} → {macro_apt.end_month})
                  </div>
                </div>

                <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
                  <div className="text-[10px] text-slate-400">MONETARY & CPI JOINT F-TEST</div>
                  <div className="mt-1 text-base font-bold text-slate-200 tabular-nums">
                    F = {macro_apt.macro_joint_test?.f_stat ?? 0} · p = {macro_apt.macro_joint_test?.p_value ?? 1}
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    Tests joint significance of ΔRepo, Term Spread & ΔCPI
                  </div>
                </div>

                <div className="md:col-span-2 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
                  <div className="text-[10px] text-slate-400">ESTIMATED MACRO EXPOSURE PROFILE</div>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {(macro_apt.profile_tags ?? []).map((tag) => (
                      <span
                        key={tag}
                        className="rounded border border-sky-500/40 bg-sky-500/15 px-2 py-0.5 text-[11px] text-sky-300"
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                <div className="lg:col-span-7 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 overflow-x-auto">
                  <div className="mb-2 font-semibold text-amber-300">
                    MONTHLY MACRO-APT COEFFICIENTS (% RETURN PER UNIT MACRO MOVE · HAC SE)
                  </div>
                  <table className="w-full text-left text-[11px] tabular-nums">
                    <thead>
                      <tr className="border-b border-[#1C273A] text-slate-400">
                        <th className="py-1.5">MACRO FACTOR</th>
                        <th className="py-1.5 text-right">BETA</th>
                        <th className="py-1.5 text-right">HAC SE</th>
                        <th className="py-1.5 text-right">t-STAT</th>
                        <th className="py-1.5 text-right">p-VAL</th>
                        <th className="py-1.5 text-right">VIF</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#141D2D]">
                      {(macro_apt.coefficients ?? []).map((c) => (
                        <tr key={c.factor} className="hover:bg-[#101827]">
                          <td className="py-1.5 text-slate-200">{c.label}</td>
                          <td className={`py-1.5 text-right font-semibold ${c.beta >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                            {c.beta.toFixed(3)}
                          </td>
                          <td className="py-1.5 text-right text-slate-400">{c.std_err.toFixed(3)}</td>
                          <td className="py-1.5 text-right text-slate-200">{c.t_stat.toFixed(2)}</td>
                          <td className={`py-1.5 text-right ${c.significant_10pct ? "text-amber-300 font-bold" : "text-slate-400"}`}>
                            {c.p_value.toFixed(4)}
                          </td>
                          <td className="py-1.5 text-right text-slate-400">
                            {c.vif !== null && c.vif !== undefined ? c.vif.toFixed(2) : "--"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="lg:col-span-5 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-amber-300">
                      INDIA POLICY RATE, 10Y G-SEC & CPI (%)
                    </span>
                  </div>
                  <MacroHistorySvg timeline={macro_apt.timeline ?? []} />
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 6: OOS STRATEGY BACKTEST */}
      {tab === "backtest" && (
        <div className="space-y-4">
          {!backtest || !backtest.available ? (
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-6 text-center text-slate-400">
              {backtest?.reason ?? "Backtest unavailable."}
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-amber-300">
                    WALK-FORWARD EQUITY CURVE (BASE = 100 · NET OF {backtest.cost_bps} BPS NSE COSTS)
                  </span>
                  <span className="text-[10px] text-slate-400">
                    {backtest.start_date} → {backtest.end_date} ({backtest.n_days} days)
                  </span>
                </div>
                <BacktestEquitySvg curve={backtest.equity_curve ?? []} />
                <p className="text-[10px] text-slate-400">
                  <strong>Causal T-1 Signal</strong> uses only prior-close inputs/outputs/momentum/news + weekday dummies (zero look-ahead).{" "}
                  <strong>APT Factor-Timing</strong> conditions on contemporaneous Market/Supply-Chain returns as an ex-post factor replication ceiling.
                </p>
              </div>

              <div className="lg:col-span-5 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 overflow-x-auto">
                <div className="mb-2 font-semibold text-amber-300">
                  OUT-OF-SAMPLE STRATEGY PERFORMANCE
                </div>
                <table className="w-full text-left text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-[#1C273A] text-slate-400">
                      <th className="py-1.5">STRATEGY</th>
                      <th className="py-1.5 text-right">TOT %</th>
                      <th className="py-1.5 text-right">SHARPE</th>
                      <th className="py-1.5 text-right">MAX DD</th>
                      <th className="py-1.5 text-right">TRADES</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#141D2D]">
                    {(backtest.strategies ?? []).map((s) => (
                      <tr key={s.name} className="hover:bg-[#101827]">
                        <td className="py-1.5 text-slate-200">{s.name}</td>
                        <td className={`py-1.5 text-right font-bold ${s.total_return_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                          {s.total_return_pct >= 0 ? "+" : ""}
                          {s.total_return_pct.toFixed(1)}%
                        </td>
                        <td className="py-1.5 text-right text-amber-300">{s.sharpe.toFixed(2)}</td>
                        <td className="py-1.5 text-right text-rose-400">{s.max_drawdown_pct.toFixed(1)}%</td>
                        <td className="py-1.5 text-right text-slate-400">{s.trades}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/* ---------- Helper SVG Visuals ---------- */

function IrfSvgChart({ data }: { data: Record<string, number>[] }) {
  if (!data.length) return <div className="text-slate-500 p-4">No IRF path computed.</div>;
  const W = 560;
  const H = 220;
  const pad = 32;
  const keys = [
    { key: "input_ret_cum_bps", color: "#10B981" },
    { key: "output_ret_cum_bps", color: "#38BDF8" },
    { key: "news_score_cum_bps", color: "#F59E0B" },
  ].filter((k) => data.some((d) => typeof d[k.key] === "number"));

  const allVals = data.flatMap((d) => keys.map((k) => d[k.key] ?? 0)).concat([0]);
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = Math.max(1e-3, maxV - minV);
  const sx = (i: number) => pad + (i / Math.max(1, data.length - 1)) * (W - 2 * pad);
  const sy = (v: number) => H - pad - ((v - minV) / span) * (H - 2 * pad);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-56 bg-[#080D16] rounded border border-[#192335]">
      <line x1={pad} y1={sy(0)} x2={W - pad} y2={sy(0)} stroke="#334155" strokeDasharray="3 3" />
      {keys.map((k) => {
        const pts = data.map((d, i) => `${sx(i)},${sy(d[k.key] ?? 0)}`).join(" ");
        return <polyline key={k.key} fill="none" stroke={k.color} strokeWidth="2.2" points={pts} />;
      })}
      {data.map((d, i) => (
        <text key={d.horizon} x={sx(i)} y={H - 10} textAnchor="middle" fill="#64748B" fontSize="9">
          t+{d.horizon}
        </text>
      ))}
      <text x={8} y={pad} fill="#94A3B8" fontSize="9">{maxV.toFixed(0)}bp</text>
      <text x={8} y={H - pad} fill="#94A3B8" fontSize="9">{minV.toFixed(0)}bp</text>
    </svg>
  );
}

function CarSvgChart({ buckets }: { buckets: Record<string, { curve: { tau: number; car_pct: number }[] }> }) {
  const palette: Record<string, string> = {
    "Good News": "#10B981",
    "Bad News": "#EF4444",
    Merger: "#38BDF8",
    Layoff: "#F97316",
    Earnings: "#F59E0B",
    "Tax/Reg": "#A78BFA",
  };
  const entries = Object.entries(buckets).filter(([, b]) => b.curve?.length > 0);
  if (!entries.length) return null;

  const W = 540;
  const H = 200;
  const pad = 30;
  const allY = entries.flatMap(([, b]) => b.curve.map((c) => c.car_pct)).concat([0]);
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const spanY = Math.max(0.1, maxY - minY);
  const sx = (tau: number) => pad + ((tau + 5) / 15) * (W - 2 * pad);
  const sy = (v: number) => H - pad - ((v - minY) / spanY) * (H - 2 * pad);

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap gap-3 text-[10px]">
        {entries.map(([name]) => (
          <span key={name} style={{ color: palette[name] || "#CBD5E1" }}>
            ● {name}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-48 bg-[#080D16] rounded border border-[#192335]">
        <line x1={pad} y1={sy(0)} x2={W - pad} y2={sy(0)} stroke="#334155" strokeDasharray="3 3" />
        <line x1={sx(0)} y1={pad / 2} x2={sx(0)} y2={H - pad} stroke="#F59E0B" strokeOpacity="0.45" strokeDasharray="3 3" />
        {entries.map(([name, b]) => {
          const pts = b.curve.map((p) => `${sx(p.tau)},${sy(p.car_pct)}`).join(" ");
          return <polyline key={name} fill="none" stroke={palette[name] || "#CBD5E1"} strokeWidth="2" points={pts} />;
        })}
        <text x={sx(-5)} y={H - 8} textAnchor="middle" fill="#64748B" fontSize="9">-5d</text>
        <text x={sx(0)} y={H - 8} textAnchor="middle" fill="#F59E0B" fontSize="9">Event (t=0)</text>
        <text x={sx(10)} y={H - 8} textAnchor="middle" fill="#64748B" fontSize="9">+10d</text>
        <text x={4} y={pad} fill="#94A3B8" fontSize="9">{maxY.toFixed(1)}%</text>
        <text x={4} y={H - pad} fill="#94A3B8" fontSize="9">{minY.toFixed(1)}%</text>
      </svg>
    </div>
  );
}

function MacroHistorySvg({
  timeline,
}: {
  timeline: NonNullable<MacroAptResult["timeline"]>;
}) {
  if (!timeline.length) return <div className="p-4 text-slate-500">No macro history.</div>;
  const W = 520;
  const H = 225;
  const pad = 32;
  const lines = [
    { key: "repo_rate_pct" as const, label: "RBI Repo %", color: "#F59E0B" },
    { key: "yield_10y_pct" as const, label: "India 10Y %", color: "#38BDF8" },
    { key: "cpi_yoy_pct" as const, label: "India CPI YoY %", color: "#EF4444" },
  ];
  const allY = timeline.flatMap((t) => lines.map((l) => t[l.key]));
  const minY = Math.max(0, Math.floor(Math.min(...allY) - 0.5));
  const maxY = Math.ceil(Math.max(...allY) + 0.5);
  const spanY = Math.max(1, maxY - minY);
  const sx = (i: number) => pad + (i / Math.max(1, timeline.length - 1)) * (W - 2 * pad);
  const sy = (v: number) => H - pad - ((v - minY) / spanY) * (H - 2 * pad);

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap gap-3 text-[10px]">
        {lines.map((l) => (
          <span key={l.key} style={{ color: l.color }}>
            ● {l.label}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-56 bg-[#080D16] rounded border border-[#192335]">
        {lines.map((l) => {
          const pts = timeline.map((t, i) => `${sx(i)},${sy(t[l.key])}`).join(" ");
          return <polyline key={l.key} fill="none" stroke={l.color} strokeWidth="2.2" points={pts} />;
        })}
        <text x={pad} y={H - 8} fill="#64748B" fontSize="9">{timeline[0].month}</text>
        <text x={W - pad} y={H - 8} textAnchor="end" fill="#64748B" fontSize="9">{timeline[timeline.length - 1].month}</text>
        <text x={6} y={pad} fill="#94A3B8" fontSize="9">{maxY.toFixed(1)}%</text>
        <text x={6} y={H - pad} fill="#94A3B8" fontSize="9">{minY.toFixed(1)}%</text>
      </svg>
    </div>
  );
}

function BacktestEquitySvg({
  curve,
}: {
  curve: NonNullable<BacktestResult["equity_curve"]>;
}) {
  if (!curve.length) return <div className="p-4 text-slate-500">No backtest points.</div>;
  const W = 580;
  const H = 230;
  const pad = 34;
  const lines = [
    { key: "causal" as const, label: "Causal T-1 Signal (Net)", color: "#10B981", dash: undefined },
    { key: "apt_factor" as const, label: "APT Factor-Timing (Ex-Post)", color: "#A78BFA", dash: "4 3" },
    { key: "buy_hold" as const, label: "Buy & Hold Target", color: "#F59E0B", dash: undefined },
    { key: "nifty" as const, label: "NIFTY 50", color: "#38BDF8", dash: undefined },
  ].filter((l) => curve.some((c) => typeof c[l.key] === "number"));

  const allY = curve.flatMap((c) =>
    lines.map((l) => Number(c[l.key] ?? 100))
  ).concat([100]);
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const spanY = Math.max(0.5, maxY - minY);
  const sx = (i: number) => pad + (i / Math.max(1, curve.length - 1)) * (W - 2 * pad);
  const sy = (v: number) => H - pad - ((v - minY) / spanY) * (H - 2 * pad);

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap gap-3 text-[10px]">
        {lines.map((l) => (
          <span key={l.key} style={{ color: l.color }}>
            ● {l.label}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-56 bg-[#080D16] rounded border border-[#192335]">
        <line x1={pad} y1={sy(100)} x2={W - pad} y2={sy(100)} stroke="#334155" strokeDasharray="3 3" />
        {lines.map((l) => {
          const pts = curve.map((c, i) => `${sx(i)},${sy(Number(c[l.key] ?? 100))}`).join(" ");
          return (
            <polyline
              key={l.key}
              fill="none"
              stroke={l.color}
              strokeWidth="2"
              strokeDasharray={l.dash}
              points={pts}
            />
          );
        })}
        <text x={pad} y={H - 8} fill="#64748B" fontSize="9">{curve[0].date}</text>
        <text x={W - pad} y={H - 8} textAnchor="end" fill="#64748B" fontSize="9">{curve[curve.length - 1].date}</text>
        <text x={4} y={pad} fill="#94A3B8" fontSize="9">{maxY.toFixed(0)}</text>
        <text x={4} y={H - pad} fill="#94A3B8" fontSize="9">{minY.toFixed(0)}</text>
      </svg>
    </div>
  );
}

function RollingBetasSvgChart({
  betas,
  windowDays,
}: {
  betas: { date: string; beta_mkt: number; beta_input: number; beta_output: number }[];
  windowDays: number;
}) {
  if (!betas.length) {
    return (
      <div className="p-4 text-slate-500">
        Need longer history for rolling {windowDays}-day betas.
      </div>
    );
  }
  const W = 620;
  const H = 220;
  const pad = 34;
  const vals = betas.flatMap((b) => [b.beta_mkt, b.beta_input, b.beta_output]);
  const minY = Math.min(-0.3, ...vals);
  const maxY = Math.max(1.2, ...vals);
  const span = Math.max(0.1, maxY - minY);
  const sx = (i: number) => pad + (i / Math.max(1, betas.length - 1)) * (W - 2 * pad);
  const sy = (v: number) => H - pad - ((v - minY) / span) * (H - 2 * pad);
  const last = betas[betas.length - 1];
  const series = [
    { key: "beta_mkt" as const, label: `Market β (${last.beta_mkt.toFixed(2)})`, color: "#38BDF8" },
    { key: "beta_input" as const, label: `Inputs β (${last.beta_input.toFixed(2)})`, color: "#F59E0B" },
    { key: "beta_output" as const, label: `Outputs β (${last.beta_output.toFixed(2)})`, color: "#10B981" },
  ];

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-3 text-[10px]">
        {series.map((s) => (
          <span key={s.key} className="flex items-center gap-1.5 text-slate-300 tabular-nums">
            <span className="inline-block h-2 w-4 rounded-sm" style={{ backgroundColor: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-52 bg-[#080D16] rounded border border-[#192335]">
        <line x1={pad} y1={sy(0)} x2={W - pad} y2={sy(0)} stroke="#334155" strokeDasharray="3 3" />
        {series.map((s) => {
          const pts = betas.map((b, i) => `${sx(i)},${sy(b[s.key])}`).join(" ");
          return (
            <polyline
              key={s.key}
              fill="none"
              stroke={s.color}
              strokeWidth="2"
              points={pts}
            />
          );
        })}
        <text x={pad} y={H - 8} fill="#64748B" fontSize="9">{betas[0].date}</text>
        <text x={W - pad} y={H - 8} textAnchor="end" fill="#64748B" fontSize="9">{last.date}</text>
        <text x={4} y={pad} fill="#94A3B8" fontSize="9">{maxY.toFixed(2)}</text>
        <text x={4} y={H - pad} fill="#94A3B8" fontSize="9">{minY.toFixed(2)}</text>
      </svg>
    </div>
  );
}

function PeerScatterSvg({
  peers,
  xKey,
  yKey,
  onPick,
}: {
  peers: NonNullable<FamaMacBethResult["peers"]>;
  xKey: "median_age" | "employees" | "effective_tax_rate_pct" | "beta_mkt";
  yKey: "ann_return_pct" | "pe_ratio";
  onPick: (ticker: string) => void;
}) {
  const [hoveredTicker, setHoveredTicker] = useState<string | null>(null);

  const valid = peers.filter(
    (p) => p[xKey] !== null && p[xKey] !== undefined && p[yKey] !== null && p[yKey] !== undefined
  );
  if (!valid.length) return <div className="p-4 text-slate-500">No peer scatter points.</div>;

  const W = 540;
  const H = 260;
  const pad = 36;
  const xs = valid.map((p) => Number(p[xKey]));
  const ys = valid.map((p) => Number(p[yKey]));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(1e-5, maxX - minX);
  const spanY = Math.max(1e-5, maxY - minY);

  const sx = (v: number) => pad + ((v - minX) / spanX) * (W - 2 * pad);
  const sy = (v: number) => H - pad - ((v - minY) / spanY) * (H - 2 * pad);

  // Declutter overlapping text labels while always preserving target & hovered points
  const sortedForLabels = [...valid].sort((a, b) => Number(b.is_target) - Number(a.is_target));
  const placedBoxes: { x1: number; x2: number; y1: number; y2: number }[] = [];
  const visibleLabels = new Set<string>();
  for (const p of sortedForLabels) {
    const cx = sx(Number(p[xKey]));
    const cy = sy(Number(p[yKey]));
    const shortName = p.ticker.split(".")[0];
    const lblW = shortName.length * 6.2 + 12;
    const alignLeft = cx > W - 95;
    const x1 = alignLeft ? cx - lblW : cx + 6;
    const x2 = alignLeft ? cx - 4 : cx + 6 + lblW;
    const y1 = cy - 7;
    const y2 = cy + 7;
    const collides = placedBoxes.some(
      (b) => !(x2 < b.x1 || x1 > b.x2 || y2 < b.y1 || y1 > b.y2)
    );
    if (!collides || p.is_target) {
      placedBoxes.push({ x1, x2, y1, y2 });
      visibleLabels.add(p.ticker);
    }
  }

  const hoveredPeer = valid.find((p) => p.ticker === hoveredTicker) || null;

  return (
    <div className="space-y-1.5">
      <div className="min-h-[20px] rounded border border-[#192335] bg-[#080D16] px-2.5 py-1 text-[10px] text-slate-300 tabular-nums">
        {hoveredPeer ? (
          <span>
            <strong className="text-amber-300">{hoveredPeer.ticker}</strong> ({hoveredPeer.sector}) ·{" "}
            {xKey}: <strong>{Number(hoveredPeer[xKey]).toLocaleString("en-IN")}</strong> ·{" "}
            {yKey}: <strong>{Number(hoveredPeer[yKey]).toFixed(1)}</strong> · Emp{" "}
            {hoveredPeer.employees.toLocaleString("en-IN")} · Age {hoveredPeer.median_age}y · Tax{" "}
            {hoveredPeer.effective_tax_rate_pct}%
          </span>
        ) : (
          <span className="text-slate-500">
            Hover any dot for exact workforce/tax/return details · Click dot to load stock
          </span>
        )}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-64 bg-[#080D16] rounded border border-[#192335]">
        {valid.map((p) => {
          const cx = sx(Number(p[xKey]));
          const cy = sy(Number(p[yKey]));
          const isHov = p.ticker === hoveredTicker;
          const showLbl = isHov || visibleLabels.has(p.ticker);
          return (
            <g
              key={p.ticker}
              className="cursor-pointer"
              onMouseEnter={() => setHoveredTicker(p.ticker)}
              onMouseLeave={() => setHoveredTicker(null)}
              onClick={() => onPick(p.ticker)}
            >
              <circle
                cx={cx}
                cy={cy}
                r={isHov ? 7.5 : p.is_target ? 6.5 : 4}
                fill={p.is_target ? "#F59E0B" : isHov ? "#10B981" : "#38BDF8"}
                fillOpacity={p.is_target || isHov ? 0.95 : 0.72}
                stroke={p.is_target || isHov ? "#FFFFFF" : "none"}
                strokeWidth={1.5}
              />
              {showLbl && (
                <text
                  x={cx > W - 95 ? cx - 7 : cx + 7}
                  y={cy + 3}
                  textAnchor={cx > W - 95 ? "end" : "start"}
                  fill={p.is_target ? "#FCD34D" : isHov ? "#6EE7B7" : "#94A3B8"}
                  fontSize={p.is_target || isHov ? "10" : "8"}
                >
                  {p.ticker.split(".")[0]}
                </text>
              )}
            </g>
          );
        })}
        <text x={pad} y={H - 8} fill="#64748B" fontSize="9">{minX.toFixed(1)}</text>
        <text x={W - pad} y={H - 8} textAnchor="end" fill="#64748B" fontSize="9">{maxX.toFixed(1)}</text>
        <text x={6} y={pad} fill="#64748B" fontSize="9">{maxY.toFixed(1)}</text>
        <text x={6} y={H - pad} fill="#64748B" fontSize="9">{minY.toFixed(1)}</text>
      </svg>
    </div>
  );
}
