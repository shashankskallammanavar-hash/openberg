"use client";

import React, { useEffect, useState } from "react";
import { RotateCcw, SlidersHorizontal, Zap } from "lucide-react";
import type { SimulationResponse, TerminalBundle } from "@/lib/types";
import { runSimulation } from "@/lib/api";

interface WhatIfSimulatorViewProps {
  bundle: TerminalBundle;
}

const WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"];

export default function WhatIfSimulatorView({ bundle }: WhatIfSimulatorViewProps) {
  const [marketShock, setMarketShock] = useState(0);
  const [inputShock, setInputShock] = useState(-3.0);
  const [outputShock, setOutputShock] = useState(2.5);
  const [newsScore, setNewsScore] = useState(0.0);
  const [weekday, setWeekday] = useState("Monday");
  const [headcountPct, setHeadcountPct] = useState(0);
  const [ageDelta, setAgeDelta] = useState(0);
  const [taxDeltaPp, setTaxDeltaPp] = useState(0);
  const [repoShockBps, setRepoShockBps] = useState(0);
  const [yield10yShockBps, setYield10yShockBps] = useState(0);
  const [cpiShockPp, setCpiShockPp] = useState(0);
  const [brentShockPct, setBrentShockPct] = useState(0);
  const [usdinrShockPct, setUsdinrShockPct] = useState(0);
  const [goldShockPct, setGoldShockPct] = useState(0);

  const [result, setResult] = useState<SimulationResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const executeSim = async () => {
    setLoading(true);
    try {
      const res = await runSimulation({
        ticker: bundle.ticker,
        period: bundle.period,
        rf_annual: bundle.rf_annual,
        include_macro: bundle.include_macro,
        market_shock_pct: marketShock,
        input_shock_pct: inputShock,
        output_shock_pct: outputShock,
        news_score: newsScore,
        weekday,
        headcount_change_pct: headcountPct,
        median_age_delta_yrs: ageDelta,
        tax_rate_delta_pp: taxDeltaPp,
        repo_shock_bps: repoShockBps,
        yield_10y_shock_bps: yield10yShockBps,
        cpi_shock_pp: cpiShockPp,
        brent_shock_pct: brentShockPct,
        usdinr_shock_pct: usdinrShockPct,
        gold_shock_pct: goldShockPct,
      });
      setResult(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const t = setTimeout(() => {
      executeSim();
    }, 220);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    bundle.ticker,
    marketShock,
    inputShock,
    outputShock,
    newsScore,
    weekday,
    headcountPct,
    ageDelta,
    taxDeltaPp,
    repoShockBps,
    yield10yShockBps,
    cpiShockPp,
    brentShockPct,
    usdinrShockPct,
    goldShockPct,
  ]);

  const reset = () => {
    setMarketShock(0);
    setInputShock(0);
    setOutputShock(0);
    setNewsScore(0);
    setWeekday("Wednesday");
    setHeadcountPct(0);
    setAgeDelta(0);
    setTaxDeltaPp(0);
    setRepoShockBps(0);
    setYield10yShockBps(0);
    setCpiShockPp(0);
    setBrentShockPct(0);
    setUsdinrShockPct(0);
    setGoldShockPct(0);
  };

  return (
    <div className="p-4 max-w-7xl mx-auto space-y-4 font-mono">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1C273A] bg-[#0B111B] p-4">
        <div>
          <div className="flex items-center gap-2 text-sm font-bold text-amber-300">
            <SlidersHorizontal className="h-4 w-4" />
            INTERACTIVE MULTI-FACTOR & FUNDAMENTAL STRESS SIMULATOR ({bundle.ticker})
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Combines estimated Extended APT betas, Fama-MacBeth workforce/age risk premia, after-tax DCF shield, and GJR-GARCH-X volatility shocks.
          </p>
        </div>
        <button
          onClick={reset}
          className="flex items-center gap-1.5 rounded border border-[#26344C] bg-[#101827] px-3 py-1.5 text-xs text-slate-300 hover:text-white"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          RESET SHOCKS
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left Controls */}
        <div className="lg:col-span-5 rounded-lg border border-[#1C273A] bg-[#0B111B] p-4 space-y-4 text-xs">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400">
            1. Market & Supply-Chain Shocks
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>NIFTY 50 Market Shock</span>
              <span className="tabular-nums text-amber-300">{marketShock.toFixed(1)}%</span>
            </div>
            <input
              type="range"
              min="-6"
              max="6"
              step="0.25"
              value={marketShock}
              onChange={(e) => setMarketShock(parseFloat(e.target.value))}
              className="w-full accent-amber-500 mt-1"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Input Suppliers Basket Shock</span>
              <span className="tabular-nums text-emerald-300">{inputShock.toFixed(1)}%</span>
            </div>
            <input
              type="range"
              min="-10"
              max="10"
              step="0.5"
              value={inputShock}
              onChange={(e) => setInputShock(parseFloat(e.target.value))}
              className="w-full accent-emerald-500 mt-1"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Output Customers Basket Shock</span>
              <span className="tabular-nums text-sky-300">{outputShock.toFixed(1)}%</span>
            </div>
            <input
              type="range"
              min="-10"
              max="10"
              step="0.5"
              value={outputShock}
              onChange={(e) => setOutputShock(parseFloat(e.target.value))}
              className="w-full accent-sky-500 mt-1"
            />
          </div>

          <div className="border-t border-[#182234] pt-3 text-[11px] font-semibold uppercase tracking-wider text-amber-400">
            2. Corporate News Event & Day-of-Week
          </div>

          <div>
            <div className="flex justify-between text-slate-300 mb-1.5">
              <span>News Event Sentiment</span>
              <span className="tabular-nums text-slate-200">{newsScore.toFixed(2)}</span>
            </div>
            <div className="grid grid-cols-5 gap-1 mb-2 text-[10px]">
              {[
                { label: "Layoffs", val: -0.75, cls: "text-rose-300 border-rose-500/40" },
                { label: "Tax Notice", val: -0.5, cls: "text-rose-300 border-rose-500/30" },
                { label: "Neutral", val: 0, cls: "text-slate-300 border-slate-600" },
                { label: "Beat", val: 0.6, cls: "text-emerald-300 border-emerald-500/30" },
                { label: "Merger", val: 0.85, cls: "text-emerald-300 border-emerald-500/40" },
              ].map((p) => (
                <button
                  key={p.label}
                  onClick={() => setNewsScore(p.val)}
                  className={`rounded border bg-[#0E1522] py-1 hover:bg-[#172133] ${p.cls}`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <input
              type="range"
              min="-1"
              max="1"
              step="0.05"
              value={newsScore}
              onChange={(e) => setNewsScore(parseFloat(e.target.value))}
              className="w-full accent-amber-500"
            />
          </div>

          <div>
            <div className="text-slate-300 mb-1.5">Trading Day of Week</div>
            <div className="grid grid-cols-5 gap-1 text-[10px]">
              {WEEKDAYS.map((d) => (
                <button
                  key={d}
                  onClick={() => setWeekday(d)}
                  className={`rounded border py-1 ${
                    weekday === d
                      ? "border-amber-500 bg-amber-500/20 text-amber-300 font-bold"
                      : "border-[#1E2B40] bg-[#0E1522] text-slate-400"
                  }`}
                >
                  {d.slice(0, 3).toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div className="border-t border-[#182234] pt-3 text-[11px] font-semibold uppercase tracking-wider text-amber-400">
            3. Workforce Demographics & Corporate Taxes
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Employee Headcount Change</span>
              <span className="tabular-nums text-slate-200">{headcountPct >= 0 ? "+" : ""}{headcountPct}%</span>
            </div>
            <input
              type="range"
              min="-30"
              max="50"
              step="1"
              value={headcountPct}
              onChange={(e) => setHeadcountPct(parseFloat(e.target.value))}
              className="w-full accent-violet-500 mt-1"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Median Employee Age Shift</span>
              <span className="tabular-nums text-slate-200">{ageDelta >= 0 ? "+" : ""}{ageDelta.toFixed(1)} yrs</span>
            </div>
            <input
              type="range"
              min="-5"
              max="5"
              step="0.5"
              value={ageDelta}
              onChange={(e) => setAgeDelta(parseFloat(e.target.value))}
              className="w-full accent-violet-500 mt-1"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Effective Tax Rate Change</span>
              <span className="tabular-nums text-slate-200">{taxDeltaPp >= 0 ? "+" : ""}{taxDeltaPp.toFixed(1)} pp</span>
            </div>
            <input
              type="range"
              min="-10"
              max="15"
              step="0.5"
              value={taxDeltaPp}
              onChange={(e) => setTaxDeltaPp(parseFloat(e.target.value))}
              className="w-full accent-rose-500 mt-1"
            />
          </div>

          <div className="border-t border-[#182234] pt-3 text-[11px] font-semibold uppercase tracking-wider text-amber-400">
            4. RBI Monetary Policy & Inflation Shocks
          </div>

          <div className="grid grid-cols-2 gap-1.5 text-[10px]">
            <button
              onClick={() => {
                setRepoShockBps(50);
                setYield10yShockBps(25);
                setCpiShockPp(1.0);
                setBrentShockPct(6.0);
              }}
              className="rounded border border-rose-500/40 bg-[#0E1522] py-1 text-rose-300 hover:bg-[#172133]"
            >
              Hawkish RBI (+50bp / +1% CPI)
            </button>
            <button
              onClick={() => {
                setRepoShockBps(-50);
                setYield10yShockBps(-30);
                setCpiShockPp(-0.8);
                setBrentShockPct(-6.0);
              }}
              className="rounded border border-emerald-500/40 bg-[#0E1522] py-1 text-emerald-300 hover:bg-[#172133]"
            >
              Dovish Cut (-50bp / Cool CPI)
            </button>
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>RBI Repo Rate Shock</span>
              <span className="tabular-nums text-amber-300">{repoShockBps >= 0 ? "+" : ""}{repoShockBps} bps</span>
            </div>
            <input
              type="range"
              min="-100"
              max="100"
              step="25"
              value={repoShockBps}
              onChange={(e) => setRepoShockBps(parseFloat(e.target.value))}
              className="w-full accent-amber-500 mt-1"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>India 10Y G-Sec Yield Shock</span>
              <span className="tabular-nums text-slate-200">{yield10yShockBps >= 0 ? "+" : ""}{yield10yShockBps} bps</span>
            </div>
            <input
              type="range"
              min="-100"
              max="100"
              step="10"
              value={yield10yShockBps}
              onChange={(e) => setYield10yShockBps(parseFloat(e.target.value))}
              className="w-full accent-sky-500 mt-1"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>India CPI Inflation Shock</span>
              <span className="tabular-nums text-rose-300">{cpiShockPp >= 0 ? "+" : ""}{cpiShockPp.toFixed(1)} pp</span>
            </div>
            <input
              type="range"
              min="-2"
              max="2"
              step="0.2"
              value={cpiShockPp}
              onChange={(e) => setCpiShockPp(parseFloat(e.target.value))}
              className="w-full accent-rose-500 mt-1"
            />
          </div>

          <div className="grid grid-cols-3 gap-2 text-[10px]">
            <div>
              <div className="flex justify-between text-slate-400">
                <span>Brent</span>
                <span className="tabular-nums">{brentShockPct >= 0 ? "+" : ""}{brentShockPct}%</span>
              </div>
              <input
                type="range"
                min="-15"
                max="15"
                step="1"
                value={brentShockPct}
                onChange={(e) => setBrentShockPct(parseFloat(e.target.value))}
                className="w-full accent-amber-500 mt-1"
              />
            </div>
            <div>
              <div className="flex justify-between text-slate-400">
                <span>USD/INR</span>
                <span className="tabular-nums">{usdinrShockPct >= 0 ? "+" : ""}{usdinrShockPct}%</span>
              </div>
              <input
                type="range"
                min="-5"
                max="5"
                step="0.5"
                value={usdinrShockPct}
                onChange={(e) => setUsdinrShockPct(parseFloat(e.target.value))}
                className="w-full accent-sky-500 mt-1"
              />
            </div>
            <div>
              <div className="flex justify-between text-slate-400">
                <span>Gold</span>
                <span className="tabular-nums">{goldShockPct >= 0 ? "+" : ""}{goldShockPct}%</span>
              </div>
              <input
                type="range"
                min="-10"
                max="10"
                step="1"
                value={goldShockPct}
                onChange={(e) => setGoldShockPct(parseFloat(e.target.value))}
                className="w-full accent-yellow-500 mt-1"
              />
            </div>
          </div>
        </div>

        {/* Right Output */}
        <div className="lg:col-span-7 space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
              <div className="text-[10px] text-slate-400">SPOT PRICE</div>
              <div className="mt-1 text-lg font-bold text-slate-200 tabular-nums">
                ₹{bundle.quote.price.toLocaleString("en-IN")}
              </div>
            </div>
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3">
              <div className="flex items-center gap-1 text-[10px] text-amber-300">
                <Zap className="h-3 w-3" /> PROJECTED PRICE
              </div>
              <div className="mt-1 text-lg font-bold text-white tabular-nums">
                {result ? `₹${result.projected_price.toLocaleString("en-IN")}` : "..."}
              </div>
            </div>
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
              <div className="text-[10px] text-slate-400">COMBINED IMPACT</div>
              <div
                className={`mt-1 text-lg font-bold tabular-nums ${
                  (result?.combined_price_impact_pct ?? 0) >= 0
                    ? "text-emerald-400"
                    : "text-rose-400"
                }`}
              >
                {result
                  ? `${result.combined_price_impact_pct >= 0 ? "+" : ""}${result.combined_price_impact_pct.toFixed(2)}%`
                  : "..."}
              </div>
            </div>
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
              <div className="text-[10px] text-slate-400">GARCH COND. VOL</div>
              <div className="mt-1 text-lg font-bold text-violet-300 tabular-nums">
                {result ? `${result.projected_cond_vol_pct.toFixed(1)}%` : "..."}
                {result && (
                  <span className="ml-1 text-[10px] text-slate-400">
                    (base {result.baseline_cond_vol_pct.toFixed(1)}%)
                  </span>
                )}
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-4">
            <div className="mb-3 flex items-center justify-between text-xs">
              <span className="font-semibold text-amber-300">
                SCENARIO RETURN & FAIR-VALUE DECOMPOSITION
              </span>
              {loading && <span className="text-[10px] text-slate-400">RECALCULATING...</span>}
            </div>
            <div className="space-y-2.5 text-xs">
              {(result?.decomposition ?? []).map((row) => {
                const pos = row.impact_pct >= 0;
                const barW = Math.min(100, Math.abs(row.impact_pct) * 14);
                return (
                  <div key={row.driver} className="grid grid-cols-12 items-center gap-3">
                    <span className="col-span-5 text-slate-300 truncate">{row.driver}</span>
                    <div className="col-span-5 h-3 rounded bg-[#070B12] overflow-hidden">
                      <div
                        className={`h-full ${pos ? "bg-emerald-500" : "bg-rose-500"}`}
                        style={{ width: `${Math.max(2, barW)}%` }}
                      />
                    </div>
                    <span
                      className={`col-span-2 text-right font-semibold tabular-nums ${
                        pos ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {pos ? "+" : ""}
                      {row.impact_pct.toFixed(3)}%
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
