"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Command,
  Download,
  FlaskConical,
  LayoutGrid,
  Lock,
  Network,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Database,
  Unlock,
  X,
} from "lucide-react";
import type { MacroContext, MacroTapeItem, SearchResult, TerminalBundle } from "@/lib/types";
import { getExportFactorPanelUrl, getExportPricesUrl, searchTickers } from "@/lib/api";

export type WorkspaceTab = "terminal" | "supply" | "quant" | "simulator" | "universe";

interface CommandBarProps {
  activeTicker: string;
  companyName?: string;
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  onSelectTicker: (ticker: string) => void;
  period: string;
  onPeriodChange: (p: string) => void;
  includeMacro: boolean;
  onToggleMacro: () => void;
  rfAnnual: number;
  onRfChange: (rf: number) => void;
  snapshotOnly?: boolean;
  onToggleSnapshot?: () => void;
  snapshotMeta?: TerminalBundle["snapshot"];
  onRefresh: () => void;
  loading: boolean;
  macroTape: MacroTapeItem[];
  macroContext?: MacroContext;
  onResetLayout: () => void;
}

const PRESET_PILLS = [
  { ticker: "MARUTI.NS", short: "MARUTI" },
  { ticker: "TMPV.NS", short: "TATA MOTORS" },
  { ticker: "RELIANCE.NS", short: "RELIANCE" },
  { ticker: "TCS.NS", short: "TCS" },
  { ticker: "INFY.NS", short: "INFY" },
  { ticker: "TATASTEEL.NS", short: "TATASTEEL" },
  { ticker: "ASIANPAINT.NS", short: "ASIANPAINT" },
  { ticker: "SUNPHARMA.NS", short: "SUNPHARMA" },
];

export default function CommandBar({
  activeTicker,
  companyName,
  activeTab,
  onTabChange,
  onSelectTicker,
  period,
  onPeriodChange,
  includeMacro,
  onToggleMacro,
  rfAnnual,
  onRfChange,
  snapshotOnly = false,
  onToggleSnapshot,
  snapshotMeta,
  onRefresh,
  loading,
  macroTape,
  macroContext,
  onResetLayout,
}: CommandBarProps) {
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (e.key === "Escape") {
        setPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (paletteOpen) {
      setTimeout(() => inputRef.current?.focus(), 30);
      searchTickers(query)
        .then(setResults)
        .catch(() => setResults([]));
    }
  }, [paletteOpen, query]);

  const handleCommandSubmit = (val: string) => {
    const clean = val.trim().toUpperCase();
    if (!clean) return;
    if (clean === "/QUANT") {
      onTabChange("quant");
    } else if (clean === "/SUPPLY") {
      onTabChange("supply");
    } else if (clean === "/SIM" || clean === "/SIMULATOR") {
      onTabChange("simulator");
    } else if (clean === "/UNIVERSE" || clean === "/DATA") {
      onTabChange("universe");
    } else if (clean === "/TERMINAL") {
      onTabChange("terminal");
    } else if (clean === "/RESET") {
      onResetLayout();
    } else {
      onSelectTicker(clean);
    }
    setPaletteOpen(false);
    setQuery("");
  };

  return (
    <>
      <header className="sticky top-0 z-30 border-b border-[#1C273A] bg-[#070B12]/95 backdrop-blur">
        {/* Top Macro Tape Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141D2D] px-4 py-1.5 text-[11px] font-mono">
          <div className="flex flex-wrap items-center gap-4">
            <span className="flex items-center gap-1.5 font-semibold tracking-wider text-amber-400">
              <Activity className="h-3.5 w-3.5" />
              OPENBERG // NSE INDIA
            </span>
            {macroTape.map((m) => (
              <div key={m.ticker} className="flex items-center gap-1.5 tabular-nums">
                <span className="text-slate-400">{m.label}</span>
                <span className="font-semibold text-slate-100">
                  {m.price !== null ? m.price.toLocaleString("en-IN") : "--"}
                </span>
                {m.change_pct !== null && (
                  <span
                    className={
                      m.change_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                    }
                  >
                    {m.change_pct >= 0 ? "+" : ""}
                    {m.change_pct.toFixed(2)}%
                  </span>
                )}
              </div>
            ))}
          </div>
          <div className="flex items-center gap-3 text-slate-400">
            {macroContext && (
              <div className="flex flex-wrap items-center gap-3 tabular-nums">
                <span>
                  RBI REPO{" "}
                  <strong className="text-amber-300">{macroContext.repo_rate_pct.toFixed(2)}%</strong>
                </span>
                <span>
                  IN 10Y <strong className="text-slate-100">{macroContext.yield_10y_pct.toFixed(2)}%</strong>
                </span>
                <span>
                  SPREAD{" "}
                  <strong className={macroContext.term_spread_pct >= 0 ? "text-emerald-400" : "text-rose-400"}>
                    {macroContext.term_spread_pct >= 0 ? "+" : ""}
                    {macroContext.term_spread_pct.toFixed(2)}%
                  </strong>
                </span>
                <span>
                  IN CPI <strong className="text-rose-300">{macroContext.cpi_yoy_pct.toFixed(2)}%</strong>
                </span>
                {macroContext.iip_index !== null && macroContext.iip_index !== undefined && (
                  <span>
                    IIP{" "}
                    <strong className="text-emerald-300">
                      {macroContext.iip_index.toFixed(1)}
                    </strong>
                    <span className="text-[9px] text-slate-500"> ({macroContext.iip_source})</span>
                  </span>
                )}
                {macroContext.epu_index !== null && macroContext.epu_index !== undefined && (
                  <span>
                    EPU{" "}
                    <strong className="text-sky-300">
                      {macroContext.epu_index.toFixed(0)}
                    </strong>
                  </span>
                )}
              </div>
            )}
            <span className="hidden xl:inline text-slate-600">|</span>
            <span className="hidden xl:inline text-emerald-400/90 tabular-nums">
              {snapshotMeta
                ? `NSE CAL · SNAP ${snapshotMeta.id}${snapshotOnly ? " (LOCKED)" : ""}`
                : "NSE CALENDAR · IST ALIGNED"}
            </span>
          </div>
        </div>

        {/* Main Navigation & Command Row */}
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2">
          <div className="flex flex-wrap items-center gap-3">
            {/* Ctrl+K Trigger */}
            <button
              onClick={() => setPaletteOpen(true)}
              className="flex items-center gap-2 rounded border border-[#26344C] bg-[#0E1624] px-3 py-1.5 text-xs font-mono text-slate-200 transition hover:border-amber-500/60 hover:text-amber-300"
            >
              <Search className="h-3.5 w-3.5 text-amber-400" />
              <span className="font-semibold text-amber-300">{activeTicker}</span>
              {companyName && (
                <span className="hidden md:inline max-w-[170px] truncate text-slate-400">
                  {companyName}
                </span>
              )}
              <kbd className="ml-2 inline-flex items-center gap-0.5 rounded bg-[#182235] px-1.5 py-0.5 text-[10px] text-slate-400">
                <Command className="h-2.5 w-2.5" />K
              </kbd>
            </button>

            {/* Primary Tabs */}
            <nav className="flex items-center gap-1 rounded border border-[#1C273A] bg-[#0A101A] p-0.5 text-xs font-mono">
              {[
                { id: "terminal", label: "TERMINAL", icon: LayoutGrid },
                { id: "supply", label: "SUPPLY CHAIN", icon: Network },
                { id: "quant", label: "QUANT LAB", icon: FlaskConical },
                { id: "simulator", label: "WHAT-IF SIM", icon: SlidersHorizontal },
                { id: "universe", label: "UNIVERSE & CSV", icon: Database },
              ].map((t) => {
                const Icon = t.icon;
                const isActive = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    onClick={() => onTabChange(t.id as WorkspaceTab)}
                    className={`flex items-center gap-1.5 rounded px-2.5 py-1 transition ${
                      isActive
                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                        : "text-slate-400 hover:text-slate-200 border border-transparent"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    <span>{t.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>

          {/* Model Parameters & Refresh Controls */}
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
            <div className="flex items-center rounded border border-[#1C273A] bg-[#0B111B] p-0.5">
              {["1y", "2y", "3y", "5y"].map((p) => (
                <button
                  key={p}
                  onClick={() => onPeriodChange(p)}
                  className={`rounded px-2 py-0.5 uppercase transition ${
                    period === p
                      ? "bg-amber-500 text-slate-950 font-bold"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>

            <button
              onClick={onToggleMacro}
              title="Toggle India VIX, USD/INR, and Brent Crude APT controls"
              className={`rounded border px-2 py-1 transition ${
                includeMacro
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-[#1C273A] bg-[#0B111B] text-slate-400"
              }`}
            >
              MACRO APT: {includeMacro ? "ON" : "OFF"}
            </button>

            <label className="flex items-center gap-1 rounded border border-[#1C273A] bg-[#0B111B] px-2 py-1 text-slate-400">
              <span>Rf%</span>
              <input
                type="number"
                step="0.1"
                min="0"
                max="20"
                value={(rfAnnual * 100).toFixed(1)}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (!Number.isNaN(v)) onRfChange(Math.max(0, Math.min(0.25, v / 100)));
                }}
                className="w-11 bg-transparent text-right text-slate-200 focus:outline-none tabular-nums"
              />
            </label>

            {onToggleSnapshot && (
              <button
                onClick={onToggleSnapshot}
                title="Lock analysis strictly to cached SQLite snapshot for deterministic reproducibility"
                className={`flex items-center gap-1 rounded border px-2 py-1 transition ${
                  snapshotOnly
                    ? "border-sky-500/50 bg-sky-500/15 text-sky-300"
                    : "border-[#1C273A] bg-[#0B111B] text-slate-400 hover:text-slate-200"
                }`}
              >
                {snapshotOnly ? <Lock className="h-3 w-3" /> : <Unlock className="h-3 w-3" />}
                <span>{snapshotOnly ? "SNAP LOCKED" : "SNAP LIVE"}</span>
              </button>
            )}

            <a
              href={getExportFactorPanelUrl(activeTicker, period, rfAnnual, includeMacro)}
              download
              title="Download NSE-aligned daily factor panel CSV (both contemporaneous t and causal t-1 columns)"
              className="flex items-center gap-1 rounded border border-[#1C273A] bg-[#0B111B] px-2 py-1 text-slate-300 transition hover:border-amber-500/40 hover:text-amber-300"
            >
              <Download className="h-3 w-3" />
              <span>FACTOR CSV</span>
            </a>

            <a
              href={getExportPricesUrl(activeTicker, period)}
              download
              title="Download raw cached close prices CSV for offline replication"
              className="hidden sm:flex items-center gap-1 rounded border border-[#1C273A] bg-[#0B111B] px-2 py-1 text-slate-400 transition hover:border-slate-500 hover:text-slate-200"
            >
              <Download className="h-3 w-3" />
              <span>PRICES CSV</span>
            </a>

            {activeTab === "terminal" && (
              <button
                onClick={onResetLayout}
                className="rounded border border-[#1C273A] bg-[#0B111B] px-2 py-1 text-slate-400 transition hover:border-slate-500 hover:text-slate-200"
              >
                RESET GRID
              </button>
            )}

            <button
              onClick={onRefresh}
              disabled={loading}
              className="flex items-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/15 px-2.5 py-1 text-amber-300 transition hover:bg-amber-500/25 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              <span>{loading ? "ESTIMATING..." : "REFRESH"}</span>
            </button>
          </div>
        </div>

        {/* Preset Ticker Strip */}
        <div className="flex items-center gap-1.5 overflow-x-auto border-t border-[#141D2D] px-4 py-1.5 text-[11px] font-mono">
          <span className="text-slate-500 mr-1">PRESETS:</span>
          {PRESET_PILLS.map((p) => {
            const active = activeTicker === p.ticker;
            return (
              <button
                key={p.ticker}
                onClick={() => onSelectTicker(p.ticker)}
                className={`whitespace-nowrap rounded px-2 py-0.5 transition ${
                  active
                    ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                    : "bg-[#0D1420] text-slate-400 border border-[#1B2638] hover:text-slate-200 hover:border-slate-600"
                }`}
              >
                {p.short}
              </button>
            );
          })}
        </div>
      </header>

      {/* Ctrl+K Command Palette Modal */}
      {paletteOpen && (
        <div
          className="fixed inset-0 z-50 flex items-start justify-center bg-black/75 pt-20 px-4 backdrop-blur-sm"
          onClick={() => setPaletteOpen(false)}
        >
          <div
            className="w-full max-w-xl rounded-lg border border-amber-500/40 bg-[#0A101A] shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2 border-b border-[#1C273A] px-3 py-2.5">
              <Search className="h-4 w-4 text-amber-400" />
              <input
                ref={inputRef}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    if (results.length > 0 && !query.startsWith("/")) {
                      handleCommandSubmit(results[0].ticker);
                    } else {
                      handleCommandSubmit(query);
                    }
                  }
                }}
                placeholder="Type NSE ticker (e.g. RELIANCE, TATAMOTORS, TCS) or command (/quant, /sim, /universe)..."
                className="w-full bg-transparent font-mono text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
              />
              <button
                onClick={() => setPaletteOpen(false)}
                className="text-slate-400 hover:text-slate-200"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="max-h-72 overflow-y-auto divide-y divide-[#131C2B]">
              {results.map((r) => (
                <button
                  key={r.ticker}
                  onClick={() => handleCommandSubmit(r.ticker)}
                  className="flex w-full items-center justify-between px-4 py-2.5 text-left font-mono text-xs transition hover:bg-[#131D2E]"
                >
                  <div>
                    <span className="font-bold text-amber-300">{r.ticker}</span>
                    <span className="ml-2 text-slate-300">{r.company_name}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    {r.has_preset && (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                        SUPPLY PRESET
                      </span>
                    )}
                    <span className="text-slate-500">{r.sector}</span>
                  </div>
                </button>
              ))}
            </div>

            <div className="flex items-center justify-between border-t border-[#1C273A] bg-[#070B12] px-4 py-1.5 text-[10px] font-mono text-slate-500">
              <span>Commands: /terminal · /supply · /quant · /sim · /universe · /reset</span>
              <span>ENTER to GO · ESC to close</span>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
