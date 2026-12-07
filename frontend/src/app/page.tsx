"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { GridLayout, type Layout } from "react-grid-layout";
import { AlertCircle, GripHorizontal } from "lucide-react";
import CommandBar, { type WorkspaceTab } from "@/components/CommandBar";
import AdvisorBanner from "@/components/AdvisorBanner";
import PriceImpliedChart from "@/components/PriceImpliedChart";
import SupplyChainWidget from "@/components/SupplyChainWidget";
import SupplyChainFullView from "@/components/SupplyChainFullView";
import NewsEventsWidget from "@/components/NewsEventsWidget";
import QuantSummaryWidget from "@/components/QuantSummaryWidget";
import QuantLabView from "@/components/QuantLabView";
import WhatIfSimulatorView from "@/components/WhatIfSimulatorView";
import UniverseDataView from "@/components/UniverseDataView";
import { fetchMacroTape, fetchTerminalBundle } from "@/lib/api";
import type { MacroTapeItem, TerminalBundle } from "@/lib/types";

const DEFAULT_LAYOUT: Layout = [
  { i: "chart", x: 0, y: 0, w: 7, h: 9, minW: 4, minH: 6 },
  { i: "quant", x: 7, y: 0, w: 5, h: 9, minW: 4, minH: 6 },
  { i: "supply", x: 0, y: 9, w: 7, h: 9, minW: 4, minH: 6 },
  { i: "news", x: 7, y: 9, w: 5, h: 9, minW: 3, minH: 6 },
];

const LAYOUT_STORAGE_KEY = "openberg_terminal_layout_v1";

export default function HomePage() {
  const [ticker, setTicker] = useState("MARUTI.NS");
  const [period, setPeriod] = useState("3y");
  const [includeMacro, setIncludeMacro] = useState(true);
  const [rfAnnual, setRfAnnual] = useState(0.067);
  const [snapshotOnly, setSnapshotOnly] = useState(false);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("terminal");

  const [bundle, setBundle] = useState<TerminalBundle | null>(null);
  const [macroTape, setMacroTape] = useState<MacroTapeItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [layout, setLayout] = useState<Layout>(() => {
    if (typeof window !== "undefined") {
      try {
        const saved = localStorage.getItem(LAYOUT_STORAGE_KEY);
        if (saved) return JSON.parse(saved) as Layout;
      } catch {
        // ignore invalid json
      }
    }
    return DEFAULT_LAYOUT;
  });

  const gridWrapRef = useRef<HTMLDivElement>(null);
  const [gridWidth, setGridWidth] = useState<number>(0);

  useEffect(() => {
    if (!bundle || activeTab !== "terminal") return;
    const el = gridWrapRef.current;
    if (!el) return;
    const measure = () => {
      const w = el.clientWidth - 20;
      if (w > 200) setGridWidth(w);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [bundle, activeTab]);

  const loadAll = useCallback(
    async (forceRefresh = false) => {
      setLoading(true);
      setError(null);
      try {
        const [b, tape] = await Promise.all([
          fetchTerminalBundle({
            ticker,
            period,
            rf: rfAnnual,
            includeMacro,
            refresh: forceRefresh,
            snapshotOnly: forceRefresh ? false : snapshotOnly,
          }),
          fetchMacroTape(forceRefresh),
        ]);
        setBundle(b);
        setMacroTape(tape);
        if (b.ticker && b.ticker !== ticker) {
          setTicker(b.ticker);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load terminal data.");
      } finally {
        setLoading(false);
      }
    },
    [ticker, period, rfAnnual, includeMacro, snapshotOnly]
  );

  useEffect(() => {
    let cancelled = false;
    Promise.resolve().then(() => {
      if (!cancelled) loadAll(false);
    });
    return () => {
      cancelled = true;
    };
  }, [loadAll]);

  const handleLayoutChange = (next: Layout) => {
    setLayout(next);
    try {
      localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage quota errors
    }
  };

  const resetLayout = () => {
    setLayout(DEFAULT_LAYOUT);
    try {
      localStorage.removeItem(LAYOUT_STORAGE_KEY);
    } catch {
      // ignore
    }
  };

  const handleJumpTicker = (sym: string) => {
    setTicker(sym);
    setActiveTab("terminal");
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#06090F] text-slate-200">
      <CommandBar
        activeTicker={bundle?.ticker || ticker}
        companyName={bundle?.fundamental?.company_name}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onSelectTicker={(sym) => setTicker(sym)}
        period={period}
        onPeriodChange={setPeriod}
        includeMacro={includeMacro}
        onToggleMacro={() => setIncludeMacro((v) => !v)}
        rfAnnual={rfAnnual}
        onRfChange={setRfAnnual}
        snapshotOnly={snapshotOnly}
        onToggleSnapshot={() => setSnapshotOnly((v) => !v)}
        snapshotMeta={bundle?.snapshot}
        onRefresh={() => {
          setSnapshotOnly(false);
          loadAll(true);
        }}
        loading={loading}
        macroTape={macroTape}
        macroContext={bundle?.macro_context}
        onResetLayout={resetLayout}
      />

      {/* Active Equity Quote Banner */}
      {bundle && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#141D2D] bg-[#080D16] px-4 py-2 font-mono text-xs tabular-nums">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <span className="text-sm font-bold text-white">{bundle.ticker}</span>
              <span className="ml-2 text-slate-400">{bundle.fundamental.company_name}</span>
              <span className="ml-2 rounded bg-[#141E30] px-1.5 py-0.5 text-[10px] text-amber-300">
                {bundle.fundamental.sector || "NSE Equity"}
              </span>
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-base font-bold text-white">
                ₹{bundle.quote.price.toLocaleString("en-IN")}
              </span>
              <span
                className={`font-semibold ${
                  bundle.quote.change_pct >= 0 ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {bundle.quote.change_pct >= 0 ? "+" : ""}
                {bundle.quote.change_pct.toFixed(2)}%
              </span>
            </div>
            <span className="text-slate-400">
              52W: ₹{bundle.quote.low_52w.toLocaleString("en-IN")} – ₹
              {bundle.quote.high_52w.toLocaleString("en-IN")}
            </span>
            {bundle.fundamental.pe_ratio && (
              <span className="text-slate-400">P/E {bundle.fundamental.pe_ratio}x</span>
            )}
          </div>

          <div className="flex items-center gap-3 text-[11px] text-slate-400">
            {bundle.alias_notice && (
              <span className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-amber-300">
                {bundle.alias_notice}
              </span>
            )}
            <span>AS OF {bundle.quote.last_date}</span>
            {bundle.snapshot && (
              <span className="rounded border border-[#1C273A] bg-[#0E1522] px-1.5 py-0.5 text-[10px] text-slate-300">
                SNAP {bundle.snapshot.id} · N={bundle.snapshot.nse_bars} NSE
              </span>
            )}
          </div>
        </div>
      )}

      {bundle?.models.advisor && <AdvisorBanner advisor={bundle.models.advisor} />}

      {error && (
        <div className="m-4 flex items-center gap-2 rounded border border-rose-500/40 bg-rose-500/10 px-4 py-3 font-mono text-xs text-rose-300">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {!bundle && loading && (
        <div className="flex-1 flex flex-col items-center justify-center p-12 font-mono text-xs text-amber-300 space-y-2">
          <div className="h-6 w-6 animate-spin rounded-full border-2 border-amber-400 border-t-transparent" />
          <div>LOADING NSE MARKET DATA, SUPPLY-CHAIN GRAPH, NEWS & ECONOMETRIC SUITE...</div>
        </div>
      )}

      {bundle && activeTab === "terminal" && (
        <main ref={gridWrapRef} className="flex-1 w-full overflow-x-hidden p-2.5">
          {gridWidth > 200 && (
            <GridLayout
              width={gridWidth}
              layout={layout}
              onLayoutChange={handleLayoutChange}
              gridConfig={{ cols: 12, rowHeight: 42, margin: [10, 10] }}
              dragConfig={{ enabled: true, handle: ".panel-drag-handle" }}
              resizeConfig={{ enabled: true }}
            >
              <div
                key="chart"
                className="flex flex-col overflow-hidden rounded-lg border border-[#1C273A] bg-[#0B111B]"
              >
                <div className="panel-drag-handle flex cursor-grab items-center justify-between border-b border-[#162032] bg-[#080D16] px-3 py-1 text-[10px] font-mono text-slate-400 active:cursor-grabbing">
                  <span>PRICE ACTION & IMPLIED MODEL VALUATION</span>
                  <GripHorizontal className="h-3.5 w-3.5 text-slate-600" />
                </div>
                <div className="flex-1 min-h-0">
                  <PriceImpliedChart
                    ticker={bundle.ticker}
                    candles={bundle.candles}
                    markers={bundle.models.event_study.markers}
                    splitDate={bundle.models.capm_apt.split_date}
                  />
                </div>
              </div>

              <div
                key="quant"
                className="flex flex-col overflow-hidden rounded-lg border border-[#1C273A] bg-[#0B111B]"
              >
                <div className="panel-drag-handle flex cursor-grab items-center justify-between border-b border-[#162032] bg-[#080D16] px-3 py-1 text-[10px] font-mono text-slate-400 active:cursor-grabbing">
                  <span>FACTOR SCORECARD, OOS MODELS & SHAP</span>
                  <GripHorizontal className="h-3.5 w-3.5 text-slate-600" />
                </div>
                <div className="flex-1 min-h-0">
                  <QuantSummaryWidget
                    bundle={bundle}
                    onOpenQuantLab={() => setActiveTab("quant")}
                  />
                </div>
              </div>

              <div
                key="supply"
                className="flex flex-col overflow-hidden rounded-lg border border-[#1C273A] bg-[#0B111B]"
              >
                <div className="panel-drag-handle flex cursor-grab items-center justify-between border-b border-[#162032] bg-[#080D16] px-3 py-1 text-[10px] font-mono text-slate-400 active:cursor-grabbing">
                  <span>INPUT SUPPLIERS & OUTPUT CUSTOMERS</span>
                  <GripHorizontal className="h-3.5 w-3.5 text-slate-600" />
                </div>
                <div className="flex-1 min-h-0">
                  <SupplyChainWidget
                    ticker={bundle.ticker}
                    price={bundle.quote.price}
                    changePct={bundle.quote.change_pct}
                    inputs={bundle.supply_chain.inputs}
                    outputs={bundle.supply_chain.outputs}
                    isAutoDefault={bundle.supply_chain.is_auto_default}
                    onUpdated={() => loadAll(false)}
                    onJumpTicker={handleJumpTicker}
                    onOpenFullView={() => setActiveTab("supply")}
                  />
                </div>
              </div>

              <div
                key="news"
                className="flex flex-col overflow-hidden rounded-lg border border-[#1C273A] bg-[#0B111B]"
              >
                <div className="panel-drag-handle flex cursor-grab items-center justify-between border-b border-[#162032] bg-[#080D16] px-3 py-1 text-[10px] font-mono text-slate-400 active:cursor-grabbing">
                  <span>CORPORATE EVENTS & SENTIMENT STREAM</span>
                  <GripHorizontal className="h-3.5 w-3.5 text-slate-600" />
                </div>
                <div className="flex-1 min-h-0">
                  <NewsEventsWidget
                    ticker={bundle.ticker}
                    news={bundle.news}
                    onRefreshBundle={() => loadAll(false)}
                  />
                </div>
              </div>
            </GridLayout>
          )}
        </main>
      )}

      {bundle && activeTab === "supply" && (
        <SupplyChainFullView
          bundle={bundle}
          onUpdated={() => loadAll(false)}
          onJumpTicker={handleJumpTicker}
        />
      )}

      {bundle && activeTab === "quant" && (
        <QuantLabView
          key={`${bundle.ticker}-${bundle.period}-${bundle.rf_annual}`}
          bundle={bundle}
          onJumpTicker={handleJumpTicker}
        />
      )}

      {bundle && activeTab === "simulator" && (
        <WhatIfSimulatorView bundle={bundle} />
      )}

      {activeTab === "universe" && (
        <UniverseDataView
          onSelectTicker={handleJumpTicker}
          onDataUpdated={() => loadAll(false)}
        />
      )}
    </div>
  );
}
