"use client";

import React, { useEffect, useState } from "react";
import { Check, Database, Download, Edit3, Landmark, RefreshCw, Upload, Users, X } from "lucide-react";
import type { FundamentalData, MacroMonthlyRow } from "@/lib/types";
import {
  fetchMacroLedger,
  fetchUniverse,
  getFiiDiiTemplateCsvUrl,
  getMacroTemplateCsvUrl,
  getOisTemplateCsvUrl,
  getUniverseTemplateCsvUrl,
  refreshMacroFred,
  refreshUniverseLive,
  updateFundamental,
  updateMacroMonth,
  uploadFiiDiiCsv,
  uploadMacroCsv,
  uploadOisCsv,
  uploadUniverseCsv,
} from "@/lib/api";

interface UniverseDataViewProps {
  onSelectTicker: (ticker: string) => void;
  onDataUpdated: () => void;
}

function sourcePill(src?: string) {
  if (src === "Live Filing" || src === "FRED Live" || src === "MoSPI Live" || src === "NSE Live") {
    return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  }
  if (src === "User CSV") {
    return "border-sky-500/40 bg-sky-500/15 text-sky-300";
  }
  if (src === "Unpublished") {
    return "border-slate-600/40 bg-slate-700/20 text-slate-400";
  }
  return "border-amber-500/40 bg-amber-500/15 text-amber-300";
}

export default function UniverseDataView({
  onSelectTicker,
  onDataUpdated,
}: UniverseDataViewProps) {
  const [ledgerTab, setLedgerTab] = useState<"firms" | "macro">("firms");

  // Firm fundamentals state
  const [rows, setRows] = useState<FundamentalData[]>([]);
  const [editingTicker, setEditingTicker] = useState<string | null>(null);
  const [editEmp, setEditEmp] = useState("");
  const [editAge, setEditAge] = useState("");
  const [editEtr, setEditEtr] = useState("");
  const [editTaxCr, setEditTaxCr] = useState("");

  // Macro monthly ledger state
  const [macroRows, setMacroRows] = useState<MacroMonthlyRow[]>([]);
  const [macroCtx, setMacroCtx] = useState<{ fii_dii_days?: number; ois_days?: number; fii_dii_latest?: { date: string; fii_net_cr: number | null; dii_net_cr: number | null; source: string } | null }>({});
  const [editingMonth, setEditingMonth] = useState<string | null>(null);
  const [editRepo, setEditRepo] = useState("");
  const [editY10, setEditY10] = useState("");
  const [editCpi, setEditCpi] = useState("");

  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const loadFirms = async () => {
    const items = await fetchUniverse();
    setRows(items);
  };

  const loadMacro = async () => {
    const res = await fetchMacroLedger();
    setMacroRows(res.items);
    setMacroCtx(res.context);
  };

  useEffect(() => {
    let cancelled = false;
    fetchUniverse().then((items) => {
      if (!cancelled) setRows(items);
    });
    fetchMacroLedger().then((res) => {
      if (!cancelled) {
        setMacroRows(res.items);
        setMacroCtx(res.context);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const startEdit = (r: FundamentalData) => {
    setEditingTicker(r.ticker);
    setEditEmp(r.employees ? String(r.employees) : "");
    setEditAge(r.median_age ? String(r.median_age) : "");
    setEditEtr(
      r.effective_tax_rate !== null && r.effective_tax_rate !== undefined
        ? String((r.effective_tax_rate * 100).toFixed(2))
        : ""
    );
    setEditTaxCr(r.tax_paid_cr ? String(r.tax_paid_cr) : "");
  };

  const saveEdit = async (ticker: string) => {
    setBusy(true);
    try {
      await updateFundamental(ticker, {
        employees: editEmp ? parseInt(editEmp, 10) : undefined,
        median_age: editAge ? parseFloat(editAge) : undefined,
        effective_tax_rate: editEtr ? parseFloat(editEtr) / 100.0 : undefined,
        tax_paid_cr: editTaxCr ? parseFloat(editTaxCr) : undefined,
      });
      setEditingTicker(null);
      await loadFirms();
      onDataUpdated();
      setMsg(`Saved custom fundamentals for ${ticker} (marked User CSV).`);
    } finally {
      setBusy(false);
    }
  };

  const handleRefreshLive = async () => {
    setBusy(true);
    setMsg("Refreshing live Yahoo Finance headcount & income-statement taxes across all 24 NSE firms...");
    try {
      const updated = await refreshUniverseLive();
      setRows(updated);
      onDataUpdated();
      setMsg("Live Yahoo Finance filings refreshed (existing User CSV overrides preserved).");
    } finally {
      setBusy(false);
    }
  };

  const handleUploadCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    try {
      const res = await uploadUniverseCsv(f);
      setRows(res.items);
      onDataUpdated();
      setMsg(`Imported ${res.updated} rows from CSV.`);
    } finally {
      setBusy(false);
    }
  };

  const startMacroEdit = (m: MacroMonthlyRow) => {
    setEditingMonth(m.month);
    setEditRepo(m.repo_rate !== null ? String(m.repo_rate) : "");
    setEditY10(m.yield_10y !== null ? String(m.yield_10y) : "");
    setEditCpi(m.cpi_yoy !== null ? String(m.cpi_yoy) : "");
  };

  const saveMacroEdit = async (month: string) => {
    setBusy(true);
    try {
      await updateMacroMonth(month, {
        repo_rate: editRepo ? parseFloat(editRepo) : undefined,
        yield_10y: editY10 ? parseFloat(editY10) : undefined,
        cpi_yoy: editCpi ? parseFloat(editCpi) : undefined,
      });
      setEditingMonth(null);
      await loadMacro();
      onDataUpdated();
      setMsg(`Saved custom macro figures for ${month} (marked User CSV).`);
    } finally {
      setBusy(false);
    }
  };

  const handleRefreshFred = async () => {
    setBusy(true);
    setMsg("Syncing live feeds (RBI 10Y G-Sec, CPI, MoSPI India IIP, India EPU, NSE FII/DII)...");
    try {
      const res = await refreshMacroFred();
      setMacroRows(res.items);
      setMacroCtx(res.context);
      onDataUpdated();
      setMsg("Live macro feeds synced (MoSPI India IIP + FRED EPU + NSE FII/DII preserved alongside User CSVs).");
    } finally {
      setBusy(false);
    }
  };

  const handleUploadFiiDiiCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    try {
      const res = await uploadFiiDiiCsv(f);
      await loadMacro();
      onDataUpdated();
      setMsg(`Imported ${res.updated} daily FII/DII flow rows (ledger total: ${res.count} days).`);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadOisCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    try {
      const res = await uploadOisCsv(f);
      await loadMacro();
      onDataUpdated();
      setMsg(`Imported ${res.updated} daily MIBOR OIS curve rows (ledger total: ${res.count} days).`);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadMacroCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    try {
      const res = await uploadMacroCsv(f);
      setMacroRows(res.items);
      onDataUpdated();
      setMsg(`Imported ${res.updated} macro months from CSV.`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="p-4 max-w-7xl mx-auto space-y-4 font-mono">
      {/* Sub-view switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3">
        <div className="flex items-center gap-1.5 rounded border border-[#1C273A] bg-[#080D16] p-0.5 text-xs">
          <button
            onClick={() => setLedgerTab("firms")}
            className={`flex items-center gap-1.5 rounded px-3 py-1.5 transition ${
              ledgerTab === "firms"
                ? "bg-amber-500/20 text-amber-300 border border-amber-500/40 font-bold"
                : "text-slate-400 hover:text-white border border-transparent"
            }`}
          >
            <Users className="h-3.5 w-3.5" />
            FIRM WORKFORCE & TAX LEDGER ({rows.length})
          </button>
          <button
            onClick={() => setLedgerTab("macro")}
            className={`flex items-center gap-1.5 rounded px-3 py-1.5 transition ${
              ledgerTab === "macro"
                ? "bg-amber-500/20 text-amber-300 border border-amber-500/40 font-bold"
                : "text-slate-400 hover:text-white border border-transparent"
            }`}
          >
            <Landmark className="h-3.5 w-3.5" />
            RBI MACRO LEDGER: REPO / 10Y / CPI ({macroRows.length}M)
          </button>
        </div>

        {ledgerTab === "firms" ? (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <a
              href={getUniverseTemplateCsvUrl()}
              className="flex items-center gap-1.5 rounded border border-[#26344C] bg-[#101827] px-3 py-1.5 text-slate-300 hover:text-white"
            >
              <Download className="h-3.5 w-3.5" />
              CSV TEMPLATE
            </a>
            <label className="flex cursor-pointer items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-sky-300 hover:bg-sky-500/25">
              <Upload className="h-3.5 w-3.5" />
              UPLOAD CSV
              <input type="file" accept=".csv" className="hidden" onChange={handleUploadCsv} />
            </label>
            <button
              onClick={handleRefreshLive}
              disabled={busy}
              className="flex items-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
              REFRESH LIVE FILINGS
            </button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <a
              href={getMacroTemplateCsvUrl()}
              className="flex items-center gap-1.5 rounded border border-[#26344C] bg-[#101827] px-3 py-1.5 text-slate-300 hover:text-white"
            >
              <Download className="h-3.5 w-3.5" />
              MACRO CSV TEMPLATE
            </a>
            <label className="flex cursor-pointer items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-sky-300 hover:bg-sky-500/25">
              <Upload className="h-3.5 w-3.5" />
              UPLOAD MACRO CSV
              <input type="file" accept=".csv" className="hidden" onChange={handleUploadMacroCsv} />
            </label>
            <button
              onClick={handleRefreshFred}
              disabled={busy}
              className="flex items-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
              SYNC FRED LIVE
            </button>
          </div>
        )}
      </div>

      {msg && (
        <div className="rounded border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
          {msg}
        </div>
      )}

      {ledgerTab === "firms" ? (
        <div className="overflow-x-auto rounded-lg border border-[#1C273A] bg-[#0B111B]">
          <div className="border-b border-[#1C273A] px-4 py-2.5 text-xs text-slate-400">
            <Database className="inline h-3.5 w-3.5 mr-1.5 text-amber-400" />
            Feeds the Fama-MacBeth cross-sectional model. Every cell tracks provenance (<span className="text-emerald-300">Live Filing</span>, <span className="text-amber-300">Benchmark Estimate</span>, or <span className="text-sky-300">User CSV</span>).
          </div>
          <table className="w-full text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-[#1C273A] bg-[#080D16] text-[11px] text-slate-400">
                <th className="px-3 py-2.5">TICKER</th>
                <th className="px-3 py-2.5">COMPANY</th>
                <th className="px-3 py-2.5">SECTOR</th>
                <th className="px-3 py-2.5 text-right">EMPLOYEES</th>
                <th className="px-3 py-2.5 text-right">MEDIAN AGE</th>
                <th className="px-3 py-2.5 text-right">EFF. TAX %</th>
                <th className="px-3 py-2.5 text-right">TAX PAID (₹Cr)</th>
                <th className="px-3 py-2.5 text-right">MCAP (₹Cr)</th>
                <th className="px-3 py-2.5 text-center">EDIT</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#141D2D]">
              {rows.map((r) => {
                const isEd = editingTicker === r.ticker;
                return (
                  <tr key={r.ticker} className="hover:bg-[#101827]">
                    <td className="px-3 py-2">
                      <button
                        onClick={() => onSelectTicker(r.ticker)}
                        className="font-bold text-amber-300 hover:underline"
                      >
                        {r.ticker}
                      </button>
                    </td>
                    <td className="px-3 py-2 text-slate-200">{r.company_name}</td>
                    <td className="px-3 py-2 text-slate-400">{r.sector}</td>

                    <td className="px-3 py-2 text-right">
                      {isEd ? (
                        <input
                          value={editEmp}
                          onChange={(e) => setEditEmp(e.target.value)}
                          className="w-24 rounded border border-amber-500/50 bg-[#06090F] px-1.5 py-0.5 text-right text-white"
                        />
                      ) : (
                        <div className="flex flex-col items-end">
                          <span>{r.employees ? r.employees.toLocaleString("en-IN") : "--"}</span>
                          <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(r.employees_source)}`}>
                            {r.employees_source}
                          </span>
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-2 text-right">
                      {isEd ? (
                        <input
                          value={editAge}
                          onChange={(e) => setEditAge(e.target.value)}
                          className="w-16 rounded border border-amber-500/50 bg-[#06090F] px-1.5 py-0.5 text-right text-white"
                        />
                      ) : (
                        <div className="flex flex-col items-end">
                          <span>{r.median_age ? `${r.median_age.toFixed(1)}y` : "--"}</span>
                          <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(r.age_source)}`}>
                            {r.age_source}
                          </span>
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-2 text-right">
                      {isEd ? (
                        <input
                          value={editEtr}
                          onChange={(e) => setEditEtr(e.target.value)}
                          className="w-16 rounded border border-amber-500/50 bg-[#06090F] px-1.5 py-0.5 text-right text-white"
                        />
                      ) : (
                        <div className="flex flex-col items-end">
                          <span>
                            {r.effective_tax_rate !== null && r.effective_tax_rate !== undefined
                              ? `${(r.effective_tax_rate * 100).toFixed(1)}%`
                              : "--"}
                          </span>
                          <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(r.tax_source)}`}>
                            {r.tax_source}
                          </span>
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-2 text-right text-slate-300">
                      {isEd ? (
                        <input
                          value={editTaxCr}
                          onChange={(e) => setEditTaxCr(e.target.value)}
                          className="w-20 rounded border border-amber-500/50 bg-[#06090F] px-1.5 py-0.5 text-right text-white"
                        />
                      ) : r.tax_paid_cr !== null && r.tax_paid_cr !== undefined ? (
                        `₹${r.tax_paid_cr.toLocaleString("en-IN")}`
                      ) : (
                        "--"
                      )}
                    </td>

                    <td className="px-3 py-2 text-right text-slate-400">
                      {r.market_cap_cr ? `₹${Math.round(r.market_cap_cr).toLocaleString("en-IN")}` : "--"}
                    </td>

                    <td className="px-3 py-2 text-center">
                      {isEd ? (
                        <div className="flex items-center justify-center gap-1">
                          <button
                            onClick={() => saveEdit(r.ticker)}
                            className="rounded bg-emerald-500/20 p-1 text-emerald-300 hover:bg-emerald-500/30"
                          >
                            <Check className="h-3.5 w-3.5" />
                          </button>
                          <button
                            onClick={() => setEditingTicker(null)}
                            className="rounded bg-slate-700/40 p-1 text-slate-300"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      ) : (
                        <button
                          onClick={() => startEdit(r)}
                          className="rounded border border-[#243248] p-1 text-slate-400 hover:border-amber-500/50 hover:text-amber-300"
                        >
                          <Edit3 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="space-y-4">
          {/* FII/DII & MIBOR OIS Historical CSV Importers */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-semibold text-amber-300">NSE DAILY FII / DII FLOW LEDGER ({macroCtx.fii_dii_days ?? 0}/60 DAYS)</div>
                <div className="text-[10px] text-slate-400">
                  {macroCtx.fii_dii_latest
                    ? `Latest ${macroCtx.fii_dii_latest.date}: FII ₹${macroCtx.fii_dii_latest.fii_net_cr?.toLocaleString("en-IN") ?? "--"}Cr · DII ₹${macroCtx.fii_dii_latest.dii_net_cr?.toLocaleString("en-IN") ?? "--"}Cr`
                    : "Auto-captures today on sync; upload historical CSV for >=60d Granger causality."}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <a href={getFiiDiiTemplateCsvUrl()} className="rounded border border-[#26344C] bg-[#101827] px-2.5 py-1 text-[11px] text-slate-300 hover:text-white">
                  FII/DII TEMPLATE
                </a>
                <label className="cursor-pointer rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[11px] text-sky-300 hover:bg-sky-500/25">
                  UPLOAD FII/DII CSV
                  <input type="file" accept=".csv" className="hidden" onChange={handleUploadFiiDiiCsv} />
                </label>
              </div>
            </div>

            <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-semibold text-emerald-300">MIBOR OIS SWAP CURVE ({macroCtx.ois_days ?? 0} DAYS)</div>
                <div className="text-[10px] text-slate-400">
                  Feeds RBI WP 03/2024 Target & Path MPC Surprises (defaults to ^NSEBANK proxy when empty).
                </div>
              </div>
              <div className="flex items-center gap-2">
                <a href={getOisTemplateCsvUrl()} className="rounded border border-[#26344C] bg-[#101827] px-2.5 py-1 text-[11px] text-slate-300 hover:text-white">
                  OIS TEMPLATE
                </a>
                <label className="cursor-pointer rounded border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] text-emerald-300 hover:bg-emerald-500/25">
                  UPLOAD OIS CSV
                  <input type="file" accept=".csv" className="hidden" onChange={handleUploadOisCsv} />
                </label>
              </div>
            </div>
          </div>

          <div className="overflow-x-auto rounded-lg border border-[#1C273A] bg-[#0B111B]">
            <div className="border-b border-[#1C273A] px-4 py-2.5 text-xs text-slate-400">
              <Landmark className="inline h-3.5 w-3.5 mr-1.5 text-amber-400" />
              Feeds Monthly Chen-Roll-Ross Macro-APT and Dynamic Rf(t). Combines <span className="text-emerald-300">MoSPI India IIP</span>, FRED <span className="text-emerald-300">INDEPUINDXM</span> & <span className="text-emerald-300">INDIRLTLT01STM</span>, and RBI MPC dates.
            </div>
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[#1C273A] bg-[#080D16] text-[11px] text-slate-400">
                  <th className="px-3 py-2.5">MONTH</th>
                  <th className="px-3 py-2.5 text-right">RBI REPO (%)</th>
                  <th className="px-3 py-2.5 text-right">INDIA 10Y G-SEC (%)</th>
                  <th className="px-3 py-2.5 text-right">SPREAD (%)</th>
                  <th className="px-3 py-2.5 text-right">CPI YoY (%)</th>
                  <th className="px-3 py-2.5 text-right">MoSPI IIP</th>
                  <th className="px-3 py-2.5 text-right">INDIA EPU</th>
                  <th className="px-3 py-2.5 text-center">EDIT</th>
                </tr>
              </thead>
            <tbody className="divide-y divide-[#141D2D]">
              {macroRows.map((m) => {
                const isEd = editingMonth === m.month;
                const spread =
                  m.yield_10y !== null && m.repo_rate !== null
                    ? m.yield_10y - m.repo_rate
                    : null;
                return (
                  <tr key={m.month} className="hover:bg-[#101827]">
                    <td className="px-3 py-2 font-bold text-amber-300">{m.month}</td>

                    <td className="px-3 py-2 text-right">
                      {isEd ? (
                        <input
                          value={editRepo}
                          onChange={(e) => setEditRepo(e.target.value)}
                          className="w-20 rounded border border-amber-500/50 bg-[#06090F] px-1.5 py-0.5 text-right text-white"
                        />
                      ) : (
                        <div className="flex flex-col items-end">
                          <span>{m.repo_rate !== null ? `${m.repo_rate.toFixed(2)}%` : "--"}</span>
                          <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(m.repo_source)}`}>
                            {m.repo_source}
                          </span>
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-2 text-right">
                      {isEd ? (
                        <input
                          value={editY10}
                          onChange={(e) => setEditY10(e.target.value)}
                          className="w-20 rounded border border-amber-500/50 bg-[#06090F] px-1.5 py-0.5 text-right text-white"
                        />
                      ) : (
                        <div className="flex flex-col items-end">
                          <span>{m.yield_10y !== null ? `${m.yield_10y.toFixed(2)}%` : "--"}</span>
                          <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(m.yield_source)}`}>
                            {m.yield_source}
                          </span>
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-2 text-right">
                      {spread !== null ? (
                        <span className={spread >= 0 ? "text-emerald-400 font-semibold" : "text-rose-400 font-semibold"}>
                          {spread >= 0 ? "+" : ""}
                          {spread.toFixed(2)}%
                        </span>
                      ) : (
                        "--"
                      )}
                    </td>

                    <td className="px-3 py-2 text-right">
                      {isEd ? (
                        <input
                          value={editCpi}
                          onChange={(e) => setEditCpi(e.target.value)}
                          className="w-20 rounded border border-amber-500/50 bg-[#06090F] px-1.5 py-0.5 text-right text-white"
                        />
                      ) : (
                        <div className="flex flex-col items-end">
                          <span>{m.cpi_yoy !== null ? `${m.cpi_yoy.toFixed(2)}%` : "--"}</span>
                          <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(m.cpi_source)}`}>
                            {m.cpi_source}
                          </span>
                        </div>
                      )}
                    </td>

                    <td className="px-3 py-2 text-right">
                      <div className="flex flex-col items-end">
                        <span>{m.indpro !== null && m.indpro !== undefined ? m.indpro.toFixed(1) : "--"}</span>
                        <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(m.iip_source)}`}>
                          {m.iip_source ?? "Unpublished"}
                        </span>
                      </div>
                    </td>

                    <td className="px-3 py-2 text-right">
                      <div className="flex flex-col items-end">
                        <span>{m.epu !== null && m.epu !== undefined ? m.epu.toFixed(1) : "--"}</span>
                        <span className={`mt-0.5 rounded border px-1 text-[9px] ${sourcePill(m.epu_source)}`}>
                          {m.epu_source ?? "Unpublished"}
                        </span>
                      </div>
                    </td>

                    <td className="px-3 py-2 text-center">
                      {isEd ? (
                        <div className="flex items-center justify-center gap-1">
                          <button
                            onClick={() => saveMacroEdit(m.month)}
                            className="rounded bg-emerald-500/20 p-1 text-emerald-300 hover:bg-emerald-500/30"
                          >
                            <Check className="h-3.5 w-3.5" />
                          </button>
                          <button
                            onClick={() => setEditingMonth(null)}
                            className="rounded bg-slate-700/40 p-1 text-slate-300"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      ) : (
                        <button
                          onClick={() => startMacroEdit(m)}
                          className="rounded border border-[#243248] p-1 text-slate-400 hover:border-amber-500/50 hover:text-amber-300"
                        >
                          <Edit3 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          </div>
        </div>
      )}
    </div>
  );
}
