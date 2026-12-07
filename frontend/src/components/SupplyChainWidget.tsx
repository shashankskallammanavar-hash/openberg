"use client";

import React, { useState } from "react";
import { AlertTriangle, ArrowRight, ArrowUpRight, Edit3, Plus, Save, Trash2, Upload, X } from "lucide-react";
import type { SupplyChainPeer } from "@/lib/types";
import { updateSupplyChain, uploadSupplyChainCsv } from "@/lib/api";

interface SupplyChainWidgetProps {
  ticker: string;
  price: number;
  changePct: number;
  inputs: SupplyChainPeer[];
  outputs: SupplyChainPeer[];
  isAutoDefault?: boolean;
  onUpdated: () => void;
  onJumpTicker: (sym: string) => void;
  onOpenFullView: () => void;
}

export default function SupplyChainWidget({
  ticker,
  price,
  changePct,
  inputs,
  outputs,
  isAutoDefault,
  onUpdated,
  onJumpTicker,
  onOpenFullView,
}: SupplyChainWidgetProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<SupplyChainPeer[]>([]);
  const [newPeer, setNewPeer] = useState("");
  const [newRole, setNewRole] = useState<"input" | "output">("input");
  const [newWeight, setNewWeight] = useState("0.25");
  const [newRel, setNewRel] = useState("");
  const [saving, setSaving] = useState(false);

  const openEditor = () => {
    setDraft([...inputs, ...outputs].map((x) => ({ ...x })));
    setEditing(true);
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      await updateSupplyChain(
        ticker,
        draft.map((d) => ({
          peer_ticker: d.peer_ticker,
          role: d.role,
          weight: Number(d.weight) || 0.1,
          label: d.label || d.peer_ticker.split(".")[0],
          relationship: d.relationship || "",
          weight_basis: d.weight_basis || "User Ind AS 108 / Custom",
        }))
      );
      setEditing(false);
      onUpdated();
    } finally {
      setSaving(false);
    }
  };

  const handleAddPeer = () => {
    const sym = newPeer.trim().toUpperCase();
    if (!sym) return;
    setDraft((prev) => [
      ...prev,
      {
        peer_ticker: sym,
        role: newRole,
        weight: parseFloat(newWeight) || 0.25,
        label: sym.split(".")[0],
        relationship: newRel.trim() || (newRole === "input" ? "Supplier" : "Customer"),
      },
    ]);
    setNewPeer("");
    setNewRel("");
  };

  const handleCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setSaving(true);
    try {
      await uploadSupplyChainCsv(ticker, file);
      setEditing(false);
      onUpdated();
    } finally {
      setSaving(false);
    }
  };

  const renderPeerCard = (p: SupplyChainPeer, side: "input" | "output") => {
    const accent =
      side === "input"
        ? "border-emerald-500/35 hover:border-emerald-400/70"
        : "border-sky-500/35 hover:border-sky-400/70";
    const pct = p.chg_1m_pct ?? p.chg_1d_pct;
    return (
      <div
        key={`${p.role}-${p.peer_ticker}`}
        onClick={() => {
          if (!p.peer_ticker.startsWith("^") && !p.peer_ticker.includes("=")) {
            onJumpTicker(p.peer_ticker);
          }
        }}
        className={`cursor-pointer rounded border bg-[#0E1522] px-2.5 py-2 transition ${accent}`}
      >
        <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
          <span className="font-bold text-slate-100 truncate">{p.label || p.peer_ticker}</span>
          <span className="rounded bg-[#182235] px-1.5 py-0.5 text-[10px] text-amber-300 tabular-nums">
            w {(p.weight * 100).toFixed(0)}%
          </span>
        </div>
        <div className="mt-0.5 flex items-center justify-between font-mono text-[10px] text-slate-400 tabular-nums">
          <span>{p.peer_ticker}</span>
          {pct !== null && pct !== undefined && (
            <span className={pct >= 0 ? "text-emerald-400" : "text-rose-400"}>
              1M {pct >= 0 ? "+" : ""}
              {pct.toFixed(1)}%
            </span>
          )}
        </div>
        <div className="mt-1 flex items-center justify-between text-[10px] text-slate-500">
          <span className="truncate max-w-[140px]" title={p.relationship}>
            {p.relationship}
          </span>
          <div className="flex items-center gap-1.5">
            {p.weight_basis && (
              <span className="rounded bg-[#131C2D] px-1 text-[9px] text-slate-400" title={p.weight_basis}>
                {p.weight_basis.includes("Curated") ? "Bench Wt" : p.weight_basis.includes("Auto") ? "Proxy Wt" : "Custom Wt"}
              </span>
            )}
            {p.corr_with_target !== null && p.corr_with_target !== undefined && (
              <span className="font-mono text-slate-400 tabular-nums">
                ρ={p.corr_with_target.toFixed(2)}
              </span>
            )}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#182234] px-3 py-1.5 text-[11px] font-mono">
        <div className="flex items-center gap-2">
          <span className="text-slate-300 font-semibold">
            INPUTS ({inputs.length}) → TARGET → OUTPUTS ({outputs.length})
          </span>
          {isAutoDefault && (
            <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 text-[9px] text-amber-300">
              <AlertTriangle className="h-2.5 w-2.5" /> AUTO PROXY
            </span>
          )}
        </div>
        {!editing ? (
          <div className="flex items-center gap-1.5">
            <button
              onClick={onOpenFullView}
              className="flex items-center gap-0.5 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 text-[10px] text-sky-300 hover:bg-sky-500/20"
            >
              VIEW ALL ({inputs.length + outputs.length}) <ArrowUpRight className="h-3 w-3" />
            </button>
            <button
              onClick={openEditor}
              className="flex items-center gap-1 rounded border border-[#243248] bg-[#101827] px-2 py-0.5 text-amber-300 hover:border-amber-500/50"
            >
              <Edit3 className="h-3 w-3" />
              EDIT
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-1.5">
            <label className="flex cursor-pointer items-center gap-1 rounded border border-[#243248] bg-[#101827] px-2 py-0.5 text-slate-300 hover:text-white">
              <Upload className="h-3 w-3" />
              CSV
              <input type="file" accept=".csv" className="hidden" onChange={handleCsv} />
            </label>
            <button
              onClick={handleSave}
              disabled={saving}
              className="flex items-center gap-1 rounded bg-amber-500 px-2 py-0.5 font-bold text-slate-950 hover:bg-amber-400"
            >
              <Save className="h-3 w-3" />
              {saving ? "SAVING..." : "APPLY"}
            </button>
            <button
              onClick={() => setEditing(false)}
              className="rounded border border-[#243248] p-0.5 text-slate-400 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {!editing ? (
        <div className="flex-1 overflow-y-auto p-3">
          <div className="grid grid-cols-1 md:grid-cols-7 gap-2 items-center h-full">
            {/* Left: Inputs */}
            <div className="md:col-span-3 space-y-2">
              <div className="text-[10px] font-mono font-semibold uppercase tracking-wider text-emerald-400">
                Upstream Inputs (Suppliers / Costs)
              </div>
              <div className="space-y-1.5">
                {inputs.map((p) => renderPeerCard(p, "input"))}
              </div>
            </div>

            {/* Center: Target Hub */}
            <div className="md:col-span-1 flex flex-col items-center justify-center py-2">
              <div className="hidden md:flex items-center gap-1 text-emerald-500/70 mb-2">
                <span className="h-px w-4 bg-emerald-500/50" />
                <ArrowRight className="h-3.5 w-3.5" />
              </div>
              <div className="w-full rounded-lg border-2 border-amber-500/60 bg-amber-500/10 px-2 py-3 text-center font-mono shadow-lg">
                <div className="text-[10px] text-amber-400">TARGET</div>
                <div className="text-xs font-bold text-white truncate">
                  {ticker.split(".")[0]}
                </div>
                <div className="mt-1 text-xs font-semibold text-slate-100 tabular-nums">
                  ₹{price.toLocaleString("en-IN")}
                </div>
                <div
                  className={`text-[10px] tabular-nums ${
                    changePct >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {changePct >= 0 ? "+" : ""}
                  {changePct.toFixed(2)}%
                </div>
              </div>
              <div className="hidden md:flex items-center gap-1 text-sky-500/70 mt-2">
                <span className="h-px w-4 bg-sky-500/50" />
                <ArrowRight className="h-3.5 w-3.5" />
              </div>
            </div>

            {/* Right: Outputs */}
            <div className="md:col-span-3 space-y-2">
              <div className="text-[10px] font-mono font-semibold uppercase tracking-wider text-sky-400">
                Downstream Outputs (Customers / Demand)
              </div>
              <div className="space-y-1.5">
                {outputs.map((p) => renderPeerCard(p, "output"))}
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex-1 overflow-y-auto p-3 space-y-3 text-xs font-mono">
          <div className="grid grid-cols-12 gap-2 items-center rounded border border-[#1E2B40] bg-[#0E1522] p-2">
            <select
              value={newRole}
              onChange={(e) => setNewRole(e.target.value as "input" | "output")}
              className="col-span-2 rounded border border-[#243248] bg-[#080D16] px-2 py-1 text-slate-200"
            >
              <option value="input">INPUT</option>
              <option value="output">OUTPUT</option>
            </select>
            <input
              value={newPeer}
              onChange={(e) => setNewPeer(e.target.value)}
              placeholder="Ticker e.g. HINDALCO"
              className="col-span-3 rounded border border-[#243248] bg-[#080D16] px-2 py-1 text-slate-200"
            />
            <input
              value={newWeight}
              onChange={(e) => setNewWeight(e.target.value)}
              placeholder="Wt"
              className="col-span-2 rounded border border-[#243248] bg-[#080D16] px-2 py-1 text-slate-200"
            />
            <input
              value={newRel}
              onChange={(e) => setNewRel(e.target.value)}
              placeholder="Relationship note"
              className="col-span-4 rounded border border-[#243248] bg-[#080D16] px-2 py-1 text-slate-200"
            />
            <button
              onClick={handleAddPeer}
              className="col-span-1 flex items-center justify-center rounded bg-emerald-500/20 py-1 text-emerald-300 hover:bg-emerald-500/30"
            >
              <Plus className="h-4 w-4" />
            </button>
          </div>

          <div className="space-y-1.5">
            {draft.map((item, idx) => (
              <div
                key={`${item.role}-${item.peer_ticker}-${idx}`}
                className="grid grid-cols-12 gap-2 items-center rounded border border-[#192336] bg-[#0A101B] px-2 py-1.5"
              >
                <span
                  className={`col-span-2 font-bold ${
                    item.role === "input" ? "text-emerald-400" : "text-sky-400"
                  }`}
                >
                  {item.role.toUpperCase()}
                </span>
                <span className="col-span-3 text-slate-100">{item.peer_ticker}</span>
                <input
                  type="number"
                  step="0.05"
                  min="0.01"
                  value={item.weight}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value) || 0.1;
                    setDraft((prev) =>
                      prev.map((x, i) => (i === idx ? { ...x, weight: v } : x))
                    );
                  }}
                  className="col-span-2 rounded border border-[#243248] bg-[#070B12] px-1.5 py-0.5 text-slate-200 tabular-nums"
                />
                <span className="col-span-4 truncate text-slate-400">
                  {item.relationship}
                </span>
                <button
                  onClick={() =>
                    setDraft((prev) => prev.filter((_, i) => i !== idx))
                  }
                  className="col-span-1 flex justify-center text-rose-400 hover:text-rose-300"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
