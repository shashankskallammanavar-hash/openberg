"use client";

import React, { useState } from "react";
import { AlertTriangle, ArrowRight, Edit3, Network, Plus, Save, Trash2, Upload, X } from "lucide-react";
import type { SupplyChainPeer, TerminalBundle } from "@/lib/types";
import { updateSupplyChain, uploadSupplyChainCsv } from "@/lib/api";

interface SupplyChainFullViewProps {
  bundle: TerminalBundle;
  onUpdated: () => void;
  onJumpTicker: (sym: string) => void;
}

export default function SupplyChainFullView({
  bundle,
  onUpdated,
  onJumpTicker,
}: SupplyChainFullViewProps) {
  const { ticker, quote, supply_chain, models } = bundle;
  const { inputs, outputs, individual_betas = [], is_auto_default, is_curated_preset } = supply_chain;

  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<SupplyChainPeer[]>([]);
  const [newPeer, setNewPeer] = useState("");
  const [newRole, setNewRole] = useState<"input" | "output">("input");
  const [newWeight, setNewWeight] = useState("0.25");
  const [newRel, setNewRel] = useState("");
  const [saving, setSaving] = useState(false);

  const betaMap = new Map(individual_betas.map((b) => [`${b.role}:${b.peer_ticker}`, b]));
  const aptCoefs = models.capm_apt.apt?.coefficients ?? [];
  const inputBasketBeta = aptCoefs.find((c) => c.factor === "input_ret")?.beta;
  const outputBasketBeta = aptCoefs.find((c) => c.factor === "output_ret")?.beta;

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

  const renderNode = (p: SupplyChainPeer, side: "input" | "output") => {
    const b = betaMap.get(`${side}:${p.peer_ticker}`);
    const clickable = !p.peer_ticker.startsWith("^") && !p.peer_ticker.includes("=");
    const borderCls =
      side === "input"
        ? "border-emerald-500/40 hover:border-emerald-400"
        : "border-sky-500/40 hover:border-sky-400";
    return (
      <div
        key={`${side}-${p.peer_ticker}`}
        onClick={() => clickable && onJumpTicker(p.peer_ticker)}
        className={`rounded-lg border bg-[#0E1522] p-3 transition ${borderCls} ${
          clickable ? "cursor-pointer" : ""
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <div>
            <span className="text-sm font-bold text-white">{p.label || p.peer_ticker}</span>
            <span className="ml-2 text-[11px] text-slate-400">{p.peer_ticker}</span>
          </div>
          <span className="rounded bg-[#182235] px-2 py-0.5 text-[11px] font-bold text-amber-300 tabular-nums">
            Wt {(p.weight * 100).toFixed(0)}%
          </span>
        </div>
        <div className="mt-1 flex items-center justify-between gap-2 text-[11px]">
          <p className="text-slate-400">{p.relationship}</p>
          {p.weight_basis && (
            <span className="shrink-0 rounded border border-[#243248] bg-[#0B111B] px-1.5 py-0.5 text-[9px] text-slate-400">
              {p.weight_basis}
            </span>
          )}
        </div>
        <div className="mt-2 grid grid-cols-4 gap-2 border-t border-[#1A2538] pt-2 text-[11px] tabular-nums">
          <div>
            <div className="text-[9px] text-slate-500">PRICE</div>
            <div className="text-slate-200">{p.price !== null && p.price !== undefined ? p.price.toLocaleString("en-IN") : "--"}</div>
          </div>
          <div>
            <div className="text-[9px] text-slate-500">1M CHG</div>
            <div className={(p.chg_1m_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
              {p.chg_1m_pct !== null && p.chg_1m_pct !== undefined
                ? `${p.chg_1m_pct >= 0 ? "+" : ""}${p.chg_1m_pct.toFixed(1)}%`
                : "--"}
            </div>
          </div>
          <div>
            <div className="text-[9px] text-slate-500">CORR ρ</div>
            <div className="text-slate-300">{p.corr_with_target !== null && p.corr_with_target !== undefined ? p.corr_with_target.toFixed(2) : "--"}</div>
          </div>
          <div>
            <div className="text-[9px] text-slate-500">PARTIAL β</div>
            <div className={b?.significant_5pct ? "font-bold text-amber-300" : "text-slate-300"}>
              {b ? `${b.partial_beta.toFixed(2)}${b.significant_5pct ? "*" : ""}` : "--"}
            </div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="p-4 max-w-7xl mx-auto space-y-4 font-mono text-xs">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1C273A] bg-[#0B111B] p-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2 text-sm font-bold text-amber-300">
            <Network className="h-4 w-4" />
            <span>
              FULL PRODUCTION NETWORK FOR {ticker} — {inputs.length} INPUT SUPPLIERS & {outputs.length} OUTPUT BUYERS
            </span>
            {is_auto_default ? (
              <span className="inline-flex items-center gap-1 rounded border border-amber-500/50 bg-amber-500/15 px-2 py-0.5 text-[10px] text-amber-200">
                <AlertTriangle className="h-3 w-3" /> AUTO-DEFAULT PROXY
              </span>
            ) : is_curated_preset ? (
              <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] text-emerald-300">
                CURATED SUPPLY CHAIN
              </span>
            ) : (
              <span className="rounded border border-sky-500/40 bg-sky-500/15 px-2 py-0.5 text-[10px] text-sky-300">
                CUSTOM USER LINKS
              </span>
            )}
          </div>
          <p className="text-slate-400">
            Click any supplier or customer card to jump to that company. Partial β measures price sensitivity controlling for NIFTY 50 (<span className="text-amber-300 font-bold">*</span> indicates p &lt; 0.05).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label className="flex cursor-pointer items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-sky-300 hover:bg-sky-500/25">
            <Upload className="h-3.5 w-3.5" />
            UPLOAD CSV
            <input type="file" accept=".csv" className="hidden" onChange={handleCsv} />
          </label>
          {!editing ? (
            <button
              onClick={openEditor}
              className="flex items-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-amber-300 hover:bg-amber-500/25"
            >
              <Edit3 className="h-3.5 w-3.5" />
              EDIT SUPPLIERS & BUYERS
            </button>
          ) : (
            <>
              <button
                onClick={handleSave}
                disabled={saving}
                className="flex items-center gap-1.5 rounded bg-amber-500 px-3 py-1.5 font-bold text-slate-950 hover:bg-amber-400"
              >
                <Save className="h-3.5 w-3.5" />
                {saving ? "SAVING..." : "SAVE & RE-ESTIMATE"}
              </button>
              <button
                onClick={() => setEditing(false)}
                className="rounded border border-[#26344C] p-1.5 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </>
          )}
        </div>
      </div>

      {is_auto_default && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>
            {ticker} is not one of the 8 pre-curated supply chains, so it is currently using the generic 5-peer Auto-Default proxy. Click &quot;EDIT SUPPLIERS &amp; BUYERS&quot; or upload a CSV (`role,peer_ticker,weight,label,relationship`) for true company-specific links.
          </span>
        </div>
      )}

      {editing && (
        <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-4 space-y-3">
          <div className="grid grid-cols-12 gap-2 items-center rounded border border-[#1E2B40] bg-[#0E1522] p-2">
            <select
              value={newRole}
              onChange={(e) => setNewRole(e.target.value as "input" | "output")}
              className="col-span-2 rounded border border-[#243248] bg-[#080D16] px-2 py-1.5 text-slate-200"
            >
              <option value="input">INPUT SUPPLIER</option>
              <option value="output">OUTPUT BUYER</option>
            </select>
            <input
              value={newPeer}
              onChange={(e) => setNewPeer(e.target.value)}
              placeholder="Ticker (e.g. HINDALCO)"
              className="col-span-3 rounded border border-[#243248] bg-[#080D16] px-2 py-1.5 text-slate-200"
            />
            <input
              value={newWeight}
              onChange={(e) => setNewWeight(e.target.value)}
              placeholder="Weight (0.25)"
              className="col-span-2 rounded border border-[#243248] bg-[#080D16] px-2 py-1.5 text-slate-200"
            />
            <input
              value={newRel}
              onChange={(e) => setNewRel(e.target.value)}
              placeholder="Economic relationship description"
              className="col-span-4 rounded border border-[#243248] bg-[#080D16] px-2 py-1.5 text-slate-200"
            />
            <button
              onClick={() => {
                const sym = newPeer.trim().toUpperCase();
                if (!sym) return;
                setDraft((prev) => [
                  ...prev,
                  {
                    peer_ticker: sym,
                    role: newRole,
                    weight: parseFloat(newWeight) || 0.25,
                    label: sym.split(".")[0],
                    relationship: newRel.trim() || (newRole === "input" ? "Supplier" : "Buyer"),
                  },
                ]);
                setNewPeer("");
                setNewRel("");
              }}
              className="col-span-1 flex items-center justify-center rounded bg-emerald-500/20 py-1.5 text-emerald-300 hover:bg-emerald-500/30"
            >
              <Plus className="h-4 w-4" />
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
            {draft.map((item, idx) => (
              <div
                key={`${item.role}-${item.peer_ticker}-${idx}`}
                className="grid grid-cols-12 gap-2 items-center rounded border border-[#192336] bg-[#0A101B] px-2.5 py-2"
              >
                <span className={`col-span-2 font-bold ${item.role === "input" ? "text-emerald-400" : "text-sky-400"}`}>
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
                    setDraft((prev) => prev.map((x, i) => (i === idx ? { ...x, weight: v } : x)));
                  }}
                  className="col-span-2 rounded border border-[#243248] bg-[#070B12] px-1.5 py-0.5 text-slate-200 tabular-nums"
                />
                <span className="col-span-4 truncate text-slate-400">{item.relationship}</span>
                <button
                  onClick={() => setDraft((prev) => prev.filter((_, i) => i !== idx))}
                  className="col-span-1 flex justify-center text-rose-400 hover:text-rose-300"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Full Non-Clipped 3-Column Supply Chain */}
      <div className="grid grid-cols-1 lg:grid-cols-11 gap-4 items-start">
        <div className="lg:col-span-4 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2.5">
          <div className="flex items-center justify-between border-b border-[#182234] pb-2">
            <span className="font-bold text-emerald-400">UPSTREAM INPUT SUPPLIERS ({inputs.length})</span>
            {inputBasketBeta !== undefined && (
              <span className="text-[11px] text-slate-300 tabular-nums">
                Basket β = {inputBasketBeta.toFixed(3)}
              </span>
            )}
          </div>
          <div className="space-y-2.5">{inputs.map((p) => renderNode(p, "input"))}</div>
        </div>

        <div className="lg:col-span-3 flex flex-col items-center justify-center rounded-lg border-2 border-amber-500/60 bg-amber-500/10 p-5 text-center space-y-2">
          <div className="flex items-center gap-2 text-emerald-400 text-[11px]">
            <span>INPUTS</span>
            <ArrowRight className="h-3.5 w-3.5" />
            <span className="text-amber-300 font-bold">TARGET</span>
            <ArrowRight className="h-3.5 w-3.5 text-sky-400" />
            <span className="text-sky-400">OUTPUTS</span>
          </div>
          <div className="text-xl font-bold text-white">{ticker}</div>
          <div className="text-xs text-slate-300">{bundle.fundamental.company_name}</div>
          <div className="text-lg font-bold text-amber-300 tabular-nums">
            ₹{quote.price.toLocaleString("en-IN")}{" "}
            <span className={`text-xs ${quote.change_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
              ({quote.change_pct >= 0 ? "+" : ""}
              {quote.change_pct.toFixed(2)}%)
            </span>
          </div>
          <div className="w-full border-t border-amber-500/30 pt-2 grid grid-cols-2 gap-2 text-[11px] tabular-nums">
            <div>
              <div className="text-slate-400">CAPM β</div>
              <div className="font-bold text-white">{models.capm_apt.capm?.beta_market ?? "--"}</div>
            </div>
            <div>
              <div className="text-slate-400">APT R²</div>
              <div className="font-bold text-emerald-400">
                {models.capm_apt.apt ? `${(models.capm_apt.apt.r2 * 100).toFixed(1)}%` : "--"}
              </div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-4 rounded-lg border border-[#1C273A] bg-[#0B111B] p-3 space-y-2.5">
          <div className="flex items-center justify-between border-b border-[#182234] pb-2">
            <span className="font-bold text-sky-400">DOWNSTREAM OUTPUT BUYERS ({outputs.length})</span>
            {outputBasketBeta !== undefined && (
              <span className="text-[11px] text-slate-300 tabular-nums">
                Basket β = {outputBasketBeta.toFixed(3)}
              </span>
            )}
          </div>
          <div className="space-y-2.5">{outputs.map((p) => renderNode(p, "output"))}</div>
        </div>
      </div>

      {/* Per-Company Partial Beta Attribution Table */}
      {individual_betas.length > 0 && (
        <div className="rounded-lg border border-[#1C273A] bg-[#0B111B] p-4 overflow-x-auto">
          <div className="mb-2 font-bold text-amber-300">
            INDIVIDUAL SUPPLIER & BUYER SENSITIVITY (MARKET-CONTROLLED PARTIAL β OVER {models.capm_apt.n_obs ?? "--"} DAYS)
          </div>
          <table className="w-full text-left text-[11px] tabular-nums">
            <thead>
              <tr className="border-b border-[#1C273A] text-slate-400">
                <th className="py-1.5">ROLE</th>
                <th className="py-1.5">COMPANY</th>
                <th className="py-1.5">TICKER</th>
                <th className="py-1.5 text-right">WEIGHT</th>
                <th className="py-1.5 text-right">CORR ρ</th>
                <th className="py-1.5 text-right">PARTIAL β</th>
                <th className="py-1.5 text-right">t-STAT</th>
                <th className="py-1.5 text-right">p-VALUE</th>
                <th className="py-1.5 text-center">SIG</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#141D2D]">
              {individual_betas.map((b) => (
                <tr key={`${b.role}-${b.peer_ticker}`} className="hover:bg-[#101827]">
                  <td className="py-1.5">
                    <span className={b.role === "input" ? "text-emerald-400 font-bold" : "text-sky-400 font-bold"}>
                      {b.role.toUpperCase()}
                    </span>
                  </td>
                  <td className="py-1.5 text-slate-200">{b.label}</td>
                  <td className="py-1.5 text-amber-300">{b.peer_ticker}</td>
                  <td className="py-1.5 text-right text-slate-300">{(b.weight * 100).toFixed(0)}%</td>
                  <td className="py-1.5 text-right text-slate-300">{b.corr.toFixed(3)}</td>
                  <td className={`py-1.5 text-right font-semibold ${b.partial_beta >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                    {b.partial_beta.toFixed(4)}
                  </td>
                  <td className="py-1.5 text-right text-slate-300">{b.t_stat.toFixed(2)}</td>
                  <td className={`py-1.5 text-right ${b.significant_5pct ? "text-amber-300 font-bold" : "text-slate-400"}`}>
                    {b.p_value.toFixed(4)}
                  </td>
                  <td className="py-1.5 text-center">
                    {b.significant_5pct ? (
                      <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">5%</span>
                    ) : (
                      <span className="text-slate-600">-</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
