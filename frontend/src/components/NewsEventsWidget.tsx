"use client";

import React, { useState } from "react";
import { Download, ExternalLink, Newspaper, Plus, RefreshCw, Upload } from "lucide-react";
import type { NewsItem } from "@/lib/types";
import { addCustomNewsEvent, getNewsTemplateCsvUrl, overrideNewsItem, refreshNews, uploadNewsCsv } from "@/lib/api";

interface NewsEventsWidgetProps {
  ticker: string;
  news: NewsItem[];
  onRefreshBundle: () => void;
}

const NEXT_LABEL: Record<"Good" | "Neutral" | "Bad", "Good" | "Neutral" | "Bad"> = {
  Good: "Neutral",
  Neutral: "Bad",
  Bad: "Good",
};

export default function NewsEventsWidget({
  ticker,
  news,
  onRefreshBundle,
}: NewsEventsWidgetProps) {
  const [filter, setFilter] = useState<"ALL" | "Good" | "Neutral" | "Bad">("ALL");
  const [busy, setBusy] = useState(false);
  const [showAdd, setShowAdd] = useState(false);
  const [title, setTitle] = useState("");
  const [pubDate, setPubDate] = useState(new Date().toISOString().slice(0, 10));
  const [sentiment, setSentiment] = useState<"Good" | "Neutral" | "Bad">("Bad");
  const [eventType, setEventType] = useState("Merger");

  const handleRefresh = async () => {
    setBusy(true);
    try {
      await refreshNews(ticker);
      onRefreshBundle();
    } finally {
      setBusy(false);
    }
  };

  const handleCycleSentiment = async (item: NewsItem) => {
    const nextLbl = NEXT_LABEL[item.sentiment_label];
    await overrideNewsItem(item.id, {
      sentiment_label: nextLbl,
      event_type: item.event_type,
    });
    onRefreshBundle();
  };

  const handleAddEvent = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim()) return;
    setBusy(true);
    try {
      await addCustomNewsEvent(ticker, {
        title: title.trim(),
        published_at: pubDate,
        sentiment_label: sentiment,
        event_type: eventType,
      });
      setTitle("");
      setShowAdd(false);
      onRefreshBundle();
    } finally {
      setBusy(false);
    }
  };

  const handleUploadCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      await uploadNewsCsv(ticker, file);
      onRefreshBundle();
    } finally {
      setBusy(false);
    }
  };

  const filtered =
    filter === "ALL" ? news : news.filter((n) => n.sentiment_label === filter);

  const counts = {
    Good: news.filter((n) => n.sentiment_label === "Good").length,
    Neutral: news.filter((n) => n.sentiment_label === "Neutral").length,
    Bad: news.filter((n) => n.sentiment_label === "Bad").length,
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#182234] px-3 py-1.5 text-[11px] font-mono">
        <div className="flex items-center gap-2">
          <Newspaper className="h-3.5 w-3.5 text-amber-400" />
          <span className="font-semibold text-slate-200">NEWS & EVENT TAPE</span>
          <span className="text-emerald-400">+{counts.Good}</span>
          <span className="text-slate-400">/{counts.Neutral}</span>
          <span className="text-rose-400">/-{counts.Bad}</span>
        </div>
        <div className="flex items-center gap-1.5">
          {(["ALL", "Good", "Neutral", "Bad"] as const).map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`rounded px-1.5 py-0.5 text-[10px] border ${
                filter === f
                  ? "border-amber-500/50 bg-amber-500/20 text-amber-300"
                  : "border-[#1E2B40] text-slate-400 hover:text-white"
              }`}
            >
              {f.toUpperCase()}
            </button>
          ))}
          <button
            onClick={() => setShowAdd((v) => !v)}
            className="flex items-center gap-0.5 rounded border border-[#243248] bg-[#101827] px-1.5 py-0.5 text-[10px] text-sky-300 hover:border-sky-400"
          >
            <Plus className="h-3 w-3" />
            EVENT
          </button>
          <label
            title="Upload historical news/events CSV (published_at,title,sentiment_label,event_type)"
            className="flex cursor-pointer items-center gap-0.5 rounded border border-[#243248] bg-[#101827] px-1.5 py-0.5 text-[10px] text-emerald-300 hover:border-emerald-400"
          >
            <Upload className="h-3 w-3" />
            CSV
            <input type="file" accept=".csv" className="hidden" onChange={handleUploadCsv} />
          </label>
          <button
            onClick={handleRefresh}
            disabled={busy}
            className="rounded border border-[#243248] bg-[#101827] p-1 text-slate-300 hover:text-amber-300"
            title="Fetch live news from Yahoo, Google RSS & GDELT"
          >
            <RefreshCw className={`h-3 w-3 ${busy ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {showAdd && (
        <form
          onSubmit={handleAddEvent}
          className="border-b border-[#1C273A] bg-[#0D1522] p-2.5 text-xs font-mono space-y-2"
        >
          <input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Headline (e.g. Board approves strategic merger / Plant layoff)"
            className="w-full rounded border border-[#26344C] bg-[#070B12] px-2 py-1 text-slate-100"
          />
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="date"
              value={pubDate}
              onChange={(e) => setPubDate(e.target.value)}
              className="rounded border border-[#26344C] bg-[#070B12] px-2 py-1 text-slate-200"
            />
            <select
              value={sentiment}
              onChange={(e) => setSentiment(e.target.value as "Good" | "Neutral" | "Bad")}
              className="rounded border border-[#26344C] bg-[#070B12] px-2 py-1 text-slate-200"
            >
              <option value="Good">Good</option>
              <option value="Neutral">Neutral</option>
              <option value="Bad">Bad</option>
            </select>
            <select
              value={eventType}
              onChange={(e) => setEventType(e.target.value)}
              className="rounded border border-[#26344C] bg-[#070B12] px-2 py-1 text-slate-200"
            >
              <option value="Merger">Merger</option>
              <option value="Layoff">Layoff</option>
              <option value="Earnings">Earnings</option>
              <option value="Tax/Reg">Tax/Reg</option>
              <option value="Expansion">Expansion</option>
            </select>
            <a
              href={getNewsTemplateCsvUrl()}
              className="flex items-center gap-1 rounded border border-[#26344C] px-2 py-1 text-[10px] text-slate-300 hover:text-white"
            >
              <Download className="h-3 w-3" />
              TEMPLATE
            </a>
            <button
              type="submit"
              disabled={busy}
              className="ml-auto rounded bg-amber-500 px-2.5 py-1 font-bold text-slate-950 hover:bg-amber-400"
            >
              INJECT & RUN
            </button>
          </div>
        </form>
      )}

      <div className="flex-1 overflow-y-auto divide-y divide-[#141D2D]">
        {filtered.length === 0 ? (
          <div className="p-4 text-center font-mono text-xs text-slate-500">
            No headlines matched filter. Click refresh or add a custom corporate event.
          </div>
        ) : (
          filtered.map((item) => {
            const badgeStyle =
              item.sentiment_label === "Good"
                ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                : item.sentiment_label === "Bad"
                ? "bg-rose-500/15 text-rose-300 border-rose-500/40"
                : "bg-slate-700/30 text-slate-300 border-slate-600/40";
            return (
              <div
                key={item.id}
                className="flex items-start justify-between gap-2 px-3 py-2 text-xs hover:bg-[#101827]"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-slate-400">
                    <span>{item.published_at}</span>
                    <span className="text-slate-600">·</span>
                    <span className="text-slate-300">{item.source}</span>
                    <span className="rounded bg-[#172133] px-1.5 py-0.5 text-amber-300">
                      {item.event_type}
                    </span>
                    {item.manual_override === 1 && (
                      <span className="text-[9px] text-sky-400">(EDITED)</span>
                    )}
                  </div>
                  <p className="mt-1 text-slate-200 leading-snug">{item.title}</p>
                </div>
                <div className="flex shrink-0 flex-col items-end gap-1">
                  <button
                    onClick={() => handleCycleSentiment(item)}
                    title="Click to cycle Good / Neutral / Bad override & re-run models"
                    className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold transition ${badgeStyle}`}
                  >
                    {item.sentiment_label.toUpperCase()} ({item.sentiment_score.toFixed(2)})
                  </button>
                  {item.url && (
                    <a
                      href={item.url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-slate-500 hover:text-amber-300"
                    >
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
