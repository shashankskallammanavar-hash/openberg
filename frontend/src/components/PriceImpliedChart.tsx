"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  LineSeries,
  LineStyle,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import type { CandlePoint, EventStudyResult } from "@/lib/types";

interface PriceImpliedChartProps {
  ticker: string;
  candles: CandlePoint[];
  markers?: EventStudyResult["markers"];
  splitDate?: string;
}

export default function PriceImpliedChart({
  ticker,
  candles,
  markers = [],
  splitDate,
}: PriceImpliedChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [showApt, setShowApt] = useState(false);
  const [showCapm, setShowCapm] = useState(false);
  const [showOos, setShowOos] = useState(false);
  const [showRolling, setShowRolling] = useState(false);
  const [showEvents, setShowEvents] = useState(true);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || candles.length === 0) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0B111B" },
        textColor: "#94A3B8",
        fontFamily: "var(--font-geist-mono), monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "#151F30" },
        horzLines: { color: "#151F30" },
      },
      crosshair: {
        vertLine: { color: "#F59E0B", width: 1, style: LineStyle.Dashed },
        horzLine: { color: "#F59E0B", width: 1, style: LineStyle.Dashed },
      },
      rightPriceScale: {
        borderColor: "#1C273A",
      },
      timeScale: {
        borderColor: "#1C273A",
        timeVisible: false,
      },
      width: el.clientWidth || 640,
      height: el.clientHeight || 340,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#10B981",
      downColor: "#EF4444",
      borderVisible: false,
      wickUpColor: "#10B981",
      wickDownColor: "#EF4444",
    });

    candleSeries.setData(
      candles.map((c) => ({
        time: c.time as Time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    );

    if (showApt) {
      const aptData = candles
        .filter((c) => c.attr_one_step != null)
        .map((c) => ({ time: c.time as Time, value: c.attr_one_step as number }));
      if (aptData.length > 0) {
        const aptSeries = chart.addSeries(LineSeries, {
          color: "#F59E0B",
          lineWidth: 2,
          title: "Ex-Post Attr. Fit (t)",
        });
        aptSeries.setData(aptData);
      }
    }

    if (showCapm) {
      const capmData = candles
        .filter((c) => c.capm_attr_one_step != null)
        .map((c) => ({ time: c.time as Time, value: c.capm_attr_one_step as number }));
      if (capmData.length > 0) {
        const capmSeries = chart.addSeries(LineSeries, {
          color: "#38BDF8",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          title: "Ex-Post CAPM Attr. (t)",
        });
        capmSeries.setData(capmData);
      }
    }

    if (showOos) {
      const oosData = candles
        .filter((c) => c.attr_oos_path != null)
        .map((c) => ({
          time: c.time as Time,
          value: c.attr_oos_path as number,
        }));
      if (oosData.length > 0) {
        const oosSeries = chart.addSeries(LineSeries, {
          color: "#A78BFA",
          lineWidth: 2,
          title: "Ex-Post Attr. Path (Not Forecast)",
        });
        oosSeries.setData(oosData);
      }
    }

    if (showRolling) {
      const rollingData = candles
        .filter((c) => c.rolling_attr_path != null)
        .map((c) => ({
          time: c.time as Time,
          value: c.rolling_attr_path as number,
        }));
      if (rollingData.length > 0) {
        const rollingSeries = chart.addSeries(LineSeries, {
          color: "#2DD4BF",
          lineWidth: 2,
          lineStyle: LineStyle.Dashed,
          title: "Rolling 120D Attr. (Ex-Post)",
        });
        rollingSeries.setData(rollingData);
      }
    }

    if (showEvents && markers.length > 0) {
      const candleIdxByDate = new Map<string, number>();
      candles.forEach((c, idx) => candleIdxByDate.set(c.time, idx));

      const shortTag = (evType: string, label: string) => {
        if (evType === "Merger") return "M&A";
        if (evType === "Layoff") return "LAY";
        if (evType === "Tax/Reg") return "TAX";
        if (evType === "Earnings") return "EARN";
        if (evType === "Expansion") return "EXP";
        return label === "Good" ? "+" : label === "Bad" ? "-" : "EV";
      };

      // Prioritize named corporate events and high-conviction sentiment, spaced >= 10 bars apart
      const ranked = [...markers]
        .filter((m) => candleIdxByDate.has(m.date) && !(m.sentiment_label === "Neutral" && m.event_type === "General"))
        .sort((a, b) => {
          const scoreA = Math.abs(a.sentiment_score) + (a.event_type !== "General" ? 0.5 : 0);
          const scoreB = Math.abs(b.sentiment_score) + (b.event_type !== "General" ? 0.5 : 0);
          return scoreB - scoreA;
        });

      const chosen: { idx: number; marker: SeriesMarker<Time> }[] = [];
      for (const m of ranked) {
        const idx = candleIdxByDate.get(m.date)!;
        if (chosen.some((c) => Math.abs(c.idx - idx) < 10)) continue;
        chosen.push({
          idx,
          marker: {
            time: m.date as Time,
            position: m.sentiment_label === "Bad" ? "aboveBar" : "belowBar",
            color:
              m.sentiment_label === "Good"
                ? "#10B981"
                : m.sentiment_label === "Bad"
                ? "#EF4444"
                : "#F59E0B",
            shape: m.sentiment_label === "Bad" ? "arrowDown" : "arrowUp",
            text: shortTag(m.event_type, m.sentiment_label),
          },
        });
      }

      const chartMarkers = chosen
        .sort((a, b) => a.idx - b.idx)
        .map((c) => c.marker);
      if (chartMarkers.length > 0) {
        createSeriesMarkers(candleSeries, chartMarkers);
      }
    }

    chart.timeScale().fitContent();

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 50 && height > 50) {
          chart.resize(Math.floor(width), Math.floor(height));
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
    };
  }, [candles, markers, showApt, showCapm, showOos, showRolling, showEvents]);

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#182234] px-3 py-1.5 text-[11px] font-mono">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-amber-300">{ticker}</span>
          <span className="text-slate-500">NSE OHLC · OVERLAYS = EX-POST ATTRIBUTION (NOT FORECAST)</span>
          {splitDate && (
            <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] text-violet-300">
              EVAL SPLIT: {splitDate}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setShowApt((v) => !v)}
            title="Contemporaneous Day-t APT factor fit (uses realized NIFTY & peers)"
            className={`rounded px-1.5 py-0.5 border transition ${
              showApt
                ? "border-amber-500/50 bg-amber-500/15 text-amber-300"
                : "border-[#1C273A] text-slate-500"
            }`}
          >
            Attr. Fit (t)
          </button>
          <button
            onClick={() => setShowOos((v) => !v)}
            title="Ex-post conditional attribution path (not a forecast)"
            className={`rounded px-1.5 py-0.5 border transition ${
              showOos
                ? "border-violet-500/50 bg-violet-500/15 text-violet-300"
                : "border-[#1C273A] text-slate-500"
            }`}
          >
            Attr. Path (Ex-Post)
          </button>
          <button
            onClick={() => setShowRolling((v) => !v)}
            title="Rolling 120-day ex-post attribution path"
            className={`rounded px-1.5 py-0.5 border transition ${
              showRolling
                ? "border-teal-500/50 bg-teal-500/15 text-teal-300"
                : "border-[#1C273A] text-slate-500"
            }`}
          >
            Rolling Attr.
          </button>
          <button
            onClick={() => setShowCapm((v) => !v)}
            title="Contemporaneous Day-t CAPM fit"
            className={`rounded px-1.5 py-0.5 border transition ${
              showCapm
                ? "border-sky-500/50 bg-sky-500/15 text-sky-300"
                : "border-[#1C273A] text-slate-500"
            }`}
          >
            CAPM Attr.
          </button>
          <button
            onClick={() => setShowEvents((v) => !v)}
            className={`rounded px-1.5 py-0.5 border transition ${
              showEvents
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-[#1C273A] text-slate-500"
            }`}
          >
            News Markers
          </button>
        </div>
      </div>
      <div ref={containerRef} className="relative min-h-[260px] flex-1 w-full" />
    </div>
  );
}
