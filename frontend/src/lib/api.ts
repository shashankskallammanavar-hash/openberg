import type {
  FamaMacBethResult,
  FundamentalData,
  MacroContext,
  MacroMonthlyRow,
  MacroTapeItem,
  ModelTrialRow,
  NewsItem,
  SearchResult,
  SimulationResponse,
  SupplyChainPeer,
  TerminalBundle,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = `API error ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function fetchMacroTape(refresh = false): Promise<MacroTapeItem[]> {
  const d = await req<{ items: MacroTapeItem[] }>(`/api/macro-tape?refresh=${refresh}`);
  return d.items;
}

export async function searchTickers(q: string): Promise<SearchResult[]> {
  const d = await req<{ results: SearchResult[] }>(`/api/search?q=${encodeURIComponent(q)}`);
  return d.results;
}

export async function fetchTerminalBundle(params: {
  ticker: string;
  period: string;
  rf: number;
  includeMacro: boolean;
  refresh?: boolean;
  snapshotOnly?: boolean;
}): Promise<TerminalBundle> {
  const { ticker, period, rf, includeMacro, refresh = false, snapshotOnly = false } = params;
  return req<TerminalBundle>(
    `/api/terminal/${encodeURIComponent(ticker)}?period=${period}&rf=${rf}&include_macro=${includeMacro}&refresh=${refresh}&snapshot_only=${snapshotOnly}`
  );
}

export function getExportPricesUrl(ticker: string, period: string): string {
  return `${API_BASE}/api/export/prices/${encodeURIComponent(ticker)}?period=${period}`;
}

export function getExportFactorPanelUrl(
  ticker: string,
  period: string,
  rf: number,
  includeMacro: boolean
): string {
  return `${API_BASE}/api/export/factor-panel/${encodeURIComponent(ticker)}?period=${period}&rf=${rf}&include_macro=${includeMacro}`;
}

export async function updateSupplyChain(
  ticker: string,
  links: { peer_ticker: string; role: "input" | "output"; weight: number; label: string; relationship: string; weight_basis?: string }[]
): Promise<{ inputs: SupplyChainPeer[]; outputs: SupplyChainPeer[] }> {
  const d = await req<{ supply_chain: { inputs: SupplyChainPeer[]; outputs: SupplyChainPeer[] } }>(
    `/api/supply-chain/${encodeURIComponent(ticker)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ links }),
    }
  );
  return d.supply_chain;
}

export async function uploadSupplyChainCsv(ticker: string, file: File): Promise<void> {
  const fd = new FormData();
  fd.append("file", file);
  await req(`/api/supply-chain/${encodeURIComponent(ticker)}/upload-csv`, {
    method: "POST",
    body: fd,
  });
}

export async function fetchFamaMacBeth(params: {
  period: string;
  rf: number;
  target: string;
  live_only?: boolean;
}): Promise<FamaMacBethResult> {
  return req<FamaMacBethResult>(
    `/api/fama-macbeth?period=${params.period}&rf=${params.rf}&target=${encodeURIComponent(params.target)}&live_only=${params.live_only ?? true}`
  );
}

export async function fetchUniverse(): Promise<FundamentalData[]> {
  const d = await req<{ items: FundamentalData[] }>("/api/universe");
  return d.items;
}

export async function updateFundamental(
  ticker: string,
  patch: Partial<Pick<FundamentalData, "employees" | "median_age" | "effective_tax_rate" | "tax_paid_cr" | "pretax_income_cr">>
): Promise<FundamentalData> {
  const d = await req<{ item: FundamentalData }>(`/api/universe/${encodeURIComponent(ticker)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  return d.item;
}

export async function refreshUniverseLive(): Promise<FundamentalData[]> {
  const d = await req<{ items: FundamentalData[] }>("/api/universe/refresh-live", {
    method: "POST",
  });
  return d.items;
}

export async function uploadUniverseCsv(file: File): Promise<{ updated: number; items: FundamentalData[] }> {
  const fd = new FormData();
  fd.append("file", file);
  return req<{ updated: number; items: FundamentalData[] }>("/api/universe/upload-csv", {
    method: "POST",
    body: fd,
  });
}

export function getUniverseTemplateCsvUrl(): string {
  return `${API_BASE}/api/universe/template-csv`;
}

export async function refreshNews(ticker: string): Promise<NewsItem[]> {
  const d = await req<{ news: NewsItem[] }>(`/api/news/${encodeURIComponent(ticker)}/refresh`, {
    method: "POST",
  });
  return d.news;
}

export async function uploadNewsCsv(ticker: string, file: File): Promise<{ added: number; news: NewsItem[] }> {
  const fd = new FormData();
  fd.append("file", file);
  return req<{ added: number; news: NewsItem[] }>(`/api/news/${encodeURIComponent(ticker)}/upload-csv`, {
    method: "POST",
    body: fd,
  });
}

export function getNewsTemplateCsvUrl(): string {
  return `${API_BASE}/api/news/template-csv`;
}

export async function addCustomNewsEvent(
  ticker: string,
  payload: { title: string; published_at: string; sentiment_label: "Good" | "Neutral" | "Bad"; event_type: string }
): Promise<NewsItem[]> {
  const d = await req<{ news: NewsItem[] }>(`/api/news/${encodeURIComponent(ticker)}/event`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return d.news;
}

export async function overrideNewsItem(
  eventId: number,
  payload: { sentiment_label: "Good" | "Neutral" | "Bad"; event_type: string }
): Promise<void> {
  await req(`/api/news/item/${eventId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function runSimulation(payload: {
  ticker: string;
  period: string;
  rf_annual: number;
  include_macro: boolean;
  market_shock_pct: number;
  input_shock_pct: number;
  output_shock_pct: number;
  news_score: number;
  weekday: string;
  headcount_change_pct: number;
  median_age_delta_yrs: number;
  tax_rate_delta_pp: number;
  repo_shock_bps: number;
  yield_10y_shock_bps: number;
  cpi_shock_pp: number;
  brent_shock_pct: number;
  usdinr_shock_pct: number;
  gold_shock_pct: number;
}): Promise<SimulationResponse> {
  return req<SimulationResponse>("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchMacroLedger(): Promise<{ context: MacroContext; items: MacroMonthlyRow[] }> {
  return req<{ context: MacroContext; items: MacroMonthlyRow[] }>("/api/macro-ledger");
}

export async function refreshMacroFred(): Promise<{ context: MacroContext; items: MacroMonthlyRow[] }> {
  return req<{ context: MacroContext; items: MacroMonthlyRow[] }>("/api/macro-ledger/refresh-fred", {
    method: "POST",
  });
}

export async function updateMacroMonth(
  month: string,
  patch: { repo_rate?: number; yield_10y?: number; cpi_yoy?: number }
): Promise<{ updated: boolean; context: MacroContext }> {
  return req<{ updated: boolean; context: MacroContext }>(`/api/macro-ledger/${encodeURIComponent(month)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function uploadMacroCsv(
  file: File
): Promise<{ updated: number; context: MacroContext; items: MacroMonthlyRow[] }> {
  const fd = new FormData();
  fd.append("file", file);
  return req<{ updated: number; context: MacroContext; items: MacroMonthlyRow[] }>("/api/macro-ledger/upload-csv", {
    method: "POST",
    body: fd,
  });
}

export function getMacroTemplateCsvUrl(): string {
  return `${API_BASE}/api/macro-ledger/template-csv`;
}

export async function fetchTrials(ticker?: string): Promise<{
  total_trials: number;
  hlz_t_hurdle: number;
  trials_clearing_3: number;
  items: ModelTrialRow[];
}> {
  const qs = ticker ? `?ticker=${encodeURIComponent(ticker)}` : "";
  return req(`/api/trials${qs}`);
}

export async function fetchFiiDiiLedger(): Promise<{ count: number; required_days: number; items: { date: string; fii_net_cr: number | null; dii_net_cr: number | null; source: string }[] }> {
  return req("/api/fii-dii");
}

export async function uploadFiiDiiCsv(file: File): Promise<{ updated: number; count: number }> {
  const fd = new FormData();
  fd.append("file", file);
  return req("/api/fii-dii/upload-csv", { method: "POST", body: fd });
}

export function getFiiDiiTemplateCsvUrl(): string {
  return `${API_BASE}/api/fii-dii/template-csv`;
}

export async function fetchOisLedger(): Promise<{ count: number; items: { date: string; ois_3m: number | null; ois_1y: number | null; ois_5y: number | null; source: string }[] }> {
  return req("/api/ois");
}

export async function uploadOisCsv(file: File): Promise<{ updated: number; count: number }> {
  const fd = new FormData();
  fd.append("file", file);
  return req("/api/ois/upload-csv", { method: "POST", body: fd });
}

export function getOisTemplateCsvUrl(): string {
  return `${API_BASE}/api/ois/template-csv`;
}
