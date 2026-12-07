export interface MacroTapeItem {
  ticker: string;
  label: string;
  price: number | null;
  change_pct: number | null;
}

export interface SearchResult {
  ticker: string;
  company_name: string;
  sector: string;
  has_preset: boolean;
}

export interface TaxHistoryEntry {
  period: string;
  frequency: string;
  tax_paid_cr: number | null;
  pretax_income_cr: number | null;
  revenue_cr: number | null;
  effective_tax_rate: number | null;
}

export interface FundamentalData {
  ticker: string;
  company_name: string;
  sector: string;
  market_cap_cr?: number | null;
  pe_ratio?: number | null;
  employees?: number | null;
  employees_source: string;
  median_age?: number | null;
  age_source: string;
  effective_tax_rate?: number | null;
  tax_paid_cr?: number | null;
  pretax_income_cr?: number | null;
  revenue_cr?: number | null;
  tax_source: string;
  tax_history?: TaxHistoryEntry[];
  updated_at?: string;
}

export interface RatioItem {
  key: string;
  category: string;
  label: string;
  value: number | null;
  formatted: string;
  status: "STRONG" | "HEALTHY" | "WATCH" | "WEAK" | "INFO";
  benchmark: string;
  note: string;
}

export interface RatiosResult {
  available: boolean;
  reason?: string;
  health_score?: number;
  health_grade?: string;
  strong_count?: number;
  watch_weak_count?: number;
  peer_median_pe?: number | null;
  items: RatioItem[];
}

export interface SupplyChainPeer {
  id?: number;
  peer_ticker: string;
  role: "input" | "output";
  weight: number;
  label: string;
  relationship: string;
  source?: string;
  price?: number | null;
  chg_1d_pct?: number | null;
  chg_1m_pct?: number | null;
  chg_3m_pct?: number | null;
  corr_with_target?: number | null;
}

export interface CandlePoint {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  apt_implied?: number | null;
  apt_oos_implied?: number | null;
  rolling_oos_implied?: number | null;
  capm_implied?: number | null;
}

export interface NewsItem {
  id: number;
  ticker: string;
  published_at: string;
  title: string;
  url: string;
  source: string;
  sentiment_label: "Good" | "Neutral" | "Bad";
  sentiment_score: number;
  event_type: string;
  manual_override: number;
}

export interface AptCoefficient {
  factor: string;
  label: string;
  beta: number;
  std_err: number;
  t_stat: number;
  p_value: number;
  significant_5pct: boolean;
  vif?: number | null;
}

export interface WeekdayStat {
  day: string;
  count: number;
  mean_bps: number;
  vol_ann_pct: number;
  pos_pct: number;
}

export interface OosMetrics {
  rmse_bps: number;
  oos_r2: number;
  hit_rate_pct: number;
}

export interface LeaderboardRow extends OosMetrics {
  model: string;
}

export interface CapmAptResult {
  error?: string;
  n_obs?: number;
  split_date?: string;
  capm?: {
    alpha_ann_pct: number;
    beta_market: number;
    beta_t_stat: number;
    beta_p_value: number;
    r2: number;
    adj_r2: number;
    oos: OosMetrics;
  };
  apt?: {
    alpha_ann_pct: number;
    r2: number;
    adj_r2: number;
    aic: number;
    bic: number;
    f_stat: number;
    f_pvalue: number;
    oos: OosMetrics;
    elasticnet_oos?: OosMetrics | null;
    rolling_oos?: OosMetrics | null;
    pruned_oos_note?: string | null;
    coefficients: AptCoefficient[];
    latest_attribution_bps: { factor: string; label: string; contrib_bps: number }[];
  };
  rolling_window_days?: number;
  rolling_betas?: {
    date: string;
    beta_mkt: number;
    beta_input: number;
    beta_output: number;
  }[];
  day_of_week_test?: {
    f_stat: number;
    p_value: number;
    significant: boolean;
    verdict: string;
  };
  weekday_stats?: WeekdayStat[];
}

export interface VarResult {
  available: boolean;
  reason?: string;
  lag_order?: number;
  variables?: { key: string; label: string }[];
  causality?: {
    pair: string;
    cause: string;
    effect: string;
    f_stat: number;
    p_value: number;
    significant_5pct: boolean;
    significant_10pct: boolean;
  }[];
  irf?: Record<string, number>[];
  target_equation_lags?: { term: string; coef: number; p_value: number }[];
  oos?: OosMetrics;
}

export interface EventBucket {
  n_events: number;
  car_0_pct: number;
  car_0_3_pct: number;
  car_full_pct: number;
  t_stat: number;
  curve: { tau: number; aar_pct: number; car_pct: number }[];
}

export interface EventStudyResult {
  available: boolean;
  reason?: string;
  buckets?: Record<string, EventBucket>;
  markers?: {
    date: string;
    title: string;
    sentiment_label: "Good" | "Neutral" | "Bad";
    sentiment_score: number;
    event_type: string;
    car_3d_pct: number;
  }[];
}

export interface GarchXResult {
  available: boolean;
  reason?: string;
  omega?: number;
  alpha_arch?: number;
  gamma_asymmetry?: number;
  beta_garch?: number;
  persistence?: number;
  latest_cond_vol_ann_pct?: number;
  dow_volatility_lr_test?: {
    lr_stat: number;
    p_value: number;
    significant: boolean;
    verdict: string;
  };
  exog_variance_effects?: { factor: string; variance_shift: number }[];
  weekday_cond_vol?: { day: string; cond_vol_ann_pct: number }[];
  volatility_series?: { date: string; cond_vol_ann_pct: number }[];
}

export interface MlShapResult {
  available: boolean;
  reason?: string;
  ridge_oos?: OosMetrics;
  xgboost_oos?: OosMetrics;
  base_value_bps?: number;
  latest_pred_bps?: number;
  latest_date?: string;
  global_importance?: { feature: string; label: string; mean_abs_shap_bps: number }[];
  latest_waterfall?: {
    feature: string;
    label: string;
    shap_bps: number;
    feature_value: number;
  }[];
}

export interface IndividualPeerBeta {
  peer_ticker: string;
  role: "input" | "output";
  label: string;
  weight: number;
  relationship: string;
  partial_beta: number;
  t_stat: number;
  p_value: number;
  significant_5pct: boolean;
  corr: number;
}

export interface BacktestStrategy {
  name: string;
  total_return_pct: number;
  ann_return_pct: number;
  ann_vol_pct: number;
  sharpe: number;
  max_drawdown_pct: number;
  win_rate_pct: number;
  trades: number;
}

export interface BacktestResult {
  available: boolean;
  reason?: string;
  cost_bps?: number;
  start_date?: string;
  end_date?: string;
  n_days?: number;
  strategies?: BacktestStrategy[];
  equity_curve?: {
    date: string;
    causal: number;
    apt_factor?: number;
    buy_hold: number;
    nifty: number;
  }[];
}

export interface AdvisorPillar {
  name: string;
  signal: "Bullish" | "Neutral" | "Bearish";
  score: number;
  rationale: string;
}

export interface AdvisorResult {
  verdict: string;
  action_tone: "positive" | "neutral" | "negative";
  composite_score: number;
  confidence_pct: number;
  headline: string;
  sizing?: {
    allocation_tier: string;
    cond_vol_ann_pct: number;
    daily_var_95_pct: number;
    band_20d_low: number;
    band_20d_high: number;
  };
  pillars: AdvisorPillar[];
  playbook: string[];
  disclaimer: string;
}

export interface MacroMonthlyRow {
  month: string;
  repo_rate: number | null;
  yield_10y: number | null;
  cpi_yoy: number | null;
  indpro?: number | null;
  repo_source: string;
  yield_source: string;
  cpi_source: string;
  updated_at?: string;
}

export interface MacroContext {
  as_of_month: string;
  repo_rate_pct: number;
  repo_change_bps: number;
  repo_source: string;
  yield_10y_pct: number;
  yield_source: string;
  term_spread_pct: number;
  cpi_yoy_pct: number;
  cpi_change_pp: number;
  cpi_source: string;
  mpc_regime: string;
  last_mpc?: { date: string; action: string; bps: number; repo: number };
  history?: MacroMonthlyRow[];
}

export interface MacroAptResult {
  available: boolean;
  reason?: string;
  n_months?: number;
  start_month?: string;
  end_month?: string;
  r2?: number;
  adj_r2?: number;
  f_stat?: number;
  f_pvalue?: number;
  macro_joint_test?: { f_stat: number; p_value: number; significant: boolean };
  profile_tags?: string[];
  coefficients?: {
    factor: string;
    label: string;
    beta: number;
    std_err: number;
    t_stat: number;
    p_value: number;
    significant_10pct: boolean;
    significant_5pct: boolean;
    vif?: number | null;
  }[];
  timeline?: {
    month: string;
    target_ret_pct: number;
    repo_rate_pct: number;
    yield_10y_pct: number;
    cpi_yoy_pct: number;
    term_spread_pct: number;
  }[];
}

export interface TerminalBundle {
  ticker: string;
  alias_notice?: string | null;
  period: string;
  rf_annual: number;
  include_macro: boolean;
  quote: {
    price: number;
    change_pct: number;
    high_52w: number;
    low_52w: number;
    last_date: string;
  };
  fundamental: FundamentalData;
  ratios?: RatiosResult;
  supply_chain: {
    inputs: SupplyChainPeer[];
    outputs: SupplyChainPeer[];
    individual_betas?: IndividualPeerBeta[];
    is_auto_default?: boolean;
    is_curated_preset?: boolean;
  };
  macro_context?: MacroContext;
  candles: CandlePoint[];
  news: NewsItem[];
  models: {
    leaderboard: LeaderboardRow[];
    advisor?: AdvisorResult;
    capm_apt: CapmAptResult;
    macro_apt?: MacroAptResult;
    var: VarResult;
    event_study: EventStudyResult;
    garch_x: GarchXResult;
    ml_shap: MlShapResult;
    backtest?: BacktestResult;
  };
}

export interface FamaMacBethResult {
  available: boolean;
  reason?: string;
  n_firms?: number;
  n_months?: number;
  avg_monthly_r2?: number;
  premia?: {
    factor: string;
    label: string;
    lambda_monthly_pct: number;
    lambda_annual_pct: number;
    std_err_monthly: number;
    t_stat: number;
    p_value: number;
    significant_5pct: boolean;
    significant_10pct: boolean;
  }[];
  valuation_pe_regression?: {
    n_firms: number;
    r2: number;
    effects: { factor: string; coef_pe_points: number; p_value: number }[];
  } | null;
  peers?: {
    ticker: string;
    company_name: string;
    sector: string;
    is_target: boolean;
    beta_mkt: number;
    ann_return_pct: number;
    ann_excess_pct: number;
    ann_vol_pct: number;
    sharpe: number;
    employees: number;
    employees_source: string;
    median_age: number;
    age_source: string;
    effective_tax_rate_pct: number;
    tax_source: string;
    pe_ratio?: number | null;
    market_cap_cr?: number | null;
  }[];
}

export interface SimulationResponse {
  current_price: number;
  projected_price: number;
  daily_shock_return_pct: number;
  macro_regime_shift_pct?: number;
  fundamental_fair_value_shift_pct: number;
  combined_price_impact_pct: number;
  baseline_cond_vol_pct: number;
  projected_cond_vol_pct: number;
  decomposition: { driver: string; impact_pct: number }[];
  annual_risk_premium_shift_pct: number;
}
