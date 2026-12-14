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
  weight_basis?: string;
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
  attr_one_step?: number | null;
  attr_oos_path?: number | null;
  rolling_attr_path?: number | null;
  capm_attr_one_step?: number | null;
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
  n_oos?: number;
  rmse_bps: number;
  naive_zero_rmse_bps?: number;
  naive_mean_rmse_bps?: number;
  oos_r2: number;
  oos_r2_vs_zero?: number;
  hit_rate_pct: number;
  majority_base_rate_pct?: number;
  accuracy_edge_pct?: number;
  binom_p_value?: number;
  cw_stat_vs_zero?: number;
  cw_p_vs_zero?: number;
  cw_stat_vs_mean?: number;
  cw_p_vs_mean?: number;
}

export interface LeaderboardRow extends OosMetrics {
  model: string;
}

export interface CausalForecastFold {
  fold: string;
  start_date: string;
  end_date: string;
  n_days: number;
  oos_r2_vs_zero: number;
  hit_rate_pct: number;
  base_rate_pct: number;
  cw_stat_vs_zero: number;
}

export interface CausalForecastResult {
  available: boolean;
  reason?: string;
  n_eval?: number;
  eval_start_date?: string;
  feature_cols?: string[];
  ols_oos?: OosMetrics;
  ridge_oos?: OosMetrics;
  ct_oos?: OosMetrics;
  naive_zero_oos?: OosMetrics;
  naive_mean_oos?: OosMetrics;
  folds?: CausalForecastFold[];
  next_day_ridge_bps?: number;
  next_day_ct_bps?: number;
  next_day_ols_bps?: number;
  max_abs_t?: number;
  residual_distribution?: {
    std_bps: number;
    q10_bps: number;
    q90_bps: number;
    q025_bps: number;
    q975_bps: number;
  };
}

export interface CapmAptResult {
  error?: string;
  n_obs?: number;
  split_date?: string;
  attribution_mode_note?: string;
  capm?: {
    alpha_ann_pct: number;
    alpha_t_stat?: number;
    alpha_p_value?: number;
    beta_market: number;
    beta_t_stat: number;
    beta_p_value: number;
    r2: number;
    adj_r2: number;
    oos: OosMetrics;
  };
  apt?: {
    alpha_ann_pct: number;
    alpha_t_stat?: number;
    alpha_p_value?: number;
    r2: number;
    adj_r2: number;
    aic: number;
    bic: number;
    f_stat: number;
    f_pvalue: number;
    oos: OosMetrics;
    elasticnet_oos?: OosMetrics | null;
    rolling_oos?: OosMetrics | null;
    coefficients: AptCoefficient[];
    latest_attribution_bps: { factor: string; label: string; contrib_bps: number }[];
  };
  causal_forecast?: CausalForecastResult;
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
  attr_ridge_oos?: OosMetrics;
  attr_xgboost_oos?: OosMetrics;
  causal_next_day_ridge_bps?: number;
  causal_next_day_xgb_bps?: number;
  causal_waterfall?: {
    feature: string;
    label: string;
    shap_bps: number;
    feature_value: number;
  }[];
  base_value_bps?: number;
  latest_attr_pred_bps?: number;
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
  rf_annual_pct?: number;
  start_date?: string;
  end_date?: string;
  n_days?: number;
  strategies?: BacktestStrategy[];
  ex_post_benchmark?: BacktestStrategy | null;
  equity_curve?: {
    date: string;
    causal: number;
    apt_ex_post?: number;
    buy_hold: number;
    nifty: number;
  }[];
}

export interface AdvisorPillar {
  name: string;
  signal: "Bullish" | "Neutral" | "Bearish";
  score: number;
  unit?: string;
  mode?: string;
  rationale: string;
}

export interface AdvisorResult {
  verdict: string;
  action_tone: "positive" | "neutral" | "negative";
  has_causal_edge?: boolean;
  composite_score: number;
  confidence_pct: number;
  headline: string;
  forecast?: {
    model_name: string;
    expected_next_day_bps: number;
    band_1d_80_low_bps: number;
    band_1d_80_high_bps: number;
    band_1d_95_low_bps: number;
    band_1d_95_high_bps: number;
    oos_r2_vs_zero: number;
    oos_r2_vs_mean: number;
    hit_rate_pct: number;
    majority_base_rate_pct: number;
    accuracy_edge_pct: number;
    cw_stat_vs_zero: number;
    cw_p_vs_zero: number;
    binom_p_value: number;
  };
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
  epu?: number | null;
  repo_source: string;
  yield_source: string;
  cpi_source: string;
  iip_source?: string;
  epu_source?: string;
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
  iip_index?: number | null;
  iip_month?: string;
  iip_source?: string;
  epu_index?: number | null;
  epu_month?: string;
  epu_source?: string;
  mpc_regime: string;
  last_mpc?: { date: string; action: string; bps: number; repo: number; source?: string };
  mpc_count?: number;
  fii_dii_days?: number;
  fii_dii_latest?: { date: string; fii_net_cr: number | null; dii_net_cr: number | null; source: string } | null;
  ois_days?: number;
  history?: MacroMonthlyRow[];
}

export interface MpcSurpriseResult {
  available: boolean;
  reason?: string;
  source_mode?: string;
  has_ois_csv?: boolean;
  n_mpc_days?: number;
  r2?: number | null;
  target_beta_per_10bps?: number | null;
  target_t_stat?: number | null;
  target_p_value?: number | null;
  path_beta_per_10bps?: number | null;
  path_p_value?: number | null;
  events?: {
    date: string;
    action: string;
    policy_bps: number;
    surprise_bps: number;
    path_surprise_bps: number | null;
    stock_excess_pct: number;
    mkt_excess_pct: number;
    source: string;
  }[];
}

export interface SizeMatchedRow {
  beta: number;
  t_stat: number;
  p_value: number;
  n_peers: number;
}

export interface SizeMatchedCheck {
  available: boolean;
  reason?: string;
  output_hand_weighted?: SizeMatchedRow;
  output_value_weighted?: SizeMatchedRow;
  output_equal_weighted?: SizeMatchedRow;
  input_hand_weighted?: SizeMatchedRow;
  small_cap_peers?: SizeMatchedRow;
  large_cap_peers?: SizeMatchedRow;
}

export interface FiiDiiGrangerSide {
  f_stat: number;
  p_value: number;
  significant_10pct: boolean;
}

export interface FiiDiiResult {
  available: boolean;
  n_days: number;
  aligned_days: number;
  required_days: number;
  latest?: { date: string; fii_net_cr: number | null; dii_net_cr: number | null; source: string } | null;
  reason?: string;
  lag_order?: number;
  fii_causes_ret?: FiiDiiGrangerSide;
  ret_causes_fii?: FiiDiiGrangerSide;
}

export interface ModelTrialRow {
  id: number;
  ticker: string;
  snapshot_id: string;
  model_name: string;
  max_abs_t: number;
  cw_t: number;
  oos_r2_zero: number;
  n_features: number;
  created_at: string;
}

export interface HlzAuditResult {
  ticker_trials: number;
  trial_count: number;
  hlz_t_hurdle: number;
  trials_clearing_3: number;
  recent_trials: ModelTrialRow[];
}

export interface MacroAptResult {
  available: boolean;
  reason?: string;
  n_months?: number;
  active_repo_change_months?: number;
  low_dof_warning?: string;
  start_month?: string;
  end_month?: string;
  r2?: number;
  adj_r2?: number;
  f_stat?: number;
  f_pvalue?: number;
  macro_joint_test?: { f_stat: number; p_value: number; significant: boolean };
  mpc_surprise?: MpcSurpriseResult;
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

export interface FactorDiscoveryLoadingVar {
  feature: string;
  label: string;
  short_label: string;
  category: string;
  loading: number;
  abs_loading: number;
  in_current_apt: boolean;
}

export interface LatentFactorItem {
  id: string;
  name: string;
  variance_explained_pct: number;
  latest_z_score: number;
  ridge_beta_bps: number;
  target_corr: number;
  target_t_stat: number;
  top_variables: FactorDiscoveryLoadingVar[];
}

export interface FactorDiscoveryCandidate {
  feature: string;
  label: string;
  category: string;
  in_current_apt: boolean;
  train_corr: number;
  train_t_stat: number;
  oos_corr: number;
  oos_t_stat: number;
  pls_weight: number;
  pls_norm_importance: number;
  dominant_pc: string;
  dominant_pc_loading: number;
  sign_consistent_oos: boolean;
}

export interface FactorDiscoveryResult {
  available: boolean;
  reason?: string;
  ticker?: string;
  n_obs?: number;
  n_candidates?: number;
  n_new_candidates?: number;
  eval_start_date?: string;
  n_eval?: number;
  k_pca?: number;
  k_pls?: number;
  pca_cum_var_pct?: number;
  max_pc_offdiag_corr?: number;
  max_abs_t?: number;
  next_day_pca_bps?: number;
  next_day_pls_bps?: number;
  pca_oos?: OosMetrics;
  pls_oos?: OosMetrics;
  latent_factors?: LatentFactorItem[];
  candidate_rankings?: FactorDiscoveryCandidate[];
  top_new_discoveries?: FactorDiscoveryCandidate[];
  method_note?: string;
}

export interface TerminalBundle {
  ticker: string;
  alias_notice?: string | null;
  period: string;
  rf_annual: number;
  include_macro: boolean;
  snapshot?: {
    id: string;
    locked: boolean;
    nse_bars: number;
    last_nse_date: string;
    news_count: number;
    macro_month: string;
    calendar_mode: string;
  };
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
    size_matched_check?: SizeMatchedCheck;
    is_auto_default?: boolean;
    is_curated_preset?: boolean;
  };
  macro_context?: MacroContext;
  candles: CandlePoint[];
  news: NewsItem[];
  models: {
    leaderboard: LeaderboardRow[];
    causal_leaderboard?: LeaderboardRow[];
    attribution_leaderboard?: LeaderboardRow[];
    advisor?: AdvisorResult;
    capm_apt: CapmAptResult;
    macro_apt?: MacroAptResult;
    var: VarResult;
    event_study: EventStudyResult;
    garch_x: GarchXResult;
    ml_shap: MlShapResult;
    factor_discovery?: FactorDiscoveryResult;
    backtest?: BacktestResult;
    fii_dii?: FiiDiiResult;
    hlz_audit?: HlzAuditResult;
  };
}

export interface FamaMacBethResult {
  available: boolean;
  reason?: string;
  live_only?: boolean;
  rolling_pass1_betas?: boolean;
  skipped_benchmark?: number;
  omitted_notes?: string[];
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
