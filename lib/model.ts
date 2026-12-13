// Empirical valuation, cohort launch-odds, and farm-economics engine for Token Launch Radar.
//
// Every parameter and validation metric is fitted from scratch on each run directly from
// the sealed DefiLlama snapshot — zero external data, zero hardcoded protocol names:
//   1. Joint Huber-IRLS random-effects model fits scale elasticity (beta) and Empirical-Bayes
//      category intercepts (prior weight k = 8, fallback below 3 peers) simultaneously across
//      all non-CEX token-bearing peers with mcap_usd > 0 and tvl_usd > 0.
//   2. Every multiplicative adjustment (7d growth, age maturity, chain breadth) is validated
//      via blind 4-fold stratified CV and peer-level LOOCV; maturity and breadth are dropped
//      from conditional valuation (set to neutral 1.00x) on held-out evidence, while mild
//      clamped 7d momentum (w = 0.10 on [-30%, +60%]) is retained.
//   3. Per-protocol P10-P90 uncertainty intervals (value_low_usd, value_high_usd) are derived
//      deterministically from LOOCV conformal-leverage residual quantiles.
//   4. A deterministic 55/20/25 3-family ensemble of Grouped-L2 Logistic Regression (IRLS,
//      core lambda=2.0, one-hot lambda=6.0), a 3-bag depth-2 Newton GBDT (inner 5-fold OOF
//      target encoding), and an Exact Cholesky RBF Kernel Ridge classifier (gamma=0.8/d,
//      lambda=1.2 on standardized features) estimates historical cohort token share across all
//      non-CEX protocols from age spline + <6m regime, TVL, 7d momentum regime, chains &
//      chain ecosystem size, category, own-chain/structural hygiene flags, and training-fold
//      leave-one-out sibling-suite token status (historical cohort rate, never a prediction
//      of whether or when a protocol issues a token).
//   5. Concrete 7-step farm plans compute explicit capital, gas bands, cadence, and hold
//      windows strictly from each protocol's category, chains, TVL, 7d change, and age.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export type CandidateTier = 'watchlist' | 'early' | 'ecosystem';

export interface ModelKnobs {
  huber_delta: number;
  growth_weight: number;
  growth_min_pct: number;
  growth_max_pct: number;
  maturity_base: number;
  maturity_span: number;
  maturity_cap_days: number;
  unknown_age_days: number;
  breadth_per_chain: number;
  breadth_max_extra: number;
  min_category_peers: number;
  shrinkage_prior: number;
  cohort_l2_lambda: number;
  cohort_core_l2_lambda: number;
  cohort_onehot_l2_lambda: number;
  cohort_logreg_weight: number;
  cohort_gbdt_weight: number;
  cohort_krr_weight: number;
}

export const DEFAULT_KNOBS: ModelKnobs = {
  huber_delta: 1.345,
  growth_weight: 0.10,
  growth_min_pct: -30,
  growth_max_pct: 60,
  maturity_base: 1.00,
  maturity_span: 0.00,
  maturity_cap_days: 1095,
  unknown_age_days: 365,
  breadth_per_chain: 0.00,
  breadth_max_extra: 8,
  min_category_peers: 3,
  shrinkage_prior: 8,
  cohort_l2_lambda: 5.0,
  cohort_core_l2_lambda: 2.0,
  cohort_onehot_l2_lambda: 6.0,
  cohort_logreg_weight: 0.55,
  cohort_gbdt_weight: 0.20,
  cohort_krr_weight: 0.25,
};

export interface CategoryMultipleFit {
  category: string;
  peer_count: number;
  raw_median_ratio: number;
  shrunk_mult_at_ref: number;
  shrunk_mult_se: number;
  uses_category: boolean;
}

export interface AgeCohortRate {
  bucket: string;
  total: number;
  with_token: number;
  smoothed_rate: number;
}

export interface AblationRecord {
  target: 'valuation' | 'cohort';
  feature: string;
  decision: 'KEEP' | 'DROP' | 'UPGRADE';
  cv4_metric: string;
  loocv_or_brier: string;
  rationale: string;
}

export interface CalibrationDecile {
  decile: number;
  n: number;
  pred_pct: number;
  obs_pct: number;
}

export interface DecisionStrategyRow {
  strategy: string;
  auc: number;
  top50_hits: number;
  d10_hits: number;
  d10_n: number;
  top100_hits: number;
  top200_hits: number;
  d10_lift: number;
}

export interface EvCaptureRow {
  strategy: string;
  top30_live_hits: number;
  top50_live_hits: number;
  top30_mcap_share_pct: number;
  top50_mcap_share_pct: number;
}

export interface SensitivityRow {
  perturbation: string;
  scope: string;
  spearman_rho: number;
  detail: string;
}

export interface CrossfitOddsDetail {
  logit: number;
  p_logreg: number;
  p_gbdt: number;
  p_krr: number;
  odds_low: number;
  odds_high: number;
  odds_sd: number;
  uses_sib_gate: boolean;
}

export interface ValidationMetrics {
  peer_count: number;
  cohort_count: number;
  cv4_median_log10_err: number;
  cv4_mean_log10_err: number;
  cv4_within_3x_pct: number;
  cv4_spearman_rho: number;
  loocv_median_log10_err: number;
  loocv_mean_log10_err: number;
  loocv_within_3x_pct: number;
  loocv_within_3x_count: number;
  loocv_spearman_rho: number;
  baseline_median_log10_err: number;
  baseline_mean_log10_err: number;
  baseline_within_3x_pct: number;
  p10_p90_cv_coverage_pct: number;
  p10_p90_cv_hits: number;
  cohort_cv4_auc: number;
  cohort_cv4_brier: number;
  cohort_cv4_ece: number;
  cohort_cv4_p100_pct: number;
  cohort_cv4_d10_pct: number;
  cohort_cv4_d10_lift: number;
  cohort_cv4_d1_pct: number;
  cohort_base_brier: number;
  cohort_brier_skill_pct: number;
  cohort_core_cv4_brier: number;
  cohort_core_rep5x4_brier: number;
  cohort_cal_deciles: CalibrationDecile[];
  cohort_v1_cv4_auc: number;
  cohort_v2_cv4_auc: number;
  cohort_rep5x4_auc: number;
  cohort_rep5x4_auc_std: number;
  cohort_rep5x4_brier: number;
  cohort_rep5x4_brier_skill_pct: number;
  cohort_group5x4_auc: number;
  cohort_nosib_rep5x4_auc: number;
  cohort_core_cv4_auc: number;
  cohort_core_rep5x4_auc_std: number;
  cohort_core_group5x4_auc: number;
  cohort_core_logit_rep5x4_auc: number;
  cohort_core_gbdt_rep5x4_auc: number;
  cohort_core_krr_rep5x4_auc: number;
  cohort_core_logit_group5x4_auc: number;
  cohort_core_gbdt_group5x4_auc: number;
  cohort_core_krr_group5x4_auc: number;
  cohort_bd_cv4_auc: number;
  cohort_bd_rep5x4_auc: number;
  cohort_bd_group5x4_auc: number;
  cohort_core_bd_cv4_auc: number;
  cohort_core_bd_rep5x4_auc: number;
  cohort_core_bd_group5x4_auc: number;
  cohort_board_negatives: number;
  cohort_board_with_sibling: number;
  cohort_ungated_rep5x4_auc: number;
  cohort_ungated_group5x4_auc: number;
  cohort_gate_sib_weight: number;
  cohort_insample_auc_inflation: number;
  cohort_insample_mean_shift_pct: number;
  cohort_insample_rank_rho: number;
  crossfit_folds: number;
  crossfit_partitions: number;
  decision_cohort_rows: DecisionStrategyRow[];
  decision_ev_n: number;
  decision_ev_total_mcap_usd: number;
  decision_ev_rows: EvCaptureRow[];
  sensitivity_rows: SensitivityRow[];
  board_boot_mean_rho: number;
  board_beta20_min_rho: number;
  odds_seed_mean_rho: number;
  odds_family_med_spread_pp: number;
  ablation_decisions: AblationRecord[];
}

export interface GbdtNode {
  leaf: boolean;
  val?: number;
  feat?: number;
  thresh?: number;
  left?: GbdtNode;
  right?: GbdtNode;
}

export interface GbdtModel {
  base_score: number;
  lr: number;
  trees: GbdtNode[];
}

export interface RbfKrrModel {
  scale: Float64Array;
  Utr: Float64Array;
  norms: Float64Array;
  n: number;
  d: number;
  alpha: Float64Array;
  yMean: number;
  gamma: number;
}

export interface FittedCohortModel {
  stats: CohortStats;
  weights: number[];
  gbdt_models: GbdtModel[];
  krr_model: RbfKrrModel | null;
  core_weights: number[];
  core_gbdt_models: GbdtModel[];
  core_krr_model: RbfKrrModel | null;
  gate_sib_weight: number;
  logreg_weight: number;
  gbdt_weight: number;
  krr_weight: number;
  train_slugs: Set<string>;
  /** Cross-fitted (never saw own label) gated blend logit + 3-family member probabilities & split SD per cohort slug. */
  crossfit_detail: Map<string, CrossfitOddsDetail>;
}

export interface FittedModel {
  version: string;
  knobs: ModelKnobs;
  beta: number;
  beta_se: number;
  beta_ci90: [number, number];
  ref_tvl_usd: number;
  var_ln_tvl: number;
  global_log_alpha: number;
  global_mult_at_ref: number;
  global_mult_se: number;
  global_mult_ci90: [number, number];
  global_raw_median_ratio: number;
  boot_replicates: number;
  p10_norm_z: number;
  p90_norm_z: number;
  category_multiples: Record<string, CategoryMultipleFit>;
  cohort_global_rate: number;
  cohort_age_rates: Record<string, AgeCohortRate>;
  cohort_model: FittedCohortModel;
  boot_cores?: PeersCoreFit[];
  validation: ValidationMetrics;
}

export interface FarmStepDetail {
  step: number;
  phase: string;
  action: string;
  cost: string;
  time: string;
  line: string;
}

export interface FarmEconomics {
  primary_chain: string;
  secondary_chain: string;
  cadence_label: string;
  cadence_count: number;
  capital_usd: number;
  secondary_capital_usd: number;
  total_capital_usd: number;
  hold_days: number;
  hold_weeks: number;
  est_gas_min_usd: number;
  est_gas_max_usd: number;
  est_gas_mid_usd: number;
  gas_drag_pct: number;
  scenario_pool_pct: number;
  est_pool_usd: number;
  pro_rata_gross_usd: number;
  pro_rata_ev_usd: number;
  breakeven_cap_usd: number;
  roi_ev_per_gas: number;
  verdict: string;
}

export interface ValuationBreakdown {
  cat_mult_at_ref: number;
  cat_peer_count: number;
  used_category_fit: boolean;
  scale_factor: number;
  growth_pct: number;
  growth_mult: number;
  maturity_mult: number;
  breadth_mult: number;
  leverage: number;
  effective_multiple: number;
}

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  tier: CandidateTier;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_record: 'records_no_token';
  age_days: number | null;
  implied_value_usd: number;
  value_low_usd: number;
  value_high_usd: number;
  curve_low_usd: number;
  curve_high_usd: number;
  rank_low: number;
  rank_high: number;
  cohort_token_rate: number;
  odds_low: number;
  odds_high: number;
  odds_logreg: number;
  odds_gbdt: number;
  odds_krr: number;
  odds_sd: number;
  uses_sib_gate: boolean;
  cohort_weighted_usd: number;
  flags: string[];
  valuation: ValuationBreakdown;
  farm_economics: FarmEconomics;
  farm_steps: string[];
}

export interface CompactBoardRow {
  rank: number;
  rank_low: number;
  rank_high: number;
  slug: string;
  name: string;
  tier: CandidateTier;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  implied_value_usd: number;
  value_low_usd: number;
  value_high_usd: number;
  curve_low_usd: number;
  curve_high_usd: number;
  cohort_token_rate: number;
  odds_low: number;
  odds_high: number;
  odds_logreg: number;
  odds_gbdt: number;
  odds_krr: number;
  odds_sd: number;
  uses_sib_gate: boolean;
  cohort_weighted_usd: number;
  flags: string[];
  cat_mult_at_ref: number;
  cat_peer_count: number;
  used_category_fit: boolean;
  scale_factor: number;
  growth_mult: number;
  maturity_mult: number;
  breadth_mult: number;
  leverage: number;
  effective_multiple: number;
}

export interface LiveTokenRow {
  slug: string;
  name: string;
  symbol: string | null;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  mcap_tvl_ratio: number | null;
  change_7d: number | null;
  age_days: number | null;
  used_in_fit: boolean;
}

export interface ExcludedRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  reason: string;
}

export interface UniverseCounts {
  total_snapshot: number;
  live_token_total: number;
  live_fit_peers: number;
  no_token_total: number;
  ranked_total: number;
  watchlist_count: number;
  early_count: number;
  ecosystem_count: number;
  excluded_no_token_count: number;
  excluded_by_reason: Record<string, number>;
}

export interface DashboardCopy {
  methodology_summary: string;
  cohort_summary: string;
  limits_short: string;
  limits_items: string[];
  excluded_note: string;
}

export interface DashboardPayload {
  as_of: string;
  source: string;
  floor_usd: number;
  counts: UniverseCounts;
  copy: DashboardCopy;
  model: Omit<FittedModel, 'cohort_model' | 'boot_cores'>;
  rows: CompactBoardRow[];
  live: LiveTokenRow[];
  excluded_sample: ExcludedRow[];
}

export const MODEL_VERSION = 'empirical-huber-eb-v5';

const MS_PER_DAY = 86_400_000;
const EXCLUDED_CATEGORIES = new Set([
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'CEX',
]);
const INFRA_WRAPPER_CATS = new Set([
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
]);
const VERSION_SUFFIX_RE = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const VERSION_ANY_RE = /(\bv\d+(\.\d+)?\b|-v\d+(-|$))/i;
const WRAPPED_STAKED_RE = /\b(wrapped|staked|staking)\b/i;
const EXCHANGE_PREFIX_RE = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;
// Domain entity & synthetic-asset receipt lexicon (R2-2B; label-free structural naming flags)
const SERVICE_ENTITY_RE = /\b(capital|labs?|curators?|curation|validators?|funds?|management|advisors?|research)\b/i;
const WHITE_LABEL_BY_RE = /\bby\s+[a-z0-9]/i;
const ASSET_RECEIPT_RE = /\b[a-z]{1,5}(USD|BTC|ETH|SOL|BILL|USDT|USDC)\b/;

function cmpCodeUnit(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function roundTo(value: number, digits: number): number {
  const scale = 10 ** digits;
  return Math.round(value * scale) / scale;
}

function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

function median(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function quantile(values: readonly number[], q: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * clamp(q, 0, 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

function logit(p: number): number {
  const c = clamp(p, 0.02, 0.98);
  return Math.log(c / (1 - c));
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-clamp(z, -30, 30)));
}

function spearmanCorrelation(xs: readonly number[], ys: readonly number[]): number {
  if (xs.length < 2 || xs.length !== ys.length) return 0;
  const rankify = (arr: readonly number[]): number[] => {
    const indexed = arr.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0]);
    const out = new Array<number>(arr.length);
    for (let i = 0; i < indexed.length; ) {
      let j = i;
      while (j < indexed.length && indexed[j]![0] === indexed[i]![0]) j++;
      const avg = (i + j - 1) / 2;
      for (let k = i; k < j; k++) out[indexed[k]![1]] = avg;
      i = j;
    }
    return out;
  };
  const rx = rankify(xs);
  const ry = rankify(ys);
  const mx = rx.reduce((s, v) => s + v, 0) / rx.length;
  const my = ry.reduce((s, v) => s + v, 0) / ry.length;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < rx.length; i++) {
    const ax = rx[i]! - mx;
    const ay = ry[i]! - my;
    num += ax * ay;
    dx += ax * ax;
    dy += ay * ay;
  }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
}

function computeRocAuc(preds: readonly number[], labels: readonly number[]): number {
  let concordant = 0;
  let totalPairs = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] !== 1) continue;
    for (let j = 0; j < labels.length; j++) {
      if (labels[j] !== 0) continue;
      totalPairs += 1;
      if (preds[i]! > preds[j]!) concordant += 1;
      else if (preds[i]! === preds[j]!) concordant += 0.5;
    }
  }
  return totalPairs > 0 ? concordant / totalPairs : 0.5;
}

const DATE_MS_CACHE = new Map<string, number>();

function parseDateMs(dateStr: string): number {
  let ms = DATE_MS_CACHE.get(dateStr);
  if (ms === undefined) {
    ms = Date.parse(`${dateStr}T00:00:00Z`);
    DATE_MS_CACHE.set(dateStr, ms);
  }
  return ms;
}

export function ageInDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const end = parseDateMs(asOf);
  const start = parseDateMs(listedAt);
  if (!Number.isFinite(end) || !Number.isFinite(start)) return null;
  return Math.max(0, Math.floor((end - start) / MS_PER_DAY));
}

export function ageBucketOf(days: number | null): string {
  if (days === null) return 'unknown';
  if (days < 180) return '<6m';
  if (days < 365) return '6-12m';
  if (days < 730) return '1-2y';
  if (days < 1095) return '2-3y';
  return '3y+';
}

export function recordsNoToken(p: SnapshotProtocol): boolean {
  return p.gecko_id === null && p.symbol === null && p.mcap_usd === null;
}

/** Deterministic stratified K-fold split by (category, age_bucket, slug). */
function makeStratifiedFolds(items: readonly SnapshotProtocol[], asOf: string, k = 4): number[] {
  const sorted = [...items].sort((a, b) => {
    const ca = a.category ?? 'Uncategorized';
    const cb = b.category ?? 'Uncategorized';
    if (ca !== cb) return cmpCodeUnit(ca, cb);
    const ba = ageBucketOf(ageInDays(asOf, a.listed_at));
    const bb = ageBucketOf(ageInDays(asOf, b.listed_at));
    if (ba !== bb) return cmpCodeUnit(ba, bb);
    return cmpCodeUnit(a.slug, b.slug);
  });
  const foldOf = new Map<string, number>();
  sorted.forEach((p, idx) => foldOf.set(p.slug, idx % k));
  return items.map((p) => foldOf.get(p.slug)!);
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error('Invalid JSON in snapshot file');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Error('Snapshot root must be a JSON object');
  }
  const obj = raw as Record<string, unknown>;
  if (typeof obj.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(obj.as_of)) {
    throw new Error('Snapshot missing valid as_of date');
  }
  if (typeof obj.source !== 'string' || obj.source.trim().length === 0) {
    throw new Error('Snapshot missing source string');
  }
  if (typeof obj.floor_usd !== 'number' || !Number.isSafeInteger(obj.floor_usd) || obj.floor_usd <= 0) {
    throw new Error('Snapshot missing valid floor_usd');
  }
  if (!Array.isArray(obj.protocols)) {
    throw new Error('Snapshot missing protocols array');
  }
  if (!Array.isArray(obj.watchlist) || obj.watchlist.some((s) => typeof s !== 'string')) {
    throw new Error('Snapshot missing watchlist array');
  }

  const protocols: SnapshotProtocol[] = obj.protocols.map((item, idx) => {
    if (typeof item !== 'object' || item === null || Array.isArray(item)) {
      throw new Error(`Protocol entry ${idx} is not an object`);
    }
    const p = item as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new Error(`Protocol entry ${idx} missing slug, name, or finite tvl_usd`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });

  return {
    as_of: obj.as_of,
    source: obj.source,
    floor_usd: obj.floor_usd,
    protocols,
    watchlist: obj.watchlist as string[],
  };
}

/**
 * Partition the snapshot into:
 *   - ranked candidates: 100% of watchlist + clean below-floor early protocols + clean
 *     above-floor ecosystem protocols that record no token and have no live-token sibling
 *   - excluded no-token records (with exact hygiene reason)
 *   - live-token protocols (kept strictly separate from the ranked pre-token board)
 */
export function classifyProtocols(snapshot: Snapshot): {
  candidates: { protocol: SnapshotProtocol; tier: CandidateTier }[];
  excluded: ExcludedRow[];
  live: SnapshotProtocol[];
} {
  const watchlistSet = new Set(snapshot.watchlist);
  const live: SnapshotProtocol[] = [];
  const liveRoots = new Map<string, string>();

  for (const p of snapshot.protocols) {
    if (!recordsNoToken(p)) {
      live.push(p);
      const tokenLabel = p.symbol ?? p.gecko_id ?? p.slug;
      liveRoots.set(p.slug, tokenLabel);
      const firstToken = p.slug.split('-')[0] ?? '';
      if (firstToken.length >= 4 && !liveRoots.has(firstToken)) {
        liveRoots.set(firstToken, tokenLabel);
      }
    }
  }

  const candidates: { protocol: SnapshotProtocol; tier: CandidateTier }[] = [];
  const excluded: ExcludedRow[] = [];

  for (const p of snapshot.protocols) {
    if (watchlistSet.has(p.slug)) {
      candidates.push({ protocol: p, tier: 'watchlist' });
      continue;
    }
    if (!recordsNoToken(p)) {
      continue;
    }

    const reason = exclusionReason(p, liveRoots);
    if (reason !== null) {
      excluded.push({
        slug: p.slug,
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        reason,
      });
      continue;
    }

    const tier: CandidateTier = p.tvl_usd < snapshot.floor_usd ? 'early' : 'ecosystem';
    candidates.push({ protocol: p, tier });
  }

  excluded.sort((a, b) => b.tvl_usd - a.tvl_usd || cmpCodeUnit(a.slug, b.slug));
  return { candidates, excluded, live };
}

function exclusionReason(p: SnapshotProtocol, liveRoots: ReadonlyMap<string, string>): string | null {
  if (p.category === 'CEX') return 'Centralized exchange';
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) {
    return `Excluded wrapper/infra category (${p.category})`;
  }
  if (VERSION_SUFFIX_RE.test(p.name)) return 'Versioned deployment suffix';
  if (WRAPPED_STAKED_RE.test(p.name)) return 'Wrapped or staked asset product';
  if (EXCHANGE_PREFIX_RE.test(p.name)) return 'Exchange-branded staking or wrapper';
  const root = p.slug.split('-')[0] ?? '';
  if (root.length >= 4 && liveRoots.has(root)) {
    return `Sibling shares root slug with live token (${liveRoots.get(root)})`;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Joint Huber-IRLS Empirical-Bayes Valuation Core
// ---------------------------------------------------------------------------

interface PeersCoreFit {
  beta: number;
  refTvl: number;
  lnRef: number;
  varLnTvl: number;
  peerCount: number;
  globalLogAlpha: number;
  catAlphaMap: Map<string, { logAlpha: number; peerCount: number; rawMedian: number; usedCat: boolean }>;
}

/**
 * Jointly fit scale elasticity (beta) and Empirical-Bayes category random intercepts
 * under Huber IRLS loss so extreme MCap/TVL outliers cannot distort slope or category anchors.
 */
function medianFloat64(arr: Float64Array, scratch: Float64Array): number {
  const n = arr.length;
  if (n === 0) return 0;
  scratch.set(arr);
  scratch.sort();
  const mid = n >> 1;
  return (n & 1) === 1 ? scratch[mid]! : (scratch[mid - 1]! + scratch[mid]!) * 0.5;
}

function fitPeersCore(peers: readonly SnapshotProtocol[], knobs: ModelKnobs): PeersCoreFit {
  const nPeers = peers.length;
  const tvls = new Float64Array(nPeers);
  const scratch = new Float64Array(nPeers);
  for (let i = 0; i < nPeers; i++) tvls[i] = peers[i]!.tvl_usd;
  const refTvl = medianFloat64(tvls, scratch);
  const lnRef = Math.log(refTvl);
  const xs = new Float64Array(nPeers);
  const ys = new Float64Array(nPeers);
  const cats = new Array<string>(nPeers);

  let sumX2 = 0;
  const byCatRatios = new Map<string, number[]>();
  const catCountsMap = new Map<string, number>();
  for (let i = 0; i < nPeers; i++) {
    const p = peers[i]!;
    const x = Math.log(p.tvl_usd) - lnRef;
    xs[i] = x;
    sumX2 += x * x;
    ys[i] = Math.log(p.mcap_usd!);
    const c = p.category ?? 'Uncategorized';
    cats[i] = c;
    catCountsMap.set(c, (catCountsMap.get(c) ?? 0) + 1);
    const arr = byCatRatios.get(c);
    const ratio = p.mcap_usd! / p.tvl_usd;
    if (arr === undefined) byCatRatios.set(c, [ratio]);
    else arr.push(ratio);
  }
  const varLnTvl = Math.max(0.25, sumX2 / Math.max(1, nPeers));
  const uniqCats = [...catCountsMap.keys()].sort(cmpCodeUnit);
  const nCats = uniqCats.length;
  const catToId = new Map<string, number>();
  const catCountArr = new Int32Array(nCats);
  for (let c = 0; c < nCats; c++) {
    catToId.set(uniqCats[c]!, c);
    catCountArr[c] = catCountsMap.get(uniqCats[c]!)!;
  }
  const catIds = new Int32Array(nPeers);
  for (let i = 0; i < nPeers; i++) catIds[i] = catToId.get(cats[i]!)!;

  let alpha0 = medianFloat64(ys, scratch);
  let beta = 0.50;
  const u = new Float64Array(nCats);
  const numC = new Float64Array(nCats);
  const denC = new Float64Array(nCats);
  const absRes = new Float64Array(nPeers);
  const ws = new Float64Array(nPeers);
  const delta = knobs.huber_delta;
  const kCat = knobs.shrinkage_prior;
  const minPeers = knobs.min_category_peers;

  for (let iter = 0; iter < 35; iter++) {
    for (let i = 0; i < nPeers; i++) {
      absRes[i] = Math.abs(ys[i]! - (alpha0 + u[catIds[i]!]! + beta * xs[i]!));
    }
    const mad = medianFloat64(absRes, scratch) * 1.4826 || 1.0;
    const thresh = delta * mad;

    let sw = 0;
    let swx = 0;
    let swy = 0;
    let swxx = 0;
    let swxy = 0;
    for (let i = 0; i < nPeers; i++) {
      const ar = absRes[i]!;
      const w = ar <= thresh ? 1 : thresh / ar;
      ws[i] = w;
      const x = xs[i]!;
      const yi = ys[i]! - u[catIds[i]!]!;
      sw += w;
      swx += w * x;
      swy += w * yi;
      swxx += w * x * x;
      swxy += w * x * yi;
    }
    const mx = swx / sw;
    const my = swy / sw;
    const covXY = swxy - sw * mx * my;
    const varX = swxx - sw * mx * mx;
    beta = varX > 0 ? clamp(covXY / varX, 0.25, 0.95) : beta;
    alpha0 = my - beta * mx;

    numC.fill(0);
    denC.fill(0);
    for (let i = 0; i < nPeers; i++) {
      const cid = catIds[i]!;
      if (catCountArr[cid]! < minPeers) continue;
      const w = ws[i]!;
      const r = ys[i]! - (alpha0 + beta * xs[i]!);
      numC[cid] = numC[cid]! + w * r;
      denC[cid] = denC[cid]! + w;
    }
    for (let c = 0; c < nCats; c++) {
      if (catCountArr[c]! < minPeers) u[c] = 0;
      else u[c] = numC[c]! / (denC[c]! + kCat);
    }

    let sumU = 0;
    let sumW = 0;
    for (let i = 0; i < nPeers; i++) {
      const w = ws[i]!;
      sumU += w * u[catIds[i]!]!;
      sumW += w;
    }
    const meanU = sumU / sumW;
    alpha0 += meanU;
    for (let c = 0; c < nCats; c++) {
      if (catCountArr[c]! >= minPeers) u[c] = u[c]! - meanU;
    }
  }

  // Convert centered intercept alpha0 (at lnRef) to logAlpha for ln(mcap) = logAlpha + beta * ln(tvl)
  const globalLogAlpha = alpha0 - beta * lnRef;
  const catAlphaMap = new Map<string, { logAlpha: number; peerCount: number; rawMedian: number; usedCat: boolean }>();
  for (let c = 0; c < nCats; c++) {
    const cname = uniqCats[c]!;
    const n = catCountArr[c]!;
    const usedCat = n >= minPeers;
    const logAlpha = usedCat ? globalLogAlpha + u[c]! : globalLogAlpha;
    catAlphaMap.set(cname, {
      logAlpha,
      peerCount: n,
      rawMedian: median(byCatRatios.get(cname)!),
      usedCat,
    });
  }

  return { beta, refTvl, lnRef, varLnTvl, peerCount: nPeers, globalLogAlpha, catAlphaMap };
}

/** Legacy within-category OLS core (used only to compute live v1-vs-v2 ablation deltas). */
function fitLegacyOlsCore(peers: readonly SnapshotProtocol[], knobs: ModelKnobs): PeersCoreFit {
  const byCat = new Map<string, SnapshotProtocol[]>();
  for (const p of peers) {
    const c = p.category ?? 'Uncategorized';
    const arr = byCat.get(c);
    if (arr === undefined) byCat.set(c, [p]);
    else arr.push(p);
  }
  let num = 0;
  let den = 0;
  for (const arr of byCat.values()) {
    if (arr.length < 2) continue;
    const mx = arr.reduce((s, p) => s + Math.log(p.tvl_usd), 0) / arr.length;
    const my = arr.reduce((s, p) => s + Math.log(p.mcap_usd!), 0) / arr.length;
    for (const p of arr) {
      const dx = Math.log(p.tvl_usd) - mx;
      const dy = Math.log(p.mcap_usd!) - my;
      num += dx * dy;
      den += dx * dx;
    }
  }
  const beta = den > 0 ? clamp(num / den, 0.5, 0.95) : 0.7;
  const refTvl = median(peers.map((p) => p.tvl_usd));
  const lnRef = Math.log(refTvl);
  const residuals = peers.map((p) => Math.log(p.mcap_usd!) - beta * Math.log(p.tvl_usd));
  const globalLogAlpha = median(residuals);
  const varLnTvl = Math.max(0.25, peers.reduce((s, p) => s + (Math.log(p.tvl_usd) - lnRef) ** 2, 0) / peers.length);

  const catAlphaMap = new Map<string, { logAlpha: number; peerCount: number; rawMedian: number; usedCat: boolean }>();
  for (const [c, arr] of byCat) {
    const resC = arr.map((p) => Math.log(p.mcap_usd!) - beta * Math.log(p.tvl_usd));
    const n = arr.length;
    const usedCat = n >= knobs.min_category_peers;
    const logAlpha = usedCat ? (n * median(resC) + knobs.shrinkage_prior * globalLogAlpha) / (n + knobs.shrinkage_prior) : globalLogAlpha;
    catAlphaMap.set(c, { logAlpha, peerCount: n, rawMedian: median(arr.map((p) => p.mcap_usd! / p.tvl_usd)), usedCat });
  }
  return { beta, refTvl, lnRef, varLnTvl, peerCount: peers.length, globalLogAlpha, catAlphaMap };
}

function protocolLeverage(
  tvlUsd: number,
  catPeerCount: number,
  refTvl: number,
  varLnTvl: number,
  peerCount: number,
  shrinkagePrior: number,
): number {
  const dx = Math.log(Math.max(1, tvlUsd)) - Math.log(Math.max(1, refTvl));
  const tvlTerm = (dx * dx) / Math.max(1, peerCount * varLnTvl);
  const catTerm = 1 / (catPeerCount + shrinkagePrior);
  return Math.sqrt(1 + tvlTerm + catTerm);
}

function predictFromCore(p: SnapshotProtocol, asOf: string, core: PeersCoreFit, knobs: ModelKnobs): number {
  const cat = p.category ?? 'Uncategorized';
  const catInfo = core.catAlphaMap.get(cat);
  const logAlpha = catInfo !== undefined ? catInfo.logAlpha : core.globalLogAlpha;
  const catMultAtRef = Math.exp(logAlpha + (core.beta - 1) * core.lnRef);
  const scaleFactor = Math.pow(Math.max(1, p.tvl_usd) / core.refTvl, core.beta - 1);
  const growthPct = clamp(p.change_7d ?? 0, knobs.growth_min_pct, knobs.growth_max_pct);
  const growthMult = 1 + (growthPct / 100) * knobs.growth_weight;
  const age = ageInDays(asOf, p.listed_at);
  const effAge = age ?? knobs.unknown_age_days;
  const maturityMult =
    knobs.maturity_base + (Math.min(effAge, knobs.maturity_cap_days) / knobs.maturity_cap_days) * knobs.maturity_span;
  const extraChains = Math.min(Math.max(0, p.chains.length - 1), knobs.breadth_max_extra);
  const breadthMult = 1 + extraChains * knobs.breadth_per_chain;
  return Math.max(1, Math.round(p.tvl_usd * catMultAtRef * scaleFactor * growthMult * maturityMult * breadthMult));
}

function evalValuationSplit(
  peers: readonly SnapshotProtocol[],
  folds: readonly number[],
  asOf: string,
  knobs: ModelKnobs,
  useLegacyOls = false,
): { med: number; mean: number; w3x: number; rho: number } {
  const preds: number[] = [];
  const actuals: number[] = [];
  const errs: number[] = [];
  for (let f = 0; f < 4; f++) {
    const train = peers.filter((_, i) => folds[i] !== f);
    const test = peers.filter((_, i) => folds[i] === f);
    const core = useLegacyOls ? fitLegacyOlsCore(train, knobs) : fitPeersCore(train, knobs);
    for (const p of test) {
      const pr = predictFromCore(p, asOf, core, knobs);
      preds.push(pr);
      actuals.push(p.mcap_usd!);
      errs.push(Math.abs(Math.log10(pr) - Math.log10(p.mcap_usd!)));
    }
  }
  const log3 = Math.log10(3);
  return {
    med: median(errs),
    mean: errs.reduce((s, v) => s + v, 0) / errs.length,
    w3x: (errs.filter((e) => e <= log3).length / errs.length) * 100,
    rho: spearmanCorrelation(preds, actuals),
  };
}

function evalValuationLoocv(
  peers: readonly SnapshotProtocol[],
  asOf: string,
  knobs: ModelKnobs,
  useLegacyOls = false,
): { med: number; mean: number; w3x: number; rho: number } {
  const preds: number[] = [];
  const actuals: number[] = [];
  const errs: number[] = [];
  for (let i = 0; i < peers.length; i++) {
    const test = peers[i]!;
    const train = peers.filter((_, j) => j !== i);
    const core = useLegacyOls ? fitLegacyOlsCore(train, knobs) : fitPeersCore(train, knobs);
    const pr = predictFromCore(test, asOf, core, knobs);
    preds.push(pr);
    actuals.push(test.mcap_usd!);
    errs.push(Math.abs(Math.log10(pr) - Math.log10(test.mcap_usd!)));
  }
  const log3 = Math.log10(3);
  return {
    med: median(errs),
    mean: errs.reduce((s, v) => s + v, 0) / errs.length,
    w3x: (errs.filter((e) => e <= log3).length / errs.length) * 100,
    rho: spearmanCorrelation(preds, actuals),
  };
}

function sampleStd(values: readonly number[]): number {
  if (values.length < 2) return 0;
  const mu = values.reduce((s, v) => s + v, 0) / values.length;
  const v = values.reduce((s, x) => s + (x - mu) * (x - mu), 0) / (values.length - 1);
  return Math.sqrt(Math.max(0, v));
}

// ---------------------------------------------------------------------------
// Deterministic Grouped-L2 Logistic Regression + Newton GBDT Cohort Model
// ---------------------------------------------------------------------------

interface CountPos {
  n: number;
  pos: number;
}

interface SuiteMeta {
  n: number;
  hasNullAge: boolean;
  maxKnownAgeY: number;
  sumTvl: number;
}

interface CohortGlobalMeta {
  /** Label-free root-slug counts over the whole snapshot (transductive; no labels used). */
  rootN: ReadonlyMap<string, number>;
  /** Label-free parent-suite maturity & TVL totals per 4+ char root slug (R2-1A). */
  suite: ReadonlyMap<string, SuiteMeta>;
  /** Dynamic 85th-percentile known protocol age (years) for OG lineage reference. */
  ogAgeY: number;
}

interface CohortStats {
  /** Training-fold row count (used for dynamic snapshot-adaptive thresholds). */
  trainCount: number;
  /** Label-free root-slug counts over the whole snapshot (transductive; no labels used). */
  rootN: ReadonlyMap<string, number>;
  /** Label-free suite lineage metadata over the whole snapshot. */
  suite: ReadonlyMap<string, SuiteMeta>;
  /** Dynamic 85th-percentile known age in years over the snapshot cohort. */
  ogAgeY: number;
  globalRate: number;
  meanLnTvl: number;
  catStats: Map<string, CountPos>;
  chainStats: Map<string, CountPos>;
  primStats: Map<string, CountPos>;
  rootStats: Map<string, CountPos>;
  catMedTvl: Map<string, number>;
  catMedChg: Map<string, number>;
  catMedAge: Map<string, number>;
  topCats: string[];
  topChains: string[];
}

interface CohortEvalConfig {
  coreLam: number;
  ohLam: number;
  minChainCount: number;
  verAny: boolean;
  useSibTok: boolean;
  useGbdt: boolean;
  useKrr?: boolean;
  logregWeight: number;
  gbdtWeight?: number;
  krrWeight?: number;
  /** Count suite siblings from every snapshot row (label-free) instead of the training fold only. */
  rootAll: boolean;
  /** Label-free suite lineage maturity & scale features. */
  useLineage?: boolean;
  /** Label-free domain entity & receipt-ticker lexicon flags. */
  useLexicon?: boolean;
  /** Label-free chain-ecosystem size, dynamic own-chain flag & early (<6m) regime. */
  useEcoAge?: boolean;
}

const REPEATED_CV_SEEDS = [101, 202, 303, 404, 505] as const;
const GBDT_BAG_SEEDS = [11, 22, 33] as const;
const CROSSFIT_FOLDS = 10;
const CROSSFIT_SEEDS = [31, 32, 33, 34, 35, 36, 37, 38, 39, 40] as const;
/** Global sibling-exposure gate weight w* selected once on mixed-exposure CV by OOF logloss (w=1 when >=1 train sibling, w=0 otherwise). */
const COHORT_GATE_SIB_WEIGHT = 1.0;

/** Label-free whole-snapshot suite counts, maturity/scale lineage, and 85th-pct OG age (zero labels used). */
function cohortGlobalMetaOf(items: readonly SnapshotProtocol[], asOf: string): CohortGlobalMeta {
  const rootN = new Map<string, number>();
  const suite = new Map<string, SuiteMeta>();
  const knownAgesY: number[] = [];
  for (const p of items) {
    const r = p.slug.split('-')[0] ?? '';
    const ag = ageInDays(asOf, p.listed_at);
    const cc = p.category ?? 'Uncategorized';
    if (ag !== null) knownAgesY.push(ag / 365.25);
    if (r.length >= 4) {
      rootN.set(r, (rootN.get(r) ?? 0) + 1);
      const si = suite.get(r) ?? { n: 0, hasNullAge: false, maxKnownAgeY: 0, sumTvl: 0 };
      si.n += 1;
      si.sumTvl += Math.max(1, p.tvl_usd);
      if (ag !== null) si.maxKnownAgeY = Math.max(si.maxKnownAgeY, ag / 365.25);
      else if (!INFRA_WRAPPER_CATS.has(cc) && cc !== 'Chain') si.hasNullAge = true;
      suite.set(r, si);
    }
  }
  const ogAgeY = knownAgesY.length > 0 ? quantile(knownAgesY, 0.85) : 3.5;
  return { rootN, suite, ogAgeY };
}

/** Deterministic FNV-1a seed mixer for repeated stratified & root-grouped CV. */
function hashSeed(str: string, seed: number): number {
  let h = (2166136261 ^ seed) >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/** Deterministic Mulberry32 PRNG (fixed seeds only — zero wall-clock or Math.random). */
function makeSeededRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic seeded K-fold stratified by (label, category). */
function makeSeededStratifiedFolds(items: readonly SnapshotProtocol[], seed: number, k = 4): number[] {
  const sorted = [...items].sort((a, b) => {
    const ya = recordsNoToken(a) ? 0 : 1;
    const yb = recordsNoToken(b) ? 0 : 1;
    if (ya !== yb) return ya - yb;
    const ca = a.category ?? 'Uncategorized';
    const cb = b.category ?? 'Uncategorized';
    if (ca !== cb) return cmpCodeUnit(ca, cb);
    return hashSeed(a.slug, seed) - hashSeed(b.slug, seed) || cmpCodeUnit(a.slug, b.slug);
  });
  const foldOf = new Map<string, number>();
  sorted.forEach((p, idx) => foldOf.set(p.slug, idx % k));
  return items.map((p) => foldOf.get(p.slug)!);
}

/** Deterministic root-grouped K-fold split (all siblings sharing a root slug stay in one fold). */
function makeRootGroupedFolds(items: readonly SnapshotProtocol[], seed: number, k = 4): number[] {
  const groups = new Map<string, SnapshotProtocol[]>();
  for (const p of items) {
    const r = p.slug.split('-')[0] ?? p.slug;
    const key = r.length >= 4 ? r : p.slug;
    const arr = groups.get(key);
    if (arr === undefined) groups.set(key, [p]);
    else arr.push(p);
  }
  const ordered = [...groups.entries()].sort(
    (a, b) => hashSeed(a[0], seed) - hashSeed(b[0], seed) || cmpCodeUnit(a[0], b[0]),
  );
  const foldOf = new Map<string, number>();
  const sizes = new Array<number>(k).fill(0);
  for (const [, members] of ordered) {
    let bestF = 0;
    for (let f = 1; f < k; f++) if (sizes[f]! < sizes[bestF]!) bestF = f;
    for (const p of members) foldOf.set(p.slug, bestF);
    sizes[bestF] = sizes[bestF]! + members.length;
  }
  return items.map((p) => foldOf.get(p.slug)!);
}

function computeCohortStats(
  items: readonly SnapshotProtocol[],
  ys: readonly number[],
  asOf: string,
  minChainCount: number,
  meta: CohortGlobalMeta,
): CohortStats {
  const n = items.length;
  const globalRate = ys.reduce((s, v) => s + v, 0) / Math.max(1, n);
  const catStats = new Map<string, CountPos>();
  const chainStats = new Map<string, CountPos>();
  const primStats = new Map<string, CountPos>();
  const rootStats = new Map<string, CountPos>();
  const catTvls = new Map<string, number[]>();
  const catChgs = new Map<string, number[]>();
  const catAges = new Map<string, number[]>();
  let sumLnTvl = 0;

  for (let i = 0; i < n; i++) {
    const p = items[i]!;
    const y = ys[i]!;
    const c = p.category ?? 'Uncategorized';
    const cs = catStats.get(c) ?? { n: 0, pos: 0 };
    cs.n += 1;
    cs.pos += y;
    catStats.set(c, cs);

    const pc = p.chains[0] ?? 'Unknown';
    const ps = primStats.get(pc) ?? { n: 0, pos: 0 };
    ps.n += 1;
    ps.pos += y;
    primStats.set(pc, ps);

    for (const ch of p.chains) {
      const chs = chainStats.get(ch) ?? { n: 0, pos: 0 };
      chs.n += 1;
      chs.pos += y;
      chainStats.set(ch, chs);
    }

    const r = p.slug.split('-')[0] ?? '';
    if (r.length >= 4) {
      const rs = rootStats.get(r) ?? { n: 0, pos: 0 };
      rs.n += 1;
      rs.pos += y;
      rootStats.set(r, rs);
    }

    const lnT = Math.log(Math.max(1, p.tvl_usd));
    sumLnTvl += lnT;
    const ct = catTvls.get(c);
    if (ct === undefined) catTvls.set(c, [lnT]);
    else ct.push(lnT);

    if (p.change_7d !== null) {
      const cc = catChgs.get(c);
      if (cc === undefined) catChgs.set(c, [p.change_7d]);
      else cc.push(p.change_7d);
    }
    const age = ageInDays(asOf, p.listed_at);
    if (age !== null) {
      const ca = catAges.get(c);
      if (ca === undefined) catAges.set(c, [age / 365.25]);
      else ca.push(age / 365.25);
    }
  }

  const catMedTvl = new Map<string, number>();
  const catMedChg = new Map<string, number>();
  const catMedAge = new Map<string, number>();
  for (const [c, a] of catTvls) catMedTvl.set(c, median(a));
  for (const [c, a] of catChgs) catMedChg.set(c, median(a));
  for (const [c, a] of catAges) catMedAge.set(c, median(a));

  const topCats = [...catStats.entries()].filter(([, v]) => v.n >= 4).map(([k]) => k).sort(cmpCodeUnit);
  const topChains = [...chainStats.entries()]
    .filter(([, v]) => v.n >= minChainCount)
    .map(([k]) => k)
    .sort(cmpCodeUnit);

  return {
    trainCount: n,
    rootN: meta.rootN,
    suite: meta.suite,
    ogAgeY: meta.ogAgeY,
    globalRate,
    meanLnTvl: sumLnTvl / Math.max(1, n),
    catStats,
    chainStats,
    primStats,
    rootStats,
    catMedTvl,
    catMedChg,
    catMedAge,
    topCats,
    topChains,
  };
}

/** Label-free dynamic own-chain flag, training-fold chain ecosystem size (max/min log count), and <6m early-cohort flag. */
function extractEcoAgeFeatures(p: SnapshotProtocol, asOf: string, stats: CohortStats): [number, number, number, number] {
  const ch0Full = p.chains[0] ?? '';
  const ownThresh = Math.max(4, Math.round(stats.trainCount * 0.017));
  const ch0Word = ch0Full.toLowerCase().split(/\s+/)[0] ?? '';
  const isOwn =
    p.category === 'Chain' ||
    (p.chains.length === 1 &&
      (stats.chainStats.get(ch0Full)?.n ?? 0) < ownThresh &&
      ch0Word.length >= 4 &&
      (p.slug.includes(ch0Word) || p.name.toLowerCase().includes(ch0Word)))
      ? 1
      : 0;
  let maxCnt = 1;
  let minCnt = Infinity;
  if (p.chains.length > 0) {
    for (const ch of p.chains) {
      const cnt = Math.max(1, stats.chainStats.get(ch)?.n ?? 1);
      if (cnt > maxCnt) maxCnt = cnt;
      if (cnt < minCnt) minCnt = cnt;
    }
  } else {
    minCnt = 1;
  }
  const maxEco = Math.log(maxCnt) - 4.0;
  const minEco = Math.log(minCnt) - 4.0;
  const ag = ageInDays(asOf, p.listed_at);
  const young6m = ag !== null && ag < 180 ? 1 : 0;
  return [isOwn, maxEco, minEco, young6m];
}

function ebLogitOffset(map: ReadonlyMap<string, CountPos>, key: string, globalRate: number, priorM: number): number {
  const s = map.get(key) ?? { n: 0, pos: 0 };
  const rate = (s.pos + priorM * globalRate) / (s.n + priorM);
  return logit(rate) - logit(globalRate);
}

function extractCohortLinFeatures(
  p: SnapshotProtocol,
  asOf: string,
  stats: CohortStats,
  excludeSelf: boolean,
  ySelf: number,
  cfg: CohortEvalConfig,
): { f: number[]; pen: number[] } {
  const f: number[] = [];
  const pen: number[] = [];
  const add = (val: number, lam: number): void => {
    f.push(val);
    pen.push(lam);
  };

  add(1, 0);
  const age = ageInDays(asOf, p.listed_at);
  const known = age !== null ? 1 : 0;
  const ageY = known ? age! / 365.25 : 0;
  const cat = p.category ?? 'Uncategorized';
  const isExcl = INFRA_WRAPPER_CATS.has(cat) ? 1 : 0;
  const isCanon = cat === 'Canonical Bridge' ? 1 : 0;
  const g = clamp(p.change_7d ?? 0, -40, 60);
  const r = p.slug.split('-')[0] ?? '';
  const rs = r.length >= 4 ? (stats.rootStats.get(r) ?? { n: 0, pos: 0 }) : { n: 0, pos: 0 };
  const cL = cfg.coreLam;
  const oL = cfg.ohLam;

  // Piecewise-linear age spline + unknown-listing interactions
  add(known ? ageY : 0, cL);
  add(known ? Math.max(0, ageY - 1.5) : 0, cL);
  add(known ? Math.max(0, ageY - 2.5) : 0, cL);
  add(known ? Math.max(0, ageY - 3.5) : 0, cL);
  add(1 - known, cL);
  add((1 - known) * isExcl, cL);
  add((1 - known) * isCanon, cL);

  // TVL & chain breadth
  add(Math.log(Math.max(1, p.tvl_usd)) - stats.meanLnTvl, cL);
  add(Math.log(Math.max(1, p.chains.length)), cL);

  // 7-day TVL momentum regime
  add(g / 20, cL);
  add(p.change_7d !== null && p.change_7d <= -5 ? 1 : 0, cL);
  add(p.change_7d !== null && p.change_7d > 1 ? 1 : 0, cL);

  // Structural hygiene indicators (zero hardcoded protocol names)
  add(isExcl, cL);
  const hasVer = cfg.verAny
    ? VERSION_ANY_RE.test(p.name) || VERSION_SUFFIX_RE.test(p.name)
    : VERSION_SUFFIX_RE.test(p.name);
  add(hasVer ? 1 : 0, cL);
  add(WRAPPED_STAKED_RE.test(p.name) ? 1 : 0, cL);
  add(EXCHANGE_PREFIX_RE.test(p.name) ? 1 : 0, cL);

  // Compact 2-feature training-fold sibling-suite token status (has-token flag + log ratio; strictly excludes self)
  if (cfg.useSibTok) {
    const otherN = r.length >= 4 ? (excludeSelf ? Math.max(0, rs.n - 1) : rs.n) : 0;
    const otherPos = r.length >= 4 ? (excludeSelf ? Math.max(0, rs.pos - ySelf) : rs.pos) : 0;
    const otherNeg = otherN - otherPos;
    add(otherPos > 0 ? 1 : 0, cL);
    add(Math.log(1 + otherPos) - Math.log(1 + otherNeg), cL);
  } else if (cfg.rootAll) {
    const nOth = r.length >= 4 ? Math.max(0, (stats.rootN.get(r) ?? 1) - 1) : 0;
    add(nOth >= 1 ? 1 : 0, cL);
    add(Math.log(1 + nOth), cL);
  } else {
    add(rs.n >= 2 ? 1 : 0, cL);
    add(Math.log(1 + rs.n), cL);
  }

  if (cfg.useLineage) {
    const si = r.length >= 4 ? stats.suite.get(r) : undefined;
    const suiteN = si ? si.n : 1;
    const ogAgeY = stats.ogAgeY;
    const ownEffAge = known ? ageY : ogAgeY;
    const effSuiteAgeY = si ? Math.max(ownEffAge, si.maxKnownAgeY, si.hasNullAge ? ogAgeY : 0) : ownEffAge;
    add(suiteN >= 2 ? Math.max(0, effSuiteAgeY - ownEffAge) : 0, cL);
    add(suiteN >= 2 && known === 1 && si!.hasNullAge ? 1 : 0, cL);
    add(suiteN >= 2 ? Math.log(si!.sumTvl) - Math.log(Math.max(1, p.tvl_usd)) : 0, cL);
  }
  if (cfg.useLexicon) {
    const nOth = r.length >= 4 ? Math.max(0, (stats.rootN.get(r) ?? 1) - 1) : 0;
    add(SERVICE_ENTITY_RE.test(p.name) ? 1 : 0, cL);
    add(WHITE_LABEL_BY_RE.test(p.name) ? 1 : 0, cL);
    add(ASSET_RECEIPT_RE.test(p.name) ? 1 : 0, cL);
    add(nOth === 0 && !p.slug.includes('-') && !/\s/.test(p.name.trim()) ? 1 : 0, cL);
  }

  for (const tc of stats.topCats) add(cat === tc ? 1 : 0, oL);
  for (const ch of stats.topChains) add(p.chains.includes(ch) ? 1 : 0, oL);
  if (cfg.useEcoAge) {
    for (const v of extractEcoAgeFeatures(p, asOf, stats)) add(v, cL);
  }
  return { f, pen };
}

function extractCohortTreeFeatures(
  p: SnapshotProtocol,
  asOf: string,
  stats: CohortStats,
  excludeSelf: boolean,
  ySelf: number,
  useSibTok: boolean,
  rootAll: boolean,
  useLineage = false,
  useLexicon = false,
  useEcoAge = false,
): number[] {
  const age = ageInDays(asOf, p.listed_at);
  const known = age !== null ? 1 : 0;
  const ageY = known ? age! / 365.25 : 6.0;
  const cat = p.category ?? 'Uncategorized';
  const isExcl = INFRA_WRAPPER_CATS.has(cat) ? 1 : 0;
  const isCanon = cat === 'Canonical Bridge' ? 1 : 0;
  const lnTvl = Math.log(Math.max(1, p.tvl_usd));
  const chgVal = p.change_7d ?? 0;
  const r = p.slug.split('-')[0] ?? '';
  const rs = r.length >= 4 ? (stats.rootStats.get(r) ?? { n: 0, pos: 0 }) : { n: 0, pos: 0 };
  const otherNlab = r.length >= 4 ? (excludeSelf ? Math.max(0, rs.n - 1) : rs.n) : 0;
  const otherN = rootAll ? (r.length >= 4 ? Math.max(0, (stats.rootN.get(r) ?? 1) - 1) : 0) : otherNlab;
  const otherPos = r.length >= 4 ? (excludeSelf ? Math.max(0, rs.pos - ySelf) : rs.pos) : 0;
  const otherNeg = otherNlab - otherPos;

  const catEb = ebLogitOffset(stats.catStats, cat, stats.globalRate, 6);
  const primEb = ebLogitOffset(stats.primStats, p.chains[0] ?? 'Unknown', stats.globalRate, 8);
  let sumCh = 0;
  let maxCh = -5;
  let minCh = 5;
  for (const ch of p.chains) {
    const v = ebLogitOffset(stats.chainStats, ch, stats.globalRate, 8);
    sumCh += v;
    if (v > maxCh) maxCh = v;
    if (v < minCh) minCh = v;
  }
  const meanCh = p.chains.length > 0 ? sumCh / p.chains.length : 0;

  const f = [
    ageY,
    known,
    known ? ageY - (stats.catMedAge.get(cat) ?? 1.8) : 3.0,
    lnTvl - stats.meanLnTvl,
    lnTvl - (stats.catMedTvl.get(cat) ?? stats.meanLnTvl),
    p.chains.length,
    chgVal,
    Math.abs(chgVal),
    chgVal - (stats.catMedChg.get(cat) ?? 0),
    isExcl,
    isCanon,
    VERSION_ANY_RE.test(p.name) || VERSION_SUFFIX_RE.test(p.name) ? 1 : 0,
    WRAPPED_STAKED_RE.test(p.name) ? 1 : 0,
    EXCHANGE_PREFIX_RE.test(p.name) ? 1 : 0,
    otherN,
    catEb,
    primEb,
    meanCh,
    maxCh,
    minCh,
  ];
  if (useLineage) {
    const si = r.length >= 4 ? stats.suite.get(r) : undefined;
    const suiteN = si ? si.n : 1;
    const ogAgeY = stats.ogAgeY;
    const ownEffAge = known ? age! / 365.25 : ogAgeY;
    const effSuiteAgeY = si ? Math.max(ownEffAge, si.maxKnownAgeY, si.hasNullAge ? ogAgeY : 0) : ownEffAge;
    f.push(
      suiteN >= 2 ? Math.max(0, effSuiteAgeY - ownEffAge) : 0,
      suiteN >= 2 && known === 1 && si!.hasNullAge ? 1 : 0,
      suiteN >= 2 ? Math.log(si!.sumTvl) - lnTvl : 0,
    );
  }
  if (useLexicon) {
    const nOth = r.length >= 4 ? Math.max(0, (stats.rootN.get(r) ?? 1) - 1) : 0;
    f.push(
      SERVICE_ENTITY_RE.test(p.name) ? 1 : 0,
      WHITE_LABEL_BY_RE.test(p.name) ? 1 : 0,
      ASSET_RECEIPT_RE.test(p.name) ? 1 : 0,
      nOth === 0 && !p.slug.includes('-') && !/\s/.test(p.name.trim()) ? 1 : 0,
    );
  }
  if (useSibTok) {
    f.push(otherPos > 0 ? 1 : 0, Math.log(1 + otherPos) - Math.log(1 + otherNeg));
  }
  if (useEcoAge) {
    f.push(...extractEcoAgeFeatures(p, asOf, stats));
  }
  return f;
}

/** Deterministic Newton-Raphson / IRLS solver for Grouped-L2 logistic regression (sparse CSR + flat SPD Cholesky). */
function fitL2LogReg(
  X: readonly number[][],
  y: readonly number[],
  lambdas: readonly number[],
  maxIter = 25,
  initW?: readonly number[],
): number[] {
  const n = X.length;
  const d = X[0]!.length;
  const w = new Float64Array(d);
  if (initW !== undefined) {
    const lim = Math.min(d, initW.length);
    for (let j = 0; j < lim; j++) w[j] = initW[j]!;
  }

  // Build CSR sparse row structure once (all zero entries skipped identically since 0 * x === 0).
  let totalNnz = 0;
  for (let i = 0; i < n; i++) {
    const xi = X[i]!;
    for (let j = 0; j < d; j++) if (xi[j] !== 0) totalNnz++;
  }
  const rowPtr = new Int32Array(n + 1);
  const nzCols = new Int32Array(totalNnz);
  const nzVals = new Float64Array(totalNnz);
  let pos = 0;
  for (let i = 0; i < n; i++) {
    rowPtr[i] = pos;
    const xi = X[i]!;
    for (let j = 0; j < d; j++) {
      const v = xi[j]!;
      if (v !== 0) {
        nzCols[pos] = j;
        nzVals[pos] = v;
        pos++;
      }
    }
  }
  rowPtr[n] = pos;

  const H = new Float64Array(d * d);
  const g = new Float64Array(d);
  const delta = new Float64Array(d);
  const invD = new Float64Array(d);

  for (let it = 0; it < maxIter; it++) {
    H.fill(0);
    g.fill(0);
    for (let i = 0; i < n; i++) {
      const p0 = rowPtr[i]!;
      const p1 = rowPtr[i + 1]!;
      let z = 0;
      for (let a = p0; a < p1; a++) z += w[nzCols[a]!]! * nzVals[a]!;
      const pr = sigmoid(z);
      const r = y[i]! - pr;
      const wt = Math.max(1e-6, pr * (1 - pr));
      for (let a = p0; a < p1; a++) {
        const j = nzCols[a]!;
        const xj = nzVals[a]!;
        g[j] = g[j]! + xj * r;
        const wxi = wt * xj;
        const jOff = j * d;
        // Accumulate lower triangle (k <= j) directly for in-place Cholesky.
        for (let b = p0; b <= a; b++) {
          const col = nzCols[b]!;
          H[jOff + col] = H[jOff + col]! + wxi * nzVals[b]!;
        }
      }
    }
    for (let j = 0; j < d; j++) {
      const lam = j === 0 ? 1e-6 : lambdas[j]!;
      H[j * d + j] = H[j * d + j]! + lam;
      if (j > 0) g[j] = g[j]! - lam * w[j]!;
    }

    // Solve strictly SPD system H * delta = g in-place via Cholesky (4-way j-unrolled).
    for (let i = 0; i < d; i++) {
      const iOff = i * d;
      let j = 0;
      const jLim = i - 3;
      for (; j < jLim; j += 4) {
        let s0 = H[iOff + j]!;
        let s1 = H[iOff + j + 1]!;
        let s2 = H[iOff + j + 2]!;
        let s3 = H[iOff + j + 3]!;
        const j0 = j * d;
        const j1 = j0 + d;
        const j2 = j1 + d;
        const j3 = j2 + d;
        for (let k = 0; k < j; k++) {
          const lik = H[iOff + k]!;
          s0 -= lik * H[j0 + k]!;
          s1 -= lik * H[j1 + k]!;
          s2 -= lik * H[j2 + k]!;
          s3 -= lik * H[j3 + k]!;
        }
        const l0 = s0 * invD[j]!;
        H[iOff + j] = l0;
        const l1 = (s1 - l0 * H[j1 + j]!) * invD[j + 1]!;
        H[iOff + j + 1] = l1;
        const l2 = (s2 - l0 * H[j2 + j]! - l1 * H[j2 + j + 1]!) * invD[j + 2]!;
        H[iOff + j + 2] = l2;
        const l3 = (s3 - l0 * H[j3 + j]! - l1 * H[j3 + j + 1]! - l2 * H[j3 + j + 2]!) * invD[j + 3]!;
        H[iOff + j + 3] = l3;
      }
      for (; j < i; j++) {
        const jOff = j * d;
        let sum = H[iOff + j]!;
        for (let k = 0; k < j; k++) sum -= H[iOff + k]! * H[jOff + k]!;
        H[iOff + j] = sum * invD[j]!;
      }
      let diag = H[iOff + i]!;
      for (let k = 0; k < i; k++) {
        const v = H[iOff + k]!;
        diag -= v * v;
      }
      const dv = Math.sqrt(Math.max(1e-12, diag));
      H[iOff + i] = dv;
      invD[i] = 1 / dv;
    }
    for (let i = 0; i < d; i++) {
      const iOff = i * d;
      let sum = g[i]!;
      for (let k = 0; k < i; k++) sum -= H[iOff + k]! * delta[k]!;
      delta[i] = sum * invD[i]!;
    }
    for (let i = d - 1; i >= 0; i--) {
      let sum = delta[i]!;
      for (let k = i + 1; k < d; k++) sum -= H[k * d + i]! * delta[k]!;
      delta[i] = sum * invD[i]!;
    }

    let maxStep = 0;
    for (let j = 0; j < d; j++) {
      w[j] = w[j]! + delta[j]!;
      const ad = Math.abs(delta[j]!);
      if (ad > maxStep) maxStep = ad;
    }
    if (maxStep < 1e-6) break;
  }

  return Array.from(w);
}

interface BinnedGbdtData {
  n: number;
  d: number;
  cuts: number[][];
  colBins: Uint8Array[];
}

function computeFeatureCutAndBins(valsCol: Float64Array, maxBins = 24): { ts: number[]; bins: Uint8Array } {
  const n = valsCol.length;
  const sorted = new Float64Array(valsCol);
  sorted.sort();
  const uniq: number[] = [];
  for (let i = 0; i < n; i++) {
    if (i === 0 || sorted[i]! > sorted[i - 1]! + 1e-12) uniq.push(sorted[i]!);
  }
  const bins = new Uint8Array(n);
  if (uniq.length <= 1) return { ts: [], bins };
  const ts: number[] = [];
  if (uniq.length - 1 <= maxBins) {
    for (let i = 0; i < uniq.length - 1; i++) ts.push(0.5 * (uniq[i]! + uniq[i + 1]!));
  } else {
    for (let b = 1; b <= maxBins; b++) {
      const idx = Math.floor((b * uniq.length) / (maxBins + 1));
      const t = 0.5 * (uniq[idx - 1]! + uniq[idx]!);
      if (ts.length === 0 || t > ts[ts.length - 1]! + 1e-12) ts.push(t);
    }
  }
  const m = ts.length;
  for (let i = 0; i < n; i++) {
    const v = valsCol[i]!;
    let lo = 0;
    let hi = m;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (v <= ts[mid]!) hi = mid;
      else lo = mid + 1;
    }
    bins[i] = lo;
  }
  return { ts, bins };
}

function prepareGbdtData(X: readonly number[][], maxBins = 24): BinnedGbdtData {
  const n = X.length;
  const d = X[0]!.length;
  const cuts: number[][] = new Array(d);
  const colBins: Uint8Array[] = new Array(d);
  const col = new Float64Array(n);
  for (let f = 0; f < d; f++) {
    for (let i = 0; i < n; i++) col[i] = X[i]![f]!;
    const { ts, bins } = computeFeatureCutAndBins(col, maxBins);
    cuts[f] = ts;
    colBins[f] = bins;
  }
  return { n, d, cuts, colBins };
}

interface InternalGbdtNode extends GbdtNode {
  bin?: number;
  left?: InternalGbdtNode;
  right?: InternalGbdtNode;
}

const GBDT_BIN_G = new Float64Array(32);
const GBDT_BIN_H = new Float64Array(32);

function findBestSplitExact(
  cuts: readonly number[][],
  colBins: readonly Uint8Array[],
  indices: Int32Array,
  nIdx: number,
  gLoc: Float64Array,
  hLoc: Float64Array,
  G: number,
  H: number,
  regLambda: number,
  minChildH: number,
  gamma: number,
  featMask: Uint8Array,
): { bestFeat: number; bestBin: number; bestThresh: number } {
  const d = cuts.length;
  const parentScore = (G * G) / (H + regLambda);
  let bestGain = 0;
  let bestFeat = -1;
  let bestBin = 0;
  let bestThresh = 0;

  for (let f = 0; f < d; f++) {
    if (featMask[f] === 0) continue;
    const ts = cuts[f]!;
    const m = ts.length;
    if (m === 0) continue;
    const cb = colBins[f]!;
    if (m === 1) {
      let g0 = 0;
      let h0 = 0;
      for (let i = 0; i < nIdx; i++) {
        if (cb[indices[i]!]! === 0) {
          g0 += gLoc[i]!;
          h0 += hLoc[i]!;
        }
      }
      const GR = G - g0;
      const HR = H - h0;
      if (h0 >= minChildH && HR >= minChildH) {
        const gain = 0.5 * ((g0 * g0) / (h0 + regLambda) + (GR * GR) / (HR + regLambda) - parentScore) - gamma;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestBin = 0;
          bestThresh = ts[0]!;
        }
      }
      continue;
    }
    for (let b = 0; b <= m; b++) {
      GBDT_BIN_G[b] = 0;
      GBDT_BIN_H[b] = 0;
    }
    for (let i = 0; i < nIdx; i++) {
      const b = cb[indices[i]!]!;
      GBDT_BIN_G[b] = GBDT_BIN_G[b]! + gLoc[i]!;
      GBDT_BIN_H[b] = GBDT_BIN_H[b]! + hLoc[i]!;
    }
    let GL = 0;
    let HL = 0;
    for (let b = 0; b < m; b++) {
      GL += GBDT_BIN_G[b]!;
      HL += GBDT_BIN_H[b]!;
      const GR = G - GL;
      const HR = H - HL;
      if (HL < minChildH || HR < minChildH) continue;
      const gain = 0.5 * ((GL * GL) / (HL + regLambda) + (GR * GR) / (HR + regLambda) - parentScore) - gamma;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = f;
        bestBin = b;
        bestThresh = ts[b]!;
      }
    }
  }
  return { bestFeat, bestBin, bestThresh };
}

function makeDepth1LeafSplit(
  colBins: readonly Uint8Array[],
  gLoc: Float64Array,
  hLoc: Float64Array,
  indices: Int32Array,
  nIdx: number,
  bestFeat: number,
  bestBin: number,
  bestThresh: number,
  regLambda: number,
): InternalGbdtNode {
  const bestCb = colBins[bestFeat]!;
  let GL = 0;
  let HL = 0;
  let GR = 0;
  let HR = 0;
  for (let i = 0; i < nIdx; i++) {
    if (bestCb[indices[i]!]! <= bestBin) {
      GL += gLoc[i]!;
      HL += hLoc[i]!;
    } else {
      GR += gLoc[i]!;
      HR += hLoc[i]!;
    }
  }
  return {
    leaf: false,
    feat: bestFeat,
    bin: bestBin,
    thresh: bestThresh,
    left: { leaf: true, val: -GL / (HL + regLambda) },
    right: { leaf: true, val: -GR / (HR + regLambda) },
  };
}

/**
 * Build a depth-2 Newton GBDT tree using pre-binned columns, packed local gradient/hessian buffers,
 * and a dedicated m=1 binary-feature fast path (bit-for-bit identical summation order to buildNewtonTree).
 */
function buildDepth2NewtonTreeBinned(
  cuts: readonly number[][],
  colBins: readonly Uint8Array[],
  g: Float64Array,
  h: Float64Array,
  indices: Int32Array,
  nIdx: number,
  regLambda: number,
  minChildH: number,
  gamma: number,
  featMask: Uint8Array,
  leftBuf: Int32Array,
  rightBuf: Int32Array,
  gLoc: Float64Array,
  hLoc: Float64Array,
  gLocL: Float64Array,
  hLocL: Float64Array,
  gLocR: Float64Array,
  hLocR: Float64Array,
): InternalGbdtNode {
  let G = 0;
  let H = 0;
  for (let i = 0; i < nIdx; i++) {
    const idx = indices[i]!;
    const gi = g[idx]!;
    const hi = h[idx]!;
    gLoc[i] = gi;
    hLoc[i] = hi;
    G += gi;
    H += hi;
  }
  const rootLeafVal = -G / (H + regLambda);
  if (nIdx < 8 || H < 2 * minChildH) return { leaf: true, val: rootLeafVal };

  const rootSplit = findBestSplitExact(cuts, colBins, indices, nIdx, gLoc, hLoc, G, H, regLambda, minChildH, gamma, featMask);
  if (rootSplit.bestFeat === -1) return { leaf: true, val: rootLeafVal };

  const bestCb = colBins[rootSplit.bestFeat]!;
  let nL = 0;
  let nR = 0;
  let GL = 0;
  let HL = 0;
  let GR = 0;
  let HR = 0;
  for (let i = 0; i < nIdx; i++) {
    const idx = indices[i]!;
    const gi = gLoc[i]!;
    const hi = hLoc[i]!;
    if (bestCb[idx]! <= rootSplit.bestBin) {
      leftBuf[nL] = idx;
      gLocL[nL] = gi;
      hLocL[nL] = hi;
      nL++;
      GL += gi;
      HL += hi;
    } else {
      rightBuf[nR] = idx;
      gLocR[nR] = gi;
      hLocR[nR] = hi;
      nR++;
      GR += gi;
      HR += hi;
    }
  }

  let leftNode: InternalGbdtNode;
  if (nL < 8 || HL < 2 * minChildH) {
    leftNode = { leaf: true, val: -GL / (HL + regLambda) };
  } else {
    const ls = findBestSplitExact(cuts, colBins, leftBuf, nL, gLocL, hLocL, GL, HL, regLambda, minChildH, gamma, featMask);
    leftNode =
      ls.bestFeat === -1
        ? { leaf: true, val: -GL / (HL + regLambda) }
        : makeDepth1LeafSplit(colBins, gLocL, hLocL, leftBuf, nL, ls.bestFeat, ls.bestBin, ls.bestThresh, regLambda);
  }

  let rightNode: InternalGbdtNode;
  if (nR < 8 || HR < 2 * minChildH) {
    rightNode = { leaf: true, val: -GR / (HR + regLambda) };
  } else {
    const rs = findBestSplitExact(cuts, colBins, rightBuf, nR, gLocR, hLocR, GR, HR, regLambda, minChildH, gamma, featMask);
    rightNode =
      rs.bestFeat === -1
        ? { leaf: true, val: -GR / (HR + regLambda) }
        : makeDepth1LeafSplit(colBins, gLocR, hLocR, rightBuf, nR, rs.bestFeat, rs.bestBin, rs.bestThresh, regLambda);
  }

  return {
    leaf: false,
    feat: rootSplit.bestFeat,
    bin: rootSplit.bestBin,
    thresh: rootSplit.bestThresh,
    left: leftNode,
    right: rightNode,
  };
}

function predictNewtonTree(node: GbdtNode, x: readonly number[]): number {
  let cur = node;
  while (!cur.leaf) {
    cur = x[cur.feat!]! <= cur.thresh! ? cur.left! : cur.right!;
  }
  return cur.val!;
}

/** Fast depth<=2 score update using pre-binned columns (exact equivalence to predictNewtonTree). */
function updateScoresFromBinnedTree(
  F: Float64Array,
  n: number,
  lr: number,
  tree: InternalGbdtNode,
  colBins: readonly Uint8Array[],
): void {
  if (tree.leaf) {
    const d = lr * tree.val!;
    for (let i = 0; i < n; i++) F[i] = F[i]! + d;
    return;
  }
  const cb0 = colBins[tree.feat!]!;
  const b0 = tree.bin!;
  const L = tree.left!;
  const R = tree.right!;
  if (L.leaf && R.leaf) {
    const vL = lr * L.val!;
    const vR = lr * R.val!;
    for (let i = 0; i < n; i++) F[i] = F[i]! + (cb0[i]! <= b0 ? vL : vR);
  } else if (!L.leaf && !R.leaf) {
    const cbL = colBins[L.feat!]!;
    const bL = L.bin!;
    const vLL = lr * L.left!.val!;
    const vLR = lr * L.right!.val!;
    const cbR = colBins[R.feat!]!;
    const bR = R.bin!;
    const vRL = lr * R.left!.val!;
    const vRR = lr * R.right!.val!;
    for (let i = 0; i < n; i++) {
      if (cb0[i]! <= b0) F[i] = F[i]! + (cbL[i]! <= bL ? vLL : vLR);
      else F[i] = F[i]! + (cbR[i]! <= bR ? vRL : vRR);
    }
  } else if (!L.leaf) {
    const cbL = colBins[L.feat!]!;
    const bL = L.bin!;
    const vLL = lr * L.left!.val!;
    const vLR = lr * L.right!.val!;
    const vR = lr * R.val!;
    for (let i = 0; i < n; i++) {
      if (cb0[i]! <= b0) F[i] = F[i]! + (cbL[i]! <= bL ? vLL : vLR);
      else F[i] = F[i]! + vR;
    }
  } else {
    const vL = lr * L.val!;
    const cbR = colBins[R.feat!]!;
    const bR = R.bin!;
    const vRL = lr * R.left!.val!;
    const vRR = lr * R.right!.val!;
    for (let i = 0; i < n; i++) {
      if (cb0[i]! <= b0) F[i] = F[i]! + vL;
      else F[i] = F[i]! + (cbR[i]! <= bR ? vRL : vRR);
    }
  }
}

/** Deterministic second-order Newton GBDT (depth-2, pre-binned, fixed-seed). */
function fitNewtonGbdtFromBinned(data: BinnedGbdtData, y: readonly number[], seed: number): GbdtModel {
  const nTrees = 70;
  const lr = 0.05;
  const regLambda = 12;
  const minChildH = 4;
  const gamma = 0.1;
  const subsample = 0.8;
  const colSample = 0.7;

  const { n, d, cuts, colBins } = data;
  let posSum = 0;
  for (let i = 0; i < n; i++) posSum += y[i]!;
  const baseScore = logit(posSum / Math.max(1, n));
  const F = new Float64Array(n).fill(baseScore);
  const g = new Float64Array(n);
  const h = new Float64Array(n);
  const indices = new Int32Array(n);
  const leftBuf = new Int32Array(n);
  const rightBuf = new Int32Array(n);
  const gLoc = new Float64Array(n);
  const hLoc = new Float64Array(n);
  const gLocL = new Float64Array(n);
  const hLocL = new Float64Array(n);
  const gLocR = new Float64Array(n);
  const hLocR = new Float64Array(n);
  const featMask = new Uint8Array(d);
  const rng = makeSeededRng(seed);
  const trees: GbdtNode[] = new Array(nTrees);

  for (let t = 0; t < nTrees; t++) {
    for (let i = 0; i < n; i++) {
      const pr = sigmoid(F[i]!);
      g[i] = pr - y[i]!;
      h[i] = Math.max(1e-4, pr * (1 - pr));
    }
    let nIdx = 0;
    for (let i = 0; i < n; i++) if (rng() < subsample) indices[nIdx++] = i;
    for (let f = 0; f < d; f++) featMask[f] = rng() < colSample ? 1 : 0;
    const tree = buildDepth2NewtonTreeBinned(
      cuts,
      colBins,
      g,
      h,
      indices,
      nIdx,
      regLambda,
      minChildH,
      gamma,
      featMask,
      leftBuf,
      rightBuf,
      gLoc,
      hLoc,
      gLocL,
      hLocL,
      gLocR,
      hLocR,
    );
    trees[t] = tree;
    updateScoresFromBinnedTree(F, n, lr, tree, colBins);
  }
  return { base_score: baseScore, lr, trees };
}

function predictNewtonGbdt(model: GbdtModel, x: readonly number[]): number {
  let z = model.base_score;
  for (let t = 0; t < model.trees.length; t++) z += model.lr * predictNewtonTree(model.trees[t]!, x);
  return z;
}

interface InnerOofCache {
  innerFolds: number[];
  innerStats: CohortStats[];
}

function buildInnerOofCache(
  trItems: readonly SnapshotProtocol[],
  trY: readonly number[],
  asOf: string,
  minChainCount: number,
  meta: CohortGlobalMeta,
  innerSeed: number,
): InnerOofCache {
  const innerFolds = makeSeededStratifiedFolds(trItems, innerSeed, 5);
  const innerStats: CohortStats[] = [];
  for (let k = 0; k < 5; k++) {
    const subItems: SnapshotProtocol[] = [];
    const subY: number[] = [];
    for (let i = 0; i < trItems.length; i++) {
      if (innerFolds[i] !== k) {
        subItems.push(trItems[i]!);
        subY.push(trY[i]!);
      }
    }
    innerStats.push(computeCohortStats(subItems, subY, asOf, minChainCount, meta));
  }
  return { innerFolds, innerStats };
}

// Reusable scratch buffers for KRR kernel matrices and Cholesky inverses (zero GC churn across folds).
let KRR_BUF_1 = new Float64Array(0);
let KRR_BUF_2 = new Float64Array(0);
let KRR_INVD_1 = new Float64Array(0);
let KRR_INVD_2 = new Float64Array(0);

function ensureKrrBuffers(n: number): void {
  const need = n * n;
  if (KRR_BUF_1.length < need) {
    KRR_BUF_1 = new Float64Array(need);
    KRR_BUF_2 = new Float64Array(need);
  }
  if (KRR_INVD_1.length < n) {
    KRR_INVD_1 = new Float64Array(n);
    KRR_INVD_2 = new Float64Array(n);
  }
}

/**
 * In-place lower-triangular Cholesky factorization of SPD matrix A (stride n), starting at row `startRow`
 * (allowing prefix rows 0..startRow-1 to be shared verbatim across core/full kernel matrices).
 * Uses 4-way j-unrolling + 2-way k-unrolling for pipeline utilization.
 */
function cholFactorInPlace(A: Float64Array, n: number, startRow: number, invD: Float64Array): void {
  for (let i = startRow; i < n; i++) {
    const iOff = i * n;
    let j = 0;
    const jLim = i - 3;
    for (; j < jLim; j += 4) {
      let s0 = A[iOff + j]!;
      let s1 = A[iOff + j + 1]!;
      let s2 = A[iOff + j + 2]!;
      let s3 = A[iOff + j + 3]!;
      const j0 = j * n;
      const j1 = j0 + n;
      const j2 = j1 + n;
      const j3 = j2 + n;
      let k = 0;
      const kLim = j - 1;
      for (; k < kLim; k += 2) {
        const lik0 = A[iOff + k]!;
        const lik1 = A[iOff + k + 1]!;
        s0 -= lik0 * A[j0 + k]! + lik1 * A[j0 + k + 1]!;
        s1 -= lik0 * A[j1 + k]! + lik1 * A[j1 + k + 1]!;
        s2 -= lik0 * A[j2 + k]! + lik1 * A[j2 + k + 1]!;
        s3 -= lik0 * A[j3 + k]! + lik1 * A[j3 + k + 1]!;
      }
      if (k < j) {
        const lik = A[iOff + k]!;
        s0 -= lik * A[j0 + k]!;
        s1 -= lik * A[j1 + k]!;
        s2 -= lik * A[j2 + k]!;
        s3 -= lik * A[j3 + k]!;
      }
      const l0 = s0 * invD[j]!;
      A[iOff + j] = l0;
      const l1 = (s1 - l0 * A[j1 + j]!) * invD[j + 1]!;
      A[iOff + j + 1] = l1;
      const l2 = (s2 - l0 * A[j2 + j]! - l1 * A[j2 + j + 1]!) * invD[j + 2]!;
      A[iOff + j + 2] = l2;
      const l3 = (s3 - l0 * A[j3 + j]! - l1 * A[j3 + j + 1]! - l2 * A[j3 + j + 2]!) * invD[j + 3]!;
      A[iOff + j + 3] = l3;
    }
    for (; j < i; j++) {
      const jOff = j * n;
      let sum = A[iOff + j]!;
      for (let k = 0; k < j; k++) sum -= A[iOff + k]! * A[jOff + k]!;
      A[iOff + j] = sum * invD[j]!;
    }
    let diag = A[iOff + i]!;
    for (let k = 0; k < i; k++) {
      const v = A[iOff + k]!;
      diag -= v * v;
    }
    const dv = Math.sqrt(Math.max(1e-12, diag));
    A[iOff + i] = dv;
    invD[i] = 1 / dv;
  }
}

/** Solve L L^T x = b given lower-triangular factor L (in-place in A) and invD = 1/diag(L). */
function cholSolveFromFactor(L: Float64Array, invD: Float64Array, n: number, b: Float64Array): Float64Array {
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    let sum = b[i]!;
    for (let k = 0; k < i; k++) sum -= L[iOff + k]! * y[k]!;
    y[i] = sum * invD[i]!;
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i]!;
    for (let k = i + 1; k < n; k++) sum -= L[k * n + i]! * x[k]!;
    x[i] = sum * invD[i]!;
  }
  return x;
}

function computeKrrScales(
  trLin: readonly { f: number[]; pen: number[] }[],
  coreLam: number,
  ohScale: number,
): Float64Array {
  const n = trLin.length;
  const pens = trLin[0]!.pen;
  const d = pens.length - 1;
  const scale = new Float64Array(d);
  for (let j = 0; j < d; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += trLin[i]!.f[j + 1]!;
    const mu = s / Math.max(1, n);
    let v = 0;
    for (let i = 0; i < n; i++) {
      const dx = trLin[i]!.f[j + 1]! - mu;
      v += dx * dx;
    }
    const sig = Math.sqrt(v / Math.max(1, n)) || 1;
    const mult = pens[j + 1]! > coreLam ? ohScale : 1.0;
    scale[j] = mult / sig;
  }
  return scale;
}

/** Deterministic Exact Cholesky RBF Kernel Ridge classifier on standardized linear features (gamma=0.8/d, lam=1.2). */
function fitRbfKrr(
  trLin: readonly { f: number[]; pen: number[] }[],
  trY: readonly number[],
  coreLam: number,
  gammaScale = 0.8,
  lam = 1.2,
  ohScale = 0.5,
): RbfKrrModel {
  const n = trLin.length;
  const d = trLin[0]!.pen.length - 1;
  // Since mu cancels identically in ||(x_i - mu)*scale - (x_j - mu)*scale||^2, use uncentered u_i = x_i * scale
  // so zero one-hot entries stay exact zero for sparse dot products.
  const scale = computeKrrScales(trLin, coreLam, ohScale);
  const Utr = new Float64Array(n * d);
  const norms = new Float64Array(n);
  let totalNnz = 0;
  for (let i = 0; i < n; i++) {
    const row = trLin[i]!.f;
    const iOff = i * d;
    let ns = 0;
    for (let j = 0; j < d; j++) {
      const fv = row[j + 1]!;
      if (fv !== 0) {
        const u = fv * scale[j]!;
        Utr[iOff + j] = u;
        ns += u * u;
        totalNnz++;
      }
    }
    norms[i] = ns;
  }
  const rowPtr = new Int32Array(n + 1);
  const nzCols = new Int32Array(totalNnz);
  const nzVals = new Float64Array(totalNnz);
  let pos = 0;
  for (let i = 0; i < n; i++) {
    rowPtr[i] = pos;
    const iOff = i * d;
    for (let j = 0; j < d; j++) {
      const u = Utr[iOff + j]!;
      if (u !== 0) {
        nzCols[pos] = j;
        nzVals[pos] = u;
        pos++;
      }
    }
  }
  rowPtr[n] = pos;

  const gamma = gammaScale / Math.max(1, d);
  ensureKrrBuffers(n);
  const K = KRR_BUF_1;
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    K[iOff + i] = 1 + lam;
    const ni = norms[i]!;
    const p0 = rowPtr[i]!;
    const p1 = rowPtr[i + 1]!;
    for (let j = 0; j < i; j++) {
      const jOff = j * d;
      let dot = 0;
      for (let a = p0; a < p1; a++) dot += nzVals[a]! * Utr[jOff + nzCols[a]!]!;
      const sq = Math.max(0, ni + norms[j]! - 2 * dot);
      K[iOff + j] = Math.exp(-gamma * sq);
    }
  }
  const yMean = trY.reduce((s, v) => s + v, 0) / Math.max(1, n);
  const yCent = new Float64Array(n);
  for (let i = 0; i < n; i++) yCent[i] = trY[i]! - yMean;
  cholFactorInPlace(K, n, 0, KRR_INVD_1);
  const alpha = cholSolveFromFactor(K, KRR_INVD_1, n, yCent);
  return { scale, Utr, norms, n, d, alpha, yMean, gamma };
}

/**
 * Jointly fit Core and Full RBF-KRR models when trLinCore and trLinFull differ only in sibling features
 * f[17], f[18] (0-based j=16, 17). Reordering zero-sibling rows first (~67% of n) makes the top-left m x m
 * block of K_core and K_full bit-for-bit identical, sharing both sparse kernel dots and the m x m Cholesky prefix.
 */
function fitRbfKrrPair(
  trLinCore: readonly { f: number[]; pen: number[] }[],
  trLinFull: readonly { f: number[]; pen: number[] }[],
  trY: readonly number[],
  coreLam: number,
  gammaScale = 0.8,
  lam = 1.2,
  ohScale = 0.5,
): { core: RbfKrrModel; full: RbfKrrModel } {
  const n = trLinCore.length;
  const d = trLinCore[0]!.pen.length - 1;
  const scaleCore = computeKrrScales(trLinCore, coreLam, ohScale);
  const scaleFull = new Float64Array(scaleCore);
  // Only j=16 (f[17]) and j=17 (f[18]) differ between core and full.
  for (const j of [16, 17]) {
    let s = 0;
    for (let i = 0; i < n; i++) s += trLinFull[i]!.f[j + 1]!;
    const mu = s / Math.max(1, n);
    let v = 0;
    for (let i = 0; i < n; i++) {
      const dx = trLinFull[i]!.f[j + 1]! - mu;
      v += dx * dx;
    }
    const sig = Math.sqrt(v / Math.max(1, n)) || 1;
    const mult = trLinFull[0]!.pen[j + 1]! > coreLam ? ohScale : 1.0;
    scaleFull[j] = mult / sig;
  }

  // Partition rows: zero-sibling rows first (0..m-1), sibling rows last (m..n-1).
  const perm = new Int32Array(n);
  let m = 0;
  for (let i = 0; i < n; i++) {
    const fc = trLinCore[i]!.f;
    const ff = trLinFull[i]!.f;
    if (fc[17] === 0 && fc[18] === 0 && ff[17] === 0 && ff[18] === 0) perm[m++] = i;
  }
  let tail = m;
  for (let i = 0; i < n; i++) {
    const fc = trLinCore[i]!.f;
    const ff = trLinFull[i]!.f;
    if (!(fc[17] === 0 && fc[18] === 0 && ff[17] === 0 && ff[18] === 0)) perm[tail++] = i;
  }

  const UtrCore = new Float64Array(n * d);
  const UtrFull = new Float64Array(n * d);
  const normsShared = new Float64Array(n);
  const normsCore = new Float64Array(n);
  const normsFull = new Float64Array(n);
  const c16 = new Float64Array(n);
  const c17 = new Float64Array(n);
  const f16 = new Float64Array(n);
  const f17 = new Float64Array(n);

  let sharedNnz = 0;
  for (let i = 0; i < n; i++) {
    const orig = perm[i]!;
    const rc = trLinCore[orig]!.f;
    const rf = trLinFull[orig]!.f;
    const iOff = i * d;
    let ns = 0;
    for (let j = 0; j < d; j++) {
      if (j === 16 || j === 17) continue;
      const fv = rc[j + 1]!;
      if (fv !== 0) {
        const u = fv * scaleCore[j]!;
        UtrCore[iOff + j] = u;
        UtrFull[iOff + j] = u;
        ns += u * u;
        sharedNnz++;
      }
    }
    const vc16 = rc[17]! * scaleCore[16]!;
    const vc17 = rc[18]! * scaleCore[17]!;
    const vf16 = rf[17]! * scaleFull[16]!;
    const vf17 = rf[18]! * scaleFull[17]!;
    UtrCore[iOff + 16] = vc16;
    UtrCore[iOff + 17] = vc17;
    UtrFull[iOff + 16] = vf16;
    UtrFull[iOff + 17] = vf17;
    c16[i] = vc16;
    c17[i] = vc17;
    f16[i] = vf16;
    f17[i] = vf17;
    normsShared[i] = ns;
    normsCore[i] = ns + vc16 * vc16 + vc17 * vc17;
    normsFull[i] = ns + vf16 * vf16 + vf17 * vf17;
  }

  const rowPtr = new Int32Array(n + 1);
  const nzCols = new Int32Array(sharedNnz);
  const nzVals = new Float64Array(sharedNnz);
  let pos = 0;
  for (let i = 0; i < n; i++) {
    rowPtr[i] = pos;
    const iOff = i * d;
    for (let j = 0; j < d; j++) {
      if (j === 16 || j === 17) continue;
      const u = UtrCore[iOff + j]!;
      if (u !== 0) {
        nzCols[pos] = j;
        nzVals[pos] = u;
        pos++;
      }
    }
  }
  rowPtr[n] = pos;

  const gamma = gammaScale / Math.max(1, d);
  ensureKrrBuffers(n);
  const KCore = KRR_BUF_1;
  const KFull = KRR_BUF_2;
  for (let i = 0; i < n; i++) {
    const iOff = i * n;
    KCore[iOff + i] = 1 + lam;
    KFull[iOff + i] = 1 + lam;
    const p0 = rowPtr[i]!;
    const p1 = rowPtr[i + 1]!;
    if (i < m) {
      const ni = normsShared[i]!;
      for (let j = 0; j < i; j++) {
        const jOff = j * d;
        let dot = 0;
        for (let a = p0; a < p1; a++) dot += nzVals[a]! * UtrCore[jOff + nzCols[a]!]!;
        KCore[iOff + j] = Math.exp(-gamma * Math.max(0, ni + normsShared[j]! - 2 * dot));
      }
    } else {
      const nic = normsCore[i]!;
      const nif = normsFull[i]!;
      const ci16 = c16[i]!;
      const ci17 = c17[i]!;
      const fi16 = f16[i]!;
      const fi17 = f17[i]!;
      // For j < m (zero-sibling rows), dotC == dotF == dotS and normsCore[j] == normsFull[j] == normsShared[j],
      // so KFull[i, j] = KCore[i, j] * exp(-gamma * (nif - nic)) without a second Math.exp call.
      const ratioJm = Math.exp(-gamma * (nif - nic));
      for (let j = 0; j < m; j++) {
        const jOff = j * d;
        let dotS = 0;
        for (let a = p0; a < p1; a++) dotS += nzVals[a]! * UtrCore[jOff + nzCols[a]!]!;
        const kc = Math.exp(-gamma * Math.max(0, nic + normsShared[j]! - 2 * dotS));
        KCore[iOff + j] = kc;
        KFull[iOff + j] = kc * ratioJm;
      }
      for (let j = m; j < i; j++) {
        const jOff = j * d;
        let dotS = 0;
        for (let a = p0; a < p1; a++) dotS += nzVals[a]! * UtrCore[jOff + nzCols[a]!]!;
        const dotC = dotS + ci16 * c16[j]! + ci17 * c17[j]!;
        const dotF = dotS + fi16 * f16[j]! + fi17 * f17[j]!;
        KCore[iOff + j] = Math.exp(-gamma * Math.max(0, nic + normsCore[j]! - 2 * dotC));
        KFull[iOff + j] = Math.exp(-gamma * Math.max(0, nif + normsFull[j]! - 2 * dotF));
      }
    }
  }

  let ySum = 0;
  for (let i = 0; i < n; i++) ySum += trY[i]!;
  const yMean = ySum / Math.max(1, n);
  const yCent = new Float64Array(n);
  for (let i = 0; i < n; i++) yCent[i] = trY[perm[i]!]! - yMean;

  // Factor KCore fully; copy exact top-left m rows of L_core into KFull and factor KFull only from row m.
  cholFactorInPlace(KCore, n, 0, KRR_INVD_1);
  const alphaCore = cholSolveFromFactor(KCore, KRR_INVD_1, n, yCent);
  if (m > 0) {
    KFull.set(KCore.subarray(0, m * n), 0);
    KRR_INVD_2.set(KRR_INVD_1.subarray(0, m), 0);
  }
  cholFactorInPlace(KFull, n, m, KRR_INVD_2);
  const alphaFull = cholSolveFromFactor(KFull, KRR_INVD_2, n, yCent);

  return {
    core: { scale: scaleCore, Utr: UtrCore, norms: normsCore, n, d, alpha: alphaCore, yMean, gamma },
    full: { scale: scaleFull, Utr: UtrFull, norms: normsFull, n, d, alpha: alphaFull, yMean, gamma },
  };
}

const KRR_PRED_COLS = new Int32Array(256);
const KRR_PRED_VALS = new Float64Array(256);

function predictRbfKrr(model: RbfKrrModel, xLin: readonly number[]): number {
  const { scale, Utr, norms, n, d, alpha, yMean, gamma } = model;
  let normT = 0;
  let nnz = 0;
  for (let j = 0; j < d; j++) {
    const v = xLin[j + 1]!;
    if (v !== 0) {
      const u = v * scale[j]!;
      KRR_PRED_COLS[nnz] = j;
      KRR_PRED_VALS[nnz] = u;
      nnz++;
      normT += u * u;
    }
  }
  let p = yMean;
  for (let i = 0; i < n; i++) {
    const iOff = i * d;
    let dot = 0;
    for (let a = 0; a < nnz; a++) dot += KRR_PRED_VALS[a]! * Utr[iOff + KRR_PRED_COLS[a]!]!;
    const sq = Math.max(0, normT + norms[i]! - 2 * dot);
    p += alpha[i]! * Math.exp(-gamma * sq);
  }
  return logit(p);
}

function fitGbdtBagWithInnerOof(
  trItems: readonly SnapshotProtocol[],
  trY: readonly number[],
  asOf: string,
  cfg: CohortEvalConfig,
  meta: CohortGlobalMeta,
  innerSeed: number,
  sharedInner?: InnerOofCache,
): GbdtModel[] {
  const { innerFolds, innerStats } =
    sharedInner ?? buildInnerOofCache(trItems, trY, asOf, cfg.minChainCount, meta, innerSeed);
  const Xtr = trItems.map((p, idx) =>
    extractCohortTreeFeatures(
      p,
      asOf,
      innerStats[innerFolds[idx]!]!,
      false,
      0,
      cfg.useSibTok,
      cfg.rootAll,
      Boolean(cfg.useLineage),
      Boolean(cfg.useLexicon),
      Boolean(cfg.useEcoAge),
    ),
  );
  const binned = prepareGbdtData(Xtr, 24);
  return GBDT_BAG_SEEDS.map((seed) => fitNewtonGbdtFromBinned(binned, trY, seed));
}

type FittedCohortMemberSet = {
  stats: CohortStats;
  weights: number[];
  gbdt: GbdtModel[] | null;
  krr: RbfKrrModel | null;
};

/** Fit LogReg + GBDT + RBF-KRR on (trItems, trY) and return a scorer for held-out rows (blend logit components). */
function fitCohortMembers(
  trItems: readonly SnapshotProtocol[],
  trY: readonly number[],
  asOf: string,
  cfg: CohortEvalConfig,
  meta: CohortGlobalMeta,
  innerSeed: number,
  sharedStats?: CohortStats,
  sharedInner?: InnerOofCache,
): FittedCohortMemberSet {
  const stats = sharedStats ?? computeCohortStats(trItems, trY, asOf, cfg.minChainCount, meta);
  const trLin = trItems.map((p, idx) => extractCohortLinFeatures(p, asOf, stats, true, trY[idx]!, cfg));
  const weights = fitL2LogReg(
    trLin.map((r) => r.f),
    trY,
    trLin[0]!.pen,
  );
  const gbdt = cfg.useGbdt ? fitGbdtBagWithInnerOof(trItems, trY, asOf, cfg, meta, innerSeed, sharedInner) : null;
  const krr = cfg.useKrr ? fitRbfKrr(trLin, trY, cfg.coreLam) : null;
  return { stats, weights, gbdt, krr };
}

/**
 * Jointly fit Core (no sibling labels) & Full (compact 2-feature sibling) 3-family ensembles on the same fold,
 * plus an optional no-EcoAge Core ablation (`optPrevCfg`). Shares feature extraction, GBDT quantile binning,
 * sparse kernel dot products, and the zero-sibling Cholesky prefix (mathematically identical, ~4-6x faster).
 */
function fitCohortMembersPair(
  trItems: readonly SnapshotProtocol[],
  trY: readonly number[],
  asOf: string,
  cfgCore: CohortEvalConfig,
  cfgFull: CohortEvalConfig,
  meta: CohortGlobalMeta,
  innerSeed: number,
  sharedStats: CohortStats,
  sharedInner: InnerOofCache,
  optPrevCfg?: CohortEvalConfig,
): { core: FittedCohortMemberSet; full: FittedCohortMemberSet; prev?: FittedCohortMemberSet } {
  const canShare =
    !cfgCore.useSibTok &&
    cfgFull.useSibTok &&
    cfgCore.minChainCount === cfgFull.minChainCount &&
    cfgCore.verAny === cfgFull.verAny &&
    cfgCore.rootAll === cfgFull.rootAll &&
    cfgCore.coreLam === cfgFull.coreLam &&
    cfgCore.ohLam === cfgFull.ohLam &&
    Boolean(cfgCore.useLineage) === Boolean(cfgFull.useLineage) &&
    Boolean(cfgCore.useLexicon) === Boolean(cfgFull.useLexicon) &&
    Boolean(cfgCore.useEcoAge) === Boolean(cfgFull.useEcoAge);

  if (!canShare) {
    const core = fitCohortMembers(trItems, trY, asOf, cfgCore, meta, innerSeed, sharedStats, sharedInner);
    const full = fitCohortMembers(trItems, trY, asOf, cfgFull, meta, innerSeed, sharedStats, sharedInner);
    const prev = optPrevCfg
      ? fitCohortMembers(trItems, trY, asOf, optPrevCfg, meta, innerSeed, sharedStats, sharedInner)
      : undefined;
    return { core, full, prev };
  }

  const n = trItems.length;
  // 1. Linear features: extract core once, derive full by replacing only f[17], f[18].
  const trLinCore = new Array<{ f: number[]; pen: number[] }>(n);
  const trLinFull = new Array<{ f: number[]; pen: number[] }>(n);
  const XCore = new Array<number[]>(n);
  const XFull = new Array<number[]>(n);
  for (let i = 0; i < n; i++) {
    const p = trItems[i]!;
    const lc = extractCohortLinFeatures(p, asOf, sharedStats, true, trY[i]!, cfgCore);
    trLinCore[i] = lc;
    XCore[i] = lc.f;
    const fFull = lc.f.slice();
    const r = p.slug.split('-')[0] ?? '';
    const rs = r.length >= 4 ? (sharedStats.rootStats.get(r) ?? { n: 0, pos: 0 }) : { n: 0, pos: 0 };
    const otherN = r.length >= 4 ? Math.max(0, rs.n - 1) : 0;
    const otherPos = r.length >= 4 ? Math.max(0, rs.pos - trY[i]!) : 0;
    const otherNeg = otherN - otherPos;
    fFull[17] = otherPos > 0 ? 1 : 0;
    fFull[18] = Math.log(1 + otherPos) - Math.log(1 + otherNeg);
    trLinFull[i] = { f: fFull, pen: lc.pen };
    XFull[i] = fFull;
  }
  const penCore = trLinCore[0]!.pen;
  const wCore = fitL2LogReg(XCore, trY, penCore);
  // Warm-start strictly convex full LogReg from wCore (zeroing only the 2 changed sibling weights).
  const wFullInit = wCore.slice();
  wFullInit[17] = 0;
  wFullInit[18] = 0;
  const wFull = fitL2LogReg(XFull, trY, penCore, 25, wFullInit);

  // 2. Tree features + binning: extract & bin core once; append 2 sibling columns for full.
  let gbdtCore: GbdtModel[] | null = null;
  let gbdtFull: GbdtModel[] | null = null;
  let gbdtPrev: GbdtModel[] | null = null;
  let binnedCore: BinnedGbdtData | null = null;
  if (cfgCore.useGbdt || cfgFull.useGbdt || optPrevCfg?.useGbdt) {
    const { innerFolds, innerStats } = sharedInner;
    const XtrCore = new Array<number[]>(n);
    const sibCol0 = new Float64Array(n);
    const sibCol1 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const p = trItems[i]!;
      const st = innerStats[innerFolds[i]!]!;
      XtrCore[i] = extractCohortTreeFeatures(
        p,
        asOf,
        st,
        false,
        0,
        false,
        cfgCore.rootAll,
        Boolean(cfgCore.useLineage),
        Boolean(cfgCore.useLexicon),
        Boolean(cfgCore.useEcoAge),
      );
      if (cfgFull.useGbdt) {
        const r = p.slug.split('-')[0] ?? '';
        const rs = r.length >= 4 ? (st.rootStats.get(r) ?? { n: 0, pos: 0 }) : { n: 0, pos: 0 };
        const otherNlab = r.length >= 4 ? rs.n : 0;
        const otherPos = r.length >= 4 ? rs.pos : 0;
        const otherNeg = otherNlab - otherPos;
        sibCol0[i] = otherPos > 0 ? 1 : 0;
        sibCol1[i] = Math.log(1 + otherPos) - Math.log(1 + otherNeg);
      }
    }
    binnedCore = prepareGbdtData(XtrCore, 24);
    if (cfgCore.useGbdt) {
      gbdtCore = GBDT_BAG_SEEDS.map((seed) => fitNewtonGbdtFromBinned(binnedCore!, trY, seed));
    }
    if (cfgFull.useGbdt) {
      const b0 = computeFeatureCutAndBins(sibCol0, 24);
      const b1 = computeFeatureCutAndBins(sibCol1, 24);
      const ecoCount = cfgCore.useEcoAge ? 4 : 0;
      const splitAt = binnedCore.d - ecoCount;
      const binnedFull: BinnedGbdtData = {
        n,
        d: binnedCore.d + 2,
        cuts: [...binnedCore.cuts.slice(0, splitAt), b0.ts, b1.ts, ...binnedCore.cuts.slice(splitAt)],
        colBins: [...binnedCore.colBins.slice(0, splitAt), b0.bins, b1.bins, ...binnedCore.colBins.slice(splitAt)],
      };
      gbdtFull = GBDT_BAG_SEEDS.map((seed) => fitNewtonGbdtFromBinned(binnedFull, trY, seed));
    }
  }

  // 3. RBF-KRR: joint fit sharing sparse dots and top-left zero-sibling Cholesky prefix.
  let krrCore: RbfKrrModel | null = null;
  let krrFull: RbfKrrModel | null = null;
  if (cfgCore.useKrr && cfgFull.useKrr) {
    const kp = fitRbfKrrPair(trLinCore, trLinFull, trY, cfgCore.coreLam);
    krrCore = kp.core;
    krrFull = kp.full;
  } else {
    if (cfgCore.useKrr) krrCore = fitRbfKrr(trLinCore, trY, cfgCore.coreLam);
    if (cfgFull.useKrr) krrFull = fitRbfKrr(trLinFull, trY, cfgFull.coreLam);
  }

  // 4. Optional no-EcoAge ablation (reuses sliced linear features and already-binned tree features!).
  let prev: FittedCohortMemberSet | undefined;
  if (optPrevCfg) {
    const dropN = cfgCore.useEcoAge && !optPrevCfg.useEcoAge ? 4 : 0;
    const XPrev = dropN > 0 ? XCore.map((r) => r.slice(0, r.length - dropN)) : XCore;
    const penPrev = dropN > 0 ? penCore.slice(0, penCore.length - dropN) : penCore;
    const wPrev = fitL2LogReg(XPrev, trY, penPrev, 25, wCore);
    if (optPrevCfg.useGbdt && binnedCore !== null) {
      const dPrev = binnedCore.d - dropN;
      const binnedPrev: BinnedGbdtData = {
        n,
        d: dPrev,
        cuts: binnedCore.cuts.slice(0, dPrev),
        colBins: binnedCore.colBins.slice(0, dPrev),
      };
      gbdtPrev = GBDT_BAG_SEEDS.map((seed) => fitNewtonGbdtFromBinned(binnedPrev, trY, seed));
    }
    prev = { stats: sharedStats, weights: wPrev, gbdt: gbdtPrev, krr: null };
  }

  return {
    core: { stats: sharedStats, weights: wCore, gbdt: gbdtCore, krr: krrCore },
    full: { stats: sharedStats, weights: wFull, gbdt: gbdtFull, krr: krrFull },
    prev,
  };
}

/** True for row i iff at least one other protocol in its training folds shares its root slug (len >= 4). */
function hasTrainSiblingMask(items: readonly SnapshotProtocol[], folds: readonly number[], k = 4): boolean[] {
  const n = items.length;
  const mask = new Array<boolean>(n).fill(false);
  for (let f = 0; f < k; f++) {
    const trainRootCounts = new Map<string, number>();
    for (let i = 0; i < n; i++) {
      if (folds[i] === f) continue;
      const r = items[i]!.slug.split('-')[0] ?? '';
      if (r.length >= 4) trainRootCounts.set(r, (trainRootCounts.get(r) ?? 0) + 1);
    }
    for (let i = 0; i < n; i++) {
      if (folds[i] !== f) continue;
      const r = items[i]!.slug.split('-')[0] ?? '';
      mask[i] = r.length >= 4 && (trainRootCounts.get(r) ?? 0) >= 1;
    }
  }
  return mask;
}

/** Gated two-model blend: w*full + (1-w)*core when >=1 training sibling exists, pure core otherwise. */
function gateCohortOof(fullOof: CohortOof, coreOof: CohortOof, hasSib: readonly boolean[], wFull: number): CohortOof {
  return {
    zL: fullOof.zL.map((v, i) => (hasSib[i] ? wFull * v + (1 - wFull) * coreOof.zL[i]! : coreOof.zL[i]!)),
    zG: fullOof.zG.map((v, i) => (hasSib[i] ? wFull * v + (1 - wFull) * coreOof.zG[i]! : coreOof.zG[i]!)),
    zK: fullOof.zK.map((v, i) => (hasSib[i] ? wFull * v + (1 - wFull) * coreOof.zK[i]! : coreOof.zK[i]!)),
  };
}

function scoreCohortMembers(
  m: { stats: CohortStats; weights: number[]; gbdt: GbdtModel[] | null; krr: RbfKrrModel | null },
  p: SnapshotProtocol,
  asOf: string,
  cfg: CohortEvalConfig,
  isMember: boolean,
  ySelf: number,
): { zL: number; zG: number; zK: number } {
  const { f: xL } = extractCohortLinFeatures(p, asOf, m.stats, isMember, ySelf, cfg);
  let zL = 0;
  for (let j = 0; j < m.weights.length; j++) zL += m.weights[j]! * xL[j]!;
  let zG = zL;
  if (m.gbdt !== null) {
    const xT = extractCohortTreeFeatures(
      p,
      asOf,
      m.stats,
      isMember,
      ySelf,
      cfg.useSibTok,
      cfg.rootAll,
      Boolean(cfg.useLineage),
      Boolean(cfg.useLexicon),
      Boolean(cfg.useEcoAge),
    );
    zG = 0;
    for (const g of m.gbdt) zG += predictNewtonGbdt(g, xT);
    zG /= m.gbdt.length;
  }
  const zK = m.krr !== null ? predictRbfKrr(m.krr, xL) : zL;
  return { zL, zG, zK };
}

interface CohortOof {
  zL: number[];
  zG: number[];
  zK: number[];
}

function cfgWeights(cfg: CohortEvalConfig): [number, number, number] {
  if (!cfg.useGbdt && !cfg.useKrr) return [1, 0, 0];
  if (cfg.useKrr) {
    return [cfg.logregWeight, cfg.gbdtWeight ?? 0.20, cfg.krrWeight ?? 0.25];
  }
  return [cfg.logregWeight, 1 - cfg.logregWeight, 0];
}

/**
 * Out-of-fold member logits. With inSampleNeg the held-out label-0 rows are added to training
 * (production-style in-sample scoring) so its optimism can be measured against true OOF scoring.
 */
function evalCohortOof(
  cohortSet: readonly SnapshotProtocol[],
  folds: readonly number[],
  asOf: string,
  cfg: CohortEvalConfig,
  inSampleNeg = false,
): CohortOof {
  const n = cohortSet.length;
  const labels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const meta = cohortGlobalMetaOf(cohortSet, asOf);
  const zL = new Array<number>(n).fill(0);
  const zG = new Array<number>(n).fill(0);
  const zK = new Array<number>(n).fill(0);
  for (let f = 0; f < 4; f++) {
    const trIdx: number[] = [];
    const teIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      if (folds[i] === f) {
        teIdx.push(i);
        if (inSampleNeg && labels[i] === 0) trIdx.push(i);
      } else trIdx.push(i);
    }
    const m = fitCohortMembers(
      trIdx.map((i) => cohortSet[i]!),
      trIdx.map((i) => labels[i]!),
      asOf,
      cfg,
      meta,
      777 + f,
    );
    for (const i of teIdx) {
      const mem = inSampleNeg && labels[i] === 0;
      const sc = scoreCohortMembers(m, cohortSet[i]!, asOf, cfg, mem, labels[i]!);
      zL[i] = sc.zL;
      zG[i] = sc.zG;
      zK[i] = sc.zK;
    }
  }
  return { zL, zG, zK };
}

/** Jointly evaluate core & full OOF logits (plus optional no-EcoAge ablation) sharing stats, binning & KRR prefix. */
function evalCohortPairOof(
  cohortSet: readonly SnapshotProtocol[],
  folds: readonly number[],
  asOf: string,
  cfgCore: CohortEvalConfig,
  cfgFull: CohortEvalConfig,
  inSampleNeg = false,
  optPrevCfg?: CohortEvalConfig,
): { core: CohortOof; full: CohortOof; prev?: CohortOof } {
  const n = cohortSet.length;
  const labels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const meta = cohortGlobalMetaOf(cohortSet, asOf);
  const cL = new Array<number>(n).fill(0);
  const cG = new Array<number>(n).fill(0);
  const cK = new Array<number>(n).fill(0);
  const fL = new Array<number>(n).fill(0);
  const fG = new Array<number>(n).fill(0);
  const fK = new Array<number>(n).fill(0);
  const pL = optPrevCfg ? new Array<number>(n).fill(0) : null;
  const pG = optPrevCfg ? new Array<number>(n).fill(0) : null;
  const pK = optPrevCfg ? new Array<number>(n).fill(0) : null;
  for (let f = 0; f < 4; f++) {
    const trIdx: number[] = [];
    const teIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      if (folds[i] === f) {
        teIdx.push(i);
        if (inSampleNeg && labels[i] === 0) trIdx.push(i);
      } else trIdx.push(i);
    }
    const trItems = trIdx.map((i) => cohortSet[i]!);
    const trY = trIdx.map((i) => labels[i]!);
    const sharedStats = computeCohortStats(trItems, trY, asOf, cfgCore.minChainCount, meta);
    const sharedInner = buildInnerOofCache(trItems, trY, asOf, cfgCore.minChainCount, meta, 777 + f);
    const { core: mCore, full: mFull, prev: mPrev } = fitCohortMembersPair(
      trItems,
      trY,
      asOf,
      cfgCore,
      cfgFull,
      meta,
      777 + f,
      sharedStats,
      sharedInner,
      optPrevCfg,
    );
    for (const i of teIdx) {
      const mem = inSampleNeg && labels[i] === 0;
      const sc = scoreCohortMembers(mCore, cohortSet[i]!, asOf, cfgCore, mem, labels[i]!);
      cL[i] = sc.zL;
      cG[i] = sc.zG;
      cK[i] = sc.zK;
      const sf = scoreCohortMembers(mFull, cohortSet[i]!, asOf, cfgFull, mem, labels[i]!);
      fL[i] = sf.zL;
      fG[i] = sf.zG;
      fK[i] = sf.zK;
      if (optPrevCfg && mPrev && pL && pG && pK) {
        const sp = scoreCohortMembers(mPrev, cohortSet[i]!, asOf, optPrevCfg, mem, labels[i]!);
        pL[i] = sp.zL;
        pG[i] = sp.zG;
        pK[i] = sp.zK;
      }
    }
  }
  return {
    core: { zL: cL, zG: cG, zK: cK },
    full: { zL: fL, zG: fG, zK: fK },
    prev: pL && pG && pK ? { zL: pL, zG: pG, zK: pK } : undefined,
  };
}

function blendLogit(o: CohortOof, wLogit: number, wGbdt = 1 - wLogit, wKrr = 0): number[] {
  return o.zL.map((v, i) => wLogit * v + wGbdt * o.zG[i]! + wKrr * o.zK[i]!);
}

function brierOf(z: readonly number[], labels: readonly number[]): number {
  return z.reduce((s, v, i) => s + (clamp(sigmoid(v), 0.02, 0.98) - labels[i]!) ** 2, 0) / z.length;
}

/** AUC restricted to the given row indices. */
function aucOver(z: readonly number[], labels: readonly number[], idx: readonly number[]): number {
  return computeRocAuc(
    idx.map((i) => z[i]!),
    idx.map((i) => labels[i]!),
  );
}

interface RepSummary {
  meanAuc: number;
  stdAuc: number;
  meanBrier: number;
  meanBd: number;
}

function summarizeOof(
  oofs: readonly CohortOof[],
  labels: readonly number[],
  bdIdx: readonly number[],
  wLogit: number,
  wGbdt = 1 - wLogit,
  wKrr = 0,
): RepSummary {
  const aucs = oofs.map((o) => computeRocAuc(blendLogit(o, wLogit, wGbdt, wKrr), labels));
  const bds = oofs.map((o) => aucOver(blendLogit(o, wLogit, wGbdt, wKrr), labels, bdIdx));
  const briers = oofs.map((o) => brierOf(blendLogit(o, wLogit, wGbdt, wKrr), labels));
  const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / a.length;
  const meanAuc = mean(aucs);
  const stdAuc = Math.sqrt(aucs.reduce((s, v) => s + (v - meanAuc) ** 2, 0) / aucs.length);
  return { meanAuc, stdAuc, meanBrier: mean(briers), meanBd: mean(bds) };
}

function evalCohortEnsemble(
  cohortSet: readonly SnapshotProtocol[],
  folds: readonly number[],
  asOf: string,
  cfg: CohortEvalConfig,
): { auc: number; brier: number } {
  const labels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const o = evalCohortOof(cohortSet, folds, asOf, cfg);
  const [wL, wG, wK] = cfgWeights(cfg);
  const z = blendLogit(o, wL, wG, wK);
  return { auc: computeRocAuc(z, labels), brier: brierOf(z, labels) };
}

function evalRepeatedCohort(
  cohortSet: readonly SnapshotProtocol[],
  foldsList: readonly (readonly number[])[],
  asOf: string,
  cfg: CohortEvalConfig,
): { meanAuc: number; stdAuc: number; meanBrier: number } {
  const labels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const oofs = foldsList.map((folds) => evalCohortOof(cohortSet, folds, asOf, cfg));
  const [wL, wG, wK] = cfgWeights(cfg);
  const s = summarizeOof(oofs, labels, labels.map((_, i) => i), wL, wG, wK);
  return { meanAuc: s.meanAuc, stdAuc: s.stdAuc, meanBrier: s.meanBrier };
}

/**
 * Cross-fitted gated scoring: every cohort row is scored only by models that never saw its label
 * (K=10 folds, averaged over fixed-seed partitions). Rows with >=1 labeled sibling in the fold's
 * training set blend w*full + (1-w)*core; rows with 0 training siblings route to the core model.
 */
function crossFitCohortLogits(
  cohortSet: readonly SnapshotProtocol[],
  asOf: string,
  cfgFull: CohortEvalConfig,
  cfgCore: CohortEvalConfig,
  wFull: number,
): Map<string, CrossfitOddsDetail> {
  const n = cohortSet.length;
  const labels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const meta = cohortGlobalMetaOf(cohortSet, asOf);
  const acc = new Float64Array(n);
  const accL = new Float64Array(n);
  const accG = new Float64Array(n);
  const accK = new Float64Array(n);
  const sibHits = new Int32Array(n);
  const partProbs: number[][] = Array.from({ length: n }, () => []);
  const [wFL, wFG, wFK] = cfgWeights(cfgFull);
  const [wCL, wCG, wCK] = cfgWeights(cfgCore);
  for (const seed of CROSSFIT_SEEDS) {
    const folds = makeSeededStratifiedFolds(cohortSet, seed, CROSSFIT_FOLDS);
    for (let f = 0; f < CROSSFIT_FOLDS; f++) {
      const trIdx: number[] = [];
      const teIdx: number[] = [];
      for (let i = 0; i < n; i++) (folds[i] === f ? teIdx : trIdx).push(i);
      const trItems = trIdx.map((i) => cohortSet[i]!);
      const trY = trIdx.map((i) => labels[i]!);
      const innerSeed = 5000 + seed * 16 + f;
      const sharedStats = computeCohortStats(trItems, trY, asOf, cfgFull.minChainCount, meta);
      const sharedInner = buildInnerOofCache(trItems, trY, asOf, cfgFull.minChainCount, meta, innerSeed);
      const { core: mCore, full: mFull } = fitCohortMembersPair(
        trItems,
        trY,
        asOf,
        cfgCore,
        cfgFull,
        meta,
        innerSeed,
        sharedStats,
        sharedInner,
      );
      for (const i of teIdx) {
        const p = cohortSet[i]!;
        const r = p.slug.split('-')[0] ?? '';
        const hasSib = r.length >= 4 && (sharedStats.rootStats.get(r)?.n ?? 0) >= 1;
        let z: number;
        let zL: number;
        let zG: number;
        let zK: number;
        if (hasSib && wFull >= 1) {
          const sf = scoreCohortMembers(mFull, p, asOf, cfgFull, false, labels[i]!);
          zL = sf.zL;
          zG = sf.zG;
          zK = sf.zK;
          z = wFL * zL + wFG * zG + wFK * zK;
        } else if (hasSib) {
          const sf = scoreCohortMembers(mFull, p, asOf, cfgFull, false, labels[i]!);
          const sc = scoreCohortMembers(mCore, p, asOf, cfgCore, false, labels[i]!);
          zL = wFull * sf.zL + (1 - wFull) * sc.zL;
          zG = wFull * sf.zG + (1 - wFull) * sc.zG;
          zK = wFull * sf.zK + (1 - wFull) * sc.zK;
          const zF = wFL * sf.zL + wFG * sf.zG + wFK * sf.zK;
          const zC = wCL * sc.zL + wCG * sc.zG + wCK * sc.zK;
          z = wFull * zF + (1 - wFull) * zC;
        } else {
          const sc = scoreCohortMembers(mCore, p, asOf, cfgCore, false, labels[i]!);
          zL = sc.zL;
          zG = sc.zG;
          zK = sc.zK;
          z = wCL * zL + wCG * zG + wCK * zK;
        }
        acc[i] = acc[i]! + z;
        accL[i] = accL[i]! + zL;
        accG[i] = accG[i]! + zG;
        accK[i] = accK[i]! + zK;
        if (hasSib) sibHits[i] = sibHits[i]! + 1;
        partProbs[i]!.push(clamp(sigmoid(z), 0.02, 0.98));
      }
    }
  }
  const S = CROSSFIT_SEEDS.length;
  const out = new Map<string, CrossfitOddsDetail>();
  cohortSet.forEach((p, i) => {
    const pL = roundTo(clamp(sigmoid(accL[i]! / S), 0.02, 0.98), 4);
    const pG = roundTo(clamp(sigmoid(accG[i]! / S), 0.02, 0.98), 4);
    const pK = roundTo(clamp(sigmoid(accK[i]! / S), 0.02, 0.98), 4);
    out.set(p.slug, {
      logit: acc[i]! / S,
      p_logreg: pL,
      p_gbdt: pG,
      p_krr: pK,
      odds_low: Math.min(pL, pG, pK),
      odds_high: Math.max(pL, pG, pK),
      odds_sd: roundTo(sampleStd(partProbs[i]!), 4),
      uses_sib_gate: sibHits[i]! > S / 2,
    });
  });
  return out;
}

function evalLegacyCohortSplit(
  cohortSet: readonly SnapshotProtocol[],
  folds: readonly number[],
  asOf: string,
): { auc: number; brier: number } {
  const labels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const preds = new Array<number>(cohortSet.length);
  for (let f = 0; f < 4; f++) {
    const tr = cohortSet.filter((_, i) => folds[i] !== f);
    const gRate = tr.reduce((s, p) => s + (recordsNoToken(p) ? 0 : 1), 0) / tr.length;
    const ageMap = new Map<string, { n: number; t: number }>();
    const catMap = new Map<string, { n: number; t: number }>();
    for (const p of tr) {
      const y = recordsNoToken(p) ? 0 : 1;
      const b = ageBucketOf(ageInDays(asOf, p.listed_at));
      const ae = ageMap.get(b) ?? { n: 0, t: 0 };
      ae.n += 1;
      ae.t += y;
      ageMap.set(b, ae);
      const c = p.category ?? 'Uncategorized';
      const ce = catMap.get(c) ?? { n: 0, t: 0 };
      ce.n += 1;
      ce.t += y;
      catMap.set(c, ce);
    }
    for (let i = 0; i < cohortSet.length; i++) {
      if (folds[i] !== f) continue;
      const p = cohortSet[i]!;
      const ae = ageMap.get(ageBucketOf(ageInDays(asOf, p.listed_at))) ?? { n: 0, t: 0 };
      const ce = catMap.get(p.category ?? 'Uncategorized') ?? { n: 0, t: 0 };
      const ar = (ae.t + 5 * gRate) / (ae.n + 5);
      const cr = (ce.t + 8 * gRate) / (ce.n + 8);
      preds[i] = clamp(sigmoid(logit(ar) + logit(cr) - logit(gRate)), 0.03, 0.97);
    }
  }
  const auc = computeRocAuc(preds, labels);
  const brier = preds.reduce((s, pr, i) => s + (pr - labels[i]!) ** 2, 0) / preds.length;
  return { auc, brier };
}

function predictCohortOddsDetail(
  p: SnapshotProtocol,
  asOf: string,
  model: FittedCohortModel,
  knobs: ModelKnobs,
): {
  rate: number;
  odds_low: number;
  odds_high: number;
  odds_logreg: number;
  odds_gbdt: number;
  odds_krr: number;
  odds_sd: number;
  uses_sib_gate: boolean;
} {
  // Cohort rows are served from cross-fitted gated logits (models that never saw the row's own label).
  const cf = model.crossfit_detail.get(p.slug);
  if (cf !== undefined) {
    return {
      rate: roundTo(clamp(sigmoid(cf.logit), 0.02, 0.98), 4),
      odds_low: cf.odds_low,
      odds_high: cf.odds_high,
      odds_logreg: cf.p_logreg,
      odds_gbdt: cf.p_gbdt,
      odds_krr: cf.p_krr,
      odds_sd: cf.odds_sd,
      uses_sib_gate: cf.uses_sib_gate,
    };
  }
  const cfgBase: Omit<CohortEvalConfig, 'useSibTok'> = {
    coreLam: knobs.cohort_core_l2_lambda,
    ohLam: knobs.cohort_onehot_l2_lambda,
    minChainCount: 5,
    verAny: true,
    useGbdt: true,
    useKrr: true,
    logregWeight: model.logreg_weight,
    gbdtWeight: model.gbdt_weight,
    krrWeight: model.krr_weight,
    rootAll: true,
    useLineage: true,
    useLexicon: true,
    useEcoAge: true,
  };
  const r = p.slug.split('-')[0] ?? '';
  const hasSib = r.length >= 4 && (model.stats.rootStats.get(r)?.n ?? 0) >= 1;
  const scCore = scoreCohortMembers(
    { stats: model.stats, weights: model.core_weights, gbdt: model.core_gbdt_models, krr: model.core_krr_model },
    p,
    asOf,
    { ...cfgBase, useSibTok: false },
    false,
    0,
  );
  const zCore = model.logreg_weight * scCore.zL + model.gbdt_weight * scCore.zG + model.krr_weight * scCore.zK;
  let zFinal = zCore;
  let zL = scCore.zL;
  let zG = scCore.zG;
  let zK = scCore.zK;
  if (hasSib) {
    const scFull = scoreCohortMembers(
      { stats: model.stats, weights: model.weights, gbdt: model.gbdt_models, krr: model.krr_model },
      p,
      asOf,
      { ...cfgBase, useSibTok: true },
      false,
      0,
    );
    const zFull = model.logreg_weight * scFull.zL + model.gbdt_weight * scFull.zG + model.krr_weight * scFull.zK;
    const wf = model.gate_sib_weight;
    zFinal = wf * zFull + (1 - wf) * zCore;
    zL = wf * scFull.zL + (1 - wf) * scCore.zL;
    zG = wf * scFull.zG + (1 - wf) * scCore.zG;
    zK = wf * scFull.zK + (1 - wf) * scCore.zK;
  }
  const pL = roundTo(clamp(sigmoid(zL), 0.02, 0.98), 4);
  const pG = roundTo(clamp(sigmoid(zG), 0.02, 0.98), 4);
  const pK = roundTo(clamp(sigmoid(zK), 0.02, 0.98), 4);
  return {
    rate: roundTo(clamp(sigmoid(zFinal), 0.02, 0.98), 4),
    odds_low: Math.min(pL, pG, pK),
    odds_high: Math.max(pL, pG, pK),
    odds_logreg: pL,
    odds_gbdt: pG,
    odds_krr: pK,
    odds_sd: 0,
    uses_sib_gate: hasSib,
  };
}

/** Fit the entire empirical valuation, uncertainty, and cohort model directly from the snapshot. */
export function fitValuationModel(snapshot: Snapshot, knobs: ModelKnobs = DEFAULT_KNOBS): FittedModel {
  const peers = snapshot.protocols.filter(
    (p) => !recordsNoToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.category !== 'CEX',
  );
  if (peers.length < 5) {
    throw new Error(`Insufficient token-bearing peers with market cap (${peers.length}) to fit empirical model`);
  }

  const core = fitPeersCore(peers, knobs);
  const globalMultAtRef = Math.exp(core.globalLogAlpha + (core.beta - 1) * core.lnRef);
  const globalRawMedian = median(peers.map((p) => p.mcap_usd! / p.tvl_usd));

  // Deterministic B=200 peer bootstrap for coefficient error bars and rank stability ranges.
  const BOOT_REPLICATES = 200;
  const bootRng = makeSeededRng(20261114);
  const bootCores: PeersCoreFit[] = [];
  const bootBetas: number[] = [];
  const bootGlobalMults: number[] = [];
  const bootCatSamples = new Map<string, number[]>();
  for (let b = 0; b < BOOT_REPLICATES; b++) {
    const sample: SnapshotProtocol[] = new Array(peers.length);
    for (let i = 0; i < peers.length; i++) {
      sample[i] = peers[Math.floor(bootRng() * peers.length)]!;
    }
    const bc = fitPeersCore(sample, knobs);
    bootCores.push(bc);
    bootBetas.push(bc.beta);
    bootGlobalMults.push(Math.exp(bc.globalLogAlpha + (bc.beta - 1) * bc.lnRef));
    for (const cat of core.catAlphaMap.keys()) {
      const info = bc.catAlphaMap.get(cat);
      const logA = info !== undefined ? info.logAlpha : bc.globalLogAlpha;
      const mult = Math.exp(logA + (bc.beta - 1) * bc.lnRef);
      const arr = bootCatSamples.get(cat) ?? [];
      arr.push(mult);
      bootCatSamples.set(cat, arr);
    }
  }
  const betaSe = roundTo(sampleStd(bootBetas), 4);
  const betaCi90: [number, number] = [roundTo(quantile(bootBetas, 0.05), 4), roundTo(quantile(bootBetas, 0.95), 4)];
  const globalMultSe = roundTo(sampleStd(bootGlobalMults), 4);
  const globalMultCi90: [number, number] = [
    roundTo(quantile(bootGlobalMults, 0.05), 4),
    roundTo(quantile(bootGlobalMults, 0.95), 4),
  ];

  const categoryMultiples: Record<string, CategoryMultipleFit> = {};
  for (const cat of [...core.catAlphaMap.keys()].sort(cmpCodeUnit)) {
    const info = core.catAlphaMap.get(cat)!;
    const shrunkAtRef = Math.exp(info.logAlpha + (core.beta - 1) * core.lnRef);
    categoryMultiples[cat] = {
      category: cat,
      peer_count: info.peerCount,
      raw_median_ratio: roundTo(info.rawMedian, 4),
      shrunk_mult_at_ref: roundTo(shrunkAtRef, 4),
      shrunk_mult_se: roundTo(sampleStd(bootCatSamples.get(cat) ?? []), 4),
      uses_category: info.usedCat,
    };
  }

  // 1. Peer-level LOOCV for point valuation + conformal-leverage P10-P90 residual quantiles
  const looPreds: number[] = [];
  const looActuals: number[] = [];
  const looErrs: number[] = [];
  const baseErrs: number[] = [];
  const looNormRes: number[] = [];

  for (let i = 0; i < peers.length; i++) {
    const test = peers[i]!;
    const train = peers.filter((_, j) => j !== i);
    const foldCore = fitPeersCore(train, knobs);
    const pred = predictFromCore(test, snapshot.as_of, foldCore, knobs);
    looPreds.push(pred);
    looActuals.push(test.mcap_usd!);
    looErrs.push(Math.abs(Math.log10(pred) - Math.log10(test.mcap_usd!)));

    const catPeers = foldCore.catAlphaMap.get(test.category ?? 'Uncategorized')?.peerCount ?? 0;
    const lev = protocolLeverage(
      test.tvl_usd,
      catPeers,
      foldCore.refTvl,
      foldCore.varLnTvl,
      foldCore.peerCount,
      knobs.shrinkage_prior,
    );
    looNormRes.push((Math.log(test.mcap_usd!) - Math.log(pred)) / lev);

    // Reference baseline: flat 0.25x TVL * starter growth * starter maturity.
    const age = ageInDays(snapshot.as_of, test.listed_at) ?? 365;
    const g = clamp(test.change_7d ?? 0, -60, 120);
    const basePred = Math.max(1, test.tvl_usd * 0.25 * (1 + (g / 100) * 0.5) * (0.6 + (Math.min(age, 1095) / 1095) * 0.4));
    baseErrs.push(Math.abs(Math.log10(basePred) - Math.log10(test.mcap_usd!)));
  }

  const p10NormZ = quantile(looNormRes, 0.10);
  const p90NormZ = quantile(looNormRes, 0.90);

  // 2. Blind 4-fold stratified CV for valuation + empirical P10-P90 coverage
  const peerFolds = makeStratifiedFolds(peers, snapshot.as_of, 4);
  const cv4Val = evalValuationSplit(peers, peerFolds, snapshot.as_of, knobs, false);

  let covHit = 0;
  let covTotal = 0;
  for (let f = 0; f < 4; f++) {
    const train = peers.filter((_, i) => peerFolds[i] !== f);
    const test = peers.filter((_, i) => peerFolds[i] === f);
    const foldCore = fitPeersCore(train, knobs);
    const innerNorm: number[] = [];
    for (let i = 0; i < train.length; i++) {
      const sub = train.filter((_, j) => j !== i);
      const subCore = fitPeersCore(sub, knobs);
      const pr = predictFromCore(train[i]!, snapshot.as_of, subCore, knobs);
      const cn = subCore.catAlphaMap.get(train[i]!.category ?? 'Uncategorized')?.peerCount ?? 0;
      const lv = protocolLeverage(train[i]!.tvl_usd, cn, subCore.refTvl, subCore.varLnTvl, subCore.peerCount, knobs.shrinkage_prior);
      innerNorm.push((Math.log(train[i]!.mcap_usd!) - Math.log(pr)) / lv);
    }
    const q10 = quantile(innerNorm, 0.10);
    const q90 = quantile(innerNorm, 0.90);
    for (const p of test) {
      const pr = predictFromCore(p, snapshot.as_of, foldCore, knobs);
      const cn = foldCore.catAlphaMap.get(p.category ?? 'Uncategorized')?.peerCount ?? 0;
      const lv = protocolLeverage(p.tvl_usd, cn, foldCore.refTvl, foldCore.varLnTvl, foldCore.peerCount, knobs.shrinkage_prior);
      const lo = pr * Math.exp(q10 * lv);
      const hi = pr * Math.exp(q90 * lv);
      if (p.mcap_usd! >= lo && p.mcap_usd! <= hi) covHit += 1;
      covTotal += 1;
    }
  }
  const p10P90Coverage = covTotal > 0 ? (covHit / covTotal) * 100 : 80;

  // 3. Blind 4-fold, 5x4-fold repeated, and 5x4-fold root-grouped cohort validation
  const cohortSet = snapshot.protocols.filter((p) => p.category !== 'CEX');
  const cohortFolds = makeStratifiedFolds(cohortSet, snapshot.as_of, 4);
  const repFoldsList = REPEATED_CV_SEEDS.map((s) => makeSeededStratifiedFolds(cohortSet, s, 4));
  const grpFoldsList = REPEATED_CV_SEEDS.map((s) => makeRootGroupedFolds(cohortSet, s, 4));
  const cohortLabels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const globalCohortRate = cohortLabels.reduce((s, v) => s + v, 0) / cohortLabels.length;
  const cohortBaseBrier = globalCohortRate * (1 - globalCohortRate);

  const cfgV2: CohortEvalConfig = {
    coreLam: knobs.cohort_l2_lambda,
    ohLam: knobs.cohort_l2_lambda,
    minChainCount: 8,
    verAny: false,
    useSibTok: false,
    useGbdt: false,
    logregWeight: 1.0,
    rootAll: false,
  };
  const cfgGrpL2: CohortEvalConfig = {
    coreLam: knobs.cohort_core_l2_lambda,
    ohLam: knobs.cohort_onehot_l2_lambda,
    minChainCount: 5,
    verAny: true,
    useSibTok: false,
    useGbdt: false,
    logregWeight: 1.0,
    rootAll: false,
  };
  // Core track: no label-derived sibling features (suite size, lineage, entity lexicon & chain-ecosystem/age features are label-free).
  const cfgNoSibEns: CohortEvalConfig = {
    ...cfgGrpL2,
    useGbdt: true,
    useKrr: true,
    logregWeight: knobs.cohort_logreg_weight,
    gbdtWeight: knobs.cohort_gbdt_weight,
    krrWeight: knobs.cohort_krr_weight,
    rootAll: true,
    useLineage: true,
    useLexicon: true,
    useEcoAge: true,
  };
  const cfgSibLin: CohortEvalConfig = {
    ...cfgGrpL2,
    useSibTok: true,
  };
  const cfgV3: CohortEvalConfig = {
    ...cfgSibLin,
    useGbdt: true,
    useKrr: true,
    logregWeight: knobs.cohort_logreg_weight,
    gbdtWeight: knobs.cohort_gbdt_weight,
    krrWeight: knobs.cohort_krr_weight,
    rootAll: true,
    useLineage: true,
    useLexicon: true,
    useEcoAge: true,
  };

  const asOf = snapshot.as_of;
  const allIdx = cohortLabels.map((_, i) => i);
  const boardSlugs = new Set(classifyProtocols(snapshot).candidates.map((c) => c.protocol.slug));
  // Bd = positives (token recorded) vs the no-token rows that can actually appear on the board.
  const bdIdx = allIdx.filter((i) => cohortLabels[i] === 1 || boardSlugs.has(cohortSet[i]!.slug));
  const wL = knobs.cohort_logreg_weight;
  const wG = knobs.cohort_gbdt_weight;
  const wK = knobs.cohort_krr_weight;

  const cohV1 = evalLegacyCohortSplit(cohortSet, cohortFolds, asOf);
  const cohV2 = evalCohortEnsemble(cohortSet, cohortFolds, asOf, cfgV2);

  const repV2 = evalRepeatedCohort(cohortSet, repFoldsList, asOf, cfgV2);
  const repGrpL2 = evalRepeatedCohort(cohortSet, repFoldsList, asOf, cfgGrpL2);
  const grpV2 = evalRepeatedCohort(cohortSet, grpFoldsList, asOf, cfgV2);
  const grpGrpL2 = evalRepeatedCohort(cohortSet, grpFoldsList, asOf, cfgGrpL2);

  const cfgNoSibPrev: CohortEvalConfig = {
    ...cfgGrpL2,
    useGbdt: true,
    useKrr: false,
    logregWeight: 0.75,
    rootAll: true,
    useLineage: true,
    useLexicon: true,
    useEcoAge: false,
  };

  // Core (sibling-label-free), ungated full, and gated two-model blend (production) OOF logits.
  // Also fuses the no-EcoAge ablation (`cfgNoSibPrev`) into pairsR/pairsG so stats & GBDT binning are shared.
  const pairB = evalCohortPairOof(cohortSet, cohortFolds, asOf, cfgNoSibEns, cfgV3);
  const coreB = pairB.core;
  const fullB = pairB.full;
  const pairsR = repFoldsList.map((f) => evalCohortPairOof(cohortSet, f, asOf, cfgNoSibEns, cfgV3, false, cfgNoSibPrev));
  const pairsG = grpFoldsList.map((f) => evalCohortPairOof(cohortSet, f, asOf, cfgNoSibEns, cfgV3, false, cfgNoSibPrev));
  const coreR = pairsR.map((p) => p.core);
  const fullR = pairsR.map((p) => p.full);
  const coreG = pairsG.map((p) => p.core);
  const fullG = pairsG.map((p) => p.full);

  const sibMaskB = hasTrainSiblingMask(cohortSet, cohortFolds, 4);
  const sibMasksR = repFoldsList.map((f) => hasTrainSiblingMask(cohortSet, f, 4));
  const sibMasksG = grpFoldsList.map((f) => hasTrainSiblingMask(cohortSet, f, 4));
  const gatedB = gateCohortOof(fullB, coreB, sibMaskB, COHORT_GATE_SIB_WEIGHT);
  const gatedR = fullR.map((o, k) => gateCohortOof(o, coreR[k]!, sibMasksR[k]!, COHORT_GATE_SIB_WEIGHT));
  const gatedG = fullG.map((o, k) => gateCohortOof(o, coreG[k]!, sibMasksG[k]!, COHORT_GATE_SIB_WEIGHT));

  const cohFinalZ = blendLogit(gatedB, wL, wG, wK);
  const cohFinal = { auc: computeRocAuc(cohFinalZ, cohortLabels), brier: brierOf(cohFinalZ, cohortLabels) };
  const coreBZ = blendLogit(coreB, wL, wG, wK);
  const coreBAuc = computeRocAuc(coreBZ, cohortLabels);
  const coreBBrier = brierOf(coreBZ, cohortLabels);
  const coreBBd = aucOver(coreBZ, cohortLabels, bdIdx);
  const fullBBd = aucOver(cohFinalZ, cohortLabels, bdIdx);

  // Held-out 10-decile calibration, ECE & decision-grade OOF precision/lift on blind 4-fold probabilities (read-only audit).
  const calOrder = cohFinalZ
    .map((z, idx) => ({ p: clamp(sigmoid(z), 0.02, 0.98), y: cohortLabels[idx]!, idx }))
    .sort((a, b) => a.p - b.p || a.idx - b.idx);
  const cohortCalDeciles: CalibrationDecile[] = [];
  let cohortCv4Ece = 0;
  for (let d = 0; d < 10; d++) {
    const lo = Math.floor((d * calOrder.length) / 10);
    const hi = Math.floor(((d + 1) * calOrder.length) / 10);
    const binN = hi - lo;
    let sumP = 0;
    let sumY = 0;
    for (let k = lo; k < hi; k++) {
      sumP += calOrder[k]!.p;
      sumY += calOrder[k]!.y;
    }
    const meanP = binN > 0 ? sumP / binN : 0;
    const meanY = binN > 0 ? sumY / binN : 0;
    cohortCv4Ece += (binN / calOrder.length) * Math.abs(meanP - meanY);
    cohortCalDeciles.push({
      decile: d + 1,
      n: binN,
      pred_pct: roundTo(meanP * 100, 1),
      obs_pct: roundTo(meanY * 100, 1),
    });
  }
  const top100N = Math.min(100, calOrder.length);
  let top100Pos = 0;
  for (let k = calOrder.length - top100N; k < calOrder.length; k++) top100Pos += calOrder[k]!.y;
  const cohortCv4P100 = top100N > 0 ? (top100Pos / top100N) * 100 : 0;
  const cohortCv4D10 = cohortCalDeciles[9]?.obs_pct ?? 0;
  const cohortCv4D1 = cohortCalDeciles[0]?.obs_pct ?? 0;
  const cohortCv4D10Lift = globalCohortRate > 0 ? (cohortCv4D10 / 100) / globalCohortRate : 1;

  // Held-out OOF decision-value backtest on all n=702 non-CEX protocols vs naive baselines (zero leakage).
  const d10N = Math.floor(cohortSet.length / 10);
  const evalDecisionStrat = (strategy: string, scores: readonly number[]): DecisionStrategyRow => {
    const ord = scores
      .map((s, idx) => ({ s, y: cohortLabels[idx]!, idx }))
      .sort((a, b) => b.s - a.s || a.idx - b.idx);
    const hits = (k: number): number => {
      let c = 0;
      const lim = Math.min(k, ord.length);
      for (let i = 0; i < lim; i++) c += ord[i]!.y;
      return c;
    };
    const d10H = hits(d10N);
    return {
      strategy,
      auc: roundTo(computeRocAuc(scores, cohortLabels), 3),
      top50_hits: hits(50),
      d10_hits: d10H,
      d10_n: d10N,
      top100_hits: hits(100),
      top200_hits: hits(200),
      d10_lift: roundTo(d10N > 0 && globalCohortRate > 0 ? d10H / d10N / globalCohortRate : 1, 2),
    };
  };
  const decisionCohortRows: DecisionStrategyRow[] = [
    evalDecisionStrat('Radar 3-Family OOF (Gated)', cohFinalZ),
    evalDecisionStrat('Radar Core OOF (Unseen Suites)', coreBZ),
    evalDecisionStrat(
      'Age-Only (Oldest Listed)',
      cohortSet.map((p) => ageInDays(asOf, p.listed_at) ?? -1),
    ),
    evalDecisionStrat(
      'TVL-Ranked (Largest TVL)',
      cohortSet.map((p) => p.tvl_usd),
    ),
    {
      strategy: 'Random Pick (Base Rate)',
      auc: 0.5,
      top50_hits: roundTo(50 * globalCohortRate, 1),
      d10_hits: roundTo(d10N * globalCohortRate, 1),
      d10_n: d10N,
      top100_hits: roundTo(100 * globalCohortRate, 1),
      top200_hits: roundTo(200 * globalCohortRate, 1),
      d10_lift: 1.0,
    },
  ];

  // Held-out Expected-Value capture on n=419 non-CEX protocols with observed MCap (119 live MCap peers + 300 no-token $0).
  // Live peers use LOOCV valuation predictions + blind-4F OOF odds; no-token rows use peer-only core valuation + blind-4F OOF odds.
  const looPredBySlug = new Map<string, number>();
  peers.forEach((p, idx) => looPredBySlug.set(p.slug, looPreds[idx]!));
  const evPool: { p: SnapshotProtocol; mcap: number; isLive: number; evFull: number; evCore: number; tvl: number; flat: number }[] = [];
  let evTotalMcap = 0;
  for (let i = 0; i < cohortSet.length; i++) {
    const p = cohortSet[i]!;
    const isNoTok = recordsNoToken(p);
    const hasMcap = !isNoTok && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0;
    if (!isNoTok && !hasMcap) continue;
    const obsMcap = hasMcap ? p.mcap_usd! : 0;
    evTotalMcap += obsMcap;
    const valOof = hasMcap ? looPredBySlug.get(p.slug)! : predictFromCore(p, asOf, core, knobs);
    const pFull = clamp(sigmoid(cohFinalZ[i]!), 0.02, 0.98);
    const pCore = clamp(sigmoid(coreBZ[i]!), 0.02, 0.98);
    const ageD = ageInDays(asOf, p.listed_at) ?? 365;
    const gCl = clamp(p.change_7d ?? 0, -60, 120);
    const flatVal = Math.max(1, p.tvl_usd * 0.25 * (1 + (gCl / 100) * 0.5) * (0.6 + (Math.min(ageD, 1095) / 1095) * 0.4));
    evPool.push({ p, mcap: obsMcap, isLive: hasMcap ? 1 : 0, evFull: valOof * pFull, evCore: valOof * pCore, tvl: p.tvl_usd, flat: flatVal });
  }
  const evalEvStrat = (strategy: string, scoreOf: (e: (typeof evPool)[number]) => number): EvCaptureRow => {
    const ord = evPool
      .map((e, idx) => ({ s: scoreOf(e), e, idx }))
      .sort((a, b) => b.s - a.s || a.idx - b.idx);
    const sliceStats = (k: number) => {
      let hits = 0;
      let mcap = 0;
      const lim = Math.min(k, ord.length);
      for (let i = 0; i < lim; i++) {
        hits += ord[i]!.e.isLive;
        mcap += ord[i]!.e.mcap;
      }
      return { hits, share: evTotalMcap > 0 ? roundTo((mcap / evTotalMcap) * 100, 1) : 0 };
    };
    const s30 = sliceStats(30);
    const s50 = sliceStats(50);
    return {
      strategy,
      top30_live_hits: s30.hits,
      top50_live_hits: s50.hits,
      top30_mcap_share_pct: s30.share,
      top50_mcap_share_pct: s50.share,
    };
  };
  const decisionEvRows: EvCaptureRow[] = [
    evalEvStrat('Radar EV (OOF Val × OOF Odds)', (e) => e.evFull),
    evalEvStrat('Radar Core EV (No Sibling)', (e) => e.evCore),
    evalEvStrat('TVL-Ranked (Largest TVL)', (e) => e.tvl),
    evalEvStrat('Flat 0.25x TVL Baseline', (e) => e.flat),
  ];

  // Cross-seed & 3-family OOF rank stability (computed directly from existing 5x4F runs, zero extra fits).
  const seedBlends = gatedR.map((o) => blendLogit(o, wL, wG, wK));
  const seedRhos: number[] = [];
  for (let a = 0; a < seedBlends.length; a++) {
    for (let b = a + 1; b < seedBlends.length; b++) {
      seedRhos.push(spearmanCorrelation(seedBlends[a]!, seedBlends[b]!));
    }
  }
  const oddsSeedMeanRho = seedRhos.length > 0 ? roundTo(seedRhos.reduce((s, v) => s + v, 0) / seedRhos.length, 4) : 1;
  const famPairLK = roundTo(spearmanCorrelation(gatedB.zL, gatedB.zK), 4);
  const famPairLG = roundTo(spearmanCorrelation(gatedB.zL, gatedB.zG), 4);
  const famPairGK = roundTo(spearmanCorrelation(gatedB.zG, gatedB.zK), 4);
  const famMeanRho = roundTo((famPairLK + famPairLG + famPairGK) / 3, 4);
  const cohortSensitivityRows: SensitivityRow[] = [
    {
      perturbation: 'Odds CV Seed Split Variation (5×4F)',
      scope: `n=${cohortSet.length} OOF odds`,
      spearman_rho: oddsSeedMeanRho,
      detail: `Mean pairwise ρ across 10 seed pairs (min ${roundTo(Math.min(...seedRhos), 3)})`,
    },
    {
      perturbation: '3-Family Cross-Architecture Agreement',
      scope: `n=${cohortSet.length} OOF odds`,
      spearman_rho: famMeanRho,
      detail: `LogReg–KRR ${famPairLK.toFixed(3)} · LogReg–GBDT ${famPairLG.toFixed(3)} · GBDT–KRR ${famPairGK.toFixed(3)}`,
    },
  ];

  const repFinal = summarizeOof(gatedR, cohortLabels, bdIdx, wL, wG, wK);
  const grpFinal = summarizeOof(gatedG, cohortLabels, bdIdx, wL, wG, wK);
  const repUngated = summarizeOof(fullR, cohortLabels, bdIdx, wL, wG, wK);
  const grpUngated = summarizeOof(fullG, cohortLabels, bdIdx, wL, wG, wK);
  const repNoSibEns = summarizeOof(coreR, cohortLabels, bdIdx, wL, wG, wK);
  const grpNoSibEns = summarizeOof(coreG, cohortLabels, bdIdx, wL, wG, wK);
  const corePrevR = summarizeOof(pairsR.map((p) => p.prev!), cohortLabels, bdIdx, 0.75, 0.25, 0);
  const corePrevG = summarizeOof(pairsG.map((p) => p.prev!), cohortLabels, bdIdx, 0.75, 0.25, 0);
  // cfgNoSibEco2 uses the exact same LogReg (zL) and GBDT (zG) as cfgNoSibEns (coreR/coreG), just blended 0.75/0.25/0.
  const coreEco2R = summarizeOof(coreR, cohortLabels, bdIdx, 0.75, 0.25, 0);
  const coreEco2G = summarizeOof(coreG, cohortLabels, bdIdx, 0.75, 0.25, 0);
  const coreLogitR = summarizeOof(coreR, cohortLabels, bdIdx, 1, 0, 0);
  const coreGbdtR = summarizeOof(coreR, cohortLabels, bdIdx, 0, 1, 0);
  const coreKrrR = summarizeOof(coreR, cohortLabels, bdIdx, 0, 0, 1);
  const coreLogitG = summarizeOof(coreG, cohortLabels, bdIdx, 1, 0, 0);
  const coreGbdtG = summarizeOof(coreG, cohortLabels, bdIdx, 0, 1, 0);
  const coreKrrG = summarizeOof(coreG, cohortLabels, bdIdx, 0, 0, 1);

  // In-sample vs cross-fit scoring simulation (gated production track): held-out no-token rows retrained on with label 0.
  const negIdx = bdIdx.filter((i) => cohortLabels[i] === 0);
  const metaAll = cohortGlobalMetaOf(cohortSet, asOf);
  const rootNAll = metaAll.rootN;
  const boardWithSib = negIdx.filter((i) => {
    const r = cohortSet[i]!.slug.split('-')[0] ?? '';
    return r.length >= 4 && (rootNAll.get(r) ?? 0) >= 2;
  }).length;
  const inAuc: number[] = [];
  const outAuc: number[] = [];
  const shifts: number[] = [];
  const rhos: number[] = [];
  repFoldsList.forEach((folds, k) => {
    const inPair = evalCohortPairOof(cohortSet, folds, asOf, cfgNoSibEns, cfgV3, true);
    const zIn = blendLogit(gateCohortOof(inPair.full, inPair.core, sibMasksR[k]!, COHORT_GATE_SIB_WEIGHT), wL, wG, wK);
    const zOut = blendLogit(gatedR[k]!, wL, wG, wK);
    inAuc.push(computeRocAuc(zIn, cohortLabels));
    outAuc.push(computeRocAuc(zOut, cohortLabels));
    shifts.push(negIdx.reduce((sum, i) => sum + sigmoid(zIn[i]!) - sigmoid(zOut[i]!), 0) / negIdx.length);
    rhos.push(
      spearmanCorrelation(
        negIdx.map((i) => zIn[i]!),
        negIdx.map((i) => zOut[i]!),
      ),
    );
  });
  const avg = (a: number[]): number => a.reduce((x, y) => x + y, 0) / a.length;

  // Fit full-snapshot members (fallback for rows outside cohort) and cross-fitted gated board scores.
  const fullStats = computeCohortStats(cohortSet, cohortLabels, asOf, cfgV3.minChainCount, metaAll);
  const fullInner = buildInnerOofCache(cohortSet, cohortLabels, asOf, cfgV3.minChainCount, metaAll, 777);
  const { core: coreMembers, full: fullMembers } = fitCohortMembersPair(
    cohortSet,
    cohortLabels,
    asOf,
    cfgNoSibEns,
    cfgV3,
    metaAll,
    777,
    fullStats,
    fullInner,
  );
  const fullW = fullMembers.weights;
  const fullGbdtModels = fullMembers.gbdt ?? [];
  const fullKrrModel = fullMembers.krr;
  const coreW = coreMembers.weights;
  const coreGbdtModels = coreMembers.gbdt ?? [];
  const coreKrrModel = coreMembers.krr;
  const crossfitDetail = crossFitCohortLogits(cohortSet, asOf, cfgV3, cfgNoSibEns, COHORT_GATE_SIB_WEIGHT);
  const fullTrainSlugs = new Set(cohortSet.map((p) => p.slug));

  // Age-bucket summary table for transparent reporting
  const AGE_PRIOR = 5;
  const ageCounts = new Map<string, { total: number; tok: number }>();
  for (const p of cohortSet) {
    const b = ageBucketOf(ageInDays(snapshot.as_of, p.listed_at));
    const entry = ageCounts.get(b) ?? { total: 0, tok: 0 };
    entry.total += 1;
    entry.tok += recordsNoToken(p) ? 0 : 1;
    ageCounts.set(b, entry);
  }
  const cohortAgeRates: Record<string, AgeCohortRate> = {};
  for (const bucket of ['<6m', '6-12m', '1-2y', '2-3y', '3y+', 'unknown']) {
    const e = ageCounts.get(bucket) ?? { total: 0, tok: 0 };
    cohortAgeRates[bucket] = {
      bucket,
      total: e.total,
      with_token: e.tok,
      smoothed_rate: roundTo((e.tok + AGE_PRIOR * globalCohortRate) / (e.total + AGE_PRIOR), 4),
    };
  }

  // 4. Live blind 4-fold ablation audit for Methodology keep/drop table
  const v1Knobs: ModelKnobs = {
    ...knobs,
    growth_weight: 0.25,
    growth_min_pct: -50,
    growth_max_pct: 100,
    maturity_base: 0.78,
    maturity_span: 0.32,
    breadth_per_chain: 0.025,
    shrinkage_prior: 6,
  };
  const v1Cv4 = evalValuationSplit(peers, peerFolds, snapshot.as_of, v1Knobs, true);
  const noGrowthCv4 = evalValuationSplit(peers, peerFolds, snapshot.as_of, { ...knobs, growth_weight: 0 }, false);
  const withMatCv4 = evalValuationSplit(
    peers,
    peerFolds,
    snapshot.as_of,
    { ...knobs, maturity_base: 0.78, maturity_span: 0.32 },
    false,
  );
  const withBreadthCv4 = evalValuationSplit(
    peers,
    peerFolds,
    snapshot.as_of,
    { ...knobs, breadth_per_chain: 0.025 },
    false,
  );
  const k6Cv4 = evalValuationSplit(peers, peerFolds, snapshot.as_of, { ...knobs, shrinkage_prior: 6 }, false);
  const v1Loo = evalValuationLoocv(peers, snapshot.as_of, v1Knobs, true);
  const k6Loo = evalValuationLoocv(peers, snapshot.as_of, { ...knobs, shrinkage_prior: 6 }, false);
  const noGrowthLoo = evalValuationLoocv(peers, snapshot.as_of, { ...knobs, growth_weight: 0 }, false);
  const withMatLoo = evalValuationLoocv(
    peers,
    snapshot.as_of,
    { ...knobs, maturity_base: 0.78, maturity_span: 0.32 },
    false,
  );
  const withBreadthLoo = evalValuationLoocv(
    peers,
    snapshot.as_of,
    { ...knobs, breadth_per_chain: 0.025 },
    false,
  );

  const log3 = Math.log10(3);
  const looMed = median(looErrs);
  const looMean = looErrs.reduce((s, v) => s + v, 0) / looErrs.length;
  const looW3xCount = looErrs.filter((e) => e <= log3).length;
  const looW3x = (looW3xCount / looErrs.length) * 100;
  const baseW3x = (baseErrs.filter((e) => e <= log3).length / baseErrs.length) * 100;

  const ablationDecisions: AblationRecord[] = [
    {
      target: 'valuation',
      feature: 'Joint Huber-IRLS scale curve (vs OLS fixed effects)',
      decision: 'UPGRADE',
      cv4_metric: `4F med ${v1Cv4.med.toFixed(3)} -> ${cv4Val.med.toFixed(3)}`,
      loocv_or_brier: `LOOCV med ${v1Loo.med.toFixed(3)} -> ${looMed.toFixed(3)}`,
      rationale: 'Downweights MCap/TVL outliers and estimates scale elasticity jointly with shrunk category effects.',
    },
    {
      target: 'valuation',
      feature: 'Empirical-Bayes shrinkage prior k=8, min 3 peers (vs k=6)',
      decision: 'UPGRADE',
      cv4_metric: `4F w3x ${k6Cv4.w3x.toFixed(1)}% -> ${cv4Val.w3x.toFixed(1)}%`,
      loocv_or_brier: `LOOCV w3x ${k6Loo.w3x.toFixed(1)}% -> ${looW3x.toFixed(1)}%`,
      rationale: 'Stronger Empirical-Bayes pooling tightens small-category variance while preserving clean fallback.',
    },
    {
      target: 'valuation',
      feature: '7d TVL momentum multiplier (w=0.10 on [-30%,+60%])',
      decision: 'KEEP',
      cv4_metric: `4F w3x ${noGrowthCv4.w3x.toFixed(1)}% -> ${cv4Val.w3x.toFixed(1)}%`,
      loocv_or_brier: `LOOCV med ${noGrowthLoo.med.toFixed(3)} -> ${looMed.toFixed(3)}`,
      rationale: 'Tight clamps retain recent growth signal without noisy tail extrapolation (max +/-3% to +6% effect).',
    },
    {
      target: 'valuation',
      feature: 'Age maturity multiplier in valuation (0.78x-1.10x)',
      decision: 'DROP',
      cv4_metric: `4F mean ${cv4Val.mean.toFixed(3)} vs ${withMatCv4.mean.toFixed(3)}`,
      loocv_or_brier: `LOOCV mean ${looMean.toFixed(3)} vs ${withMatLoo.mean.toFixed(3)}`,
      rationale: 'Age predicts whether a protocol records a token (kept in cohort model), not conditional MCap/TVL.',
    },
    {
      target: 'valuation',
      feature: 'Chain breadth bonus in valuation (+2.5%/chain)',
      decision: 'DROP',
      cv4_metric: `4F w3x ${cv4Val.w3x.toFixed(1)}% vs ${withBreadthCv4.w3x.toFixed(1)}%`,
      loocv_or_brier: `LOOCV med ${looMed.toFixed(3)} vs ${withBreadthLoo.med.toFixed(3)}`,
      rationale: 'Chain count lifts cohort token share but adds valuation noise once TVL and category are controlled.',
    },
    {
      target: 'cohort',
      feature: 'Grouped L2 regularization (core=2, one-hot=6) + chain/version flags',
      decision: 'UPGRADE',
      cv4_metric: `5x4F ${repV2.meanAuc.toFixed(3)} -> ${repGrpL2.meanAuc.toFixed(3)}`,
      loocv_or_brier: `Root-Grp ${grpV2.meanAuc.toFixed(3)} -> ${grpGrpL2.meanAuc.toFixed(3)}`,
      rationale: 'Lower core penalty preserves age-spline signal while stronger one-hot penalty curbs chain variance.',
    },
    {
      target: 'cohort',
      feature: 'Dynamic own-chain flag, chain ecosystem size & <6m regime (4 label-free)',
      decision: 'UPGRADE',
      cv4_metric: `Core 5x4F ${corePrevR.meanAuc.toFixed(3)} -> ${coreEco2R.meanAuc.toFixed(3)} (Bd ${coreEco2R.meanBd.toFixed(3)})`,
      loocv_or_brier: `Core Root-Grp ${corePrevG.meanAuc.toFixed(3)} -> ${coreEco2G.meanAuc.toFixed(3)} (Brier ${coreEco2R.meanBrier.toFixed(4)})`,
      rationale: 'Fold-computed chain ecosystem sizes, dynamic own-chain flag, and <6m cohort indicator separate niche-chain & early protocols cleanly.',
    },
    {
      target: 'cohort',
      feature: '3-family ensemble: 55% LogReg + 20% Newton-GBDT + 25% Exact RBF Kernel Ridge',
      decision: 'UPGRADE',
      cv4_metric: `Core 5x4F ${coreEco2R.meanAuc.toFixed(3)} -> ${repNoSibEns.meanAuc.toFixed(3)} (KRR solo ${coreKrrR.meanAuc.toFixed(3)})`,
      loocv_or_brier: `Core Root-Grp ${coreEco2G.meanAuc.toFixed(3)} -> ${grpNoSibEns.meanAuc.toFixed(3)} (Brier ${repNoSibEns.meanBrier.toFixed(4)})`,
      rationale: 'Exact Cholesky RBF Kernel Ridge captures smooth nonlinear feature interactions, lifting both stratified and unseen-suite AUC & Brier.',
    },
    {
      target: 'cohort',
      feature: 'Compact 2-feature sibling encoding + gated two-model blend (core if 0 train siblings)',
      decision: 'UPGRADE',
      cv4_metric: `5x4F ${repUngated.meanAuc.toFixed(3)} -> ${repFinal.meanAuc.toFixed(3)} (Bd ${repFinal.meanBd.toFixed(3)})`,
      loocv_or_brier: `Root-Grp ${grpUngated.meanAuc.toFixed(3)} -> ${grpFinal.meanAuc.toFixed(3)} (Brier ${repFinal.meanBrier.toFixed(4)})`,
      rationale: 'Inner 5-fold OOF sibling encoding prevents leakage while the sibling gate routes unseen suites to the label-free core model.',
    },
    {
      target: 'cohort',
      feature: 'Cross-fitted board scoring (K=10 folds x 10 partitions)',
      decision: 'UPGRADE',
      cv4_metric: `Removes +${(avg(inAuc) - avg(outAuc)).toFixed(3)} in-sample AUC bias`,
      loocv_or_brier: `Board shift ${(avg(shifts) * 100).toFixed(1)}pp, rank rho ${avg(rhos).toFixed(3)}`,
      rationale: 'Every board row is scored only by models that never trained on its label, matching held-out CV calibration.',
    },
    {
      target: 'cohort',
      feature: 'Rejected alternatives (Platt/isotonic cal, kNN/NB, wrapper slopes, pairwise ranker, hier-EB val)',
      decision: 'DROP',
      cv4_metric: 'Failed paired CV / Brier / nested-CV gates',
      loocv_or_brier: 'No net lift on unseen-suite or LOOCV',
      rationale: 'Platt/isotonic calibration, kNN/NB, wrapper slopes, chain-flow, pairwise ranking, and hierarchical-EB valuation failed strict held-out gates; gecko_id/symbol excluded as target leaks.',
    },
  ];

  return {
    version: MODEL_VERSION,
    knobs,
    beta: roundTo(core.beta, 4),
    beta_se: betaSe,
    beta_ci90: betaCi90,
    ref_tvl_usd: Math.round(core.refTvl),
    var_ln_tvl: roundTo(core.varLnTvl, 4),
    global_log_alpha: roundTo(core.globalLogAlpha, 6),
    global_mult_at_ref: roundTo(globalMultAtRef, 4),
    global_mult_se: globalMultSe,
    global_mult_ci90: globalMultCi90,
    global_raw_median_ratio: roundTo(globalRawMedian, 4),
    boot_replicates: BOOT_REPLICATES,
    p10_norm_z: roundTo(p10NormZ, 4),
    p90_norm_z: roundTo(p90NormZ, 4),
    category_multiples: categoryMultiples,
    cohort_global_rate: roundTo(globalCohortRate, 4),
    cohort_age_rates: cohortAgeRates,
    cohort_model: {
      stats: fullStats,
      weights: fullW.map((v) => roundTo(v, 6)),
      gbdt_models: fullGbdtModels,
      krr_model: fullKrrModel,
      core_weights: coreW.map((v) => roundTo(v, 6)),
      core_gbdt_models: coreGbdtModels,
      core_krr_model: coreKrrModel,
      gate_sib_weight: COHORT_GATE_SIB_WEIGHT,
      logreg_weight: knobs.cohort_logreg_weight,
      gbdt_weight: knobs.cohort_gbdt_weight,
      krr_weight: knobs.cohort_krr_weight,
      train_slugs: fullTrainSlugs,
      crossfit_detail: crossfitDetail,
    },
    boot_cores: bootCores,
    validation: {
      peer_count: peers.length,
      cohort_count: cohortSet.length,
      cv4_median_log10_err: roundTo(cv4Val.med, 3),
      cv4_mean_log10_err: roundTo(cv4Val.mean, 3),
      cv4_within_3x_pct: roundTo(cv4Val.w3x, 1),
      cv4_spearman_rho: roundTo(cv4Val.rho, 3),
      loocv_median_log10_err: roundTo(looMed, 3),
      loocv_mean_log10_err: roundTo(looMean, 3),
      loocv_within_3x_pct: roundTo(looW3x, 1),
      loocv_within_3x_count: looW3xCount,
      loocv_spearman_rho: roundTo(spearmanCorrelation(looPreds, looActuals), 3),
      baseline_median_log10_err: roundTo(median(baseErrs), 3),
      baseline_mean_log10_err: roundTo(baseErrs.reduce((s, v) => s + v, 0) / baseErrs.length, 3),
      baseline_within_3x_pct: roundTo(baseW3x, 1),
      p10_p90_cv_coverage_pct: roundTo(p10P90Coverage, 1),
      p10_p90_cv_hits: covHit,
      cohort_cv4_auc: roundTo(cohFinal.auc, 3),
      cohort_cv4_brier: roundTo(cohFinal.brier, 4),
      cohort_cv4_ece: roundTo(cohortCv4Ece, 4),
      cohort_cv4_p100_pct: roundTo(cohortCv4P100, 1),
      cohort_cv4_d10_pct: roundTo(cohortCv4D10, 1),
      cohort_cv4_d10_lift: roundTo(cohortCv4D10Lift, 2),
      cohort_cv4_d1_pct: roundTo(cohortCv4D1, 1),
      cohort_base_brier: roundTo(cohortBaseBrier, 4),
      cohort_brier_skill_pct: roundTo((1 - cohFinal.brier / cohortBaseBrier) * 100, 1),
      cohort_core_cv4_brier: roundTo(coreBBrier, 4),
      cohort_core_rep5x4_brier: roundTo(repNoSibEns.meanBrier, 4),
      cohort_cal_deciles: cohortCalDeciles,
      cohort_v1_cv4_auc: roundTo(cohV1.auc, 3),
      cohort_v2_cv4_auc: roundTo(cohV2.auc, 3),
      cohort_rep5x4_auc: roundTo(repFinal.meanAuc, 3),
      cohort_rep5x4_auc_std: roundTo(repFinal.stdAuc, 4),
      cohort_rep5x4_brier: roundTo(repFinal.meanBrier, 4),
      cohort_rep5x4_brier_skill_pct: roundTo((1 - repFinal.meanBrier / cohortBaseBrier) * 100, 1),
      cohort_group5x4_auc: roundTo(grpFinal.meanAuc, 3),
      cohort_nosib_rep5x4_auc: roundTo(repNoSibEns.meanAuc, 3),
      cohort_core_cv4_auc: roundTo(coreBAuc, 3),
      cohort_core_rep5x4_auc_std: roundTo(repNoSibEns.stdAuc, 4),
      cohort_core_group5x4_auc: roundTo(grpNoSibEns.meanAuc, 3),
      cohort_core_logit_rep5x4_auc: roundTo(coreLogitR.meanAuc, 3),
      cohort_core_gbdt_rep5x4_auc: roundTo(coreGbdtR.meanAuc, 3),
      cohort_core_krr_rep5x4_auc: roundTo(coreKrrR.meanAuc, 3),
      cohort_core_logit_group5x4_auc: roundTo(coreLogitG.meanAuc, 3),
      cohort_core_gbdt_group5x4_auc: roundTo(coreGbdtG.meanAuc, 3),
      cohort_core_krr_group5x4_auc: roundTo(coreKrrG.meanAuc, 3),
      cohort_bd_cv4_auc: roundTo(fullBBd, 3),
      cohort_bd_rep5x4_auc: roundTo(repFinal.meanBd, 3),
      cohort_bd_group5x4_auc: roundTo(grpFinal.meanBd, 3),
      cohort_core_bd_cv4_auc: roundTo(coreBBd, 3),
      cohort_core_bd_rep5x4_auc: roundTo(repNoSibEns.meanBd, 3),
      cohort_core_bd_group5x4_auc: roundTo(grpNoSibEns.meanBd, 3),
      cohort_board_negatives: negIdx.length,
      cohort_board_with_sibling: boardWithSib,
      cohort_ungated_rep5x4_auc: roundTo(repUngated.meanAuc, 3),
      cohort_ungated_group5x4_auc: roundTo(grpUngated.meanAuc, 3),
      cohort_gate_sib_weight: COHORT_GATE_SIB_WEIGHT,
      cohort_insample_auc_inflation: roundTo(avg(inAuc) - avg(outAuc), 3),
      cohort_insample_mean_shift_pct: roundTo(avg(shifts) * 100, 1),
      cohort_insample_rank_rho: roundTo(avg(rhos), 3),
      crossfit_folds: CROSSFIT_FOLDS,
      crossfit_partitions: CROSSFIT_SEEDS.length,
      decision_cohort_rows: decisionCohortRows,
      decision_ev_n: evPool.length,
      decision_ev_total_mcap_usd: Math.round(evTotalMcap),
      decision_ev_rows: decisionEvRows,
      sensitivity_rows: cohortSensitivityRows,
      board_boot_mean_rho: 1,
      board_beta20_min_rho: 1,
      odds_seed_mean_rho: oddsSeedMeanRho,
      odds_family_med_spread_pp: 0,
      ablation_decisions: ablationDecisions,
    },
  };
}

/** Score a single pre-token protocol from the fitted empirical model. */
export function scoreProtocol(
  protocol: SnapshotProtocol,
  asOf: string,
  fitted: FittedModel,
): {
  age_days: number | null;
  implied_value_usd: number;
  value_low_usd: number;
  value_high_usd: number;
  cohort_token_rate: number;
  odds_low: number;
  odds_high: number;
  odds_logreg: number;
  odds_gbdt: number;
  odds_krr: number;
  odds_sd: number;
  uses_sib_gate: boolean;
  cohort_weighted_usd: number;
  valuation: ValuationBreakdown;
} {
  const k = fitted.knobs;
  const cat = protocol.category ?? 'Uncategorized';
  const catFit = fitted.category_multiples[cat];
  const usedCat = catFit !== undefined && catFit.uses_category;
  const catMultAtRef = usedCat ? catFit.shrunk_mult_at_ref : fitted.global_mult_at_ref;
  const catPeerCount = catFit !== undefined ? catFit.peer_count : 0;

  const scaleFactor = Math.pow(Math.max(1, protocol.tvl_usd) / fitted.ref_tvl_usd, fitted.beta - 1);
  const growthPct = clamp(protocol.change_7d ?? 0, k.growth_min_pct, k.growth_max_pct);
  const growthMult = 1 + (growthPct / 100) * k.growth_weight;

  const age = ageInDays(asOf, protocol.listed_at);
  const effAge = age ?? k.unknown_age_days;
  const maturityMult =
    k.maturity_base + (Math.min(effAge, k.maturity_cap_days) / k.maturity_cap_days) * k.maturity_span;

  const extraChains = Math.min(Math.max(0, protocol.chains.length - 1), k.breadth_max_extra);
  const breadthMult = 1 + extraChains * k.breadth_per_chain;

  const rawImplied = protocol.tvl_usd * catMultAtRef * scaleFactor * growthMult * maturityMult * breadthMult;
  const implied = Math.max(1, Math.min(100_000_000_000_000, Math.round(rawImplied)));

  const lev = protocolLeverage(
    protocol.tvl_usd,
    catPeerCount,
    fitted.ref_tvl_usd,
    fitted.var_ln_tvl,
    fitted.validation.peer_count,
    k.shrinkage_prior,
  );
  const valueLow = Math.max(1, Math.min(implied, Math.round(implied * Math.exp(fitted.p10_norm_z * lev))));
  const valueHigh = Math.max(
    implied,
    Math.min(100_000_000_000_000, Math.round(implied * Math.exp(fitted.p90_norm_z * lev))),
  );

  const oddsInfo = predictCohortOddsDetail(protocol, asOf, fitted.cohort_model, k);
  const cohortRate = oddsInfo.rate;
  const cohortWeighted = Math.max(1, Math.round(implied * cohortRate));

  return {
    age_days: age,
    implied_value_usd: implied,
    value_low_usd: valueLow,
    value_high_usd: valueHigh,
    cohort_token_rate: cohortRate,
    odds_low: oddsInfo.odds_low,
    odds_high: oddsInfo.odds_high,
    odds_logreg: oddsInfo.odds_logreg,
    odds_gbdt: oddsInfo.odds_gbdt,
    odds_krr: oddsInfo.odds_krr,
    odds_sd: oddsInfo.odds_sd,
    uses_sib_gate: oddsInfo.uses_sib_gate,
    cohort_weighted_usd: cohortWeighted,
    valuation: {
      cat_mult_at_ref: roundTo(catMultAtRef, 4),
      cat_peer_count: catPeerCount,
      used_category_fit: usedCat,
      scale_factor: roundTo(scaleFactor, 4),
      growth_pct: roundTo(growthPct, 2),
      growth_mult: roundTo(growthMult, 4),
      maturity_mult: roundTo(maturityMult, 4),
      breadth_mult: roundTo(breadthMult, 4),
      leverage: roundTo(lev, 4),
      effective_multiple: roundTo(implied / Math.max(1, protocol.tvl_usd), 4),
    },
  };
}

// ---------------------------------------------------------------------------
// Explicit Farm Economics & 7-Step Farm Plan Generator
// ---------------------------------------------------------------------------

interface ChainGasProfile {
  unit: string;
  setupMin: number;
  setupMax: number;
  txMin: number;
  txMax: number;
  weeklyMin: number;
  weeklyMax: number;
  setup: string;
  tx: string;
  weekly: string;
}

const ULTRA_LOW_FEE_CHAINS = new Set([
  'solana',
  'sui',
  'aptos',
  'ton',
  'tron',
  'near',
  'stellar',
  'hyperliquid l1',
  'monad',
  'proton',
  'algorand',
  'sei',
]);

/** Chain-aware gas profile with numeric USD fee bands for campaign economics. */
function chainGasProfile(chain: string): ChainGasProfile {
  const lc = chain.toLowerCase();
  if (lc === 'ethereum') {
    return {
      unit: 'ETH gas',
      setupMin: 15,
      setupMax: 25,
      txMin: 8,
      txMax: 18,
      weeklyMin: 6,
      weeklyMax: 12,
      setup: '$15-$25 ETH gas',
      tx: '$8-$18 ETH gas',
      weekly: '$6-$12 ETH gas/wk',
    };
  }
  if (lc === 'bitcoin') {
    return {
      unit: 'BTC fee',
      setupMin: 8,
      setupMax: 15,
      txMin: 5,
      txMax: 12,
      weeklyMin: 4,
      weeklyMax: 8,
      setup: '$8-$15 BTC fee',
      tx: '$5-$12 BTC fee',
      weekly: '$4-$8 BTC fee/wk',
    };
  }
  if (ULTRA_LOW_FEE_CHAINS.has(lc)) {
    return {
      unit: 'native gas',
      setupMin: 0.25,
      setupMax: 1,
      txMin: 0.05,
      txMax: 0.25,
      weeklyMin: 0.15,
      weeklyMax: 0.5,
      setup: '$0.25-$1 native gas',
      tx: '$0.05-$0.25 gas',
      weekly: '$0.15-$0.50 gas/wk',
    };
  }
  return {
    unit: 'L2/alt gas',
    setupMin: 1,
    setupMax: 4,
    txMin: 0.25,
    txMax: 1.5,
    weeklyMin: 0.5,
    weeklyMax: 2,
    setup: '$1-$4 native gas',
    tx: '$0.25-$1.50 gas',
    weekly: '$0.50-$2 gas/wk',
  };
}

function fmtUsdRange(lo: number, hi: number): string {
  const f = (v: number): string => (v < 1 ? `$${v.toFixed(2)}` : v < 10 && v % 1 !== 0 ? `$${v.toFixed(1)}` : `$${Math.round(v)}`);
  return `${f(lo)}-${f(hi)}`;
}

function fmtShortUsd(n: number): string {
  if (n < 0.1) return '$<0.10';
  if (n < 10) return `$${n.toFixed(2)}`;
  if (n < 1e3) return `$${Math.round(n)}`;
  if (n < 1e6) return `$${(n / 1e3).toFixed(1)}K`;
  return `$${(n / 1e6).toFixed(2)}M`;
}

function poss(name: string): string {
  return /[sS]$/.test(name) ? `${name}'` : `${name}'s`;
}

function isHighFeeChain(chain: string): boolean {
  const lc = chain.toLowerCase();
  return lc === 'ethereum' || lc === 'bitcoin';
}

function collateralFor(chain: string): string {
  const lc = chain.toLowerCase();
  if (lc === 'tron') return 'USDT/TRX';
  if (lc === 'solana') return 'USDC/SOL';
  if (lc === 'bitcoin') return 'BTC';
  if (lc === 'sui') return 'USDC/SUI';
  if (lc === 'aptos') return 'USDC/APT';
  if (lc === 'ton') return 'USDT/TON';
  if (lc === 'bittensor') return 'TAO';
  if (lc === 'stellar') return 'USDC/XLM';
  if (lc === 'near') return 'USDC/NEAR';
  return 'USDC/ETH';
}

const CHAIN_DISPLAY: Record<string, string> = { Binance: 'BNB Chain' };

function displayChain(ch: string): string {
  return CHAIN_DISPLAY[ch] ?? ch;
}

function selectFarmChains(chains: readonly string[], preferred?: string): { primary: string; secondary: string } {
  if (chains.length === 0) return { primary: 'its primary chain', secondary: 'its primary chain' };
  let primary = chains[0]!;
  if (preferred && chains.includes(preferred)) {
    primary = preferred;
  } else if (chains.length >= 2 && isHighFeeChain(chains[0]!)) {
    primary = chains.find((c) => !isHighFeeChain(c)) ?? chains[0]!;
  }
  const secondary =
    chains.find((c) => c !== primary && !isHighFeeChain(c)) ?? chains.find((c) => c !== primary) ?? primary;
  return { primary: displayChain(primary), secondary: displayChain(secondary) };
}

type CatFam =
  | 'curator'
  | 'allocator'
  | 'cdp'
  | 'lending'
  | 'dex'
  | 'perp'
  | 'basis'
  | 'rwa'
  | 'prediction'
  | 'yield'
  | 'staking'
  | 'chain'
  | 'payments'
  | 'other';

function catFamily(category: string | null): CatFam {
  const c = (category ?? '').toLowerCase();
  if (c.includes('allocator')) return 'allocator';
  if (c.includes('curator')) return 'curator';
  if (c.includes('cdp')) return 'cdp';
  if (c.includes('lend') || c.includes('collateral')) return 'lending';
  if (c.includes('dex') || c.includes('liquidity') || c.includes('otc')) return 'dex';
  if (c.includes('derivative') || c.includes('perpetual')) return 'perp';
  if (c.includes('basis')) return 'basis';
  if (c.includes('rwa')) return 'rwa';
  if (c.includes('prediction')) return 'prediction';
  if (c.includes('yield') || c.includes('farm') || c.includes('cedefi') || c.includes('index') || c.includes('governance')) {
    return 'yield';
  }
  if (c.includes('restak') || c.includes('staking') || c.includes('stable') || c.includes('btc')) return 'staking';
  if (c === 'chain' || c.includes('bridge')) return 'chain';
  if (c.includes('payment') || c.includes('card')) return 'payments';
  return 'other';
}

function targetCapitalUsd(tvlUsd: number, primaryChain: string): number {
  const base = tvlUsd >= 2e9 ? 400 : tvlUsd >= 5e8 ? 250 : tvlUsd >= 1e8 ? 150 : tvlUsd >= 25e6 ? 100 : 50;
  const lc = primaryChain.toLowerCase();
  if (lc === 'ethereum') return Math.max(base, 400);
  if (lc === 'bitcoin') return Math.max(base, 250);
  return base;
}

function targetHoldDays(ageDays: number | null): number {
  if (ageDays === null) return 60;
  if (ageDays < 180) return 90;
  if (ageDays < 540) return 60;
  return 45;
}

function primaryActionCopy(
  fam: CatFam,
  p: SnapshotProtocol,
  ageDays: number | null,
  capital: number,
  chain: string,
): string {
  const col = collateralFor(chain);
  const name = p.name;
  const pn = poss(name);
  switch (fam) {
    case 'curator': {
      const head =
        ageDays !== null && ageDays < 180
          ? `Seed $${capital} ${col} in ${pn} early ${chain} curated market; track Season-1 shares`
          : p.chains.length >= 12
            ? `Supply $${capital} ${col} to ${pn} ${chain} vault (${p.chains.length}-chain suite); hold shares`
            : (p.change_7d ?? 0) >= 0
              ? `Deposit $${capital} ${col} into ${pn} inflow-leading ${chain} vault; hold receipt`
              : `Lend $${capital} ${col} via ${pn} blue-chip ${chain} curated pool; retain shares`;
      return `${head}. Measured: share-price accrual & vault balance-days.`;
    }
    case 'allocator': {
      const head =
        p.chains.length >= 14
          ? `Deploy $${capital} ${col} into ${pn} ${chain} ${p.chains.length}-chain allocator; hold shares`
          : p.tvl_usd >= 1e8
            ? `Allocate $${capital} ${col} in ${pn} flagship automated ${chain} vault; retain receipt`
            : `Route $${capital} ${col} into ${pn} auto-strategy ${chain} vault; hold receipt`;
      return `${head}. Measured: share-price accrual & vault balance-days.`;
    }
    case 'cdp':
      return `Collateralize $${capital} ${col} on ${name} (${chain}, health >2.0) to mint debt position. Measured: collateral balance-days & mint utilization.`;
    case 'lending': {
      const head =
        p.chains.length >= 4
          ? `Deposit $${capital} ${col} collateral on ${name} (${chain}, ${p.chains.length}-chain market, health >2.0)`
          : ageDays !== null && ageDays >= 730
            ? `Supply $${capital} ${col} into ${pn} established ${chain} lending pool (health >2.0)`
            : p.tvl_usd >= 35e6
              ? `Lend $${capital} ${col} in ${pn} liquid ${chain} money market (health >2.0)`
              : `Collateralize $${capital} ${col} on ${name} (${chain}, health >2.0) for supply credit`;
      return `${head}. Measured: supply/borrow balance-days & pool utilization.`;
    }
    case 'dex': {
      const head =
        p.tvl_usd >= 1e8
          ? `LP $${capital} in ${pn} flagship ${chain} major pair; log active range`
          : ageDays !== null && ageDays >= 180
            ? (p.change_7d ?? 0) >= 0
              ? `Add $${capital} major-pair LP to ${pn} growing ${chain} spot pool`
              : p.tvl_usd >= 10e6
                ? `Provide $${capital} deep spot LP on ${pn} mature ${chain} pair`
                : `LP $${capital} in ${pn} established ${chain} spot pool (major pair)`
            : p.tvl_usd >= 15e6
              ? `Provide $${capital} concentrated LP on ${pn} ${chain} major fee tier`
              : p.tvl_usd >= 8e6
                ? `Seed $${capital} balanced major-pair LP on ${pn} ${chain} pool`
                : `Deploy $${capital} early-pool LP on ${pn} ${chain} (major pair)`;
      return `${head}. Measured: LP time-in-range & routed swap fee volume.`;
    }
    case 'perp':
      return `Deposit $${capital} USDC margin on ${name} (${chain}) with low-leverage (1-2x) hedged trades. Measured: notional volume & open-interest days.`;
    case 'basis':
      return `Deposit $${capital} into ${pn} delta-neutral basis vault on ${chain} and stake receipt. Measured: staked basis balance-days & epoch retention.`;
    case 'rwa':
      return `Mint $${capital} of ${pn} yield-bearing RWA token on ${chain} via primary issuance. Measured: minted notional & continuous holding days.`;
    case 'prediction':
      return `Fund $${capital} USDC on ${name} (${chain}) across two liquid markets. Measured: settled market volume & unique markets traded.`;
    case 'yield':
      return `Deposit $${capital} into ${pn} flagship vault on ${chain} with auto-compounding. Measured: vault share balance-days & harvest cycles.`;
    case 'staking':
      return `Stake or mint $${capital} ${col} via ${name} on ${chain}; keep receipt active. Measured: staked/minted balance-days & pool usage.`;
    case 'chain': {
      const t = name.toLowerCase() === chain.toLowerCase() ? name : `${name} (${chain})`;
      return `Bridge or mint $${capital} USDC onto ${t} and deploy into a core native pool. Measured: bridged inflow & native app tx count.`;
    }
    case 'payments':
      return `Load $${capital} into ${name} (${chain}) and route regular transfers/settlements. Measured: settled transfer volume & active epochs.`;
    default:
      return `Commit $${capital} into ${pn} active cover or core pool on ${chain}. Measured: active capital-days & epoch participation.`;
  }
}

function secondaryActionCopy(
  fam: CatFam,
  name: string,
  chains: readonly string[],
  subCap: number,
  primary: string,
  secondary: string,
): { action: string; useSecondaryChain: boolean } {
  const pn = poss(name);
  if (chains.length >= 2 && secondary !== primary && (!isHighFeeChain(secondary) || subCap >= 150)) {
    return {
      action: `Deploy $${subCap} on ${pn} ${secondary} deployment (${chains.length} chains live) for cross-chain weighting without L1 fee drag.`,
      useSecondaryChain: true,
    };
  }
  switch (fam) {
    case 'cdp':
    case 'lending':
      return { action: `Borrow $${subCap} against ${name} collateral on ${primary}; repay half after 7d for two-sided credit usage.`, useSecondaryChain: false };
    case 'dex':
      return { action: `Route two swaps totaling ~$${subCap} on ${name} (${primary}) alongside your LP to log active taker volume.`, useSecondaryChain: false };
    case 'perp':
      return { action: `Allocate $${subCap} to ${pn} backstop vault on ${primary} or fill 3 post-only limit orders for maker depth.`, useSecondaryChain: false };
    case 'curator':
    case 'allocator':
    case 'yield':
    case 'basis':
      return { action: `Split $${subCap} into a second ${name} vault or boosted pool on ${primary} for multi-strategy depth.`, useSecondaryChain: false };
    case 'prediction':
      return { action: `Post $${subCap} of resting limit orders on an open ${name} book (${primary}) for maker credit.`, useSecondaryChain: false };
    case 'chain':
      return { action: `Route ~$${subCap} through a second native dApp on ${primary} to build contract diversity on ${name}.`, useSecondaryChain: false };
    case 'payments':
      return { action: `Send two scheduled transfers (~$${subCap} total) in separate weeks on ${name} (${primary}) for recurring flow.`, useSecondaryChain: false };
    default:
      return { action: `Deploy an auxiliary $${subCap} tranche in a secondary ${name} pool on ${primary} for non-passive usage.`, useSecondaryChain: false };
  }
}

function cadenceCopy(
  fam: CatFam,
  name: string,
  primary: string,
  cadenceCount: number,
  isBiweekly: boolean,
  momentum: number | null,
): string {
  const verb =
    fam === 'dex'
      ? 'rebalance LP or log 1 swap'
      : fam === 'lending' || fam === 'cdp'
        ? 'check health & top up/repay'
        : fam === 'perp'
          ? 'roll margin or place 1 limit trade'
          : fam === 'payments'
            ? 'route 1 organic transfer'
            : fam === 'prediction'
              ? 'refresh 1 open market position'
              : 'compound or log 1 qualifying tx';
  const freq = isBiweekly
    ? `Batch 1 check-in every 2 wks (${cadenceCount} L1 txs)`
    : `Run 1 weekly check-in (${cadenceCount} wks)`;
  const note =
    momentum !== null && momentum > 5
      ? `TVL +${momentum.toFixed(1)}% (7d): steady epochs protect share.`
      : momentum !== null && momentum < -5
        ? `TVL ${momentum.toFixed(1)}% (7d): check pool health; lower TVL lifts share/$.`
        : `TVL steady (7d): calm compounding beats churn.`;
  return `${freq} on ${name} (${primary}): ${verb}. ${note}`;
}

function auditCopy(fam: CatFam, name: string, primary: string, ageDays: number | null): string {
  const pn = poss(name);
  const season =
    ageDays === null
      ? 'check active season cutoffs'
      : ageDays < 180
        ? 'early protocol: verify unbroken Season 1 rules'
        : 'established: confirm current epoch thresholds';
  const check =
    fam === 'curator' || fam === 'allocator' || fam === 'yield'
      ? 'audit vault share-price NAV & curator fee drag'
      : fam === 'lending' || fam === 'cdp'
        ? 'audit borrow APR, >2.0 health & bad-debt notices'
        : fam === 'dex'
          ? 'compare fee APR vs IL & active tick range'
          : fam === 'perp'
            ? 'check funding drift & wash-trade exclusions'
            : fam === 'basis'
              ? 'monitor basis spread & redemption queue'
              : fam === 'rwa'
                ? 'verify proof-of-reserves & KYC redemption rules'
                : fam === 'prediction'
                  ? 'review market resolution & volume rules'
                  : fam === 'payments'
                    ? 'verify transfer fees & eligible settlement volume'
                    : fam === 'chain'
                      ? 'check bridge finality & eligible native dApps'
                      : 'audit validator uptime & unbonding terms';
  return `Log wallet & ${primary} tx hashes; ${check} in ${pn} docs (${season}).`;
}

function exitCopy(fam: CatFam, name: string, primary: string, highFee: boolean): string {
  const unwind =
    fam === 'lending' || fam === 'cdp'
      ? 'repay debt before withdrawing collateral'
      : fam === 'dex'
        ? 'pull LP & claim swap fees'
        : fam === 'perp'
          ? 'close perps & withdraw USDC margin'
          : fam === 'rwa' || fam === 'basis'
            ? 'queue epoch redemption & claim underlying'
            : fam === 'prediction'
              ? 'settle markets & cancel open orders'
              : fam === 'payments'
                ? 'settle transfers & withdraw channel balance'
                : fam === 'chain'
                  ? 'unwind native dApps & bridge funds out'
                  : 'redeem receipt shares & withdraw principal';
  const gasTip = highFee ? 'batch off-peak (<15 gwei)' : `unwind on ${primary}`;
  return `If ${name} announces a claim, verify URL only via official channels, ${unwind} (${gasTip}), revoke approvals, and never pay upfront claim fees.`;
}

export function computeFarmEconomics(
  tvlUsd: number,
  impliedValueUsd: number,
  cohortTokenRate: number,
  totalCapital: number,
  holdDays: number,
  estGasMin: number,
  estGasMax: number,
  scenarioPoolPct = 5,
): {
  ppm: number;
  est_gas_mid_usd: number;
  gas_drag_pct: number;
  scenario_pool_pct: number;
  est_pool_usd: number;
  pro_rata_gross_usd: number;
  pro_rata_ev_usd: number;
  breakeven_cap_usd: number;
  roi_ev_per_gas: number;
  verdict: string;
} {
  const denomTvl = Math.max(tvlUsd, totalCapital);
  const ppm = (totalCapital / denomTvl) * 1_000_000;
  const estPoolUsd = Math.round(impliedValueUsd * (scenarioPoolPct / 100));
  const timeWeight = holdDays / 180;
  const yieldPerDollar = (estPoolUsd / denomTvl) * timeWeight;
  const proRataGross = roundTo(totalCapital * yieldPerDollar, 2);
  const proRataEv = roundTo(proRataGross * cohortTokenRate, 2);
  const gasMid = roundTo((estGasMin + estGasMax) / 2, 2);
  const gasDragPct = roundTo((gasMid / Math.max(1, totalCapital)) * 100, 1);
  const evPerDollar = yieldPerDollar * cohortTokenRate;
  const breakevenCap = evPerDollar > 1e-12 ? Math.min(100_000_000, Math.ceil(gasMid / evPerDollar)) : 100_000_000;
  const roiEv = gasMid > 0 ? roundTo(proRataEv / gasMid, 2) : 0;
  const verdict = proRataEv >= gasMid ? '+EV at size' : `BE ${fmtShortUsd(breakevenCap)}`;
  return {
    ppm,
    est_gas_mid_usd: gasMid,
    gas_drag_pct: gasDragPct,
    scenario_pool_pct: scenarioPoolPct,
    est_pool_usd: estPoolUsd,
    pro_rata_gross_usd: proRataGross,
    pro_rata_ev_usd: proRataEv,
    breakeven_cap_usd: breakevenCap,
    roi_ev_per_gas: roiEv,
    verdict,
  };
}

/**
 * Generate a concrete 7-step farm plan and explicit pro-rata campaign economics derived strictly
 * from the protocol's snapshot fields (category, chains, TVL, 7d change, age, implied value, cohort odds).
 */
export function buildFarmPlan(
  p: SnapshotProtocol,
  ageDays: number | null,
  impliedValueUsd: number,
  cohortTokenRate: number,
  scenarioPoolPct = 5,
  preferredChain?: string,
): { economics: FarmEconomics; steps: FarmStepDetail[] } {
  const { primary: primaryChain, secondary: secondChain } = selectFarmChains(p.chains, preferredChain);
  const highFee = isHighFeeChain(primaryChain);
  const gas = chainGasProfile(primaryChain);
  const fam = catFamily(p.category);
  const capital = targetCapitalUsd(p.tvl_usd, primaryChain);
  const secondaryCapital = Math.max(25, Math.round((capital * 0.3) / 5) * 5);
  const totalCapital = capital + secondaryCapital;
  const holdDays = targetHoldDays(ageDays);
  const holdWeeks = Math.ceil(holdDays / 7);
  const isBiweekly = highFee;
  const cadenceCount = isBiweekly ? Math.max(3, Math.ceil(holdDays / 14)) : holdWeeks;
  const cadenceLabel = isBiweekly ? 'Biweekly L1 Batch' : 'Weekly Cadence';

  const depth = secondaryActionCopy(fam, p.name, p.chains, secondaryCapital, primaryChain, secondChain);
  const depthGas = depth.useSecondaryChain ? chainGasProfile(secondChain) : gas;
  const cadMinTotal = roundTo(gas.weeklyMin * cadenceCount, 2);
  const cadMaxTotal = roundTo(gas.weeklyMax * cadenceCount, 2);
  const estGasMin = roundTo(gas.setupMin + gas.txMin + depthGas.txMin + cadMinTotal + gas.txMin * 1.5, 2);
  const estGasMax = roundTo(gas.setupMax + gas.txMax + depthGas.txMax + cadMaxTotal + gas.txMax * 1.5, 2);
  const totalGasBand = fmtUsdRange(estGasMin, estGasMax);
  const cadBand = fmtUsdRange(cadMinTotal, cadMaxTotal);
  const exitBand = fmtUsdRange(gas.txMin * 1.5, gas.txMax * 1.5);

  const econ = computeFarmEconomics(
    p.tvl_usd,
    impliedValueUsd,
    cohortTokenRate,
    totalCapital,
    holdDays,
    estGasMin,
    estGasMax,
    scenarioPoolPct,
  );
  const ppmStr = econ.ppm >= 10 ? econ.ppm.toFixed(1) : econ.ppm >= 1 ? econ.ppm.toFixed(2) : econ.ppm.toFixed(3);
  const ageReason =
    ageDays === null
      ? 'unreported age -> 60d standard season window'
      : ageDays < 180
        ? `${ageDays}d young -> 90d early-season window`
        : ageDays >= 540
          ? `${ageDays}d mature -> 45d single-epoch window`
          : `${ageDays}d mid-stage -> 60d multi-epoch window`;
  const walletNote = highFee
    ? `batch L1 funding off-peak to hold gas drag at ~${econ.gas_drag_pct}%`
    : p.chains.length >= 2 && isHighFeeChain(p.chains[0]!)
      ? `routed to low-fee ${primaryChain} over ${displayChain(p.chains[0]!)} (~${econ.gas_drag_pct}% gas drag)`
      : `keeping campaign gas drag at ~${econ.gas_drag_pct}%`;

  const rawSteps: { phase: string; action: string; cost: string; time: string }[] = [
    {
      phase: 'Wallet Setup',
      action: `Create a fresh wallet for ${p.name}, fund $${totalCapital} principal + ${totalGasBand} gas reserve on ${primaryChain} (${walletNote}), and store recovery offline.`,
      cost: `${gas.setup} setup + ${totalGasBand} campaign gas`,
      time: '10 min day 0',
    },
    {
      phase: 'Core Position',
      action: primaryActionCopy(fam, p, ageDays, capital, primaryChain),
      cost: `$${capital} principal + ${gas.tx} entry tx`,
      time: '15 min day 0',
    },
    {
      phase: 'Depth Signal',
      action: depth.action,
      cost: `$${secondaryCapital} secondary + ${depthGas.tx} tx`,
      time: '10 min day 1-7',
    },
    {
      phase: cadenceLabel,
      action: cadenceCopy(fam, p.name, primaryChain, cadenceCount, isBiweekly, p.change_7d),
      cost: `${cadBand} (${cadenceCount} ${isBiweekly ? 'biweekly' : 'weekly'} txs)`,
      time: isBiweekly ? `10 min/2wk x ${cadenceCount}` : `10 min/wk x ${cadenceCount} wks`,
    },
    {
      phase: 'Hold & Economics',
      action: `Hold $${totalCapital} (${ppmStr} ppm of TVL) for ${holdDays}d (${ageReason}). Under a ${scenarioPoolPct}% TGE pool scenario (not a forecast), pro-rata is ~${fmtShortUsd(econ.pro_rata_gross_usd)} gross / ~${fmtShortUsd(econ.pro_rata_ev_usd)} EV vs ${totalGasBand} gas (break-even ~${fmtShortUsd(econ.breakeven_cap_usd)}; ${econ.pro_rata_ev_usd >= econ.est_gas_mid_usd ? '+EV at size' : econ.breakeven_cap_usd <= 10_000 ? 'scale-up needed' : 'high-TVL dilution'}).`,
      cost: `$${totalCapital} locked (${totalGasBand} gas, ${econ.gas_drag_pct}% drag)`,
      time: `${holdDays}d min (${holdWeeks} wks)`,
    },
    {
      phase: 'Risk & Points Audit',
      action: auditCopy(fam, p.name, primaryChain, ageDays),
      cost: '$0 gas (off-chain audit)',
      time: `10 min biweekly + day ${holdDays}`,
    },
    {
      phase: 'Exit & Claim Hygiene',
      action: exitCopy(fam, p.name, primaryChain, highFee),
      cost: `${exitBand} exit/claim/revoke ($0 upfront)`,
      time: '15 min at exit/TGE',
    },
  ];

  const steps = rawSteps.map((s, idx) => {
    let line = `${s.phase}: ${s.action} Cost: ${s.cost}. Time: ${s.time}.`;
    if (line.length > 600) line = `${line.slice(0, 596)}...`;
    return {
      step: idx + 1,
      phase: s.phase,
      action: s.action,
      cost: s.cost,
      time: s.time,
      line,
    };
  });

  return {
    economics: {
      primary_chain: primaryChain,
      secondary_chain: depth.useSecondaryChain ? secondChain : primaryChain,
      cadence_label: cadenceLabel,
      cadence_count: cadenceCount,
      capital_usd: capital,
      secondary_capital_usd: secondaryCapital,
      total_capital_usd: totalCapital,
      hold_days: holdDays,
      hold_weeks: holdWeeks,
      est_gas_min_usd: estGasMin,
      est_gas_max_usd: estGasMax,
      est_gas_mid_usd: econ.est_gas_mid_usd,
      gas_drag_pct: econ.gas_drag_pct,
      scenario_pool_pct: econ.scenario_pool_pct,
      est_pool_usd: econ.est_pool_usd,
      pro_rata_gross_usd: econ.pro_rata_gross_usd,
      pro_rata_ev_usd: econ.pro_rata_ev_usd,
      breakeven_cap_usd: econ.breakeven_cap_usd,
      roi_ev_per_gas: econ.roi_ev_per_gas,
      verdict: econ.verdict,
    },
    steps,
  };
}

const MAJOR_SHARED_CHAINS = new Set([
  'ethereum',
  'solana',
  'bitcoin',
  'base',
  'arbitrum',
  'optimism',
  'polygon',
  'binance',
  'avalanche',
  'sui',
  'aptos',
  'ton',
  'tron',
  'near',
  'hyperliquid',
]);

function detectRowFlags(p: SnapshotProtocol, liveRoots3: ReadonlyMap<string, string>): string[] {
  const flags: string[] = [];
  const normName = p.name.toLowerCase();
  const ch0 = (p.chains[0] ?? '').toLowerCase().split(/\s+/)[0] ?? '';
  if (
    p.category === 'Chain' ||
    (p.chains.length === 1 &&
      ch0.length >= 4 &&
      !MAJOR_SHARED_CHAINS.has(ch0) &&
      (p.slug.includes(ch0) || normName.includes(ch0)))
  ) {
    flags.push('own-chain');
  }
  if (SERVICE_ENTITY_RE.test(p.name)) {
    flags.push('service');
  }
  const root = p.slug.split('-')[0] ?? '';
  if (root.length >= 3 && liveRoots3.has(root)) {
    flags.push(`sib:${liveRoots3.get(root)!}`);
  }
  return flags;
}

/** Build the complete ranked board and dashboard payload from the sealed snapshot. */
export function buildRadarDataset(
  snapshot: Snapshot,
  knobs: ModelKnobs = DEFAULT_KNOBS,
): { board: BoardRow[]; payload: DashboardPayload } {
  const fitted = fitValuationModel(snapshot, knobs);
  const { candidates, excluded, live } = classifyProtocols(snapshot);

  const liveRoots3 = new Map<string, string>();
  for (const p of live) {
    const lbl = p.symbol ?? p.gecko_id ?? p.slug;
    const tok = p.slug.split('-')[0] ?? '';
    if (tok.length >= 3 && !liveRoots3.has(tok)) liveRoots3.set(tok, lbl);
  }

  const scored = candidates.map(({ protocol, tier }) => {
    const score = scoreProtocol(protocol, snapshot.as_of, fitted);
    return { protocol, tier, score };
  });

  scored.sort(
    (a, b) =>
      b.score.implied_value_usd - a.score.implied_value_usd ||
      b.protocol.tvl_usd - a.protocol.tvl_usd ||
      cmpCodeUnit(a.protocol.slug, b.protocol.slug),
  );

  // Compute deterministic bootstrap curve 90% CIs and P10-P90 rank ranges across B replicates.
  const bootCores = fitted.boot_cores ?? [];
  const nRows = scored.length;
  const bootCurvePreds: number[][] = Array.from({ length: nRows }, () => []);
  const bootRankSamples: number[][] = Array.from({ length: nRows }, () => []);
  const bootBoardRhos: number[] = [];
  const bootTop20Hits: number[] = [];
  const baseRanks = Array.from({ length: nRows }, (_, i) => i + 1);
  for (let b = 0; b < bootCores.length; b++) {
    const bc = bootCores[b]!;
    const vals: { idx: number; val: number; tvl: number; slug: string }[] = new Array(nRows);
    for (let i = 0; i < nRows; i++) {
      const p = scored[i]!.protocol;
      const pr = predictFromCore(p, snapshot.as_of, bc, knobs);
      bootCurvePreds[i]!.push(pr);
      vals[i] = { idx: i, val: pr, tvl: p.tvl_usd, slug: p.slug };
    }
    vals.sort((a, b2) => b2.val - a.val || b2.tvl - a.tvl || cmpCodeUnit(a.slug, b2.slug));
    const bRanks = new Array<number>(nRows);
    let t20 = 0;
    for (let r = 0; r < nRows; r++) {
      const origIdx = vals[r]!.idx;
      bootRankSamples[origIdx]!.push(r + 1);
      bRanks[origIdx] = r + 1;
      if (r < 20 && origIdx < 20) t20 += 1;
    }
    bootBoardRhos.push(spearmanCorrelation(baseRanks, bRanks));
    bootTop20Hits.push(t20);
  }

  // Board valuation sensitivity & dropout audit (exact Spearman rho & Top-20 overlap on all nRows board rows).
  const evalBoardSens = (vals: readonly number[]): { rho: number; top20: number } => {
    const ord = vals
      .map((val, idx) => ({ val, idx, tvl: scored[idx]!.protocol.tvl_usd, slug: scored[idx]!.protocol.slug }))
      .sort((a, b) => b.val - a.val || b.tvl - a.tvl || cmpCodeUnit(a.slug, b.slug));
    const rArr = new Array<number>(nRows);
    let top20 = 0;
    for (let r = 0; r < nRows; r++) {
      rArr[ord[r]!.idx] = r + 1;
      if (r < 20 && ord[r]!.idx < 20) top20 += 1;
    }
    return { rho: roundTo(spearmanCorrelation(baseRanks, rArr), 4), top20 };
  };
  const valWithBeta = (mult: number): number[] => {
    const bNew = fitted.beta * mult;
    return scored.map((e) => {
      const sf = Math.pow(Math.max(1, e.protocol.tvl_usd) / fitted.ref_tvl_usd, bNew - 1);
      return e.protocol.tvl_usd * e.score.valuation.cat_mult_at_ref * sf * e.score.valuation.growth_mult;
    });
  };
  const sBetaLo = evalBoardSens(valWithBeta(0.8));
  const sBetaHi = evalBoardSens(valWithBeta(1.2));
  const fitPeers = snapshot.protocols.filter(
    (p) => !recordsNoToken(p) && p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.category !== 'CEX',
  );
  const coreKLo = fitPeersCore(fitPeers, { ...knobs, shrinkage_prior: knobs.shrinkage_prior * 0.8 });
  const coreKHi = fitPeersCore(fitPeers, { ...knobs, shrinkage_prior: knobs.shrinkage_prior * 1.2 });
  const sKLo = evalBoardSens(scored.map((e) => predictFromCore(e.protocol, snapshot.as_of, coreKLo, knobs)));
  const sKHi = evalBoardSens(scored.map((e) => predictFromCore(e.protocol, snapshot.as_of, coreKHi, knobs)));
  const sDrop7d = evalBoardSens(scored.map((e) => e.score.implied_value_usd / Math.max(0.1, e.score.valuation.growth_mult)));
  const sDropCat = evalBoardSens(
    scored.map((e) => e.protocol.tvl_usd * fitted.global_mult_at_ref * e.score.valuation.scale_factor * e.score.valuation.growth_mult),
  );
  const bootMeanRho = bootBoardRhos.length > 0 ? roundTo(bootBoardRhos.reduce((s, v) => s + v, 0) / bootBoardRhos.length, 4) : 1;
  const bootMeanT20 = bootTop20Hits.length > 0 ? roundTo(bootTop20Hits.reduce((s, v) => s + v, 0) / bootTop20Hits.length, 1) : 20;
  const beta20MinRho = Math.min(sBetaLo.rho, sBetaHi.rho);
  const spreadsPp = scored.map((e) => (e.score.odds_high - e.score.odds_low) * 100);
  const medSpreadPp = roundTo(median(spreadsPp), 1);

  fitted.validation.board_boot_mean_rho = bootMeanRho;
  fitted.validation.board_beta20_min_rho = beta20MinRho;
  fitted.validation.odds_family_med_spread_pp = medSpreadPp;
  fitted.validation.sensitivity_rows = [
    {
      perturbation: 'Scale Elasticity β ±20%',
      scope: `${nRows} board ranks`,
      spearman_rho: beta20MinRho,
      detail: `−20% ρ=${sBetaLo.rho.toFixed(4)} (${sBetaLo.top20}/20 Top-20) · +20% ρ=${sBetaHi.rho.toFixed(4)} (${sBetaHi.top20}/20)`,
    },
    {
      perturbation: 'Category EB Prior k ±20%',
      scope: `${nRows} board ranks`,
      spearman_rho: Math.min(sKLo.rho, sKHi.rho),
      detail: `k×0.8 ρ=${sKLo.rho.toFixed(4)} (${sKLo.top20}/20) · k×1.2 ρ=${sKHi.rho.toFixed(4)} (${sKHi.top20}/20)`,
    },
    {
      perturbation: '7d Momentum Dropout (w=0)',
      scope: `${nRows} board ranks`,
      spearman_rho: sDrop7d.rho,
      detail: `${sDrop7d.top20}/20 Top-20 overlap without 7d multiplier`,
    },
    {
      perturbation: 'Category Multiple Dropout (TVL Curve Only)',
      scope: `${nRows} board ranks`,
      spearman_rho: sDropCat.rho,
      detail: `${sDropCat.top20}/20 Top-20 overlap (shows real category EB differentiation)`,
    },
    {
      perturbation: `Peer Bootstrap Resamples (B=${bootCores.length})`,
      scope: `${nRows} board ranks`,
      spearman_rho: bootMeanRho,
      detail: `Mean Top-20 overlap ${bootMeanT20}/20 across ${bootCores.length} peer resamples`,
    },
    ...fitted.validation.sensitivity_rows,
  ];

  const board: BoardRow[] = scored.map((entry, idx) => {
    const p = entry.protocol;
    const rank = idx + 1;
    const imp = entry.score.implied_value_usd;
    const preds = bootCurvePreds[idx]!;
    const ranks = bootRankSamples[idx]!;
    const curveLow =
      preds.length > 0 ? Math.max(1, Math.min(imp, Math.round(quantile(preds, 0.05)))) : entry.score.value_low_usd;
    const curveHigh =
      preds.length > 0 ? Math.max(imp, Math.min(1e14, Math.round(quantile(preds, 0.95)))) : entry.score.value_high_usd;
    const rankLow = ranks.length > 0 ? Math.max(1, Math.min(rank, Math.round(quantile(ranks, 0.10)))) : rank;
    const rankHigh = ranks.length > 0 ? Math.max(rank, Math.min(nRows, Math.round(quantile(ranks, 0.90)))) : rank;
    const plan = buildFarmPlan(p, entry.score.age_days, imp, entry.score.cohort_token_rate, 5);
    const flags = detectRowFlags(p, liveRoots3);
    return {
      rank,
      rank_low: rankLow,
      rank_high: rankHigh,
      slug: p.slug,
      name: p.name,
      tier: entry.tier,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      change_7d: p.change_7d,
      mcap_usd: p.mcap_usd,
      listed_at: p.listed_at,
      gecko_id: p.gecko_id,
      symbol: p.symbol,
      token_record: 'records_no_token',
      age_days: entry.score.age_days,
      implied_value_usd: imp,
      value_low_usd: entry.score.value_low_usd,
      value_high_usd: entry.score.value_high_usd,
      curve_low_usd: curveLow,
      curve_high_usd: curveHigh,
      cohort_token_rate: entry.score.cohort_token_rate,
      odds_low: entry.score.odds_low,
      odds_high: entry.score.odds_high,
      odds_logreg: entry.score.odds_logreg,
      odds_gbdt: entry.score.odds_gbdt,
      odds_krr: entry.score.odds_krr,
      odds_sd: entry.score.odds_sd,
      uses_sib_gate: entry.score.uses_sib_gate,
      cohort_weighted_usd: entry.score.cohort_weighted_usd,
      flags,
      valuation: entry.score.valuation,
      farm_economics: plan.economics,
      farm_steps: plan.steps.map((s) => s.line),
    };
  });

  const compactRows: CompactBoardRow[] = board.map((r) => ({
    rank: r.rank,
    rank_low: r.rank_low,
    rank_high: r.rank_high,
    slug: r.slug,
    name: r.name,
    tier: r.tier,
    category: r.category,
    chains: r.chains,
    tvl_usd: r.tvl_usd,
    change_7d: r.change_7d,
    listed_at: r.listed_at,
    age_days: r.age_days,
    implied_value_usd: r.implied_value_usd,
    value_low_usd: r.value_low_usd,
    value_high_usd: r.value_high_usd,
    curve_low_usd: r.curve_low_usd,
    curve_high_usd: r.curve_high_usd,
    cohort_token_rate: r.cohort_token_rate,
    odds_low: r.odds_low,
    odds_high: r.odds_high,
    odds_logreg: r.odds_logreg,
    odds_gbdt: r.odds_gbdt,
    odds_krr: r.odds_krr,
    odds_sd: r.odds_sd,
    uses_sib_gate: r.uses_sib_gate,
    cohort_weighted_usd: r.cohort_weighted_usd,
    flags: r.flags,
    cat_mult_at_ref: r.valuation.cat_mult_at_ref,
    cat_peer_count: r.valuation.cat_peer_count,
    used_category_fit: r.valuation.used_category_fit,
    scale_factor: r.valuation.scale_factor,
    growth_mult: r.valuation.growth_mult,
    maturity_mult: r.valuation.maturity_mult,
    breadth_mult: r.valuation.breadth_mult,
    leverage: r.valuation.leverage,
    effective_multiple: r.valuation.effective_multiple,
  }));

  const liveRows: LiveTokenRow[] = [...live]
    .sort((a, b) => (b.mcap_usd ?? -1) - (a.mcap_usd ?? -1) || b.tvl_usd - a.tvl_usd || cmpCodeUnit(a.slug, b.slug))
    .map((p) => {
      const usedInFit = p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.category !== 'CEX';
      return {
        slug: p.slug,
        name: p.name,
        symbol: p.symbol,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        mcap_usd: p.mcap_usd,
        mcap_tvl_ratio: p.mcap_usd !== null && p.tvl_usd > 0 ? roundTo(p.mcap_usd / p.tvl_usd, 4) : null,
        change_7d: p.change_7d,
        age_days: ageInDays(snapshot.as_of, p.listed_at),
        used_in_fit: usedInFit,
      };
    });

  const excludedByReason: Record<string, number> = {};
  for (const ex of excluded) {
    const key = ex.reason.startsWith('Excluded wrapper/infra')
      ? 'Bridge / LST / LRT / Restaked BTC'
      : ex.reason.startsWith('Sibling shares root')
        ? 'Live-token sibling'
        : ex.reason;
    excludedByReason[key] = (excludedByReason[key] ?? 0) + 1;
  }

  const watchlistCount = board.filter((r) => r.tier === 'watchlist').length;
  const earlyCount = board.filter((r) => r.tier === 'early').length;
  const ecosystemCount = board.filter((r) => r.tier === 'ecosystem').length;
  const fallbackCount = board.filter((r) => !r.valuation.used_category_fit).length;
  const fallbackPct = Math.round((fallbackCount / Math.max(1, board.length)) * 100);
  const v = fitted.validation;
  const typMiss = Math.pow(10, v.loocv_median_log10_err).toFixed(1);
  const sibPct = Math.round((v.cohort_board_with_sibling / Math.max(1, v.cohort_board_negatives)) * 100);
  const refTvlLbl = `$${(fitted.ref_tvl_usd / 1e6).toFixed(2)}M`;

  const copy: DashboardCopy = {
    methodology_summary:
      `Fitted on every run from the snapshot's own figures (zero hardcoded names): Joint Huber-IRLS (delta=${knobs.huber_delta}) estimates scale elasticity beta=${fitted.beta.toFixed(4)} +/- ${fitted.beta_se.toFixed(4)} (90% boot CI ${fitted.beta_ci90[0].toFixed(2)}-${fitted.beta_ci90[1].toFixed(2)}) and Empirical-Bayes category multiples (k=${knobs.shrinkage_prior}, market anchor ${fitted.global_mult_at_ref.toFixed(3)}x +/- ${fitted.global_mult_se.toFixed(3)}x at ${refTvlLbl} median TVL, market fallback when <${knobs.min_category_peers} peers). Single-token P10-P90 bands use LOOCV conformal-leverage quantiles (blind 4F empirical coverage ${v.p10_p90_cv_coverage_pct.toFixed(1)}%), shown alongside tighter ${fitted.boot_replicates}-replicate peer-bootstrap 90% curve CIs and rank ranges. Cohort token share uses a cross-fitted (K=${v.crossfit_folds} x ${v.crossfit_partitions}) 3-family 55/20/25 Grouped-L2 LogReg + 3-bag Newton GBDT + Exact RBF Kernel Ridge ensemble with a two-model sibling gate: core model (no sibling labels) achieves 5x4F AUC ${v.cohort_nosib_rep5x4_auc.toFixed(3)}, unseen-suite root-grouped ${v.cohort_core_group5x4_auc.toFixed(3)}, and board-only ${v.cohort_core_bd_rep5x4_auc.toFixed(3)}; gated full reaches ${v.cohort_rep5x4_auc.toFixed(3)} (${sibPct}% of board rows share a root slug with another product).`,
    cohort_summary:
      `Evaluated across all ${v.cohort_count} non-CEX protocols on three held-out splits: 4F Brier ${v.cohort_cv4_brier.toFixed(4)} (+${v.cohort_brier_skill_pct}% skill vs ${v.cohort_base_brier.toFixed(4)} base, 10-decile ECE ${v.cohort_cv4_ece.toFixed(4)}, P@100 ${v.cohort_cv4_p100_pct.toFixed(0)}%, D10 ${v.cohort_cv4_d10_pct.toFixed(1)}% [${v.cohort_cv4_d10_lift.toFixed(2)}x lift] vs D1 ${v.cohort_cv4_d1_pct.toFixed(1)}%) and 5x4F Brier ${v.cohort_rep5x4_brier.toFixed(4)} (+${v.cohort_rep5x4_brier_skill_pct}% skill); 5x4F stratified AUC ${v.cohort_nosib_rep5x4_auc.toFixed(3)} (core, no sibling labels; LogReg ${v.cohort_core_logit_rep5x4_auc.toFixed(3)}, GBDT ${v.cohort_core_gbdt_rep5x4_auc.toFixed(3)}, RBF-KRR ${v.cohort_core_krr_rep5x4_auc.toFixed(3)}) and ${v.cohort_rep5x4_auc.toFixed(3)} +/- ${v.cohort_rep5x4_auc_std.toFixed(3)} (gated full); unseen-suite root-grouped AUC ${v.cohort_core_group5x4_auc.toFixed(3)} (vs ungated ${v.cohort_ungated_group5x4_auc.toFixed(3)}); board-only AUC ${v.cohort_core_bd_rep5x4_auc.toFixed(3)} core / ${v.cohort_bd_rep5x4_auc.toFixed(3)} full. Historical cohort rate, never a launch forecast.`,
    limits_short:
      `Honest limits: cross-sectional snapshot (no historical walk-forward); LOOCV miss ~${typMiss}x (${v.loocv_within_3x_count}/${v.peer_count} <=3x, rho ${v.loocv_spearman_rho.toFixed(2)}); ${fallbackCount}/${board.length} (${fallbackPct}%) use market-wide multiple (<${knobs.min_category_peers} peers); P10-P90 ~100x; "records no token" != has no token.`,
    limits_items: [
      `Cross-sectional snapshot & wide single-token dispersion: this sealed snapshot observes TVL and MCap on one date (no historical launch-time prices), so validation uses full-peer LOOCV, blind 4F CV, and unseen-suite root-grouped CV rather than historical walk-forward. Across ${v.peer_count} held-out live peers, typical miss is ~${typMiss}x (LOOCV median |log10| ${v.loocv_median_log10_err.toFixed(3)}, ${v.loocv_within_3x_count}/${v.peer_count} = ${v.loocv_within_3x_pct}% within 3x, Spearman rho ${v.loocv_spearman_rho.toFixed(2)}). P10-P90 bands span ~100x to hit ~80% empirical coverage (${v.p10_p90_cv_hits}/${v.peer_count} = ${v.p10_p90_cv_coverage_pct.toFixed(1)}% in 4F CV); bootstrap curve 90% CIs separate regression uncertainty from token dispersion.`,
      `Market-wide fallback coverage: ${fallbackCount} of ${board.length} ranked rows (${fallbackPct}%), including Risk Curators and Onchain Capital Allocators, sit in categories with fewer than ${knobs.min_category_peers} live MCap peers and use the global Huber anchor (${fitted.global_mult_at_ref.toFixed(3)}x at ${refTvlLbl}).`,
      `Signal roles & TVL dominance: TVL scale drives most of the implied-value rank order; 7d TVL momentum moves value by at most -3% to +6%; protocol age was tested in valuation CV (neutral) and enters through Cohort Token Share (strongest predictor, 4F Brier ${v.cohort_cv4_brier.toFixed(4)} / ECE ${v.cohort_cv4_ece.toFixed(4)}) and farm hold sizing. Use Expected Value (value x cohort odds) to separate high-TVL B2B curators from high-odds DeFi protocols.`,
      `Pro-rata farm economics are scenario assumptions (default 5% TGE pool, adjustable in Sandbox), not forecasts. On high-TVL protocols, small retail positions face high pro-rata break-even thresholds (shown per row as BE $X); sort by Farm ROI (scenario) to surface capital-efficient early protocols. DefiLlama's record of no token is never proof a protocol lacks one.`,
    ],
    excluded_note:
      `Excluded ${excluded.length} no-token records using rule-based hygiene (zero hardcoded protocol names): ` +
      Object.entries(excludedByReason)
        .sort((a, b) => b[1] - a[1] || cmpCodeUnit(a[0], b[0]))
        .map(([k, n]) => `${n} ${k}`)
        .join(', ') +
      '.',
  };

  const { cohort_model: _omitCohortWeights, boot_cores: _omitBootCores, ...publicModel } = fitted;

  const payload: DashboardPayload = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    counts: {
      total_snapshot: snapshot.protocols.length,
      live_token_total: live.length,
      live_fit_peers: fitted.validation.peer_count,
      no_token_total: board.length + excluded.length,
      ranked_total: board.length,
      watchlist_count: watchlistCount,
      early_count: earlyCount,
      ecosystem_count: ecosystemCount,
      excluded_no_token_count: excluded.length,
      excluded_by_reason: excludedByReason,
    },
    copy,
    model: publicModel,
    rows: compactRows,
    live: liveRows,
    excluded_sample: excluded,
  };

  return { board, payload };
}

/** Verify every board gate invariant before writing /output/board.json. */
export function verifyBoardInvariants(board: readonly BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) {
    return `Row count ${board.length} outside gate range 100..4000`;
  }
  const validSlugs = new Set(snapshot.protocols.map((p) => p.slug));
  const seenSlugs = new Set<string>();
  const seenRanks = new Set<number>();

  for (let i = 0; i < board.length; i++) {
    const r = board[i]!;
    if (!validSlugs.has(r.slug)) return `Unknown slug ${r.slug}`;
    if (seenSlugs.has(r.slug)) return `Duplicate slug ${r.slug}`;
    seenSlugs.add(r.slug);

    if (r.name.trim().length === 0) return `Empty name for ${r.slug}`;
    if (!Number.isSafeInteger(r.rank) || r.rank !== i + 1 || seenRanks.has(r.rank)) {
      return `Invalid rank ${r.rank} at index ${i}`;
    }
    seenRanks.add(r.rank);

    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 100_000_000_000_000) {
      return `Invalid implied_value_usd ${r.implied_value_usd} for ${r.slug}`;
    }
    if (
      !Number.isSafeInteger(r.value_low_usd) ||
      !Number.isSafeInteger(r.value_high_usd) ||
      r.value_low_usd < 1 ||
      r.value_low_usd > r.implied_value_usd ||
      r.value_high_usd < r.implied_value_usd
    ) {
      return `Invalid P10-P90 range [${r.value_low_usd}, ${r.value_high_usd}] for ${r.slug}`;
    }
    if (i > 0 && r.implied_value_usd > board[i - 1]!.implied_value_usd) {
      return `Non-monotonic implied value at rank ${r.rank}`;
    }
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) {
      return `Invalid farm_steps length ${r.farm_steps.length} for ${r.slug}`;
    }
    for (const step of r.farm_steps) {
      const trimmed = step.trim();
      if (trimmed.length < 20 || trimmed.length > 600) {
        return `Farm step length ${trimmed.length} out of bounds for ${r.slug}`;
      }
    }
  }

  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return 'All rows share identical implied_value_usd';
  }

  for (const slug of snapshot.watchlist) {
    if (!seenSlugs.has(slug)) return `Missing watchlist slug ${slug}`;
  }
  const nonWatchlist = board.length - snapshot.watchlist.length;
  if (nonWatchlist < 60) {
    return `Only ${nonWatchlist} non-watchlist rows (minimum 60)`;
  }
  return null;
}

export function serializeDataScript(payload: DashboardPayload): string {
  return `window.RADAR_DATA=${JSON.stringify(payload)};\n`;
}
