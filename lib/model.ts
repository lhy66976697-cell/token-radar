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
//   4. A deterministic 75/25 ensemble of Grouped-L2 Logistic Regression (IRLS, core lambda=2.0,
//      one-hot lambda=6.0) and a 3-bag depth-2 Newton GBDT (inner 5-fold OOF target encoding)
//      estimates historical cohort token share across all non-CEX protocols from age spline,
//      TVL, 7d momentum regime, chains, category, structural hygiene flags, and training-fold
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
  cohort_logreg_weight: 0.75,
};

export interface CategoryMultipleFit {
  category: string;
  peer_count: number;
  raw_median_ratio: number;
  shrunk_mult_at_ref: number;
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
  loocv_spearman_rho: number;
  baseline_median_log10_err: number;
  baseline_mean_log10_err: number;
  baseline_within_3x_pct: number;
  p10_p90_cv_coverage_pct: number;
  cohort_cv4_auc: number;
  cohort_cv4_brier: number;
  cohort_base_brier: number;
  cohort_brier_skill_pct: number;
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
  cohort_core_logit_group5x4_auc: number;
  cohort_core_gbdt_group5x4_auc: number;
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

export interface FittedCohortModel {
  stats: CohortStats;
  weights: number[];
  gbdt_models: GbdtModel[];
  core_weights: number[];
  core_gbdt_models: GbdtModel[];
  gate_sib_weight: number;
  logreg_weight: number;
  train_slugs: Set<string>;
  /** Cross-fitted (never saw own label) averaged gated blend logit per cohort slug. */
  crossfit_logit: Map<string, number>;
}

export interface FittedModel {
  version: string;
  knobs: ModelKnobs;
  beta: number;
  ref_tvl_usd: number;
  var_ln_tvl: number;
  global_log_alpha: number;
  global_mult_at_ref: number;
  global_raw_median_ratio: number;
  p10_norm_z: number;
  p90_norm_z: number;
  category_multiples: Record<string, CategoryMultipleFit>;
  cohort_global_rate: number;
  cohort_age_rates: Record<string, AgeCohortRate>;
  cohort_model: FittedCohortModel;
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
  capital_usd: number;
  secondary_capital_usd: number;
  total_capital_usd: number;
  hold_days: number;
  hold_weeks: number;
  est_gas_min_usd: number;
  est_gas_max_usd: number;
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
  cohort_token_rate: number;
  cohort_weighted_usd: number;
  valuation: ValuationBreakdown;
  farm_economics: FarmEconomics;
  farm_steps: string[];
}

export interface CompactBoardRow {
  rank: number;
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
  cohort_token_rate: number;
  cohort_weighted_usd: number;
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

export interface DashboardPayload {
  as_of: string;
  source: string;
  floor_usd: number;
  counts: UniverseCounts;
  model: Omit<FittedModel, 'cohort_model'>;
  rows: CompactBoardRow[];
  live: LiveTokenRow[];
  excluded_sample: ExcludedRow[];
}

export const MODEL_VERSION = 'empirical-huber-eb-v4';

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

export function ageInDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const end = Date.parse(`${asOf}T00:00:00Z`);
  const start = Date.parse(`${listedAt}T00:00:00Z`);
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
function fitPeersCore(peers: readonly SnapshotProtocol[], knobs: ModelKnobs): PeersCoreFit {
  const refTvl = median(peers.map((p) => p.tvl_usd));
  const lnRef = Math.log(refTvl);
  const xs = peers.map((p) => Math.log(p.tvl_usd) - lnRef);
  const ys = peers.map((p) => Math.log(p.mcap_usd!));
  const cats = peers.map((p) => p.category ?? 'Uncategorized');

  const varLnTvl = Math.max(0.25, xs.reduce((s, x) => s + x * x, 0) / Math.max(1, xs.length));
  const byCatRatios = new Map<string, number[]>();
  const catCounts = new Map<string, number>();
  for (let i = 0; i < peers.length; i++) {
    const c = cats[i]!;
    catCounts.set(c, (catCounts.get(c) ?? 0) + 1);
    const arr = byCatRatios.get(c);
    const ratio = peers[i]!.mcap_usd! / peers[i]!.tvl_usd;
    if (arr === undefined) byCatRatios.set(c, [ratio]);
    else arr.push(ratio);
  }
  const uniqCats = [...catCounts.keys()].sort(cmpCodeUnit);

  let alpha0 = median(ys);
  let beta = 0.50;
  const u = new Map<string, number>(uniqCats.map((c) => [c, 0]));
  const delta = knobs.huber_delta;
  const kCat = knobs.shrinkage_prior;
  const minPeers = knobs.min_category_peers;

  for (let iter = 0; iter < 35; iter++) {
    const res = peers.map((_, i) => ys[i]! - (alpha0 + (u.get(cats[i]!) ?? 0) + beta * xs[i]!));
    const mad = median(res.map((r) => Math.abs(r))) * 1.4826 || 1.0;
    const thresh = delta * mad;
    const ws = res.map((r) => (Math.abs(r) <= thresh ? 1 : thresh / Math.abs(r)));

    let sw = 0;
    let swx = 0;
    let swy = 0;
    let swxx = 0;
    let swxy = 0;
    for (let i = 0; i < peers.length; i++) {
      const w = ws[i]!;
      const yi = ys[i]! - (u.get(cats[i]!) ?? 0);
      sw += w;
      swx += w * xs[i]!;
      swy += w * yi;
      swxx += w * xs[i]! * xs[i]!;
      swxy += w * xs[i]! * yi;
    }
    const mx = swx / sw;
    const my = swy / sw;
    const covXY = swxy - sw * mx * my;
    const varX = swxx - sw * mx * mx;
    beta = varX > 0 ? clamp(covXY / varX, 0.25, 0.95) : beta;
    alpha0 = my - beta * mx;

    const numC = new Map<string, number>();
    const denC = new Map<string, number>();
    for (let i = 0; i < peers.length; i++) {
      const c = cats[i]!;
      if ((catCounts.get(c) ?? 0) < minPeers) continue;
      const w = ws[i]!;
      const r = ys[i]! - (alpha0 + beta * xs[i]!);
      numC.set(c, (numC.get(c) ?? 0) + w * r);
      denC.set(c, (denC.get(c) ?? 0) + w);
    }
    for (const c of uniqCats) {
      if ((catCounts.get(c) ?? 0) < minPeers) u.set(c, 0);
      else u.set(c, (numC.get(c) ?? 0) / ((denC.get(c) ?? 0) + kCat));
    }

    let sumU = 0;
    let sumW = 0;
    for (let i = 0; i < peers.length; i++) {
      sumU += ws[i]! * (u.get(cats[i]!) ?? 0);
      sumW += ws[i]!;
    }
    const meanU = sumU / sumW;
    alpha0 += meanU;
    for (const c of uniqCats) {
      if ((catCounts.get(c) ?? 0) >= minPeers) u.set(c, u.get(c)! - meanU);
    }
  }

  // Convert centered intercept alpha0 (at lnRef) to logAlpha for ln(mcap) = logAlpha + beta * ln(tvl)
  const globalLogAlpha = alpha0 - beta * lnRef;
  const catAlphaMap = new Map<string, { logAlpha: number; peerCount: number; rawMedian: number; usedCat: boolean }>();
  for (const c of uniqCats) {
    const n = catCounts.get(c)!;
    const usedCat = n >= minPeers;
    const logAlpha = usedCat ? globalLogAlpha + (u.get(c) ?? 0) : globalLogAlpha;
    catAlphaMap.set(c, {
      logAlpha,
      peerCount: n,
      rawMedian: median(byCatRatios.get(c)!),
      usedCat,
    });
  }

  return { beta, refTvl, lnRef, varLnTvl, peerCount: peers.length, globalLogAlpha, catAlphaMap };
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
  /** Label-free root-slug counts over the whole snapshot (transductive; no labels used). */
  rootN: ReadonlyMap<string, number>;
  /** Label-free suite lineage metadata over the whole snapshot (R2-1A). */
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
  logregWeight: number;
  /** Count suite siblings from every snapshot row (label-free) instead of the training fold only. */
  rootAll: boolean;
  /** Label-free suite lineage maturity & scale features (R2-1A). */
  useLineage?: boolean;
  /** Label-free domain entity & receipt-ticker lexicon flags (R2-2B). */
  useLexicon?: boolean;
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
  return f;
}

/** Deterministic Newton-Raphson / IRLS solver for Grouped-L2 logistic regression. */
function fitL2LogReg(X: readonly number[][], y: readonly number[], lambdas: readonly number[], maxIter = 25): number[] {
  const n = X.length;
  const d = X[0]!.length;
  const w = new Float64Array(d);

  for (let it = 0; it < maxIter; it++) {
    const H = Array.from({ length: d }, () => new Float64Array(d));
    const g = new Float64Array(d);
    for (let i = 0; i < n; i++) {
      const xi = X[i]!;
      let z = 0;
      for (let j = 0; j < d; j++) z += w[j]! * xi[j]!;
      const pr = sigmoid(z);
      const r = y[i]! - pr;
      const wt = Math.max(1e-6, pr * (1 - pr));
      for (let j = 0; j < d; j++) {
        g[j] = g[j]! + xi[j]! * r;
        const wxi = wt * xi[j]!;
        for (let k = j; k < d; k++) H[j]![k] = H[j]![k]! + wxi * xi[k]!;
      }
    }
    for (let j = 0; j < d; j++) {
      for (let k = 0; k < j; k++) H[j]![k] = H[k]![j]!;
      const lam = j === 0 ? 1e-6 : lambdas[j]!;
      H[j]![j] = H[j]![j]! + lam;
      if (j > 0) g[j] = g[j]! - lam * w[j]!;
    }

    const A = H.map((row, r) => {
      const aug = new Float64Array(d + 1);
      aug.set(row);
      aug[d] = g[r]!;
      return aug;
    });
    for (let col = 0; col < d; col++) {
      let piv = col;
      for (let r = col + 1; r < d; r++) {
        if (Math.abs(A[r]![col]!) > Math.abs(A[piv]![col]!)) piv = r;
      }
      if (piv !== col) {
        const tmp = A[col]!;
        A[col] = A[piv]!;
        A[piv] = tmp;
      }
      const diag = A[col]![col]!;
      if (Math.abs(diag) < 1e-12) continue;
      for (let r = col + 1; r < d; r++) {
        const factor = A[r]![col]! / diag;
        for (let c = col; c <= d; c++) A[r]![c] = A[r]![c]! - factor * A[col]![c]!;
      }
    }
    const delta = new Float64Array(d);
    for (let r = d - 1; r >= 0; r--) {
      let s = A[r]![d]!;
      for (let c = r + 1; c < d; c++) s -= A[r]![c]! * delta[c]!;
      delta[r] = Math.abs(A[r]![r]!) > 1e-12 ? s / A[r]![r]! : 0;
    }
    let maxStep = 0;
    for (let j = 0; j < d; j++) {
      w[j] = w[j]! + delta[j]!;
      maxStep = Math.max(maxStep, Math.abs(delta[j]!));
    }
    if (maxStep < 1e-6) break;
  }

  return Array.from(w);
}

function precomputeSplitCuts(X: readonly number[][], maxBins = 24): number[][] {
  const n = X.length;
  const d = X[0]!.length;
  const cuts: number[][] = new Array(d);
  for (let f = 0; f < d; f++) {
    const vals = new Float64Array(n);
    for (let i = 0; i < n; i++) vals[i] = X[i]![f]!;
    vals.sort();
    const uniq: number[] = [];
    for (let i = 0; i < n; i++) {
      if (i === 0 || vals[i]! > vals[i - 1]! + 1e-12) uniq.push(vals[i]!);
    }
    if (uniq.length <= 1) {
      cuts[f] = [];
      continue;
    }
    if (uniq.length - 1 <= maxBins) {
      const ts: number[] = [];
      for (let i = 0; i < uniq.length - 1; i++) ts.push(0.5 * (uniq[i]! + uniq[i + 1]!));
      cuts[f] = ts;
    } else {
      const ts: number[] = [];
      for (let b = 1; b <= maxBins; b++) {
        const idx = Math.floor((b * uniq.length) / (maxBins + 1));
        const t = 0.5 * (uniq[idx - 1]! + uniq[idx]!);
        if (ts.length === 0 || t > ts[ts.length - 1]! + 1e-12) ts.push(t);
      }
      cuts[f] = ts;
    }
  }
  return cuts;
}

function buildNewtonTree(
  X: readonly number[][],
  cuts: readonly number[][],
  g: Float64Array,
  h: Float64Array,
  indices: readonly number[],
  depth: number,
  maxDepth: number,
  regLambda: number,
  minChildH: number,
  gamma: number,
  featMask: readonly boolean[],
): GbdtNode {
  let G = 0;
  let H = 0;
  for (let i = 0; i < indices.length; i++) {
    const idx = indices[i]!;
    G += g[idx]!;
    H += h[idx]!;
  }
  const leafVal = -G / (H + regLambda);
  if (depth >= maxDepth || indices.length < 8 || H < 2 * minChildH) {
    return { leaf: true, val: leafVal };
  }
  const parentScore = (G * G) / (H + regLambda);
  let bestGain = 0;
  let bestFeat = -1;
  let bestThresh = 0;

  for (let f = 0; f < cuts.length; f++) {
    if (!featMask[f]) continue;
    const ts = cuts[f]!;
    const m = ts.length;
    if (m === 0) continue;
    const binG = new Float64Array(m + 1);
    const binH = new Float64Array(m + 1);
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i]!;
      const v = X[idx]![f]!;
      let lo = 0;
      let hi = m;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (v <= ts[mid]!) hi = mid;
        else lo = mid + 1;
      }
      binG[lo] = binG[lo]! + g[idx]!;
      binH[lo] = binH[lo]! + h[idx]!;
    }
    let GL = 0;
    let HL = 0;
    for (let b = 0; b < m; b++) {
      GL += binG[b]!;
      HL += binH[b]!;
      const GR = G - GL;
      const HR = H - HL;
      if (HL < minChildH || HR < minChildH) continue;
      const gain = 0.5 * ((GL * GL) / (HL + regLambda) + (GR * GR) / (HR + regLambda) - parentScore) - gamma;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = f;
        bestThresh = ts[b]!;
      }
    }
  }
  if (bestFeat === -1) return { leaf: true, val: leafVal };

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let i = 0; i < indices.length; i++) {
    const idx = indices[i]!;
    if (X[idx]![bestFeat]! <= bestThresh) leftIdx.push(idx);
    else rightIdx.push(idx);
  }
  return {
    leaf: false,
    feat: bestFeat,
    thresh: bestThresh,
    left: buildNewtonTree(X, cuts, g, h, leftIdx, depth + 1, maxDepth, regLambda, minChildH, gamma, featMask),
    right: buildNewtonTree(X, cuts, g, h, rightIdx, depth + 1, maxDepth, regLambda, minChildH, gamma, featMask),
  };
}

function predictNewtonTree(node: GbdtNode, x: readonly number[]): number {
  let cur = node;
  while (!cur.leaf) {
    cur = x[cur.feat!]! <= cur.thresh! ? cur.left! : cur.right!;
  }
  return cur.val!;
}

/** Deterministic second-order Newton GBDT (depth-2, quantile-binned, fixed-seed). */
function fitNewtonGbdt(X: readonly number[][], y: readonly number[], seed: number): GbdtModel {
  const nTrees = 70;
  const lr = 0.05;
  const maxDepth = 2;
  const regLambda = 12;
  const minChildH = 4;
  const gamma = 0.1;
  const subsample = 0.8;
  const colSample = 0.7;

  const n = X.length;
  const d = X[0]!.length;
  const posRate = y.reduce((s, v) => s + v, 0) / Math.max(1, n);
  const baseScore = logit(posRate);
  const F = new Float64Array(n).fill(baseScore);
  const cuts = precomputeSplitCuts(X, 24);
  const g = new Float64Array(n);
  const h = new Float64Array(n);
  const rng = makeSeededRng(seed);
  const trees: GbdtNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    for (let i = 0; i < n; i++) {
      const pr = sigmoid(F[i]!);
      g[i] = pr - y[i]!;
      h[i] = Math.max(1e-4, pr * (1 - pr));
    }
    const indices: number[] = [];
    for (let i = 0; i < n; i++) if (rng() < subsample) indices.push(i);
    const featMask = Array.from({ length: d }, () => rng() < colSample);
    const tree = buildNewtonTree(X, cuts, g, h, indices, 0, maxDepth, regLambda, minChildH, gamma, featMask);
    trees.push(tree);
    for (let i = 0; i < n; i++) F[i] = F[i]! + lr * predictNewtonTree(tree, X[i]!);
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
    ),
  );
  return GBDT_BAG_SEEDS.map((seed) => fitNewtonGbdt(Xtr, trY, seed));
}

/** Fit LogReg + GBDT on (trItems, trY) and return a scorer for held-out rows (blend logit components). */
function fitCohortMembers(
  trItems: readonly SnapshotProtocol[],
  trY: readonly number[],
  asOf: string,
  cfg: CohortEvalConfig,
  meta: CohortGlobalMeta,
  innerSeed: number,
  sharedStats?: CohortStats,
  sharedInner?: InnerOofCache,
): { stats: CohortStats; weights: number[]; gbdt: GbdtModel[] | null } {
  const stats = sharedStats ?? computeCohortStats(trItems, trY, asOf, cfg.minChainCount, meta);
  const trLin = trItems.map((p, idx) => extractCohortLinFeatures(p, asOf, stats, true, trY[idx]!, cfg));
  const weights = fitL2LogReg(
    trLin.map((r) => r.f),
    trY,
    trLin[0]!.pen,
  );
  const gbdt = cfg.useGbdt ? fitGbdtBagWithInnerOof(trItems, trY, asOf, cfg, meta, innerSeed, sharedInner) : null;
  return { stats, weights, gbdt };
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
  };
}

function scoreCohortMembers(
  m: { stats: CohortStats; weights: number[]; gbdt: GbdtModel[] | null },
  p: SnapshotProtocol,
  asOf: string,
  cfg: CohortEvalConfig,
  isMember: boolean,
  ySelf: number,
): { zL: number; zG: number } {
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
    );
    zG = 0;
    for (const g of m.gbdt) zG += predictNewtonGbdt(g, xT);
    zG /= m.gbdt.length;
  }
  return { zL, zG };
}

interface CohortOof {
  zL: number[];
  zG: number[];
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
    }
  }
  return { zL, zG };
}

function blendLogit(o: CohortOof, wLogit: number): number[] {
  return o.zL.map((v, i) => wLogit * v + (1 - wLogit) * o.zG[i]!);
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
): RepSummary {
  const aucs = oofs.map((o) => computeRocAuc(blendLogit(o, wLogit), labels));
  const bds = oofs.map((o) => aucOver(blendLogit(o, wLogit), labels, bdIdx));
  const briers = oofs.map((o) => brierOf(blendLogit(o, wLogit), labels));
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
  const z = blendLogit(o, cfg.useGbdt ? cfg.logregWeight : 1);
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
  const s = summarizeOof(oofs, labels, labels.map((_, i) => i), cfg.useGbdt ? cfg.logregWeight : 1);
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
): Map<string, number> {
  const n = cohortSet.length;
  const labels = cohortSet.map((p) => (recordsNoToken(p) ? 0 : 1));
  const meta = cohortGlobalMetaOf(cohortSet, asOf);
  const acc = new Float64Array(n);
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
      const mFull = fitCohortMembers(trItems, trY, asOf, cfgFull, meta, innerSeed, sharedStats, sharedInner);
      const mCore = fitCohortMembers(trItems, trY, asOf, cfgCore, meta, innerSeed, sharedStats, sharedInner);
      for (const i of teIdx) {
        const p = cohortSet[i]!;
        const r = p.slug.split('-')[0] ?? '';
        const hasSib = r.length >= 4 && (sharedStats.rootStats.get(r)?.n ?? 0) >= 1;
        let z: number;
        if (hasSib && wFull >= 1) {
          const sf = scoreCohortMembers(mFull, p, asOf, cfgFull, false, labels[i]!);
          z = cfgFull.logregWeight * sf.zL + (1 - cfgFull.logregWeight) * sf.zG;
        } else if (hasSib) {
          const sf = scoreCohortMembers(mFull, p, asOf, cfgFull, false, labels[i]!);
          const sc = scoreCohortMembers(mCore, p, asOf, cfgCore, false, labels[i]!);
          const zF = cfgFull.logregWeight * sf.zL + (1 - cfgFull.logregWeight) * sf.zG;
          const zC = cfgCore.logregWeight * sc.zL + (1 - cfgCore.logregWeight) * sc.zG;
          z = wFull * zF + (1 - wFull) * zC;
        } else {
          const sc = scoreCohortMembers(mCore, p, asOf, cfgCore, false, labels[i]!);
          z = cfgCore.logregWeight * sc.zL + (1 - cfgCore.logregWeight) * sc.zG;
        }
        acc[i] = acc[i]! + z;
      }
    }
  }
  const out = new Map<string, number>();
  cohortSet.forEach((p, i) => out.set(p.slug, acc[i]! / CROSSFIT_SEEDS.length));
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

function predictCohortTokenRate(p: SnapshotProtocol, asOf: string, model: FittedCohortModel, knobs: ModelKnobs): number {
  // Cohort rows are served from cross-fitted gated logits (models that never saw the row's own label).
  const cf = model.crossfit_logit.get(p.slug);
  if (cf !== undefined) return clamp(sigmoid(cf), 0.02, 0.98);
  const cfgBase = {
    coreLam: knobs.cohort_core_l2_lambda,
    ohLam: knobs.cohort_onehot_l2_lambda,
    minChainCount: 5,
    verAny: true,
    useGbdt: true,
    logregWeight: model.logreg_weight,
    rootAll: true,
    useLineage: true,
    useLexicon: true,
  };
  const r = p.slug.split('-')[0] ?? '';
  const hasSib = r.length >= 4 && (model.stats.rootStats.get(r)?.n ?? 0) >= 1;
  const scCore = scoreCohortMembers(
    { stats: model.stats, weights: model.core_weights, gbdt: model.core_gbdt_models },
    p,
    asOf,
    { ...cfgBase, useSibTok: false },
    false,
    0,
  );
  const zCore = model.logreg_weight * scCore.zL + (1 - model.logreg_weight) * scCore.zG;
  if (!hasSib) return clamp(sigmoid(zCore), 0.02, 0.98);
  const scFull = scoreCohortMembers(
    { stats: model.stats, weights: model.weights, gbdt: model.gbdt_models },
    p,
    asOf,
    { ...cfgBase, useSibTok: true },
    false,
    0,
  );
  const zFull = model.logreg_weight * scFull.zL + (1 - model.logreg_weight) * scFull.zG;
  return clamp(sigmoid(model.gate_sib_weight * zFull + (1 - model.gate_sib_weight) * zCore), 0.02, 0.98);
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

  const categoryMultiples: Record<string, CategoryMultipleFit> = {};
  for (const cat of [...core.catAlphaMap.keys()].sort(cmpCodeUnit)) {
    const info = core.catAlphaMap.get(cat)!;
    const shrunkAtRef = Math.exp(info.logAlpha + (core.beta - 1) * core.lnRef);
    categoryMultiples[cat] = {
      category: cat,
      peer_count: info.peerCount,
      raw_median_ratio: roundTo(info.rawMedian, 4),
      shrunk_mult_at_ref: roundTo(shrunkAtRef, 4),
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
  // Core track: no label-derived sibling features (suite size, lineage 1A & lexicon 2B are label-free).
  const cfgNoSibEns: CohortEvalConfig = {
    ...cfgGrpL2,
    useGbdt: true,
    logregWeight: knobs.cohort_logreg_weight,
    rootAll: true,
    useLineage: true,
    useLexicon: true,
  };
  const cfgSibLin: CohortEvalConfig = {
    ...cfgGrpL2,
    useSibTok: true,
  };
  const cfgV3: CohortEvalConfig = {
    ...cfgSibLin,
    useGbdt: true,
    logregWeight: knobs.cohort_logreg_weight,
    rootAll: true,
    useLineage: true,
    useLexicon: true,
  };

  const asOf = snapshot.as_of;
  const allIdx = cohortLabels.map((_, i) => i);
  const boardSlugs = new Set(classifyProtocols(snapshot).candidates.map((c) => c.protocol.slug));
  // Bd = positives (token recorded) vs the no-token rows that can actually appear on the board.
  const bdIdx = allIdx.filter((i) => cohortLabels[i] === 1 || boardSlugs.has(cohortSet[i]!.slug));
  const wBlend = knobs.cohort_logreg_weight;

  const cohV1 = evalLegacyCohortSplit(cohortSet, cohortFolds, asOf);
  const cohV2 = evalCohortEnsemble(cohortSet, cohortFolds, asOf, cfgV2);
  const cohGrpL2 = evalCohortEnsemble(cohortSet, cohortFolds, asOf, cfgGrpL2);
  const cohSibLin = evalCohortEnsemble(cohortSet, cohortFolds, asOf, cfgSibLin);

  const repV2 = evalRepeatedCohort(cohortSet, repFoldsList, asOf, cfgV2);
  const repGrpL2 = evalRepeatedCohort(cohortSet, repFoldsList, asOf, cfgGrpL2);
  const repSibLin = evalRepeatedCohort(cohortSet, repFoldsList, asOf, cfgSibLin);

  // Core (sibling-label-free), ungated full, and gated two-model blend (production) OOF logits.
  const coreB = evalCohortOof(cohortSet, cohortFolds, asOf, cfgNoSibEns);
  const fullB = evalCohortOof(cohortSet, cohortFolds, asOf, cfgV3);
  const coreR = repFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgNoSibEns));
  const coreG = grpFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgNoSibEns));
  const fullR = repFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgV3));
  const fullG = grpFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgV3));

  const sibMaskB = hasTrainSiblingMask(cohortSet, cohortFolds, 4);
  const sibMasksR = repFoldsList.map((f) => hasTrainSiblingMask(cohortSet, f, 4));
  const sibMasksG = grpFoldsList.map((f) => hasTrainSiblingMask(cohortSet, f, 4));
  const gatedB = gateCohortOof(fullB, coreB, sibMaskB, COHORT_GATE_SIB_WEIGHT);
  const gatedR = fullR.map((o, k) => gateCohortOof(o, coreR[k]!, sibMasksR[k]!, COHORT_GATE_SIB_WEIGHT));
  const gatedG = fullG.map((o, k) => gateCohortOof(o, coreG[k]!, sibMasksG[k]!, COHORT_GATE_SIB_WEIGHT));

  const cohFinalZ = blendLogit(gatedB, wBlend);
  const cohFinal = { auc: computeRocAuc(cohFinalZ, cohortLabels), brier: brierOf(cohFinalZ, cohortLabels) };
  const coreBAuc = computeRocAuc(blendLogit(coreB, wBlend), cohortLabels);
  const coreBBd = aucOver(blendLogit(coreB, wBlend), cohortLabels, bdIdx);
  const fullBBd = aucOver(cohFinalZ, cohortLabels, bdIdx);
  const repFinal = summarizeOof(gatedR, cohortLabels, bdIdx, wBlend);
  const grpFinal = summarizeOof(gatedG, cohortLabels, bdIdx, wBlend);
  const repUngated = summarizeOof(fullR, cohortLabels, bdIdx, wBlend);
  const grpUngated = summarizeOof(fullG, cohortLabels, bdIdx, wBlend);
  const repNoSibEns = summarizeOof(coreR, cohortLabels, bdIdx, wBlend);
  const grpNoSibEns = summarizeOof(coreG, cohortLabels, bdIdx, wBlend);
  const cfgNoSibOld: CohortEvalConfig = { ...cfgNoSibEns, rootAll: false, useLineage: false, useLexicon: false };
  const cfgNoSibV4: CohortEvalConfig = { ...cfgNoSibEns, rootAll: true, useLineage: false, useLexicon: false };
  const coreOldR = summarizeOof(
    repFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgNoSibOld)),
    cohortLabels,
    bdIdx,
    wBlend,
  );
  const coreOldG = summarizeOof(
    grpFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgNoSibOld)),
    cohortLabels,
    bdIdx,
    wBlend,
  );
  const coreV4R = summarizeOof(
    repFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgNoSibV4)),
    cohortLabels,
    bdIdx,
    wBlend,
  );
  const coreV4G = summarizeOof(
    grpFoldsList.map((f) => evalCohortOof(cohortSet, f, asOf, cfgNoSibV4)),
    cohortLabels,
    bdIdx,
    wBlend,
  );
  const coreLogitR = summarizeOof(coreR, cohortLabels, bdIdx, 1);
  const coreGbdtR = summarizeOof(coreR, cohortLabels, bdIdx, 0);
  const coreLogitG = summarizeOof(coreG, cohortLabels, bdIdx, 1);
  const coreGbdtG = summarizeOof(coreG, cohortLabels, bdIdx, 0);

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
    const inFull = evalCohortOof(cohortSet, folds, asOf, cfgV3, true);
    const inCore = evalCohortOof(cohortSet, folds, asOf, cfgNoSibEns, true);
    const zIn = blendLogit(gateCohortOof(inFull, inCore, sibMasksR[k]!, COHORT_GATE_SIB_WEIGHT), wBlend);
    const zOut = blendLogit(gatedR[k]!, wBlend);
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
  const fullMembers = fitCohortMembers(cohortSet, cohortLabels, asOf, cfgV3, metaAll, 777, fullStats, fullInner);
  const coreMembers = fitCohortMembers(cohortSet, cohortLabels, asOf, cfgNoSibEns, metaAll, 777, fullStats, fullInner);
  const fullW = fullMembers.weights;
  const fullGbdtModels = fullMembers.gbdt ?? [];
  const coreW = coreMembers.weights;
  const coreGbdtModels = coreMembers.gbdt ?? [];
  const crossfitLogit = crossFitCohortLogits(cohortSet, asOf, cfgV3, cfgNoSibEns, COHORT_GATE_SIB_WEIGHT);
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

  const log3 = Math.log10(3);
  const looMed = median(looErrs);
  const looMean = looErrs.reduce((s, v) => s + v, 0) / looErrs.length;
  const looW3x = (looErrs.filter((e) => e <= log3).length / looErrs.length) * 100;
  const baseW3x = (baseErrs.filter((e) => e <= log3).length / baseErrs.length) * 100;

  const ablationDecisions: AblationRecord[] = [
    {
      target: 'valuation',
      feature: 'Joint Huber-IRLS scale curve (vs OLS FE)',
      decision: 'UPGRADE',
      cv4_metric: `4F med ${v1Cv4.med.toFixed(3)} -> ${cv4Val.med.toFixed(3)}`,
      loocv_or_brier: `4F mean ${v1Cv4.mean.toFixed(3)} -> ${cv4Val.mean.toFixed(3)}`,
      rationale: 'Downweights MCap/TVL outliers and estimates beta jointly with shrunk category effects.',
    },
    {
      target: 'valuation',
      feature: 'Shrinkage prior k=8, min_peers=3 (vs k=6)',
      decision: 'UPGRADE',
      cv4_metric: `4F w3x ${k6Cv4.w3x.toFixed(1)}% -> ${cv4Val.w3x.toFixed(1)}%`,
      loocv_or_brier: `4F mean ${k6Cv4.mean.toFixed(3)} -> ${cv4Val.mean.toFixed(3)}`,
      rationale: 'Stronger Empirical-Bayes pooling tightens small-category variance while keeping fallback clean.',
    },
    {
      target: 'valuation',
      feature: '7d TVL momentum (w=0.10 on [-30%,+60%])',
      decision: 'KEEP',
      cv4_metric: `4F w3x ${noGrowthCv4.w3x.toFixed(1)}% -> ${cv4Val.w3x.toFixed(1)}%`,
      loocv_or_brier: `LOO med ${looMed.toFixed(3)} (rho ${spearmanCorrelation(looPreds, looActuals).toFixed(3)})`,
      rationale: 'Tighter clamps & lower weight retain momentum signal without noisy tail extrapolation.',
    },
    {
      target: 'valuation',
      feature: 'Age maturity multiplier (v1 0.78x-1.10x)',
      decision: 'DROP',
      cv4_metric: `4F mean ${cv4Val.mean.toFixed(3)} vs ${withMatCv4.mean.toFixed(3)}`,
      loocv_or_brier: `4F rho ${cv4Val.rho.toFixed(3)} vs ${withMatCv4.rho.toFixed(3)}`,
      rationale: 'Age predicts token presence (kept in cohort model), not conditional MCap/TVL multiple.',
    },
    {
      target: 'valuation',
      feature: 'Chain breadth bonus (v1 +2.5%/chain)',
      decision: 'DROP',
      cv4_metric: `4F w3x ${cv4Val.w3x.toFixed(1)}% vs ${withBreadthCv4.w3x.toFixed(1)}%`,
      loocv_or_brier: `4F mean ${cv4Val.mean.toFixed(3)} vs ${withBreadthCv4.mean.toFixed(3)}`,
      rationale: 'Multi-chain count lifts cohort token share but adds valuation noise once TVL is controlled.',
    },
    {
      target: 'cohort',
      feature: 'Grouped L2 (core=2, one-hot=6) + ch>=5 + ver',
      decision: 'UPGRADE',
      cv4_metric: `4F ${cohV2.auc.toFixed(3)} -> ${cohGrpL2.auc.toFixed(3)}`,
      loocv_or_brier: `5x4F ${repV2.meanAuc.toFixed(3)} -> ${repGrpL2.meanAuc.toFixed(3)}`,
      rationale: 'Lower core penalty preserves hygiene/spline signal while stronger one-hot penalty curbs chain variance.',
    },
    {
      target: 'cohort',
      feature: 'Compact 2-feature sibling encoding (has-token flag + log ratio; inner 5F OOF for GBDT)',
      decision: 'UPGRADE',
      cv4_metric: `4F ${cohGrpL2.auc.toFixed(3)} -> ${cohSibLin.auc.toFixed(3)}`,
      loocv_or_brier: `5x4F ${repGrpL2.meanAuc.toFixed(3)} -> ${repSibLin.meanAuc.toFixed(3)}`,
      rationale: 'Drops raw sibling counts in GBDT & redundant negative flag in LogReg (2 features vs 3); GBDT keeps inner 5F OOF to avoid within-group LOO leakage.',
    },
    {
      target: 'cohort',
      feature: '75/25 LogReg + 3-bag Newton GBDT ensemble',
      decision: 'UPGRADE',
      cv4_metric: `4F ${cohFinal.auc.toFixed(3)} (Brier ${cohFinal.brier.toFixed(4)})`,
      loocv_or_brier: `5x4F ${repFinal.meanAuc.toFixed(3)} (grp ${grpFinal.meanAuc.toFixed(3)})`,
      rationale: 'Depth-2 Newton GBDT with inner 5F OOF encoding lifts 5x4F AUC (both with & without sibling features).',
    },
    {
      target: 'cohort',
      feature: 'Whole-snapshot suite size, label-free (core track)',
      decision: 'UPGRADE',
      cv4_metric: `core 5x4F ${coreV4R.meanAuc.toFixed(3)} (was ${coreOldR.meanAuc.toFixed(3)})`,
      loocv_or_brier: `core root-grouped ${coreV4G.meanAuc.toFixed(3)} (was ${coreOldG.meanAuc.toFixed(3)})`,
      rationale: 'Train-fold counts shrank suite size for held-out rows and zeroed it when a whole suite is held out; counting every snapshot row uses no labels and removes that mismatch.',
    },
    {
      target: 'cohort',
      feature: 'Suite lineage maturity/scale (1A) + entity/receipt lexicon (2B) bundle (core track)',
      decision: 'UPGRADE',
      cv4_metric: `core 5x4F ${coreV4R.meanAuc.toFixed(3)} -> ${repNoSibEns.meanAuc.toFixed(3)} (Bd ${repNoSibEns.meanBd.toFixed(3)})`,
      loocv_or_brier: `core grp ${coreV4G.meanAuc.toFixed(3)} -> ${grpNoSibEns.meanAuc.toFixed(3)} (Bd_G ${grpNoSibEns.meanBd.toFixed(3)})`,
      rationale: '7 label-free features (parent suite max-age/OG/TVL + service/white-label/receipt/standalone flags) pass the >=+0.0050 bundle gate 10/10 on paired D across R, G, Bd_R & Bd_G.',
    },
    {
      target: 'cohort',
      feature: 'Gated two-model blend (core when 0 train siblings, full w=1 when >=1)',
      decision: 'UPGRADE',
      cv4_metric: `root-grouped ${grpUngated.meanAuc.toFixed(3)} -> ${grpFinal.meanAuc.toFixed(3)}`,
      loocv_or_brier: `5x4F ${repUngated.meanAuc.toFixed(3)} -> ${repFinal.meanAuc.toFixed(3)} (Bd ${repFinal.meanBd.toFixed(3)})`,
      rationale: 'Routes unseen suites and singletons to the core model while keeping full sibling signal when >=1 labeled sibling is in train (w*=1 selected on mixed-exposure CV logloss).',
    },
    {
      target: 'cohort',
      feature: 'Cross-fitted board scoring (K=10 x 10 partitions)',
      decision: 'UPGRADE',
      cv4_metric: `in-sample retraining inflates AUC by +${(avg(inAuc) - avg(outAuc)).toFixed(3)}`,
      loocv_or_brier: `board scores ${(avg(shifts) * 100).toFixed(1)}pp, rank rho ${avg(rhos).toFixed(3)}`,
      rationale: 'Scoring a row with a model trained on its own label-0 pushes board rows down; every row is now scored only by models that never saw it, as the CV validates.',
    },
    {
      target: 'cohort',
      feature: 'Round 2 dropped: wrapper slopes (1B), Zipf chains (2A), chain-beta (2C), offset GBDT (R2-3), pairwise ranker (R2-4), orth sibling (R2-5), val suite-TVL/mp1 (R2-6)',
      decision: 'DROP',
      cv4_metric: 'failed pre-set gates on paired D / LOOCV',
      loocv_or_brier: 'no accepted lift over 1A+2B + gated full',
      rationale: 'Each candidate was benchmarked on paired 10-seed D (or peer LOOCV/4F for R2-6) and rejected when missing its gate; only 1A+2B cleared the bundle gate cleanly.',
    },
    {
      target: 'cohort',
      feature: 'Non-linear TVL/age interactions & gecko/symbol',
      decision: 'DROP',
      cv4_metric: `5x4F <= ${repV2.meanAuc.toFixed(3)} (no gain)`,
      loocv_or_brier: 'gecko/symbol = target leak',
      rationale: 'Quadratic TVL, cat-rel TVL & interactions did not beat repeated CV; gecko_id/symbol define the label.',
    },
  ];

  return {
    version: MODEL_VERSION,
    knobs,
    beta: roundTo(core.beta, 4),
    ref_tvl_usd: Math.round(core.refTvl),
    var_ln_tvl: roundTo(core.varLnTvl, 4),
    global_log_alpha: roundTo(core.globalLogAlpha, 6),
    global_mult_at_ref: roundTo(globalMultAtRef, 4),
    global_raw_median_ratio: roundTo(globalRawMedian, 4),
    p10_norm_z: roundTo(p10NormZ, 4),
    p90_norm_z: roundTo(p90NormZ, 4),
    category_multiples: categoryMultiples,
    cohort_global_rate: roundTo(globalCohortRate, 4),
    cohort_age_rates: cohortAgeRates,
    cohort_model: {
      stats: fullStats,
      weights: fullW.map((v) => roundTo(v, 6)),
      gbdt_models: fullGbdtModels,
      core_weights: coreW.map((v) => roundTo(v, 6)),
      core_gbdt_models: coreGbdtModels,
      gate_sib_weight: COHORT_GATE_SIB_WEIGHT,
      logreg_weight: knobs.cohort_logreg_weight,
      train_slugs: fullTrainSlugs,
      crossfit_logit: crossfitLogit,
    },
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
      loocv_spearman_rho: roundTo(spearmanCorrelation(looPreds, looActuals), 3),
      baseline_median_log10_err: roundTo(median(baseErrs), 3),
      baseline_mean_log10_err: roundTo(baseErrs.reduce((s, v) => s + v, 0) / baseErrs.length, 3),
      baseline_within_3x_pct: roundTo(baseW3x, 1),
      p10_p90_cv_coverage_pct: roundTo(p10P90Coverage, 1),
      cohort_cv4_auc: roundTo(cohFinal.auc, 3),
      cohort_cv4_brier: roundTo(cohFinal.brier, 4),
      cohort_base_brier: roundTo(cohortBaseBrier, 4),
      cohort_brier_skill_pct: roundTo((1 - cohFinal.brier / cohortBaseBrier) * 100, 1),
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
      cohort_core_logit_group5x4_auc: roundTo(coreLogitG.meanAuc, 3),
      cohort_core_gbdt_group5x4_auc: roundTo(coreGbdtG.meanAuc, 3),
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

  const cohortRate = roundTo(predictCohortTokenRate(protocol, asOf, fitted.cohort_model, k), 4);
  const cohortWeighted = Math.max(1, Math.round(implied * cohortRate));

  return {
    age_days: age,
    implied_value_usd: implied,
    value_low_usd: valueLow,
    value_high_usd: valueHigh,
    cohort_token_rate: cohortRate,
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

function targetCapitalUsd(tvlUsd: number): number {
  if (tvlUsd >= 2_000_000_000) return 400;
  if (tvlUsd >= 500_000_000) return 250;
  if (tvlUsd >= 100_000_000) return 150;
  if (tvlUsd >= 25_000_000) return 100;
  return 50;
}

function targetHoldDays(ageDays: number | null): number {
  if (ageDays === null) return 60;
  if (ageDays < 180) return 90;
  if (ageDays < 540) return 60;
  return 45;
}

function primaryActionCopy(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const n = p.name;
  if (c.includes('curator') || c.includes('allocator')) {
    return `Deposit $${capital} of USDC or blue-chip collateral into a curated ${n} vault on ${chain} and hold the vault receipt shares.`;
  }
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) {
    return `Supply $${capital} of USDC or ETH collateral to ${n} on ${chain} and maintain a healthy collateral ratio above 200%.`;
  }
  if (c.includes('dex') || c.includes('liquidity')) {
    return `Provide $${capital} into ${n}'s highest-volume pool on ${chain} using a balanced stable or major-asset pair.`;
  }
  if (c.includes('derivative') || c.includes('perpetual')) {
    return `Deposit $${capital} of USDC margin into ${n} on ${chain} and open a low-leverage (1-2x) delta-managed position.`;
  }
  if (c.includes('basis')) {
    return `Mint or deposit $${capital} into ${n}'s delta-neutral basis vault on ${chain} and keep the receipt token staked.`;
  }
  if (c.includes('rwa')) {
    return `Mint or acquire $${capital} of ${n}'s yield-bearing RWA instrument on ${chain} through its primary issuance interface.`;
  }
  if (c.includes('prediction')) {
    return `Fund $${capital} of USDC on ${n} (${chain}) and take measured positions across two liquid markets to register active volume.`;
  }
  if (c.includes('yield') || c.includes('farm') || c.includes('cedefi')) {
    return `Deposit $${capital} into ${n}'s flagship strategy vault on ${chain} and leave rewards auto-compounding.`;
  }
  if (c.includes('restak') || c.includes('staking')) {
    return `Delegate $${capital} of the native staking asset through ${n} on ${chain} and hold the delegation receipt.`;
  }
  if (c.includes('stable') || c.includes('btc')) {
    return `Mint or wrap $${capital} via ${n} on ${chain} and keep the minted asset active in its native pool.`;
  }
  if (c.includes('payment') || c.includes('card')) {
    return `Load $${capital} into ${n} on ${chain} and route routine transfers or settlement activity through your dedicated account.`;
  }
  if (c.includes('insurance')) {
    return `Underwrite or purchase $${capital} of active cover on ${n} (${chain}) for a full coverage epoch.`;
  }
  if (c.includes('bridge')) {
    return `Bridge $${capital} of USDC through ${n} to ${chain} and deploy the bridged balance in a native pool.`;
  }
  return `Deposit $${capital} of USDC into ${n}'s core product on ${chain} and maintain the open position across snapshots.`;
}

function secondaryActionCopy(p: SnapshotProtocol, secondaryCapital: number, primaryChain: string): string {
  if (p.chains.length >= 2) {
    const secondChain = p.chains[1]!;
    return `Deploy a second $${secondaryCapital} position on ${p.name}'s ${secondChain} deployment (it spans ${p.chains.length} chains) to qualify for multi-chain weighting.`;
  }
  const c = (p.category ?? '').toLowerCase();
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) {
    return `Borrow $${secondaryCapital} against your ${p.name} collateral on ${primaryChain} and repay half after 7 days to record two-sided credit usage.`;
  }
  if (c.includes('dex') || c.includes('liquidity')) {
    return `Execute two organic swaps totaling ~$${secondaryCapital} on ${p.name} (${primaryChain}) in addition to your LP deposit to register router volume.`;
  }
  if (c.includes('derivative') || c.includes('perpetual')) {
    return `Allocate $${secondaryCapital} into ${p.name}'s liquidity/backstop vault on ${primaryChain} or complete 3 limit orders to diversify activity.`;
  }
  if (c.includes('curator') || c.includes('allocator') || c.includes('yield') || c.includes('basis')) {
    return `Split $${secondaryCapital} into a second ${p.name} strategy or lock-boosted vault on ${primaryChain} to avoid single-pool concentration.`;
  }
  if (c.includes('prediction')) {
    return `Provide $${secondaryCapital} of limit-order liquidity on an open ${p.name} market book on ${primaryChain} to earn maker activity credit.`;
  }
  return `Complete one secondary feature interaction (~$${secondaryCapital} swap, stake, or governance vote) inside ${p.name} on ${primaryChain} to establish non-passive usage.`;
}

function cadenceCopy(p: SnapshotProtocol, primaryChain: string, holdWeeks: number): string {
  const momentum = p.change_7d;
  const note =
    momentum !== null && momentum > 5
      ? `TVL rose +${momentum.toFixed(1)}% over 7d, so weekly consistency matters as competition grows.`
      : momentum !== null && momentum < -5
        ? `TVL fell ${momentum.toFixed(1)}% over 7d; verify pool health first, as lower TVL can raise share per dollar.`
        : `TVL is steady over 7d, favoring calm weekly compounding over high-turnover churn.`;
  return `Run one qualifying check-in per week for ${holdWeeks} weeks on ${p.name} (${primaryChain}) — compound rewards, rebalance, or log one organic tx. ${note}`;
}

/**
 * Generate a concrete 7-step farm plan and explicit campaign economics derived strictly
 * from the protocol's snapshot fields (category, chains, TVL, 7d change, age).
 */
export function buildFarmPlan(
  p: SnapshotProtocol,
  ageDays: number | null,
): { economics: FarmEconomics; steps: FarmStepDetail[] } {
  const primaryChain = p.chains.length > 0 ? p.chains[0]! : 'its primary chain';
  const secondChain = p.chains.length >= 2 ? p.chains[1]! : primaryChain;
  const gas = chainGasProfile(primaryChain);
  const secondGas = chainGasProfile(secondChain);
  const capital = targetCapitalUsd(p.tvl_usd);
  const secondaryCapital = Math.max(25, Math.round((capital * 0.3) / 5) * 5);
  const totalCapital = capital + secondaryCapital;
  const holdDays = targetHoldDays(ageDays);
  const holdWeeks = Math.ceil(holdDays / 7);
  const weeklyMinTotal = roundTo(gas.weeklyMin * holdWeeks, 2);
  const weeklyMaxTotal = roundTo(gas.weeklyMax * holdWeeks, 2);
  const estGasMin = roundTo(gas.setupMin + gas.txMin + secondGas.txMin + weeklyMinTotal + gas.txMin * 1.5, 2);
  const estGasMax = roundTo(gas.setupMax + gas.txMax + secondGas.txMax + weeklyMaxTotal + gas.txMax * 1.5, 2);
  const totalGasBand = fmtUsdRange(estGasMin, estGasMax);
  const weeklyTotalBand = fmtUsdRange(weeklyMinTotal, weeklyMaxTotal);
  const claimExitBand = fmtUsdRange(gas.txMin * 1.5, gas.txMax * 1.5);
  const ageLabel = ageDays === null ? 'unreported listing age' : `${ageDays}d tracked without a recorded token`;

  const rawSteps: { phase: string; action: string; cost: string; time: string }[] = [
    {
      phase: 'Wallet Setup',
      action: `Create a dedicated fresh wallet for ${p.name}, fund it from a clean source on ${primaryChain} with $${totalCapital} principal plus a ${totalGasBand} full-campaign gas buffer, and store recovery offline.`,
      cost: `${gas.setup} setup + ${totalGasBand} total campaign gas reserve`,
      time: '10 min day 0',
    },
    {
      phase: 'Core Position',
      action: primaryActionCopy(p, capital, primaryChain),
      cost: `$${capital} principal + ${gas.tx} entry tx`,
      time: '15 min day 0',
    },
    {
      phase: 'Depth Signal',
      action: secondaryActionCopy(p, secondaryCapital, primaryChain),
      cost: `$${secondaryCapital} secondary capital + ${secondGas.tx} tx`,
      time: '10 min day 1-7',
    },
    {
      phase: 'Weekly Cadence',
      action: cadenceCopy(p, primaryChain, holdWeeks),
      cost: `${gas.weekly} (${weeklyTotalBand} across ${holdWeeks} wks)`,
      time: `10 min/wk x ${holdWeeks} wks`,
    },
    {
      phase: 'Hold Window',
      action: `Keep $${totalCapital} total working capital active on ${p.name} across ${holdDays} days (${ageLabel}) so multi-epoch snapshots record durable participation.`,
      cost: `$${totalCapital} locked capital ($0 protocol fee; ${totalGasBand} all-in gas)`,
      time: `${holdDays} days minimum (${holdWeeks} wks)`,
    },
    {
      phase: 'Points Audit',
      action: `Log wallet address, ${primaryChain} tx hashes, and entry dates; inspect ${p.name}'s official docs/points rules before unwinding to confirm season cutoffs and minimum thresholds.`,
      cost: '$0 gas (off-chain verification)',
      time: `10 min biweekly + pre-exit (day ${holdDays})`,
    },
    {
      phase: 'Claim Hygiene',
      action: `If ${p.name} announces a token distribution, verify the claim URL only via official channels, claim and unwind principal, revoke stale approvals, and never pay an upfront claim fee.`,
      cost: `${claimExitBand} exit/claim/revoke gas ($0 upfront fee)`,
      time: '15 min at exit or TGE',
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
      capital_usd: capital,
      secondary_capital_usd: secondaryCapital,
      total_capital_usd: totalCapital,
      hold_days: holdDays,
      hold_weeks: holdWeeks,
      est_gas_min_usd: estGasMin,
      est_gas_max_usd: estGasMax,
    },
    steps,
  };
}

/** Build the complete ranked board and dashboard payload from the sealed snapshot. */
export function buildRadarDataset(
  snapshot: Snapshot,
  knobs: ModelKnobs = DEFAULT_KNOBS,
): { board: BoardRow[]; payload: DashboardPayload } {
  const fitted = fitValuationModel(snapshot, knobs);
  const { candidates, excluded, live } = classifyProtocols(snapshot);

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

  const board: BoardRow[] = scored.map((entry, idx) => {
    const p = entry.protocol;
    const plan = buildFarmPlan(p, entry.score.age_days);
    return {
      rank: idx + 1,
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
      implied_value_usd: entry.score.implied_value_usd,
      value_low_usd: entry.score.value_low_usd,
      value_high_usd: entry.score.value_high_usd,
      cohort_token_rate: entry.score.cohort_token_rate,
      cohort_weighted_usd: entry.score.cohort_weighted_usd,
      valuation: entry.score.valuation,
      farm_economics: plan.economics,
      farm_steps: plan.steps.map((s) => s.line),
    };
  });

  const compactRows: CompactBoardRow[] = board.map((r) => ({
    rank: r.rank,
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
    cohort_token_rate: r.cohort_token_rate,
    cohort_weighted_usd: r.cohort_weighted_usd,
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

  const { cohort_model: _omitCohortWeights, ...publicModel } = fitted;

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
