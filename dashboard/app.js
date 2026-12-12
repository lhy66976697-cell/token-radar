// Token Launch Radar — Interactive Static Dashboard (zero network, zero external dependencies).
// Reads window.RADAR_DATA written by main.ts + lib/model.ts from the sealed DefiLlama snapshot.
// Recomputes valuations & P10-P90 bands live via computeImpliedValue(), derives costed 7-step
// farm plans via buildFarmPlan(), and displays live blind 4-fold Methodology & keep/drop ablations.

(function () {
  'use strict';
  const DATA = window.RADAR_DATA;
  const ROOT = document.getElementById('app');
  if (!DATA || !Array.isArray(DATA.rows)) {
    ROOT.innerHTML = '<div class="noscript-note"><strong>Missing dataset:</strong> run <code>node main.ts --input ../input/snapshot.json</code> to write <code>data.js</code>.</div>';
    return;
  }

  const K0 = { ...DATA.model.knobs };
  const state = {
    view: 'radar', tier: 'all', category: 'all', chain: 'all', search: '', minTvl: 0,
    sortKey: 'rank', sortDir: 'asc', page: 1, pageSize: 20, selectedSlug: null, sandboxOpen: false,
    sandbox: { beta: DATA.model.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span, breadth_per_chain: K0.breadth_per_chain },
    liveSearch: '', liveFitOnly: false, excludedReason: 'all', checkedSteps: {},
  };

  const el = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const esc = (s) => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const fmtPct = (v) => (v == null || !Number.isFinite(v) ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(1)}%`);
  const fmtAge = (d) => (d == null ? 'Unknown' : d >= 365 ? `${(d / 365).toFixed(1)}y` : d >= 60 ? `${Math.round(d / 30.4)}mo` : `${d}d`);
  const chainsMarkup = (list, cap) => list.slice(0, cap).map((c) => `<span class="chain-tag">${esc(c)}</span>`).join('') + (list.length > cap ? `<span class="chain-tag">+${list.length - cap}</span>` : '');
  const kpi = (l, v, n, cls = '') => `<div class="kpi-card ${cls}"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div><div class="kpi-note">${n}</div></div>`;
  const stat = (l, v, s, cls = '') => `<div class="detail-stat ${cls}"><div class="detail-stat-label">${l}</div><div class="detail-stat-val">${v}</div><div class="detail-stat-sub">${s}</div></div>`;
  const factor = (n, num, d) => `<div class="factor-card"><div class="factor-name">${n}</div><div class="factor-num">${num}</div><div class="factor-desc">${d}</div></div>`;

  function fmtUsd(n) {
    if (n == null || !Number.isFinite(n)) return '—';
    const a = Math.abs(n);
    if (a >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
    if (a >= 1e6) return `$${(n / 1e6).toFixed(a >= 1e8 ? 1 : 2)}M`;
    if (a >= 1e3) return `$${(n / 1e3).toFixed(1)}K`;
    return `$${Math.round(n).toLocaleString('en-US')}`;
  }

  function fmtRange(lo, hi) {
    const f = (v) => (v < 1 ? `$${v.toFixed(2)}` : v < 10 && v % 1 !== 0 ? `$${v.toFixed(1)}` : `$${Math.round(v)}`);
    return `${f(lo)}-${f(hi)}`;
  }

  function isSandboxModified() {
    const s = state.sandbox;
    return Math.abs(s.beta - DATA.model.beta) > 1e-4 || Math.abs(s.growth_weight - K0.growth_weight) > 1e-4 || Math.abs(s.maturity_span - K0.maturity_span) > 1e-4 || Math.abs(s.breadth_per_chain - K0.breadth_per_chain) > 1e-4;
  }

  /** Live valuation + conformal-leverage P10-P90 engine mirroring lib/model.ts scoreProtocol(). */
  function computeImpliedValue(row, model, sb) {
    const k = model.knobs;
    const scaleFactor = Math.pow(Math.max(1, row.tvl_usd) / model.ref_tvl_usd, sb.beta - 1);
    const growthPct = clamp(row.change_7d ?? 0, k.growth_min_pct, k.growth_max_pct);
    const growthMult = 1 + (growthPct / 100) * sb.growth_weight;
    const effAge = row.age_days ?? k.unknown_age_days;
    const maturityMult = (1.0 - sb.maturity_span * 0.5) + (Math.min(effAge, k.maturity_cap_days) / k.maturity_cap_days) * sb.maturity_span;
    const breadthMult = 1 + Math.min(Math.max(0, row.chains.length - 1), k.breadth_max_extra) * sb.breadth_per_chain;
    const implied = Math.max(1, Math.min(1e14, Math.round(row.tvl_usd * row.cat_mult_at_ref * scaleFactor * growthMult * maturityMult * breadthMult)));
    const lev = row.leverage || 1.05;
    return {
      implied_value_usd: implied,
      value_low_usd: Math.max(1, Math.min(implied, Math.round(implied * Math.exp(model.p10_norm_z * lev)))),
      value_high_usd: Math.max(implied, Math.min(1e14, Math.round(implied * Math.exp(model.p90_norm_z * lev)))),
      cohort_weighted_usd: Math.max(1, Math.round(implied * row.cohort_token_rate)),
      scale_factor: scaleFactor, growth_mult: growthMult, maturity_mult: maturityMult, breadth_mult: breadthMult,
      effective_multiple: implied / Math.max(1, row.tvl_usd),
    };
  }

  const LOW_FEE = new Set(['solana', 'sui', 'aptos', 'ton', 'tron', 'near', 'stellar', 'hyperliquid l1', 'monad', 'proton', 'algorand', 'sei']);
  function chainGasProfile(chain) {
    const lc = (chain || '').toLowerCase();
    if (lc === 'ethereum') return { s0: 15, s1: 25, t0: 8, t1: 18, w0: 6, w1: 12, setup: '$15-$25 ETH gas', tx: '$8-$18 ETH gas', weekly: '$6-$12 ETH gas/wk' };
    if (lc === 'bitcoin') return { s0: 8, s1: 15, t0: 5, t1: 12, w0: 4, w1: 8, setup: '$8-$15 BTC fee', tx: '$5-$12 BTC fee', weekly: '$4-$8 BTC fee/wk' };
    if (LOW_FEE.has(lc)) return { s0: 0.25, s1: 1, t0: 0.05, t1: 0.25, w0: 0.15, w1: 0.5, setup: '$0.25-$1 native gas', tx: '$0.05-$0.25 gas', weekly: '$0.15-$0.50 gas/wk' };
    return { s0: 1, s1: 4, t0: 0.25, t1: 1.5, w0: 0.5, w1: 2, setup: '$1-$4 native gas', tx: '$0.25-$1.50 gas', weekly: '$0.50-$2 gas/wk' };
  }

  const targetCapital = (tvl) => (tvl >= 2e9 ? 400 : tvl >= 5e8 ? 250 : tvl >= 1e8 ? 150 : tvl >= 25e6 ? 100 : 50);
  const targetHold = (age) => (age == null ? 60 : age < 180 ? 90 : age < 540 ? 60 : 45);
  const CORE_RULES = [
    [['curator', 'allocator'], (cap, n, ch) => `Deposit $${cap} of USDC or blue-chip collateral into a curated ${n} vault on ${ch} and hold the vault receipt shares.`],
    [['lend', 'cdp', 'collateral'], (cap, n, ch) => `Supply $${cap} of USDC or ETH collateral to ${n} on ${ch} and maintain a healthy collateral ratio above 200%.`],
    [['dex', 'liquidity'], (cap, n, ch) => `Provide $${cap} into ${n}'s highest-volume pool on ${ch} using a balanced stable or major-asset pair.`],
    [['derivative', 'perpetual'], (cap, n, ch) => `Deposit $${cap} of USDC margin into ${n} on ${ch} and open a low-leverage (1-2x) delta-managed position.`],
    [['basis'], (cap, n, ch) => `Mint or deposit $${cap} into ${n}'s delta-neutral basis vault on ${ch} and keep the receipt token staked.`],
    [['rwa'], (cap, n, ch) => `Mint or acquire $${cap} of ${n}'s yield-bearing RWA instrument on ${ch} through its primary issuance interface.`],
    [['prediction'], (cap, n, ch) => `Fund $${cap} of USDC on ${n} (${ch}) and take measured positions across two liquid markets to register active volume.`],
    [['yield', 'farm', 'cedefi'], (cap, n, ch) => `Deposit $${cap} into ${n}'s flagship strategy vault on ${ch} and leave rewards auto-compounding.`],
    [['restak', 'staking'], (cap, n, ch) => `Delegate $${cap} of the native staking asset through ${n} on ${ch} and hold the delegation receipt.`],
    [['stable', 'btc'], (cap, n, ch) => `Mint or wrap $${cap} via ${n} on ${ch} and keep the minted asset active in its native pool.`],
    [['payment', 'card'], (cap, n, ch) => `Load $${cap} into ${n} on ${ch} and route routine transfers or settlement activity through your dedicated account.`],
    [['insurance'], (cap, n, ch) => `Underwrite or purchase $${cap} of active cover on ${n} (${ch}) for a full coverage epoch.`],
    [['bridge'], (cap, n, ch) => `Bridge $${cap} of USDC through ${n} to ${ch} and deploy the bridged balance in a native pool.`],
  ];
  const DEPTH_RULES = [
    [['lend', 'cdp', 'collateral'], (s, n, ch) => `Borrow $${s} against your ${n} collateral on ${ch} and repay half after 7 days to record two-sided credit usage.`],
    [['dex', 'liquidity'], (s, n, ch) => `Execute two organic swaps totaling ~$${s} on ${n} (${ch}) in addition to your LP deposit to register router volume.`],
    [['derivative', 'perpetual'], (s, n, ch) => `Allocate $${s} into ${n}'s liquidity/backstop vault on ${ch} or complete 3 limit orders to diversify activity.`],
    [['curator', 'allocator', 'yield', 'basis'], (s, n, ch) => `Split $${s} into a second ${n} strategy or lock-boosted vault on ${ch} to avoid single-pool concentration.`],
    [['prediction'], (s, n, ch) => `Provide $${s} of limit-order liquidity on an open ${n} market book on ${ch} to earn maker activity credit.`],
  ];

  /** Concrete 7-step farm plan with explicit campaign economics mirroring lib/model.ts buildFarmPlan(). */
  function buildFarmPlan(row) {
    const primary = row.chains[0] || 'its primary chain';
    const second = row.chains[1] || primary;
    const gas = chainGasProfile(primary);
    const secondGas = chainGasProfile(second);
    const cap = targetCapital(row.tvl_usd);
    const subCap = Math.max(25, Math.round((cap * 0.3) / 5) * 5);
    const totalCap = cap + subCap;
    const hold = targetHold(row.age_days);
    const weeks = Math.ceil(hold / 7);
    const wkMin = Math.round(gas.w0 * weeks * 100) / 100;
    const wkMax = Math.round(gas.w1 * weeks * 100) / 100;
    const gasMin = Math.round((gas.s0 + gas.t0 + secondGas.t0 + wkMin + gas.t0 * 1.5) * 100) / 100;
    const gasMax = Math.round((gas.s1 + gas.t1 + secondGas.t1 + wkMax + gas.t1 * 1.5) * 100) / 100;
    const gasBand = fmtRange(gasMin, gasMax);
    const wkBand = fmtRange(wkMin, wkMax);
    const exitBand = fmtRange(gas.t0 * 1.5, gas.t1 * 1.5);
    const ageNote = row.age_days == null ? 'unreported listing age' : `${row.age_days}d tracked without a recorded token`;
    const c = (row.category || '').toLowerCase();
    const n = row.name;
    const matchRule = (rules) => rules.find(([keys]) => keys.some((k) => c.includes(k)))?.[1];
    const core = (matchRule(CORE_RULES) || (() => `Deposit $${cap} of USDC into ${n}'s core product on ${primary} and maintain the open position across snapshots.`))(cap, n, primary);
    const depth = row.chains.length >= 2
      ? `Deploy a second $${subCap} position on ${n}'s ${second} deployment (it spans ${row.chains.length} chains) to qualify for multi-chain weighting.`
      : (matchRule(DEPTH_RULES) || (() => `Complete one secondary feature interaction (~$${subCap} swap, stake, or governance vote) inside ${n} on ${primary} to establish non-passive usage.`))(subCap, n, primary);
    const m = row.change_7d;
    const momNote = m != null && m > 5 ? `TVL rose +${m.toFixed(1)}% over 7d, so weekly consistency matters as competition grows.`
      : m != null && m < -5 ? `TVL fell ${m.toFixed(1)}% over 7d; verify pool health first, as lower TVL can raise share per dollar.`
      : 'TVL is steady over 7d, favoring calm weekly compounding over high-turnover churn.';

    return {
      totalCapital: totalCap, holdDays: hold, holdWeeks: weeks, primaryChain: primary, gasBand,
      steps: [
        { phase: 'Wallet Setup', action: `Create a dedicated fresh wallet for ${n}, fund it from a clean source on ${primary} with $${totalCap} principal plus a ${gasBand} full-campaign gas buffer, and store recovery offline.`, cost: `${gas.setup} setup + ${gasBand} gas reserve`, time: '10 min day 0' },
        { phase: 'Core Position', action: core, cost: `$${cap} principal + ${gas.tx} entry tx`, time: '15 min day 0' },
        { phase: 'Depth Signal', action: depth, cost: `$${subCap} secondary capital + ${secondGas.tx} tx`, time: '10 min day 1-7' },
        { phase: 'Weekly Cadence', action: `Run one qualifying check-in per week for ${weeks} weeks on ${n} (${primary}) — compound rewards, rebalance, or log one organic tx. ${momNote}`, cost: `${gas.weekly} (${wkBand} / ${weeks} wks)`, time: `10 min/wk x ${weeks} wks` },
        { phase: 'Hold Window', action: `Keep $${totalCap} total working capital active on ${n} across ${hold} days (${ageNote}) so multi-epoch snapshots record durable participation.`, cost: `$${totalCap} locked ($0 fee; ${gasBand} all-in gas)`, time: `${hold}d min (${weeks} wks)` },
        { phase: 'Points Audit', action: `Log wallet address, ${primary} tx hashes, and entry dates; inspect ${n}'s official docs/points rules before unwinding to confirm season cutoffs and minimum thresholds.`, cost: '$0 gas (off-chain check)', time: `10 min biweekly + day ${hold}` },
        { phase: 'Claim Hygiene', action: `If ${n} announces a token distribution, verify the claim URL only via official channels, claim and unwind principal, revoke stale approvals, and never pay an upfront claim fee.`, cost: `${exitBand} exit/claim/revoke ($0 upfront)`, time: '15 min at exit/TGE' },
      ],
    };
  }

  function getScoredRows() {
    const mod = isSandboxModified();
    const mapped = DATA.rows.map((r) => (mod ? { ...r, ...computeImpliedValue(r, DATA.model, state.sandbox), live_rank: r.rank } : { ...r, live_rank: r.rank }));
    if (mod) {
      mapped.sort((a, b) => b.implied_value_usd - a.implied_value_usd || b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1));
      mapped.forEach((r, i) => { r.live_rank = i + 1; });
    }
    return mapped;
  }

  const categoryOptions = Object.entries(DATA.rows.reduce((a, r) => { const c = r.category || 'Uncategorized'; a[c] = (a[c] || 0) + 1; return a; }, {}))
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  const chainOptions = Object.entries(DATA.rows.reduce((a, r) => { r.chains.forEach((ch) => { a[ch] = (a[ch] || 0) + 1; }); return a; }, {}))
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));

  function filterAndSortRows(rows) {
    const q = state.search.trim().toLowerCase();
    const out = rows.filter((r) =>
      (state.tier === 'all' || r.tier === state.tier) &&
      (state.category === 'all' || (r.category || 'Uncategorized') === state.category) &&
      (state.chain === 'all' || r.chains.includes(state.chain)) &&
      (state.minTvl <= 0 || r.tvl_usd >= state.minTvl) &&
      (!q || `${r.name} ${r.slug} ${r.category || ''} ${r.chains.join(' ')}`.toLowerCase().includes(q))
    );
    const dir = state.sortDir === 'asc' ? 1 : -1;
    const k = state.sortKey;
    out.sort((a, b) => {
      if (k === 'name') return dir * (a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
      const val = (r) => k === 'rank' ? r.live_rank : k === 'tvl' ? r.tvl_usd : k === 'change_7d' ? (r.change_7d ?? -9999) : k === 'age' ? (r.age_days ?? -1) : k === 'cohort' ? r.cohort_token_rate : r.implied_value_usd;
      const diff = val(a) - val(b);
      return diff !== 0 ? dir * diff : a.live_rank - b.live_rank;
    });
    return out;
  }

  function applyHash() {
    const raw = window.location.hash.replace(/^#/, '');
    if (!raw) return;
    const p = new URLSearchParams(raw);
    if (p.has('view') && ['radar', 'live', 'model', 'excluded'].includes(p.get('view'))) state.view = p.get('view');
    if (p.has('tier')) state.tier = p.get('tier');
    if (p.has('cat')) state.category = p.get('cat');
    if (p.has('chain')) state.chain = p.get('chain');
    if (p.has('q')) state.search = p.get('q');
    if (p.has('minTvl')) state.minTvl = Number(p.get('minTvl')) || 0;
    if (p.has('sort')) state.sortKey = p.get('sort');
    if (p.has('dir')) state.sortDir = p.get('dir') === 'desc' ? 'desc' : 'asc';
    if (p.has('sandbox')) state.sandboxOpen = p.get('sandbox') === '1';
    if (p.has('detail')) state.selectedSlug = p.get('detail');
  }

  function renderMasthead() {
    const c = DATA.counts, m = DATA.model, v = m.validation;
    const totalImp = DATA.rows.reduce((s, r) => s + r.implied_value_usd, 0);
    const errDrop = Math.round((1 - v.loocv_median_log10_err / v.baseline_median_log10_err) * 100);
    return `<header class="masthead"><div><div class="brand-kicker">Empirical Pre-Token Valuation &amp; Farm Desk</div>
<h1 class="brand-title">Token Launch Radar</h1>
<p class="brand-sub">Ranks every clean protocol in the sealed DefiLlama snapshot that records no token, using a blind-CV validated Huber-EB value model, conformal P10–P90 bands, and costed 7-step farm plans.</p></div>
<div class="masthead-meta"><span class="meta-pill">Snapshot <strong>${esc(DATA.as_of)}</strong></span><span class="meta-pill">Floor <strong>${fmtUsd(DATA.floor_usd)}</strong></span><span class="meta-pill">Model <strong>${esc(m.version)}</strong></span></div></header>
<section class="kpi-strip" aria-label="Radar summary">
${kpi('Ranked Pre-Token Board', `${c.ranked_total} <span class="sm">protocols</span>`, `${c.watchlist_count}/${c.watchlist_count} watchlist &middot; ${c.early_count} early (&lt;$50M) &middot; ${c.ecosystem_count} ecosystem`, 'accent')}
${kpi('Combined Implied Launch', fmtUsd(totalImp), `Top #1: ${esc(DATA.rows[0].name)} (${fmtUsd(DATA.rows[0].implied_value_usd)})`)}
${kpi('Valuation Fit (LOOCV / 4F)', `${v.loocv_median_log10_err.toFixed(3)} <span class="sm pos-txt">(-${errDrop}%)</span>`, `4F med ${v.cv4_median_log10_err.toFixed(3)} &middot; ${v.loocv_within_3x_pct}% &le;3x &middot; &beta;=${m.beta.toFixed(2)}`)}
${kpi('Cohort Ensemble (4F / 5x4F)', `AUC ${v.cohort_cv4_auc.toFixed(3)} <span class="sm">(${v.cohort_rep5x4_auc.toFixed(3)})</span>`, `core ${v.cohort_nosib_rep5x4_auc.toFixed(3)} (no sibling labels) &middot; grp ${v.cohort_core_group5x4_auc.toFixed(3)} &middot; Brier ${v.cohort_cv4_brier.toFixed(4)}`)}
${kpi('P10–P90 Coverage &amp; Audit', `${v.p10_p90_cv_coverage_pct.toFixed(1)}% <span class="sm">emp</span>`, `${c.live_token_total} live separated &middot; ${c.excluded_no_token_count} wrappers/siblings audited`)}
</section>`;
  }

  function renderNav() {
    const c = DATA.counts;
    const tab = (v, lbl, cnt) => `<button class="tab-btn ${state.view === v ? 'active' : ''}" data-view="${v}">${lbl} <span class="tab-count">${cnt}</span></button>`;
    return `<nav class="view-nav" aria-label="Dashboard views"><div class="tab-group" role="tablist">
${tab('radar', 'Pre-Token Radar', c.ranked_total)}${tab('model', 'Methodology &amp; Validation', '4F CV')}${tab('live', 'Live Token Benchmarks', c.live_token_total)}${tab('excluded', 'Excluded Audit', c.excluded_no_token_count)}
</div>${state.view === 'radar' ? `<button class="sandbox-toggle ${state.sandboxOpen ? 'active' : ''}" id="toggle-sandbox">Model Sandbox${isSandboxModified() ? ' (Modified)' : ''}</button>` : ''}</nav>`;
  }

  function renderSandboxPanel() {
    if (!state.sandboxOpen || state.view !== 'radar') return '';
    const s = state.sandbox;
    const sl = (id, lbl, out, min, max, step, val, hint) => `<div class="slider-field"><label for="${id}">${lbl} <output>${out}</output></label><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${val}"><div class="slider-hint">${hint}</div></div>`;
    return `<section class="sandbox-panel" aria-label="Interactive valuation sandbox">
<div class="sandbox-head"><div><span class="sandbox-title">Interactive Valuation Sandbox</span> <span class="sandbox-formula">implied = TVL &times; cat_mult &times; (TVL/ref)^(&beta;-1) &times; growth &times; mat &times; breadth</span></div><button class="reset-btn" id="reset-sandbox">Reset to Fitted Model</button></div>
<div class="sandbox-grid">
${sl('sb-beta', 'Huber Elasticity (&beta;)', s.beta.toFixed(2), '0.30', '0.95', '0.01', s.beta.toFixed(2), `Fitted Huber-EB: ${DATA.model.beta.toFixed(2)}`)}
${sl('sb-growth', '7d Momentum Weight', s.growth_weight.toFixed(2), '0.00', '0.40', '0.02', s.growth_weight.toFixed(2), `Kept: ${K0.growth_weight.toFixed(2)} on [-30%, +60%]`)}
${sl('sb-mat', 'Age Maturity Span', s.maturity_span.toFixed(2), '0.00', '0.40', '0.02', s.maturity_span.toFixed(2), 'Dropped on 4F CV (0.00 default)')}
${sl('sb-breadth', 'Breadth / Extra Chain', `+${(s.breadth_per_chain * 100).toFixed(1)}%`, '0.00', '0.05', '0.005', s.breadth_per_chain.toFixed(3), 'Dropped on 4F CV (0.0% default)')}
</div></section>`;
  }

  /** Methodology & Blind 4-Fold Keep/Drop Section (shown on Radar page and expanded in Methodology tab). */
  function renderMethodologySection(compact) {
    const m = DATA.model, v = m.validation;
    const rows = v.ablation_decisions.map((a) => `<tr><td><span class="badge ${a.decision.toLowerCase()}">${esc(a.decision)}</span></td><td><strong>${esc(a.feature)}</strong></td><td class="mono">${esc(a.cv4_metric)}</td><td class="mono">${esc(a.loocv_or_brier)}</td>${compact ? '' : `<td>${esc(a.rationale)}</td>`}</tr>`).join('');
    return `<section class="meth-strip" aria-label="Methodology and blind validation">
<div class="meth-head"><h2>Methodology &amp; Blind 4-Fold Stratified Validation</h2>${compact ? '<button class="sandbox-toggle" data-view="model">Full Model &amp; Category Table &rarr;</button>' : `<span class="meta-pill">Peers <strong>n=${v.peer_count}</strong> &middot; Cohort <strong>n=${v.cohort_count}</strong></span>`}</div>
<p>Fitted from the snapshot&rsquo;s own figures (zero hardcoded names): Joint Huber-IRLS (&delta;=${m.knobs.huber_delta}) fits scale elasticity <strong>&beta;=${m.beta.toFixed(4)}</strong> and Empirical-Bayes category multiples (k=${m.knobs.shrinkage_prior}, anchor <strong>${m.global_mult_at_ref.toFixed(3)}x</strong> at ${fmtUsd(m.ref_tvl_usd)} median TVL, fallback &lt;${m.knobs.min_category_peers} peers). Per-row <strong>P10–P90</strong> intervals use LOOCV conformal-leverage quantiles (4F coverage <strong>${v.p10_p90_cv_coverage_pct.toFixed(1)}%</strong>). Cohort token share uses a deterministic 75/25 Grouped-L2 LogReg (&lambda;=${m.knobs.cohort_core_l2_lambda}/${m.knobs.cohort_onehot_l2_lambda}) + 3-bag depth-2 Newton GBDT ensemble with label-free suite lineage (1A) &amp; entity/receipt lexicon (2B) features, scored cross-fitted (K=${v.crossfit_folds}, ${v.crossfit_partitions} partitions) with a two-model sibling gate (0 train siblings &rarr; core; &ge;1 &rarr; compact 2-feature sibling model, w=${v.cohort_gate_sib_weight.toFixed(1)}). Honest AUC (5&times;4F / root-grouped / board-only): <strong>core, no sibling labels ${v.cohort_nosib_rep5x4_auc.toFixed(3)} / ${v.cohort_core_group5x4_auc.toFixed(3)} / ${v.cohort_core_bd_rep5x4_auc.toFixed(3)}</strong>; gated full ${v.cohort_rep5x4_auc.toFixed(3)} / ${v.cohort_group5x4_auc.toFixed(3)} / ${v.cohort_bd_rep5x4_auc.toFixed(3)} (4F ${v.cohort_cv4_auc.toFixed(3)}; ungated grp ${v.cohort_ungated_group5x4_auc.toFixed(3)}). Gating protects unseen suites when snapshots shift.</p>
<div class="eq-block">implied_usd = TVL &times; cat_mult_eb(k=${m.knobs.shrinkage_prior}) &times; (TVL / ${fmtUsd(m.ref_tvl_usd)})^(${m.beta.toFixed(4)} - 1) &times; (1 + 0.10 &times; clamp(change_7d, -30%, +60%)) &nbsp;|&nbsp; [P10, P90] = implied &times; exp([${m.p10_norm_z.toFixed(2)}, +${m.p90_norm_z.toFixed(2)}] &times; lev_i)</div>
<table class="mini-table"><thead><tr><th>Decision</th><th>Component / Feature (4-Fold Stratified by Category &amp; Age)</th><th>Blind 4F Result</th><th>Secondary Metric</th>${compact ? '' : '<th>Held-Out Rationale</th>'}</tr></thead><tbody>${rows}</tbody></table>
</section>`;
  }

  function renderRadarView(allScored) {
    const filtered = filterAndSortRows(allScored);
    const totalPages = Math.max(1, Math.ceil(filtered.length / state.pageSize));
    if (state.page > totalPages) state.page = totalPages;
    const start = (state.page - 1) * state.pageSize;
    const pageRows = filtered.slice(start, start + state.pageSize);
    const maxImp = allScored[0]?.implied_value_usd || 1;
    const c = DATA.counts;
    const subTvl = filtered.reduce((s, r) => s + r.tvl_usd, 0);
    const subImp = filtered.reduce((s, r) => s + r.implied_value_usd, 0);
    const subWl = filtered.filter((r) => r.tier === 'watchlist').length;

    const chips = [];
    if (state.tier !== 'all') chips.push({ key: 'tier', label: `Tier: ${state.tier}` });
    if (state.category !== 'all') chips.push({ key: 'category', label: `Category: ${state.category}` });
    if (state.chain !== 'all') chips.push({ key: 'chain', label: `Chain: ${state.chain}` });
    if (state.minTvl > 0) chips.push({ key: 'minTvl', label: `TVL >= ${fmtUsd(state.minTvl)}` });
    if (state.search.trim()) chips.push({ key: 'search', label: `Query: "${state.search.trim()}"` });

    const th = (key, label, num) => `<th class="sortable ${num ? 'num' : ''} ${state.sortKey === key ? 'sorted' : ''}" data-sort="${key}">${label}${state.sortKey === key ? (state.sortDir === 'asc' ? ' ▲' : ' ▼') : ''}</th>`;
    const rowsHtml = pageRows.length === 0
      ? '<tr><td colspan="9" class="empty-state">No protocols match the active filters. Reset a filter above.</td></tr>'
      : pageRows.map((r) => {
          const tierLabel = r.tier === 'watchlist' ? 'Watchlist' : r.tier === 'early' ? 'Early <$50M' : 'Ecosystem';
          const dCls = r.change_7d == null ? 'delta-flat' : r.change_7d > 0.2 ? 'delta-pos' : r.change_7d < -0.2 ? 'delta-neg' : 'delta-flat';
          const barW = Math.max(4, Math.round((Math.log(Math.max(1, r.implied_value_usd)) / Math.log(Math.max(10, maxImp))) * 100));
          const plan = buildFarmPlan(r);
          return `<tr data-slug="${esc(r.slug)}" class="${state.selectedSlug === r.slug ? 'selected' : ''}">
<td class="rank-cell ${r.live_rank <= 10 ? 'top' : ''}">#${r.live_rank}</td>
<td><div class="proto-name">${esc(r.name)} <span class="badge ${r.tier}">${tierLabel}</span></div><div class="proto-meta"><span>${esc(r.category || 'Uncategorized')}</span><span>&middot;</span><span>${r.used_category_fit ? `${r.cat_peer_count} peers` : 'anchor'}</span></div></td>
<td><div class="chain-pills">${chainsMarkup(r.chains, 3)}</div></td>
<td class="num mono">${fmtUsd(r.tvl_usd)}</td>
<td class="num mono"><span class="${dCls}">${fmtPct(r.change_7d)}</span></td>
<td class="num mono">${fmtAge(r.age_days)}</td>
<td class="num"><div class="val-primary">${fmtUsd(r.implied_value_usd)}</div><div class="val-band">P10–90: ${fmtUsd(r.value_low_usd)}–${fmtUsd(r.value_high_usd)}</div><div class="val-bar-track"><div class="val-bar-fill" style="width:${barW}%"></div></div></td>
<td class="num"><div class="cohort-pill"><div class="cohort-bar"><div class="cohort-fill" style="width:${Math.round(r.cohort_token_rate * 100)}%"></div></div><span>${Math.round(r.cohort_token_rate * 100)}%</span></div><div class="val-band">${r.effective_multiple.toFixed(2)}x TVL</div></td>
<td class="plan-preview"><div class="plan-snippet">${esc(plan.steps[1].action)}</div><span class="plan-link">$${plan.totalCapital} cap &middot; ${plan.gasBand} gas &middot; ${plan.holdDays}d &rarr;</span></td>
</tr>`;
        }).join('');

    const tierBtn = (t, lbl) => `<button class="pill-btn ${state.tier === t ? 'active' : ''}" data-tier="${t}">${lbl}</button>`;
    return `<section class="toolbar" aria-label="Board filters"><div class="toolbar-row"><div class="tier-pills" role="group">
${tierBtn('all', `All (${c.ranked_total})`)}${tierBtn('watchlist', `Watchlist (${c.watchlist_count})`)}${tierBtn('early', `Early &lt;$50M (${c.early_count})`)}${tierBtn('ecosystem', `Ecosystem &ge;$50M (${c.ecosystem_count})`)}
</div><input id="search-input" class="search-input" type="search" placeholder="Search protocol, slug, category, chain..." value="${esc(state.search)}">
<select id="cat-select" class="filter-select" aria-label="Category"><option value="all">All Categories (${categoryOptions.length})</option>${categoryOptions.map(([cat, n]) => `<option value="${esc(cat)}" ${state.category === cat ? 'selected' : ''}>${esc(cat)} (${n})</option>`).join('')}</select>
<select id="chain-select" class="filter-select" aria-label="Chain"><option value="all">All Chains (${chainOptions.length})</option>${chainOptions.map(([ch, n]) => `<option value="${esc(ch)}" ${state.chain === ch ? 'selected' : ''}>${esc(ch)} (${n})</option>`).join('')}</select>
<select id="tvl-select" class="filter-select" aria-label="Min TVL">${[[0, 'Any TVL (&ge;$5M)'], [15e6, 'TVL &ge; $15M'], [50e6, 'TVL &ge; $50M'], [200e6, 'TVL &ge; $200M']].map(([v, l]) => `<option value="${v}" ${state.minTvl === v ? 'selected' : ''}>${l}</option>`).join('')}</select>
${chips.length > 0 ? '<button class="reset-btn" id="reset-filters">Reset</button>' : ''}</div>
<div class="filter-summary"><div class="active-chips">${chips.length === 0 ? `<span>Showing all <strong>${filtered.length}</strong> protocols recording no token &middot; click any row for P10–P90 range &amp; costed 7-step plan.</span>` : `<span>Active filters:</span>${chips.map((ch) => `<span class="chip">${esc(ch.label)} <button data-clear="${ch.key}" aria-label="Clear">&times;</button></span>`).join('')}`}</div>
<div class="subset-metrics"><span>Matched <strong>${filtered.length}</strong> (${subWl} WL)</span><span>TVL <strong>${fmtUsd(subTvl)}</strong></span><span>Implied Sum <strong>${fmtUsd(subImp)}</strong></span></div></div></section>
<section class="table-card" id="main-content"><div class="table-scroll"><table class="board-table">
<thead><tr>${th('rank', 'Rank', false)}${th('name', 'Protocol / Category', false)}<th>Chains</th>${th('tvl', 'TVL', true)}${th('change_7d', '7d', true)}${th('age', 'Age', true)}${th('implied', 'Implied Value (P10–P90)', true)}${th('cohort', 'Cohort Rate / Mult', true)}<th>Farm Plan &amp; Budget</th></tr></thead>
<tbody>${rowsHtml}</tbody></table></div>
<div class="table-footer"><span>Showing ${filtered.length === 0 ? 0 : start + 1}–${Math.min(start + state.pageSize, filtered.length)} of ${filtered.length} protocols (all record no token in DefiLlama).</span>
<div class="pager-btns"><button class="pager-btn" id="prev-page" ${state.page <= 1 ? 'disabled' : ''}>&larr; Prev</button><span class="mono">Page ${state.page} / ${totalPages}</span><button class="pager-btn" id="next-page" ${state.page >= totalPages ? 'disabled' : ''}>Next &rarr;</button></div></div></section>${renderMethodologySection(true)}`;
  }

  function renderLiveView() {
    const q = state.liveSearch.trim().toLowerCase();
    const list = DATA.live.filter((p) => (!state.liveFitOnly || p.used_in_fit) && (!q || `${p.name} ${p.symbol || ''} ${p.category || ''} ${p.chains.join(' ')}`.toLowerCase().includes(q)));
    const shown = list.slice(0, 60);
    return `<section class="toolbar"><div class="toolbar-row"><input id="live-search" class="search-input" type="search" placeholder="Search live-token protocols, ticker, category..." value="${esc(state.liveSearch)}">
<button class="pill-btn ${state.liveFitOnly ? 'active' : ''}" id="live-fit-toggle">Model Fit Peers Only (${DATA.counts.live_fit_peers})</button>
<span class="subset-metrics"><span>Strictly separated from pre-token board &middot; Showing <strong>${shown.length}</strong> of ${list.length}</span></span></div></section>
<section class="table-card" id="main-content"><div class="table-scroll"><table class="board-table">
<thead><tr><th>Protocol / Ticker</th><th>Category</th><th>Chains</th><th class="num">TVL</th><th class="num">Recorded MCap</th><th class="num">MCap/TVL</th><th class="num">7d</th><th>Calibration Role</th></tr></thead>
<tbody>${shown.map((p) => `<tr style="cursor:default"><td><div class="proto-name">${esc(p.name)}${p.symbol ? ` <span class="badge neutral">${esc(p.symbol)}</span>` : ''}</div></td><td>${esc(p.category || 'Uncategorized')}</td><td><div class="chain-pills">${chainsMarkup(p.chains, 3)}</div></td><td class="num mono">${fmtUsd(p.tvl_usd)}</td><td class="num mono">${fmtUsd(p.mcap_usd)}</td><td class="num mono">${p.mcap_tvl_ratio != null ? `${p.mcap_tvl_ratio.toFixed(2)}x` : '—'}</td><td class="num mono">${fmtPct(p.change_7d)}</td><td>${p.used_in_fit ? '<span class="badge peer">Fitted Peer</span>' : '<span class="badge neutral">Excluded (no MCap/CEX)</span>'}</td></tr>`).join('')}</tbody></table></div></section>`;
  }

  function renderModelView() {
    const m = DATA.model, v = m.validation;
    const cats = Object.values(m.category_multiples).sort((a, b) => b.peer_count - a.peer_count || (a.category < b.category ? -1 : 1));
    const ages = Object.values(m.cohort_age_rates);
    return `<div id="main-content">${renderMethodologySection(false)}
<section class="model-grid"><div class="panel-card"><h2>Blind-Split &amp; LOOCV Valuation Metrics</h2>
<p>Every parameter is refitted inside each training fold (4-fold stratified by category &amp; age, plus ${v.peer_count}-fold LOOCV) vs flat 0.25x TVL baseline.</p>
<div class="val-compare">
${stat('Huber-EB (LOOCV)', `${v.loocv_median_log10_err.toFixed(3)} log10`, `Mean ${v.loocv_mean_log10_err.toFixed(3)} &middot; ${v.loocv_within_3x_pct}% &le;3x &middot; &rho;=${v.loocv_spearman_rho.toFixed(3)}`, 'highlight')}
${stat('Huber-EB (Blind 4F)', `${v.cv4_median_log10_err.toFixed(3)} log10`, `Mean ${v.cv4_mean_log10_err.toFixed(3)} &middot; ${v.cv4_within_3x_pct}% &le;3x &middot; P10–90 ${v.p10_p90_cv_coverage_pct.toFixed(1)}%`)}
${stat('Flat 0.25x Baseline', `${v.baseline_median_log10_err.toFixed(3)} log10`, `Mean ${v.baseline_mean_log10_err.toFixed(3)} &middot; ${v.baseline_within_3x_pct}% &le;3x`)}
</div>
<table class="mini-table"><thead><tr><th>Fitted Parameter</th><th>Value</th><th>Role</th></tr></thead><tbody>
<tr><td><strong>Scale Elasticity (&beta;)</strong></td><td class="mono">${m.beta.toFixed(4)}</td><td>Joint Huber-IRLS slope of ln(MCap) on ln(TVL), anchor ${fmtUsd(m.ref_tvl_usd)}</td></tr>
<tr><td><strong>Category Shrinkage</strong></td><td class="mono">k=${m.knobs.shrinkage_prior}, min=${m.knobs.min_category_peers}</td><td>Empirical-Bayes random intercept; market anchor ${m.global_mult_at_ref.toFixed(3)}x</td></tr>
<tr><td><strong>Conformal P10–P90</strong></td><td class="mono">[${m.p10_norm_z.toFixed(2)}, +${m.p90_norm_z.toFixed(2)}] ln</td><td>Normalized LOOCV residual quantiles &times; protocol leverage lev_i</td></tr>
</tbody></table></div>
<div class="panel-card"><h2>Cohort Token Share (LogReg + Newton GBDT Ensemble)</h2>
<p>Blind CV across all <strong>${v.cohort_count}</strong> non-CEX protocols (gated two-model blend): 4F AUC <strong>${v.cohort_cv4_auc.toFixed(3)}</strong>, repeated 5&times;4F <strong>${v.cohort_rep5x4_auc.toFixed(3)}&plusmn;${v.cohort_rep5x4_auc_std.toFixed(3)}</strong> (core 5&times;4F ${v.cohort_nosib_rep5x4_auc.toFixed(3)}: LogReg ${v.cohort_core_logit_rep5x4_auc.toFixed(3)}, GBDT ${v.cohort_core_gbdt_rep5x4_auc.toFixed(3)}; root-grouped gated ${v.cohort_group5x4_auc.toFixed(3)} vs ungated ${v.cohort_ungated_group5x4_auc.toFixed(3)}; board-only Bd full ${v.cohort_bd_rep5x4_auc.toFixed(3)} / core ${v.cohort_core_bd_rep5x4_auc.toFixed(3)}; v2 ${v.cohort_v2_cv4_auc.toFixed(3)}, v1 ${v.cohort_v1_cv4_auc.toFixed(3)}), 4F Brier <strong>${v.cohort_cv4_brier.toFixed(4)}</strong> (+${v.cohort_brier_skill_pct}% skill; 5&times;4F ${v.cohort_rep5x4_brier.toFixed(4)}). Historical cohort rate, not a launch forecast.</p>
<table class="mini-table"><thead><tr><th>Age Bucket</th><th class="num">Total</th><th class="num">With Token</th><th class="num">Cohort Rate</th></tr></thead>
<tbody>${ages.map((a) => `<tr><td class="mono">${esc(a.bucket)}</td><td class="num mono">${a.total}</td><td class="num mono">${a.with_token}</td><td class="num mono">${(a.smoothed_rate * 100).toFixed(1)}%</td></tr>`).join('')}</tbody></table></div></section>
<section class="panel-card"><h2>Fitted Category Multiples (at ${fmtUsd(m.ref_tvl_usd)} Anchor TVL)</h2>
<table class="mini-table"><thead><tr><th>Category</th><th class="num">Peers (n)</th><th class="num">Raw Median MCap/TVL</th><th class="num">Huber-EB Mult at Ref</th><th>Rule</th></tr></thead>
<tbody>${cats.map((c) => `<tr><td><strong>${esc(c.category)}</strong></td><td class="num mono">${c.peer_count}</td><td class="num mono">${c.raw_median_ratio.toFixed(3)}x</td><td class="num mono"><strong>${c.shrunk_mult_at_ref.toFixed(3)}x</strong></td><td>${c.uses_category ? '<span class="badge peer">Huber-EB Fit</span>' : '<span class="badge neutral">Market Fallback</span>'}</td></tr>`).join('')}</tbody></table></section></div>`;
  }

  function renderExcludedView() {
    const byReason = DATA.counts.excluded_by_reason;
    const list = DATA.excluded_sample.filter((e) => state.excludedReason === 'all' || e.reason.includes(state.excludedReason) || (state.excludedReason === 'Bridge / LST' && e.reason.startsWith('Excluded wrapper/infra')) || (state.excludedReason === 'Live-token sibling' && e.reason.startsWith('Sibling shares')));
    return `<section class="toolbar"><div class="toolbar-row"><div class="tier-pills">
<button class="pill-btn ${state.excludedReason === 'all' ? 'active' : ''}" data-ex="all">All Excluded (${DATA.counts.excluded_no_token_count})</button>
${Object.entries(byReason).map(([k, n]) => { const key = k.startsWith('Bridge') ? 'Bridge / LST' : k; return `<button class="pill-btn ${state.excludedReason === key ? 'active' : ''}" data-ex="${esc(key)}">${esc(k)} (${n})</button>`; }).join('')}
</div></div><div class="filter-summary"><span>Protocols recording no token excluded as CEX, bridges/LST/LRT, versioned deployments, wrapped/staked products, or 5 audited live-token siblings (SOLV, MANTA, HARD/Kava, LOAN/MetalX, FT/Flying Tulip).</span></div></section>
<section class="table-card" id="main-content"><div class="table-scroll"><table class="board-table">
<thead><tr><th>Protocol</th><th>Category</th><th>Chains</th><th class="num">TVL</th><th>Exclusion Reason</th></tr></thead>
<tbody>${list.slice(0, 80).map((e) => `<tr style="cursor:default"><td><strong>${esc(e.name)}</strong> <span class="mono" style="font-size:10px;color:var(--muted)">${esc(e.slug)}</span></td><td>${esc(e.category || 'Uncategorized')}</td><td><div class="chain-pills">${chainsMarkup(e.chains, 3)}</div></td><td class="num mono">${fmtUsd(e.tvl_usd)}</td><td><span class="badge neutral">${esc(e.reason)}</span></td></tr>`).join('')}</tbody></table></div></section>`;
  }

  function renderDetailDrawer(allScored) {
    if (!state.selectedSlug) return '';
    const row = allScored.find((r) => r.slug === state.selectedSlug);
    if (!row) return '';
    const plan = buildFarmPlan(row);
    const tierLabel = row.tier === 'watchlist' ? 'Official Watchlist' : row.tier === 'early' ? 'Early Radar (<$50M)' : 'Ecosystem (>=$50M)';
    const checked = state.checkedSteps[row.slug] || new Set();
    const effG = clamp(row.change_7d ?? 0, K0.growth_min_pct, K0.growth_max_pct);
    const loLn = Math.log(Math.max(1, row.value_low_usd)), hiLn = Math.log(Math.max(2, row.value_high_usd)), ptLn = Math.log(Math.max(1, row.implied_value_usd));
    const dotX = Math.round(70 + clamp((ptLn - loLn) / Math.max(0.01, hiLn - loLn), 0.1, 0.9) * 460);

    return `<div class="drawer-backdrop" id="drawer-backdrop" role="dialog" aria-modal="true" aria-label="Protocol detail"><div class="drawer-panel">
<div class="drawer-top"><div>
<div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap"><span class="badge peer">Rank #${row.live_rank}</span><span class="badge ${row.tier}">${tierLabel}</span><span class="badge neutral">Records no token</span></div>
<h2 class="drawer-title">${esc(row.name)}</h2>
<div class="proto-meta"><span>${esc(row.category || 'Uncategorized')}</span><span>&middot;</span><span>Slug: <code class="mono">${esc(row.slug)}</code></span><span>&middot;</span><span>Listed: ${esc(row.listed_at || 'Unreported')} (${fmtAge(row.age_days)})</span></div>
<div class="chain-pills" style="max-width:none;margin-top:4px">${chainsMarkup(row.chains, 9)}</div>
</div><button class="close-btn" id="close-drawer">Close &times;</button></div>
<div class="detail-metrics">
${stat('Implied Launch Value', fmtUsd(row.implied_value_usd), `${row.effective_multiple.toFixed(2)}x TVL &middot; lev ${(row.leverage || 1).toFixed(2)}x`, 'highlight')}
${stat('Recorded TVL', fmtUsd(row.tvl_usd), `7d change: ${fmtPct(row.change_7d)}`)}
${stat('Cohort Token Share', `${Math.round(row.cohort_token_rate * 100)}%`, `v4 Ensemble (4F ${DATA.model.validation.cohort_cv4_auc.toFixed(3)}, 5x4F ${DATA.model.validation.cohort_rep5x4_auc.toFixed(3)})`)}
${stat('Farm Capital &amp; Gas', `$${plan.totalCapital} <span class="sm">+ ${plan.gasBand}</span>`, `Hold &ge; ${plan.holdDays}d (${plan.holdWeeks}w) on ${esc(plan.primaryChain)}`)}
</div>
<div class="band-box">
<div class="band-labels"><span>P10 Low: <strong>${fmtUsd(row.value_low_usd)}</strong></span><span>Point: <strong style="color:var(--accent)">${fmtUsd(row.implied_value_usd)}</strong> (conformal-leverage, ${DATA.model.validation.p10_p90_cv_coverage_pct.toFixed(1)}% 4F cov)</span><span>P90 High: <strong>${fmtUsd(row.value_high_usd)}</strong></span></div>
<svg viewBox="0 0 600 16" width="100%" height="16" aria-label="P10 to P90 log-scale band"><rect x="0" y="6" width="600" height="4" rx="2" fill="#e3ded3"/><rect x="70" y="3" width="460" height="10" rx="5" fill="#99d5cc"/><circle cx="${dotX}" cy="8" r="5.5" fill="#0f766e" stroke="#fff" stroke-width="2"/></svg>
</div>
<div class="section-heading"><span>Valuation Factor Breakdown (Huber-EB)</span><span class="mono">Fitted on ${DATA.counts.live_fit_peers} peers</span></div>
<div class="waterfall-grid">
${factor('Category Multiple (at ref)', `${row.cat_mult_at_ref.toFixed(3)}x`, row.used_category_fit ? `Huber-EB k=${K0.shrinkage_prior} (${row.cat_peer_count} peers)` : `Market anchor (n=${row.cat_peer_count} < ${K0.min_category_peers})`)}
${factor('Scale Elasticity Factor', `${row.scale_factor.toFixed(3)}x`, `(TVL / ${fmtUsd(DATA.model.ref_tvl_usd)})^(${state.sandbox.beta.toFixed(2)} - 1)`)}
${factor('7d Momentum Multiplier', `${row.growth_mult.toFixed(3)}x`, `Clamped 7d: ${fmtPct(effG)} &times; ${state.sandbox.growth_weight.toFixed(2)}`)}
${factor('Maturity (Dropped on CV)', `${row.maturity_mult.toFixed(3)}x`, state.sandbox.maturity_span > 0 ? 'Sandbox override active' : 'Neutral 1.00x (age in cohort model)')}
${factor('Breadth (Dropped on CV)', `${row.breadth_mult.toFixed(3)}x`, state.sandbox.breadth_per_chain > 0 ? 'Sandbox override active' : `${row.chains.length} chain(s), neutral 1.00x`)}
${factor('Cohort-Weighted Value', fmtUsd(row.cohort_weighted_usd), `Implied &times; ${Math.round(row.cohort_token_rate * 100)}% peer cohort share`)}
</div>
<div class="section-heading"><span>Concrete 7-Step Farm Plan (Explicit Cost &amp; Timeframe)</span><span class="mono">${checked.size} / 7 completed</span></div>
<ol class="farm-list">${plan.steps.map((st, idx) => `<li class="farm-item ${checked.has(idx) ? 'done' : ''}"><input type="checkbox" class="farm-check" data-step="${idx}" ${checked.has(idx) ? 'checked' : ''} aria-label="Step ${idx + 1}"><div><div class="farm-phase-row"><span class="farm-phase">${idx + 1}. ${esc(st.phase)}</span><div class="farm-tags"><span class="cost-tag">Cost: ${esc(st.cost)}</span><span class="time-tag">Time: ${esc(st.time)}</span></div></div><div class="farm-action">${esc(st.action)}</div></div></li>`).join('')}</ol>
</div></div>`;
  }

  function render() {
    const scored = getScoredRows();
    const body = state.view === 'radar' ? renderSandboxPanel() + renderRadarView(scored)
      : state.view === 'live' ? renderLiveView() : state.view === 'model' ? renderModelView() : renderExcludedView();
    ROOT.innerHTML = `${renderMasthead()}${renderNav()}${body}<footer class="disclaimer-footer"><span>Source: ${esc(DATA.source)}. A listed protocol records no token in DefiLlama; this is not proof it lacks one.</span><span>Implied values and P10–P90 bands are empirical peer-model claims, not launch forecasts or financial advice.</span></footer>${renderDetailDrawer(scored)}`;
    bindEvents();
  }

  function bindEvents() {
    ROOT.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => { state.view = b.getAttribute('data-view'); render(); }));
    el('toggle-sandbox')?.addEventListener('click', () => { state.sandboxOpen = !state.sandboxOpen; render(); });
    el('reset-sandbox')?.addEventListener('click', () => { state.sandbox = { beta: DATA.model.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span, breadth_per_chain: K0.breadth_per_chain }; render(); });
    [['sb-beta', 'beta'], ['sb-growth', 'growth_weight'], ['sb-mat', 'maturity_span'], ['sb-breadth', 'breadth_per_chain']].forEach(([id, k]) => {
      el(id)?.addEventListener('input', (e) => { state.sandbox[k] = Number(e.target.value); render(); });
    });
    ROOT.querySelectorAll('[data-tier]').forEach((b) => b.addEventListener('click', () => { state.tier = b.getAttribute('data-tier'); state.page = 1; render(); }));
    const sEl = el('search-input');
    if (sEl) sEl.addEventListener('input', () => { const pos = sEl.selectionStart; state.search = sEl.value; state.page = 1; render(); const n = el('search-input'); if (n) { n.focus(); n.setSelectionRange(pos, pos); } });
    el('cat-select')?.addEventListener('change', (e) => { state.category = e.target.value; state.page = 1; render(); });
    el('chain-select')?.addEventListener('change', (e) => { state.chain = e.target.value; state.page = 1; render(); });
    el('tvl-select')?.addEventListener('change', (e) => { state.minTvl = Number(e.target.value) || 0; state.page = 1; render(); });
    el('reset-filters')?.addEventListener('click', () => { state.tier = 'all'; state.category = 'all'; state.chain = 'all'; state.search = ''; state.minTvl = 0; state.page = 1; render(); });
    ROOT.querySelectorAll('[data-clear]').forEach((b) => b.addEventListener('click', () => { const k = b.getAttribute('data-clear'); state[k] = k === 'minTvl' ? 0 : k === 'search' ? '' : 'all'; state.page = 1; render(); }));
    ROOT.querySelectorAll('th[data-sort]').forEach((th) => th.addEventListener('click', () => {
      const k = th.getAttribute('data-sort');
      if (state.sortKey === k) state.sortDir = state.sortDir === 'asc' ? 'desc' : 'asc';
      else { state.sortKey = k; state.sortDir = k === 'rank' || k === 'name' ? 'asc' : 'desc'; }
      state.page = 1; render();
    }));
    ROOT.querySelectorAll('tr[data-slug]').forEach((tr) => tr.addEventListener('click', () => { state.selectedSlug = tr.getAttribute('data-slug'); render(); }));
    el('prev-page')?.addEventListener('click', () => { state.page = Math.max(1, state.page - 1); render(); });
    el('next-page')?.addEventListener('click', () => { state.page += 1; render(); });
    el('close-drawer')?.addEventListener('click', () => { state.selectedSlug = null; render(); });
    el('drawer-backdrop')?.addEventListener('click', (ev) => { if (ev.target.id === 'drawer-backdrop') { state.selectedSlug = null; render(); } });
    ROOT.querySelectorAll('.farm-check').forEach((cb) => cb.addEventListener('change', (e) => {
      const step = Number(e.target.getAttribute('data-step'));
      const set = state.checkedSteps[state.selectedSlug] || new Set();
      if (e.target.checked) set.add(step); else set.delete(step);
      state.checkedSteps[state.selectedSlug] = set;
      render();
    }));
    const lEl = el('live-search');
    if (lEl) lEl.addEventListener('input', () => { const pos = lEl.selectionStart; state.liveSearch = lEl.value; render(); const n = el('live-search'); if (n) { n.focus(); n.setSelectionRange(pos, pos); } });
    el('live-fit-toggle')?.addEventListener('click', () => { state.liveFitOnly = !state.liveFitOnly; render(); });
    ROOT.querySelectorAll('[data-ex]').forEach((b) => b.addEventListener('click', () => { state.excludedReason = b.getAttribute('data-ex'); render(); }));
  }

  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.selectedSlug) { state.selectedSlug = null; render(); } });
  applyHash();
  render();
})();
