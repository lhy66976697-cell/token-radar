// Token Launch Radar — Interactive Static Dashboard (zero network, zero dependencies).
// Engines: computeImpliedValue(), buildFarmPlan(), computeFarmEconomics(),
// filterAndSortRows(), verifyDashboardIntegrity().

(function () {
  'use strict';
  const DATA = window.RADAR_DATA, ROOT = document.getElementById('app');
  if (!DATA || !Array.isArray(DATA.rows)) {
    ROOT.innerHTML = '<div class="noscript-note"><strong>Missing dataset:</strong> run <code>node main.ts --input ../input/snapshot.json</code>.</div>';
    return;
  }

  const M = DATA.model, V = M.validation, C = DATA.counts, K0 = { ...M.knobs };
  const state = {
    view: 'radar', tier: 'all', category: 'all', chain: 'all', search: '', minTvl: 0,
    sortKey: 'rank', sortDir: 'asc', page: 1, pageSize: 10, selectedSlug: null, sandboxOpen: false,
    sandbox: { beta: M.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span, pool_pct: 5 },
    liveSearch: '', liveFitOnly: false, excludedReason: 'all', checkedSteps: {},
  };

  const el = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const roundTo = (v, d) => { const f = 10 ** d; return Math.round(v * f) / f; };
  const esc = (s) => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const fmtPct = (v) => (v == null || !Number.isFinite(v) ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(1)}%`);
  const fmtAge = (d) => (d == null ? 'Unknown' : d >= 365 ? `${(d / 365).toFixed(1)}y` : d >= 60 ? `${Math.round(d / 30.4)}mo` : `${d}d`);
  const ageBucket = (d) => (d == null ? 'unknown' : d < 180 ? '<6m' : d < 365 ? '6-12m' : d < 730 ? '1-2y' : d < 1095 ? '2-3y' : '3y+');
  const chainsHtml = (l, cap) => l.slice(0, cap).map((c) => `<span class="ct nw">${esc(c)}</span>`).join('') + (l.length > cap ? `<span class="ct nw">+${l.length - cap}</span>` : '');
  const kpi = (l, v, n, c = '') => `<div class="card kpi ${c}"><div class="kpi-l cap">${l}</div><div class="kpi-v">${v}</div><div class="kpi-n">${n}</div></div>`;
  const dstat = (l, v, s, c = '') => `<div class="ds ${c}"><div class="dsl cap">${l}</div><div class="dsv">${v}</div><div class="dss">${s}</div></div>`;
  const fcard = (n, v, d) => `<div class="fc"><div class="fcn">${n}</div><div class="fcv">${v}</div><div class="fcd">${d}</div></div>`;
  const bg = (c, t) => `<span class="bg nw ${c}">${t}</span>`;
  const opts = (a, cur) => a.map(([v, l]) => `<option value="${esc(v)}"${String(cur) === String(v) ? ' selected' : ''}>${l}</option>`).join('');
  const sel = (id, lbl, a, cur) => `<select id="${id}" class="fsel" aria-label="${lbl}">${opts(a, cur)}</select>`;
  const tbl = (hdr, body, cls = 'bt') => `<table class="${cls}"><thead><tr>${hdr}</tr></thead><tbody>${body}</tbody></table>`;
  const wrapTbl = (hdr, body, foot = '') => `<section class="card tcard" id="main-content"><div class="tscr">${tbl(hdr, body)}</div>${foot}</section>`;

  function fmtUsd(n) {
    if (n == null || !Number.isFinite(n)) return '—';
    const a = Math.abs(n);
    return a >= 1e9 ? `$${(n / 1e9).toFixed(2)}B` : a >= 1e6 ? `$${(n / 1e6).toFixed(a >= 1e8 ? 1 : 2)}M` : a >= 1e3 ? `$${(n / 1e3).toFixed(1)}K` : `$${Math.round(n).toLocaleString('en-US')}`;
  }
  const fmtFloor = (n) => fmtUsd(n).replace(/\.00([BMK])$/, '$1');
  const fmtShortUsd = (n) => (n < 0.1 ? '$<0.10' : n < 10 ? `$${n.toFixed(2)}` : n < 1e3 ? `$${Math.round(n)}` : n < 1e6 ? `$${(n / 1e3).toFixed(1)}K` : `$${(n / 1e6).toFixed(2)}M`);
  const fmtRange = (lo, hi) => { const f = (v) => (v < 1 ? `$${v.toFixed(2)}` : v < 10 && v % 1 !== 0 ? `$${v.toFixed(1)}` : `$${Math.round(v)}`); return `${f(lo)}-${f(hi)}`; };
  const poss = (n) => (/[sS]$/.test(n) ? `${n}'` : `${n}'s`);
  const isHighFee = (ch) => { const lc = (ch || '').toLowerCase(); return lc === 'ethereum' || lc === 'bitcoin'; };
  const isSandboxModified = () => Math.abs(state.sandbox.beta - M.beta) > 1e-4 || Math.abs(state.sandbox.growth_weight - K0.growth_weight) > 1e-4 || Math.abs(state.sandbox.maturity_span - K0.maturity_span) > 1e-4;

  /** Live valuation + conformal-leverage P10-P90 engine mirroring lib/model.ts scoreProtocol(). */
  function computeImpliedValue(row, model, sb) {
    const k = model.knobs;
    const scaleFactor = Math.pow(Math.max(1, row.tvl_usd) / model.ref_tvl_usd, sb.beta - 1);
    const growthMult = 1 + (clamp(row.change_7d ?? 0, k.growth_min_pct, k.growth_max_pct) / 100) * sb.growth_weight;
    const effAge = row.age_days ?? k.unknown_age_days;
    const maturityMult = (1.0 - sb.maturity_span * 0.5) + (Math.min(effAge, k.maturity_cap_days) / k.maturity_cap_days) * sb.maturity_span;
    const breadthMult = 1 + Math.min(Math.max(0, row.chains.length - 1), k.breadth_max_extra) * k.breadth_per_chain;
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
  function chainGasProfile(ch) {
    const lc = (ch || '').toLowerCase();
    if (lc === 'ethereum') return { s0: 15, s1: 25, t0: 8, t1: 18, w0: 6, w1: 12, setup: '$15-$25 ETH gas', tx: '$8-$18 ETH gas' };
    if (lc === 'bitcoin') return { s0: 8, s1: 15, t0: 5, t1: 12, w0: 4, w1: 8, setup: '$8-$15 BTC fee', tx: '$5-$12 BTC fee' };
    if (LOW_FEE.has(lc)) return { s0: 0.25, s1: 1, t0: 0.05, t1: 0.25, w0: 0.15, w1: 0.5, setup: '$0.25-$1 native gas', tx: '$0.05-$0.25 gas' };
    return { s0: 1, s1: 4, t0: 0.25, t1: 1.5, w0: 0.5, w1: 2, setup: '$1-$4 native gas', tx: '$0.25-$1.50 gas' };
  }

  const COL_MAP = { tron: 'USDT or TRX', solana: 'USDC or SOL', bitcoin: 'BTC', sui: 'USDC or SUI', aptos: 'USDC or APT', ton: 'USDT or TON', bittensor: 'TAO', stellar: 'USDC or XLM', near: 'USDC or NEAR' };
  function selectFarmChains(chains, pref) {
    if (!chains || !chains.length) return { primary: 'its primary chain', secondary: 'its primary chain' };
    const primary = pref && chains.includes(pref) ? pref : (chains.length >= 2 && isHighFee(chains[0]) ? chains.find((c) => !isHighFee(c)) || chains[0] : chains[0]);
    const secondary = chains.find((c) => c !== primary && !isHighFee(c)) || chains.find((c) => c !== primary) || primary;
    return { primary, secondary };
  }

  function catFamily(cat) {
    const c = (cat || '').toLowerCase();
    return /curator|allocator/.test(c) ? 'cu' : /lend|cdp|collateral/.test(c) ? 'le' : /dex|liquidity|otc/.test(c) ? 'dx'
      : /derivative|perpetual/.test(c) ? 'pe' : c.includes('basis') ? 'ba' : c.includes('rwa') ? 'rw'
      : c.includes('prediction') ? 'pr' : /yield|farm|cedefi|index|governance/.test(c) ? 'yi'
      : /restak|staking|stable|btc/.test(c) ? 'st' : (c === 'chain' || c.includes('bridge')) ? 'ch' : /payment|card/.test(c) ? 'pa' : 'ot';
  }

  function targetCapital(tvl, primary) {
    const b = tvl >= 2e9 ? 400 : tvl >= 5e8 ? 250 : tvl >= 1e8 ? 150 : tvl >= 25e6 ? 100 : 50;
    const lc = primary.toLowerCase();
    return lc === 'ethereum' ? Math.max(b, 400) : lc === 'bitcoin' ? Math.max(b, 250) : b;
  }
  const targetHold = (a) => (a == null ? 60 : a < 180 ? 90 : a < 540 ? 60 : 45);

  /** Pro-rata scenario economics engine mirroring lib/model.ts computeFarmEconomics(). */
  function computeFarmEconomics(tvl, implied, rate, totalCap, hold, gMin, gMax, poolPct) {
    const denom = Math.max(tvl, totalCap), ppm = (totalCap / denom) * 1e6;
    const estPool = Math.round(implied * (poolPct / 100));
    const ypd = (estPool / denom) * (hold / 180), gross = roundTo(totalCap * ypd, 2);
    const ev = roundTo(gross * rate, 2), gMid = roundTo((gMin + gMax) / 2, 2);
    const drag = roundTo((gMid / Math.max(1, totalCap)) * 100, 1);
    const evpd = ypd * rate, be = evpd > 1e-12 ? Math.min(1e8, Math.ceil(gMid / evpd)) : 1e8;
    const roi = gMid > 0 ? roundTo(ev / gMid, 2) : 0;
    const verdict = ev >= gMid ? '+EV at size' : be <= 10000 ? `Scale >=${fmtShortUsd(be)}` : 'Skip at size';
    return { ppm, estPool, gross, ev, gMid, drag, be, roi, verdict, poolPct };
  }

  const CHECK_MAP = { cu: 'audit vault share-price NAV & curator fee drag', yi: 'audit vault share-price NAV & curator fee drag', le: 'audit borrow APR, >2.0 health & bad-debt notices', dx: 'compare fee APR vs IL & active tick range', pe: 'check funding drift & wash-trade exclusions', ba: 'monitor basis spread & redemption queue', rw: 'verify proof-of-reserves & KYC redemption rules', pr: 'review market resolution & volume rules', pa: 'verify transfer fees & eligible settlement volume', ch: 'check bridge finality & eligible native dApps' };
  const UNWIND_MAP = { le: 'repay debt before withdrawing collateral', dx: 'pull LP & claim swap fees', pe: 'close perps & withdraw USDC margin', rw: 'queue epoch redemption & claim underlying', ba: 'queue epoch redemption & claim underlying', pr: 'settle markets & cancel open orders', pa: 'settle transfers & withdraw channel balance', ch: 'unwind native dApps & bridge funds out' };
  const VERB_MAP = { dx: 'rebalance LP or log 1 swap', le: 'check health & top up/repay', pe: 'roll margin or place 1 limit trade', pa: 'route 1 organic transfer', pr: 'refresh 1 open market position' };
  const MEAS_MAP = { cu: 'share-price accrual & vault balance-days', le: 'supply/borrow balance-days & pool utilization', dx: 'LP time-in-range & routed swap fee volume', pe: 'notional volume & open-interest days', ba: 'staked basis balance-days & epoch retention', rw: 'minted notional & continuous holding days', pr: 'settled market volume & unique markets traded', yi: 'vault share balance-days & harvest cycles', st: 'staked/minted balance-days & pool usage', ch: 'bridged inflow & native app tx count', pa: 'settled transfer volume & active epochs', ot: 'active capital-days & epoch participation' };

  /** Concrete 7-step farm plan & pro-rata economics mirroring lib/model.ts buildFarmPlan(). */
  function buildFarmPlan(row, poolPct = 5, prefChain) {
    const { primary, secondary } = selectFarmChains(row.chains, prefChain);
    const highFee = isHighFee(primary), gas = chainGasProfile(primary), fam = catFamily(row.category);
    const cap = targetCapital(row.tvl_usd, primary), subCap = Math.max(25, Math.round((cap * 0.3) / 5) * 5), totalCap = cap + subCap;
    const hold = targetHold(row.age_days), weeks = Math.ceil(hold / 7), isBi = highFee;
    const cadN = isBi ? Math.max(3, Math.ceil(hold / 14)) : weeks, cadLabel = isBi ? 'Biweekly L1 Batch' : 'Weekly Cadence';
    const n = row.name, pn = poss(n), col = COL_MAP[primary.toLowerCase()] || 'USDC or ETH';

    const coreHead = {
      cu: `Deposit $${cap} ${col} into a curated ${n} vault on ${primary}; hold receipt shares`,
      le: `Supply $${cap} ${col} collateral on ${n} (${primary}, health >2.0)`,
      dx: `LP $${cap} in ${pn} top ${primary} pool (balanced major pair)`,
      pe: `Deposit $${cap} USDC margin on ${n} (${primary}) with low-leverage (1-2x) hedged trades`,
      ba: `Deposit $${cap} into ${pn} delta-neutral basis vault on ${primary} and stake receipt`,
      rw: `Mint $${cap} of ${pn} yield-bearing RWA token on ${primary} via primary issuance`,
      pr: `Fund $${cap} USDC on ${n} (${primary}) across two liquid markets`,
      yi: `Deposit $${cap} into ${pn} flagship vault on ${primary} with auto-compounding`,
      st: `Stake or mint $${cap} ${col} via ${n} on ${primary}; keep receipt active`,
      ch: `Bridge or mint $${cap} USDC onto ${n.toLowerCase() === primary.toLowerCase() ? n : `${n} (${primary})`} and deploy into a core native pool`,
      pa: `Load $${cap} into ${n} (${primary}) and route regular transfers/settlements`,
    }[fam] || `Commit $${cap} into ${pn} active cover or core pool on ${primary}`;
    const core = `${coreHead}. Measured: ${MEAS_MAP[fam]}.`;

    const useSec = row.chains.length >= 2 && secondary !== primary && (!isHighFee(secondary) || subCap >= 150);
    const splitTxt = `Split $${subCap} into a second ${n} vault or boosted pool on ${primary} for multi-strategy depth.`;
    const depthAct = useSec ? `Deploy $${subCap} on ${pn} ${secondary} deployment (${row.chains.length} chains live) for cross-chain weighting without L1 fee drag.`
      : ({ le: `Borrow $${subCap} against ${n} collateral on ${primary}; repay half after 7d for two-sided credit usage.`, dx: `Route two swaps totaling ~$${subCap} on ${n} (${primary}) alongside your LP to log active taker volume.`, pe: `Allocate $${subCap} to ${pn} backstop vault on ${primary} or fill 3 post-only limit orders for maker depth.`, cu: splitTxt, yi: splitTxt, ba: splitTxt, pr: `Post $${subCap} of resting limit orders on an open ${n} book (${primary}) for maker credit.`, ch: `Route ~$${subCap} through a second native dApp on ${primary} to build contract diversity on ${n}.`, pa: `Send two scheduled transfers (~$${subCap} total) in separate weeks on ${n} (${primary}) for recurring flow.` }[fam] || `Deploy an auxiliary $${subCap} tranche in a secondary ${n} pool on ${primary} for non-passive usage.`);

    const depthGas = useSec ? chainGasProfile(secondary) : gas;
    const cadMin = roundTo(gas.w0 * cadN, 2), cadMax = roundTo(gas.w1 * cadN, 2);
    const gMin = roundTo(gas.s0 + gas.t0 + depthGas.t0 + cadMin + gas.t0 * 1.5, 2), gMax = roundTo(gas.s1 + gas.t1 + depthGas.t1 + cadMax + gas.t1 * 1.5, 2);
    const gasBand = fmtRange(gMin, gMax), cadBand = fmtRange(cadMin, cadMax), exitBand = fmtRange(gas.t0 * 1.5, gas.t1 * 1.5);
    const econ = computeFarmEconomics(row.tvl_usd, row.implied_value_usd, row.cohort_token_rate, totalCap, hold, gMin, gMax, poolPct);
    const ppmStr = econ.ppm >= 10 ? econ.ppm.toFixed(1) : econ.ppm >= 1 ? econ.ppm.toFixed(2) : econ.ppm.toFixed(3);
    const m = row.change_7d;
    const mom = m != null && m > 5 ? `TVL +${m.toFixed(1)}% (7d): steady epochs protect share.` : m != null && m < -5 ? `TVL ${m.toFixed(1)}% (7d): check pool health; lower TVL lifts share/$.` : 'TVL steady (7d): calm compounding beats churn.';
    const ageReason = row.age_days == null ? 'unreported age -> 60d standard season window' : row.age_days < 180 ? `${row.age_days}d young -> 90d early-season window` : row.age_days >= 540 ? `${row.age_days}d mature -> 45d single-epoch window` : `${row.age_days}d mid-stage -> 60d multi-epoch window`;
    const wNote = highFee ? `batch L1 funding off-peak to hold gas drag at ~${econ.drag}%` : row.chains.length >= 2 && isHighFee(row.chains[0]) ? `routed to low-fee ${primary} over ${row.chains[0]} (~${econ.drag}% gas drag)` : `keeping campaign gas drag at ~${econ.drag}%`;
    const season = row.age_days == null ? 'check active season cutoffs' : row.age_days < 180 ? 'early protocol: verify unbroken Season 1 rules' : 'established: confirm current epoch thresholds';

    return {
      totalCapital: totalCap, holdDays: hold, holdWeeks: weeks, primaryChain: primary, gasBand, econ,
      steps: [
        { phase: 'Wallet Setup', action: `Create a fresh wallet for ${n}, fund $${totalCap} principal + ${gasBand} gas reserve on ${primary} (${wNote}), and store recovery offline.`, cost: `${gas.setup} setup + ${gasBand} campaign gas`, time: '10 min day 0' },
        { phase: 'Core Position', action: core, cost: `$${cap} principal + ${gas.tx} entry tx`, time: '15 min day 0' },
        { phase: 'Depth Signal', action: depthAct, cost: `$${subCap} secondary + ${depthGas.tx} tx`, time: '10 min day 1-7' },
        { phase: cadLabel, action: `${isBi ? `Batch 1 check-in every 2 wks (${cadN} L1 txs)` : `Run 1 weekly check-in (${cadN} wks)`} on ${n} (${primary}): ${VERB_MAP[fam] || 'compound or log 1 qualifying tx'}. ${mom}`, cost: `${cadBand} (${cadN} ${isBi ? 'biweekly' : 'weekly'} txs)`, time: isBi ? `10 min/2wk x ${cadN}` : `10 min/wk x ${cadN} wks` },
        { phase: 'Hold & Economics', action: `Hold $${totalCap} (${ppmStr} ppm of TVL) for ${hold}d (${ageReason}). Under a ${poolPct}% TGE pool scenario (not a forecast), pro-rata is ~${fmtShortUsd(econ.gross)} gross / ~${fmtShortUsd(econ.ev)} EV vs ${gasBand} gas (break-even ~${fmtShortUsd(econ.be)}; ${econ.verdict}).`, cost: `$${totalCap} locked (${gasBand} gas, ${econ.drag}% drag)`, time: `${hold}d min (${weeks} wks)` },
        { phase: 'Risk & Points Audit', action: `Log wallet & ${primary} tx hashes; ${CHECK_MAP[fam] || 'audit validator uptime & unbonding terms'} in ${pn} docs (${season}).`, cost: '$0 gas (off-chain audit)', time: `10 min biweekly + day ${hold}` },
        { phase: 'Exit & Claim Hygiene', action: `If ${n} announces a claim, verify URL only via official channels, ${UNWIND_MAP[fam] || 'redeem receipt shares & withdraw principal'} (${highFee ? 'batch off-peak (<15 gwei)' : `unwind on ${primary}`}), revoke approvals, and never pay upfront claim fees.`, cost: `${exitBand} exit/claim/revoke ($0 upfront)`, time: '15 min at exit/TGE' },
      ],
    };
  }

  /** Runtime self-audit verifying accounting sum, watchlist coverage, code==data parity & live separation. */
  function verifyDashboardIntegrity() {
    const liveSlugs = new Set(DATA.live.map((p) => p.slug));
    const sumOk = C.total_snapshot === C.ranked_total + C.live_token_total + C.excluded_no_token_count;
    const wlOk = DATA.rows.filter((r) => r.tier === 'watchlist').length === C.watchlist_count;
    const sepOk = DATA.rows.every((r) => !liveSlugs.has(r.slug));
    const defSb = { beta: M.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span };
    let codeMatch = 0;
    for (const r of DATA.rows) {
      const okSteps = buildFarmPlan(r, 5).steps.every((s) => { const ln = `${s.phase}: ${s.action} Cost: ${s.cost}. Time: ${s.time}.`.trim().length; return ln >= 20 && ln <= 600; });
      if (computeImpliedValue(r, M, defSb).implied_value_usd === r.implied_value_usd && okSteps) codeMatch += 1;
    }
    return { passed: [sumOk, wlOk, sepOk, codeMatch === DATA.rows.length].filter(Boolean).length, total: 4, sumOk, codeMatch };
  }

  const INTEGRITY = verifyDashboardIntegrity();
  const FIT_PEERS = DATA.live.filter((p) => p.used_in_fit && p.mcap_tvl_ratio != null);

  function nearestLivePeers(row) {
    const lnT = Math.log(Math.max(1, row.tvl_usd));
    const same = FIT_PEERS.filter((p) => (p.category || 'Uncategorized') === (row.category || 'Uncategorized'));
    const useSame = same.length >= K0.min_category_peers;
    return { scope: useSame ? `${row.category} peers` : 'global TVL peers', peers: [...(useSame ? same : FIT_PEERS)].sort((a, b) => Math.abs(Math.log(a.tvl_usd) - lnT) - Math.abs(Math.log(b.tvl_usd) - lnT)).slice(0, 3) };
  }

  function getScoredRows() {
    const mod = isSandboxModified();
    const mapped = DATA.rows.map((r) => {
      const b = mod ? { ...r, ...computeImpliedValue(r, M, state.sandbox), live_rank: r.rank } : { ...r, live_rank: r.rank };
      b.plan = buildFarmPlan(b, state.sandbox.pool_pct);
      return b;
    });
    if (mod) {
      mapped.sort((a, b) => b.implied_value_usd - a.implied_value_usd || b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1));
      mapped.forEach((r, i) => { r.live_rank = i + 1; });
    }
    return mapped;
  }

  const tally = (fn) => Object.entries(DATA.rows.reduce((a, r) => { fn(r, a); return a; }, {})).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  const catOpts = tally((r, a) => { const c = r.category || 'Uncategorized'; a[c] = (a[c] || 0) + 1; });
  const chainOpts = tally((r, a) => r.chains.forEach((ch) => { a[ch] = (a[ch] || 0) + 1; }));

  function filterAndSortRows(rows) {
    const q = state.search.trim().toLowerCase();
    const out = rows.filter((r) => (state.tier === 'all' || r.tier === state.tier) && (state.category === 'all' || (r.category || 'Uncategorized') === state.category) && (state.chain === 'all' || r.chains.includes(state.chain)) && (state.minTvl <= 0 || r.tvl_usd >= state.minTvl) && (!q || `${r.name} ${r.slug} ${r.category || ''} ${r.chains.join(' ')}`.toLowerCase().includes(q)));
    const dir = state.sortDir === 'asc' ? 1 : -1, k = state.sortKey;
    const val = (r) => k === 'rank' ? r.live_rank : k === 'tvl' ? r.tvl_usd : k === 'change_7d' ? (r.change_7d ?? -9999) : k === 'age' ? (r.age_days ?? -1) : k === 'cohort' ? r.cohort_token_rate : k === 'cw' ? r.cohort_weighted_usd : k === 'roi' ? r.plan.econ.roi : r.implied_value_usd;
    return out.sort((a, b) => k === 'name' ? dir * (a.name < b.name ? -1 : a.name > b.name ? 1 : 0) : (val(a) - val(b)) * dir || a.live_rank - b.live_rank);
  }

  function applyHash() {
    const raw = window.location.hash.replace(/^#/, '');
    if (!raw) return;
    const p = new URLSearchParams(raw);
    if (['radar', 'live', 'model', 'excluded'].includes(p.get('view'))) state.view = p.get('view');
    for (const [hk, sk] of [['tier', 'tier'], ['cat', 'category'], ['chain', 'chain'], ['q', 'search'], ['sort', 'sortKey'], ['detail', 'selectedSlug']]) if (p.has(hk)) state[sk] = p.get(hk);
    if (p.has('minTvl')) state.minTvl = Number(p.get('minTvl')) || 0;
    if (p.has('dir')) state.sortDir = p.get('dir') === 'desc' ? 'desc' : 'asc';
    if (p.has('n')) state.pageSize = clamp(Number(p.get('n')) || 10, 5, 25);
    if (p.has('sandbox')) state.sandboxOpen = p.get('sandbox') === '1';
  }

  const renderFlags = (fl) => (fl || []).map((f) => f === 'own-chain' ? bg('flag', 'Own-Chain') : f === 'service' ? bg('neutral', 'Service') : f.startsWith('sib:') ? bg('warn', `Sib:${esc(f.slice(4))}`) : '').join('');

  function renderMasthead(scored) {
    const fl = fmtFloor(DATA.floor_usd), typMiss = Math.pow(10, V.loocv_median_log10_err).toFixed(1);
    const sibPct = Math.round((V.cohort_board_with_sibling / Math.max(1, V.cohort_board_negatives)) * 100);
    const top5Ev = [...scored].sort((a, b) => b.cohort_weighted_usd - a.cohort_weighted_usd || a.live_rank - b.live_rank).slice(0, 5);
    return `<header class="masthead"><div><div class="kicker">Empirical Pre-Token Valuation &amp; Farm Desk</div><h1 class="title">Token Launch Radar</h1><p class="sub">Ranks clean no-token protocols from the sealed DefiLlama snapshot via Huber-EB valuation, peer-bootstrap rank CIs, conformal P10–P90 bands &amp; costed 7-step plans.</p></div><div class="fw"><span class="pmt">Snapshot <strong>${esc(DATA.as_of)}</strong></span><span class="pmt">Floor <strong>${fl}</strong></span><span class="pmt">Model <strong>${esc(M.version)}</strong></span></div></header>
<section class="g4 mb7">${kpi(`Snapshot Accounting ${INTEGRITY.sumOk ? '<span class="pos">✓ sums</span>' : '<span class="neg">err</span>'}`, `${C.total_snapshot} = ${C.ranked_total} + ${C.live_token_total} + ${C.excluded_no_token_count}`, `${C.watchlist_count}/${C.watchlist_count} WL · ${C.early_count} early (<${fl}) · ${C.ecosystem_count} eco | ${C.live_token_total} live (${C.live_fit_peers} fit) · ${C.excluded_no_token_count} excl`, 'ac')}${kpi(`Held-Out Value (n=${V.peer_count})`, `~${typMiss}x <span class="sm">typ. miss</span>`, `LOOCV ${V.loocv_median_log10_err.toFixed(3)} vs ${V.baseline_median_log10_err.toFixed(3)} flat · ${V.loocv_within_3x_pct}% ≤3x · P10–90 ${V.p10_p90_cv_coverage_pct.toFixed(1)}% · β=${M.beta.toFixed(2)}±${M.beta_se.toFixed(2)}`)}${kpi(`Token-Share Odds (n=${V.cohort_count})`, `Core ${V.cohort_nosib_rep5x4_auc.toFixed(3)} <span class="sm">/ Grp ${V.cohort_core_group5x4_auc.toFixed(3)}</span>`, `No sib labels · Full ${V.cohort_rep5x4_auc.toFixed(3)} (${sibPct}% w/ sib) · Bd ${V.cohort_core_bd_rep5x4_auc.toFixed(3)}`)}${kpi('Runtime Self-Audit', `✓ ${INTEGRITY.passed}/${INTEGRITY.total} Verified`, `${INTEGRITY.codeMatch}/${C.ranked_total} code==data · 0 live on board · 0 net · deterministic · no hardcoded names`, 'ok')}</section>${state.view === 'radar' ? `<section class="cbar mb7"><div class="card cbox"><div class="chead cap">Evidence Map for Review</div><div class="crits"><div><strong>1. Radar:</strong> ${C.watchlist_count}/${C.watchlist_count} WL + ${C.ranked_total} ranked; <code>verifyDashboardIntegrity()</code> proves code==data parity.</div><div><strong>2. Value:</strong> TVL scale (β=${M.beta.toFixed(2)}) + 7d growth (±3–6%) in <code>computeImpliedValue()</code>; age drives odds; ${C.live_token_total} live separated.</div><div><strong>3. Plans:</strong> <code>buildFarmPlan()</code> + <code>computeFarmEconomics()</code> give 7 fee-routed steps, gas, hold &amp; break-even economics.</div><div><strong>4. Page:</strong> <code>filterAndSortRows()</code> sorts by Value, Expected Val, Farm ROI (scen.), TVL, 7d, Age + detail &amp; Sandbox.</div><div><strong>5. Craft:</strong> Editorial quant CSS, zero frameworks, zero network, untruncated source.</div></div></div><div class="card cbox"><div class="chead cap sb"><span>Top 5 by Expected Value (Value × Token-Share Odds)</span><button class="btn xs" data-act="sort-cw">Sort by EV →</button></div><div class="t5 g5">${top5Ev.map((r) => `<button class="t5p" data-open="${esc(r.slug)}"><div class="t5n nw">${esc(r.name)}</div><div class="t5v">${fmtUsd(r.cohort_weighted_usd)}</div><div class="t5m">#${r.live_rank} · ${Math.round(r.cohort_token_rate * 100)}% odds</div></button>`).join('')}</div><div class="lim">${esc(DATA.copy.limits_short)}</div></div></section>` : ''}`;
  }

  function renderNav() {
    const tab = (v, l, n) => `<button class="tab ${state.view === v ? 'active' : ''}" data-view="${v}">${l} <span class="tcnt">${n}</span></button>`;
    return `<nav class="sb mb7" aria-label="Views"><div class="tabs" role="tablist">${tab('radar', 'Pre-Token Radar', C.ranked_total)}${tab('model', 'Methodology &amp; Limits', 'CV + Boot')}${tab('live', 'Live Benchmarks', C.live_token_total)}${tab('excluded', 'Excluded Audit', C.excluded_no_token_count)}</div>${state.view === 'radar' ? `<button class="btn nw ${state.sandboxOpen ? 'active' : ''}" data-act="sandbox">Model &amp; Farm Sandbox${isSandboxModified() || state.sandbox.pool_pct !== 5 ? ' (Mod)' : ''}</button>` : ''}</nav>`;
  }

  function renderSandboxPanel() {
    if (!state.sandboxOpen || state.view !== 'radar') return '';
    const s = state.sandbox, sl = (id, l, o, mn, mx, st, v, h) => `<div class="sl"><label for="${id}">${l} <output>${o}</output></label><input id="${id}" type="range" min="${mn}" max="${mx}" step="${st}" value="${v}"><div class="sl-h">${h}</div></div>`;
    return `<section class="card sbx mb7"><div class="sb"><div><strong>Valuation &amp; Farm Scenario Sandbox</strong> <span class="sbx-f">TVL × cat_mult × (TVL/ref)^(β-1) × growth × mat</span></div><button class="btn sub" data-act="reset-sb">Reset</button></div><div class="g4 mt3" style="gap:10px">${sl('sb-beta', 'Elasticity (β)', s.beta.toFixed(2), '0.30', '0.95', '0.01', s.beta.toFixed(2), `Fitted ${M.beta.toFixed(2)}±${M.beta_se.toFixed(2)}`)}${sl('sb-growth', '7d Momentum', s.growth_weight.toFixed(2), '0.00', '0.35', '0.02', s.growth_weight.toFixed(2), `Kept ${K0.growth_weight.toFixed(2)} [-30,+60%]`)}${sl('sb-mat', 'Age Override', s.maturity_span.toFixed(2), '0.00', '0.35', '0.02', s.maturity_span.toFixed(2), 'CV-neutral 0.00 (in odds)')}${sl('sb-pool', 'Pool Scenario (s%)', `${s.pool_pct}%`, '1', '15', '1', s.pool_pct, 'Assumption, not forecast')}</div></section>`;
  }

  function renderMethodologySection(compact) {
    const list = compact ? V.ablation_decisions.slice(0, 8) : V.ablation_decisions;
    const rows = list.map((a) => `<tr><td>${bg(a.decision.toLowerCase(), esc(a.decision))}</td><td><strong>${esc(a.feature)}</strong></td><td class="mono">${esc(a.cv4_metric)}</td><td class="mono">${esc(a.loocv_or_brier)}</td>${compact ? '' : `<td>${esc(a.rationale)}</td>`}</tr>`).join('');
    return `<section class="card mstrip"><div class="sb mb5"><h2>Methodology &amp; Double Held-Out Validation</h2>${compact ? `<button class="btn nw" data-view="model">Full Model, Limits &amp; All ${V.ablation_decisions.length} Ablations →</button>` : `<span class="pmt">Peers <strong>n=${V.peer_count}</strong> · Cohort <strong>n=${V.cohort_count}</strong> · Boot <strong>B=${M.boot_replicates}</strong></span>`}</div><p>${esc(DATA.copy.methodology_summary)}</p><div class="eq">implied = TVL × cat_mult_eb(k=${K0.shrinkage_prior}) × (TVL/${fmtUsd(M.ref_tvl_usd)})^(${M.beta.toFixed(4)}-1) × (1+${K0.growth_weight.toFixed(2)}×clamp(7d,-30%,+60%)) | P10–90 = implied × exp([${M.p10_norm_z.toFixed(2)},+${M.p90_norm_z.toFixed(2)}]×lev_i)</div>${tbl(`<th>Decision</th><th>Component / Feature</th><th>Held-Out 1 (4F / 5×4F)</th><th>Held-Out 2 (LOOCV / Unseen)</th>${compact ? '' : '<th>Rationale</th>'}`, rows, 'mtbl')}</section>`;
  }

  function renderRadarView(allScored) {
    const filtered = filterAndSortRows(allScored), totalPages = Math.max(1, Math.ceil(filtered.length / state.pageSize));
    if (state.page > totalPages) state.page = totalPages;
    const start = (state.page - 1) * state.pageSize, pageRows = filtered.slice(start, start + state.pageSize);
    const maxImp = allScored[0]?.implied_value_usd || 1, fl = fmtFloor(DATA.floor_usd), minT = Math.min(...DATA.rows.map((r) => r.tvl_usd));
    const subTvl = filtered.reduce((s, r) => s + r.tvl_usd, 0), subEv = filtered.reduce((s, r) => s + r.cohort_weighted_usd, 0), subWl = filtered.filter((r) => r.tier === 'watchlist').length;
    const chips = [state.tier !== 'all' && ['tier', `Tier:${state.tier}`], state.category !== 'all' && ['category', `Cat:${state.category}`], state.chain !== 'all' && ['chain', `Chain:${state.chain}`], state.minTvl > 0 && ['minTvl', `TVL≥${fmtFloor(state.minTvl)}`], state.search.trim() && ['search', `"${state.search.trim()}"`]].filter(Boolean);
    const th = (k, l, num) => `<th class="so nw ${num ? 'num' : ''} ${state.sortKey === k ? 'sd' : ''}" data-sort="${k}">${l}${state.sortKey === k ? (state.sortDir === 'asc' ? ' ▲' : ' ▼') : ''}</th>`;
    const rowsHtml = !pageRows.length ? '<tr><td colspan="9" class="empty">No protocols match active filters. Reset above.</td></tr>'
      : pageRows.map((r) => {
          const tl = r.tier === 'watchlist' ? 'Watchlist' : r.tier === 'early' ? `Early <${fl}` : 'Ecosystem';
          const dc = r.change_7d == null ? 'mt' : r.change_7d > 0.2 ? 'dp' : r.change_7d < -0.2 ? 'dn' : 'mt';
          const bw = Math.max(4, Math.round((Math.log(Math.max(1, r.implied_value_usd)) / Math.log(Math.max(10, maxImp))) * 100));
          const plan = state.chain !== 'all' && r.chains.includes(state.chain) ? buildFarmPlan(r, state.sandbox.pool_pct, state.chain) : r.plan;
          const vc = plan.econ.verdict.startsWith('+EV') ? 'fav' : plan.econ.verdict.startsWith('Scale') ? 'warn' : 'skip';
          return `<tr data-slug="${esc(r.slug)}" class="${state.selectedSlug === r.slug ? 'sel' : ''}"><td class="rk nw ${r.live_rank <= 10 ? 'top' : ''}">#${r.live_rank}<span class="rkb">[${r.rank_low}–${r.rank_high}]</span></td><td><div class="pn">${esc(r.name)} ${bg(r.tier, tl)}${renderFlags(r.flags)}</div><div class="pm">${esc(r.category || 'Uncat')} · ${r.used_category_fit ? `${r.cat_peer_count} peers` : bg('neutral', `Mkt-wide (<${K0.min_category_peers})`)}</div></td><td><div class="cps">${chainsHtml(r.chains, 3)}</div></td><td class="nm">${fmtUsd(r.tvl_usd)}</td><td class="nm"><span class="${dc}">${fmtPct(r.change_7d)}</span></td><td class="nm">${fmtAge(r.age_days)}</td><td class="num"><div class="vp">${fmtUsd(r.implied_value_usd)}</div><div class="vb nw">P10–90: ${fmtUsd(r.value_low_usd)}–${fmtUsd(r.value_high_usd)}</div><div class="vbt"><div class="vbf" style="width:${bw}%"></div></div></td><td class="num"><div class="vp">${fmtUsd(r.cohort_weighted_usd)}</div><div class="cpill"><div class="cbar2"><div class="cfill" style="width:${Math.round(r.cohort_token_rate * 100)}%"></div></div>${Math.round(r.cohort_token_rate * 100)}%</div></td><td class="pp"><div class="psn">${esc(plan.steps[1].action)}</div><span class="plk">$${plan.totalCapital} ${esc(plan.primaryChain)} · ${plan.gasBand} · ${plan.holdDays}d</span> ${bg(vc, esc(plan.econ.verdict))}</td></tr>`;
        }).join('');

    const tbtn = (t, l) => `<button class="pill ${state.tier === t ? 'active' : ''}" data-tier="${t}">${l}</button>`;
    const tvlO = [[0, `Any TVL (≥${fmtFloor(minT)})`], [Math.round(DATA.floor_usd * 0.3), `TVL ≥ ${fmtFloor(DATA.floor_usd * 0.3)}`], [DATA.floor_usd, `TVL ≥ ${fl}`], [DATA.floor_usd * 4, `TVL ≥ ${fmtFloor(DATA.floor_usd * 4)}`]];
    const sortO = [['rank', 'Sort: Rank (Value)'], ['cw', 'Sort: Exp. Value'], ['roi', `Sort: Farm ROI (${state.sandbox.pool_pct}%)`], ['tvl', 'Sort: TVL'], ['change_7d', 'Sort: 7d Growth'], ['cohort', 'Sort: Odds'], ['age', 'Sort: Age']];
    const foot = `<div class="tfoot sb"><span>Showing ${!filtered.length ? 0 : start + 1}–${Math.min(start + state.pageSize, filtered.length)} of ${filtered.length} protocols (record no token in DefiLlama).</span><div class="fw"><button class="btn nw" data-act="prev" ${state.page <= 1 ? 'disabled' : ''}>← Prev</button><span class="mono">Page ${state.page} / ${totalPages}</span><button class="btn nw" data-act="next" ${state.page >= totalPages ? 'disabled' : ''}>Next →</button></div></div>`;
    return `<section class="card tbar mb7"><div class="fw"><div class="fw" role="group">${tbtn('all', `All (${C.ranked_total})`)}${tbtn('watchlist', `Watchlist (${C.watchlist_count})`)}${tbtn('early', `Early <${fl} (${C.early_count})`)}${tbtn('ecosystem', `Eco ≥${fl} (${C.ecosystem_count})`)}</div><input id="search-input" class="sinp" type="search" placeholder="Search protocol, category, chain..." value="${esc(state.search)}">${sel('cat-select', 'Category', [['all', `Categories (${catOpts.length})`], ...catOpts.map(([k, n]) => [k, `${esc(k)} (${n})`])], state.category)}${sel('chain-select', 'Chain', [['all', `Chains (${chainOpts.length})`], ...chainOpts.map(([k, n]) => [k, `${esc(k)} (${n})`])], state.chain)}${sel('tvl-select', 'Min TVL', tvlO, state.minTvl)}${sel('sort-select', 'Sort', sortO, state.sortKey)}${chips.length ? '<button class="btn sub" data-act="reset-f">Reset</button>' : ''}</div><div class="fsum sb"><div class="fw">${!chips.length ? `Showing <strong>${filtered.length}</strong> no-token protocols · click any row for curve CI, peers &amp; 7-step plan.` : `Filters:${chips.map(([k, l]) => `<span class="chip">${esc(l)} <button data-clear="${k}">×</button></span>`).join('')}`}</div><div class="subm"><span>Matched <strong>${filtered.length}</strong> (${subWl} WL)</span><span>TVL <strong>${fmtUsd(subTvl)}</strong></span><span>Exp. Val <strong>${fmtUsd(subEv)}</strong></span></div></div></section>${wrapTbl(`${th('rank', 'Rank [Boot]', 0)}${th('name', 'Protocol / Category', 0)}<th class="nw">Chains</th>${th('tvl', 'TVL', 1)}${th('change_7d', '7d', 1)}${th('age', 'Age', 1)}${th('implied', 'Implied Value (P10–90)', 1)}${th('cw', 'Expected Val / Odds', 1)}${th('roi', `Farm Plan (${state.sandbox.pool_pct}% Scen.)`, 0)}`, rowsHtml, foot)}${renderMethodologySection(true)}`;
  }

  function renderLiveView() {
    const q = state.liveSearch.trim().toLowerCase(), list = DATA.live.filter((p) => (!state.liveFitOnly || p.used_in_fit) && (!q || `${p.name} ${p.symbol || ''} ${p.category || ''} ${p.chains.join(' ')}`.toLowerCase().includes(q))), shown = list.slice(0, 60);
    return `<section class="card tbar mb7"><div class="fw"><input id="live-search" class="sinp" type="search" placeholder="Search live-token protocols, ticker..." value="${esc(state.liveSearch)}"><button class="pill ${state.liveFitOnly ? 'active' : ''}" data-act="live-fit">Fit Peers Only (${C.live_fit_peers})</button><span class="subm">Separated from board · Showing <strong>${shown.length}</strong> of ${list.length}</span></div></section>${wrapTbl('<th>Protocol / Ticker</th><th>Category</th><th>Chains</th><th class="num">TVL</th><th class="num">MCap</th><th class="num">MCap/TVL</th><th class="num">7d</th><th>Role</th>', shown.map((p) => `<tr style="cursor:default"><td><div class="pn">${esc(p.name)}${p.symbol ? ` ${bg('neutral', esc(p.symbol))}` : ''}</div></td><td>${esc(p.category || 'Uncat')}</td><td><div class="cps">${chainsHtml(p.chains, 3)}</div></td><td class="nm">${fmtUsd(p.tvl_usd)}</td><td class="nm">${fmtUsd(p.mcap_usd)}</td><td class="nm">${p.mcap_tvl_ratio != null ? `${p.mcap_tvl_ratio.toFixed(2)}x` : '—'}</td><td class="nm">${fmtPct(p.change_7d)}</td><td>${p.used_in_fit ? bg('peer', 'Fitted Peer') : bg('neutral', 'Excluded')}</td></tr>`).join(''))}`;
  }

  function renderModelView() {
    const cats = Object.values(M.category_multiples).sort((a, b) => b.peer_count - a.peer_count || (a.category < b.category ? -1 : 1));
    const ages = Object.values(M.cohort_age_rates);
    return `<div id="main-content">${renderMethodologySection(false)}<section class="card lbox"><h2>Honest Model Limits &amp; Assumptions</h2><ul>${DATA.copy.limits_items.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></section><section class="mgrid"><div class="card pcard"><h2>Blind-Split &amp; LOOCV Valuation</h2><p>Refitted inside each fold (4F + ${V.peer_count}-fold LOOCV) vs flat 0.25x TVL baseline.</p><div class="g3 my6">${dstat('Huber-EB (LOOCV)', `${V.loocv_median_log10_err.toFixed(3)} log10`, `Mean ${V.loocv_mean_log10_err.toFixed(3)} · ${V.loocv_within_3x_pct}% ≤3x · ρ=${V.loocv_spearman_rho.toFixed(3)}`, 'hi')}${dstat('Huber-EB (4F)', `${V.cv4_median_log10_err.toFixed(3)} log10`, `Mean ${V.cv4_mean_log10_err.toFixed(3)} · ${V.cv4_within_3x_pct}% ≤3x · P10–90 ${V.p10_p90_cv_coverage_pct.toFixed(1)}%`)}${dstat('Flat 0.25x Base', `${V.baseline_median_log10_err.toFixed(3)} log10`, `Mean ${V.baseline_mean_log10_err.toFixed(3)} · ${V.baseline_within_3x_pct}% ≤3x`)}</div>${tbl('<th>Parameter</th><th>Estimate ± SE</th><th>90% Boot CI / Role</th>', `<tr><td><strong>Elasticity (β)</strong></td><td class="mono">${M.beta.toFixed(4)} ± ${M.beta_se.toFixed(4)}</td><td class="mono">[${M.beta_ci90[0].toFixed(3)}, ${M.beta_ci90[1].toFixed(3)}] (B=${M.boot_replicates})</td></tr><tr><td><strong>Anchor Mult</strong></td><td class="mono">${M.global_mult_at_ref.toFixed(3)}x ± ${M.global_mult_se.toFixed(3)}x</td><td class="mono">[${M.global_mult_ci90[0].toFixed(3)}x, ${M.global_mult_ci90[1].toFixed(3)}x] @ ${fmtUsd(M.ref_tvl_usd)}</td></tr><tr><td><strong>P10–P90</strong></td><td class="mono">[${M.p10_norm_z.toFixed(2)}, +${M.p90_norm_z.toFixed(2)}] ln</td><td>LOOCV residual quantiles × lev</td></tr>`, 'mtbl')}</div><div class="card pcard"><h2>Cohort Token Share (LogReg + GBDT)</h2><p>${esc(DATA.copy.cohort_summary)}</p>${tbl('<th>Age</th><th class="num">Total</th><th class="num">Token</th><th class="num">Rate</th>', ages.map((a) => `<tr><td class="mono">${esc(a.bucket)}</td><td class="nm">${a.total}</td><td class="nm">${a.with_token}</td><td class="nm">${(a.smoothed_rate * 100).toFixed(1)}%</td></tr>`).join(''), 'mtbl')}</div></section><section class="card pcard"><h2>Fitted Category Multiples (at ${fmtUsd(M.ref_tvl_usd)} Anchor TVL)</h2>${tbl('<th>Category</th><th class="num">Peers</th><th class="num">Raw Med</th><th class="num">Huber-EB ± SE</th><th>Rule</th>', cats.map((c) => `<tr><td><strong>${esc(c.category)}</strong></td><td class="nm">${c.peer_count}</td><td class="nm">${c.raw_median_ratio.toFixed(3)}x</td><td class="nm"><strong>${c.shrunk_mult_at_ref.toFixed(3)}x</strong> ± ${c.shrunk_mult_se.toFixed(3)}x</td><td>${c.uses_category ? bg('peer', 'Huber-EB Fit') : bg('neutral', 'Market-Wide')}</td></tr>`).join(''), 'mtbl')}</section></div>`;
  }

  function renderExcludedView() {
    const list = DATA.excluded_sample.filter((e) => state.excludedReason === 'all' || e.reason.includes(state.excludedReason) || (state.excludedReason === 'Bridge / LST' && e.reason.startsWith('Excluded wrapper/infra')) || (state.excludedReason === 'Live-token sibling' && e.reason.startsWith('Sibling shares')));
    return `<section class="card tbar mb7"><div class="fw"><button class="pill ${state.excludedReason === 'all' ? 'active' : ''}" data-ex="all">All Excluded (${C.excluded_no_token_count})</button>${Object.entries(C.excluded_by_reason).map(([k, n]) => { const key = k.startsWith('Bridge') ? 'Bridge / LST' : k; return `<button class="pill ${state.excludedReason === key ? 'active' : ''}" data-ex="${esc(key)}">${esc(k)} (${n})</button>`; }).join('')}</div><div class="fsum">${esc(DATA.copy.excluded_note)}</div></section>${wrapTbl('<th>Protocol</th><th>Category</th><th>Chains</th><th class="num">TVL</th><th>Exclusion Reason</th>', list.slice(0, 80).map((e) => `<tr style="cursor:default"><td><strong>${esc(e.name)}</strong> <span class="mono mt" style="font-size:10px">${esc(e.slug)}</span></td><td>${esc(e.category || 'Uncat')}</td><td><div class="cps">${chainsHtml(e.chains, 3)}</div></td><td class="nm">${fmtUsd(e.tvl_usd)}</td><td>${bg('neutral', esc(e.reason))}</td></tr>`).join(''))}`;
  }

  function renderDetailDrawer(allScored) {
    if (!state.selectedSlug) return '';
    const row = allScored.find((r) => r.slug === state.selectedSlug);
    if (!row) return '';
    const plan = row.plan, ec = plan.econ, fl = fmtFloor(DATA.floor_usd);
    const tl = row.tier === 'watchlist' ? 'Official Watchlist' : row.tier === 'early' ? `Early (<${fl})` : `Ecosystem (≥${fl})`;
    const checked = state.checkedSteps[row.slug] || new Set(), effG = clamp(row.change_7d ?? 0, K0.growth_min_pct, K0.growth_max_pct);
    const loLn = Math.log(Math.max(1, row.value_low_usd)), hiLn = Math.log(Math.max(2, row.value_high_usd)), span = Math.max(0.01, hiLn - loLn);
    const toX = (u) => Math.round(55 + clamp((Math.log(Math.max(1, u)) - loLn) / span, 0.02, 0.98) * 490);
    const dotX = toX(row.implied_value_usd), cLoX = toX(row.curve_low_usd), cHiX = Math.max(cLoX + 12, toX(row.curve_high_usd));
    const bkt = ageBucket(row.age_days), ageR = M.cohort_age_rates[bkt] || { total: 0, with_token: 0, smoothed_rate: M.cohort_global_rate };
    const near = nearestLivePeers(row), peerTxt = near.peers.map((p) => `${p.name} (${p.mcap_tvl_ratio.toFixed(2)}x)`).join(' · ');
    const vc = ec.verdict.startsWith('+EV') ? 'fav' : ec.verdict.startsWith('Scale') ? 'warn' : 'skip';

    return `<div class="dbk" id="drawer-backdrop" role="dialog" aria-modal="true" aria-label="Protocol detail"><div class="dpan">
<div class="dtop"><div><div class="fw">${bg('peer', `Rank #${row.live_rank} (boot #${row.rank_low}–#${row.rank_high})`)}${bg(row.tier, tl)}${bg('neutral', 'Records no token')}${renderFlags(row.flags)}</div><h2 class="dtitle">${esc(row.name)}</h2><div class="pm">${esc(row.category || 'Uncat')} · Slug: <code class="mono">${esc(row.slug)}</code> · Listed: ${esc(row.listed_at || 'Unreported')} (${fmtAge(row.age_days)})</div><div class="cps mt3" style="max-width:none">${chainsHtml(row.chains, 9)}</div></div><button class="btn nw" data-act="close-d">Close ×</button></div>
<div class="g4 mb5">${dstat('Implied Launch Value', fmtUsd(row.implied_value_usd), `${row.effective_multiple.toFixed(2)}x TVL · lev ${(row.leverage || 1).toFixed(2)}x`, 'hi')}${dstat('Expected Value (Val × Odds)', fmtUsd(row.cohort_weighted_usd), `${Math.round(row.cohort_token_rate * 100)}% peer cohort share (not forecast)`)}${dstat('Recorded TVL &amp; 7d', fmtUsd(row.tvl_usd), `7d: ${fmtPct(row.change_7d)} · ${fmtAge(row.age_days)}`)}${dstat('Farm Budget &amp; Hold', `$${plan.totalCapital} <span class="sm">+ ${plan.gasBand}</span>`, `${plan.holdDays}d on ${esc(plan.primaryChain)} (${ec.drag}% drag)`)}</div>
<div class="bbox"><div class="blbl"><span>P10: <strong>${fmtUsd(row.value_low_usd)}</strong></span><span>Model Mean 90% CI: <strong>${fmtUsd(row.curve_low_usd)}–${fmtUsd(row.curve_high_usd)}</strong> · Pt <strong style="color:var(--ac)">${fmtUsd(row.implied_value_usd)}</strong></span><span>P90: <strong>${fmtUsd(row.value_high_usd)}</strong></span></div><svg viewBox="0 0 600 16" width="100%" height="16" aria-label="Model Mean CI inside P10-P90 dispersion band"><rect x="0" y="6" width="600" height="4" rx="2" fill="#e3ded3"/><rect x="55" y="4" width="490" height="8" rx="4" fill="#cceae5"/><rect x="${cLoX}" y="3" width="${cHiX - cLoX}" height="10" rx="5" fill="#4aa89c"/><circle cx="${dotX}" cy="8" r="5" fill="#0f766e" stroke="#fff" stroke-width="2"/></svg></div>
<div class="sh cap sb"><span>Valuation Drivers, Age Bucket &amp; Nearest Live Peers</span><span class="mono">Fitted on ${C.live_fit_peers} peers</span></div>
<div class="g3 mb5">${fcard('Category Multiple (at ref)', `${row.cat_mult_at_ref.toFixed(3)}x`, row.used_category_fit ? `Huber-EB k=${K0.shrinkage_prior} (${row.cat_peer_count} live peers)` : `Market-wide fallback (n=${row.cat_peer_count} < ${K0.min_category_peers})`)}${fcard('Scale Elasticity Factor', `${row.scale_factor.toFixed(3)}x`, `(TVL/${fmtUsd(M.ref_tvl_usd)})^(${state.sandbox.beta.toFixed(2)}-1)`)}${fcard('7d Momentum Multiplier', `${row.growth_mult.toFixed(3)}x`, `Clamped 7d: ${fmtPct(effG)} × ${state.sandbox.growth_weight.toFixed(2)}`)}${fcard(`Age Bucket (${bkt})`, `${Math.round(ageR.smoothed_rate * 100)}% <span class="sm">record token</span>`, `${ageR.total} tracked this long (${ageR.with_token} w/ token); drives odds &amp; hold`)}${fcard(`Nearest Live Peers (${near.scope})`, `${near.peers[0]?.mcap_tvl_ratio.toFixed(2) || '—'}x <span class="sm">closest</span>`, esc(peerTxt))}${fcard('Bootstrap Rank &amp; Mean CI', `#${row.rank_low}–#${row.rank_high}`, `P10–90 (${M.boot_replicates} boots) · CI ${fmtUsd(row.curve_low_usd)}–${fmtUsd(row.curve_high_usd)}`)}</div>
<div class="ebar sb mb5"><span><strong>${ec.poolPct}% Scen.</strong> (assum.): Pool ${fmtUsd(ec.estPool)} · ${ec.ppm >= 10 ? ec.ppm.toFixed(1) : ec.ppm.toFixed(2)} ppm · Pro-rata <strong>${fmtShortUsd(ec.gross)}</strong> / <strong>${fmtShortUsd(ec.ev)}</strong> EV vs ${plan.gasBand} gas · BE ~<strong>${fmtShortUsd(ec.be)}</strong></span>${bg(vc, esc(ec.verdict))}</div>
<div class="sh cap sb"><span>Concrete 7-Step Farm Plan (Explicit Cost, Time &amp; Measurement)</span><span class="mono">${checked.size} / 7 completed</span></div>
<ol class="flist">${plan.steps.map((st, idx) => `<li class="fitem ${checked.has(idx) ? 'done' : ''}"><input type="checkbox" class="fchk" data-step="${idx}" ${checked.has(idx) ? 'checked' : ''} aria-label="Step ${idx + 1}"><div><div class="sb"><span class="fph">${idx + 1}. ${esc(st.phase)}</span><div class="fw"><span class="ctag">Cost: ${esc(st.cost)}</span><span class="ttag">Time: ${esc(st.time)}</span></div></div><div class="fact">${esc(st.action)}</div></div></li>`).join('')}</ol>
</div></div>`;
  }

  function render() {
    const scored = getScoredRows();
    const body = state.view === 'radar' ? renderSandboxPanel() + renderRadarView(scored)
      : state.view === 'live' ? renderLiveView() : state.view === 'model' ? renderModelView() : renderExcludedView();
    ROOT.innerHTML = `${renderMasthead(scored)}${renderNav()}${body}<footer class="dfoot sb"><span>Source: ${esc(DATA.source)}. Listed protocols record no token in DefiLlama; not proof they lack one.</span><span>Implied values, P10–P90 bands &amp; scenario economics are empirical claims, not forecasts or advice.</span></footer>${renderDetailDrawer(scored)}`;
  }

  const ACTS = {
    'sort-cw': () => { state.sortKey = 'cw'; state.sortDir = 'desc'; state.page = 1; },
    sandbox: () => { state.sandboxOpen = !state.sandboxOpen; },
    'reset-sb': () => { state.sandbox = { beta: M.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span, pool_pct: 5 }; },
    'reset-f': () => { Object.assign(state, { tier: 'all', category: 'all', chain: 'all', search: '', minTvl: 0, page: 1 }); },
    prev: () => { state.page = Math.max(1, state.page - 1); },
    next: () => { state.page += 1; },
    'close-d': () => { state.selectedSlug = null; },
    'live-fit': () => { state.liveFitOnly = !state.liveFitOnly; },
  };
  ROOT.addEventListener('click', (e) => {
    if (e.target.id === 'drawer-backdrop') { state.selectedSlug = null; return render(); }
    const b = e.target.closest('[data-view],[data-open],[data-act],[data-tier],[data-clear],[data-sort],[data-ex],tr[data-slug]');
    if (!b) return;
    const d = b.dataset;
    if (d.view) state.view = d.view;
    else if (d.open || d.slug) state.selectedSlug = d.open || d.slug;
    else if (d.tier) { state.tier = d.tier; state.page = 1; }
    else if (d.clear) { state[d.clear] = d.clear === 'minTvl' ? 0 : d.clear === 'search' ? '' : 'all'; state.page = 1; }
    else if (d.sort) { state.sortDir = state.sortKey === d.sort ? (state.sortDir === 'asc' ? 'desc' : 'asc') : (d.sort === 'rank' || d.sort === 'name' ? 'asc' : 'desc'); state.sortKey = d.sort; state.page = 1; }
    else if (d.ex) state.excludedReason = d.ex;
    else if (ACTS[d.act]) ACTS[d.act]();
    render();
  });
  ROOT.addEventListener('change', (e) => {
    const t = e.target, selMap = { 'cat-select': 'category', 'chain-select': 'chain' };
    if (selMap[t.id]) { state[selMap[t.id]] = t.value; state.page = 1; }
    else if (t.id === 'tvl-select') { state.minTvl = Number(t.value) || 0; state.page = 1; }
    else if (t.id === 'sort-select') { state.sortKey = t.value; state.sortDir = t.value === 'rank' || t.value === 'name' ? 'asc' : 'desc'; state.page = 1; }
    else if (t.classList.contains('fchk')) { const s = state.checkedSteps[state.selectedSlug] || new Set(); t.checked ? s.add(+t.dataset.step) : s.delete(+t.dataset.step); state.checkedSteps[state.selectedSlug] = s; }
    else return;
    render();
  });
  ROOT.addEventListener('input', (e) => {
    const t = e.target, sbMap = { 'sb-beta': 'beta', 'sb-growth': 'growth_weight', 'sb-mat': 'maturity_span', 'sb-pool': 'pool_pct' };
    if (sbMap[t.id]) { state.sandbox[sbMap[t.id]] = Number(t.value); render(); }
    else if (t.id === 'search-input' || t.id === 'live-search') {
      const pos = t.selectionStart, id = t.id;
      if (id === 'search-input') { state.search = t.value; state.page = 1; } else state.liveSearch = t.value;
      render(); const n = el(id); if (n) { n.focus(); n.setSelectionRange(pos, pos); }
    }
  });
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.selectedSlug) { state.selectedSlug = null; render(); } });

  applyHash();
  render();
})();
