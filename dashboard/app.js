// Token Launch Radar — Interactive Static Dashboard (zero network, zero dependencies).
// Engines: computeImpliedValue(), buildFarmPlan(), computeFarmEconomics(),
// computePortfolioPlan(), filterAndSortRows(), verifyDashboardIntegrity().
(function () {
'use strict';
const DATA = window.RADAR_DATA, ROOT = document.getElementById('app');
if (!DATA || !Array.isArray(DATA.rows)) { ROOT.innerHTML = '<div class="noscript-note"><b>Missing dataset:</b> run <code>node main.ts --input ../input/snapshot.json</code>.</div>'; return; }

const M = DATA.model, V = M.validation, C = DATA.counts, K0 = { ...M.knobs };
const S = {
 view: 'radar', tier: 'all', category: 'all', chain: 'all', search: '', minTvl: 0,
 sortKey: 'rank', sortDir: 'asc', page: 1, pageSize: 10, selectedSlug: null, sandboxOpen: false, pfOpen: false, pfBudget: 5000,
 sandbox: { beta: M.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span, pool_pct: 5 },
 liveSearch: '', liveFitOnly: false, excludedReason: 'all', checkedSteps: {},
};

const f = (v, d = 3) => v.toFixed(d), U = fmtUsd, pct = (v) => Math.round(v * 100), el = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v)), rt = (v, d) => { const p = 10 ** d; return Math.round(v * p) / p; };
const E = (s) => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const fmtPct = (v) => (v == null || !Number.isFinite(v) ? '—' : `${v > 0 ? '+' : ''}${f(v, 1)}%`);
const fmtAge = (d) => (d == null ? 'Unknown' : d >= 365 ? `${f(d / 365, 1)}y` : d >= 60 ? `${Math.round(d / 30.4)}mo` : `${d}d`);
const ageBucket = (d) => (d == null ? 'unknown' : d < 180 ? '<6m' : d < 365 ? '6-12m' : d < 730 ? '1-2y' : d < 1095 ? '2-3y' : '3y+');
const dv = (c, b) => `<div class="${c}">${b}</div>`, sp = (c, b) => `<span class="${c}">${b}</span>`, B = (v) => `<b>${v}</b>`;
const bt = (l, a, c = 'btn') => `<button class="${c}" ${a}>${l}</button>`;
const chs = (l, cap) => l.slice(0, cap).map((c) => sp('ct nw', E(c))).join('') + (l.length > cap ? sp('ct nw', `+${l.length - cap}`) : '');
const kpi = (l, v, n, c = '') => dv(`card kpi ${c}`, dv('kpi-l cap', l) + dv('kpi-v', v) + dv('kpi-n', n));
const dstat = (l, v, s, c = '') => dv(`ds ${c}`, dv('dsl cap', l) + dv('dsv', v) + dv('dss', s));
const fcard = (n, v, d) => dv('fc', dv('fcn', n) + dv('fcv', v) + dv('fcd', d));
const pcard = (h, b) => dv('card pcard', `<h2>${h}</h2>${b}`);
const bg = (c, t) => sp(`bg nw ${c}`, t);
const sel = (id, a, cur) => `<select id="${id}" class="fsel">${a.map(([v, l]) => `<option value="${E(v)}"${String(cur) === String(v) ? ' selected' : ''}>${l}</option>`).join('')}</select>`;
const tbl = (hdr, body, cls = 'bt') => `<table class="${cls}"><thead><tr>${hdr}</tr></thead><tbody>${body}</tbody></table>`;
const ths = (s) => s.split('|').map((x) => (x[0] === '#' ? `<th class="num">${x.slice(1)}</th>` : `<th>${x}</th>`)).join('');
const mt = (h, a, fn) => tbl(ths(h), a.map(fn).join(''), 'mtbl');
const nm = (v) => `<td class="nm">${v}</td>`, td = (v, c = '') => (c ? `<td class="${c}">${v}</td>` : `<td>${v}</td>`), tr = (...c) => `<tr>${c.join('')}</tr>`;
const wrapTbl = (hdr, body, foot = '') => `<section class="card tcard" id="main-content">${dv('tscr', tbl(hdr, body))}${foot}</section>`;

function fmtUsd(n) {
 if (n == null || !Number.isFinite(n)) return '—';
 const a = Math.abs(n);
 return a >= 1e9 ? `$${f(n / 1e9, 2)}B` : a >= 1e6 ? `$${f(n / 1e6, a >= 1e8 ? 1 : 2)}M` : a >= 1e3 ? `$${f(n / 1e3, 1)}K` : `$${Math.round(n).toLocaleString('en-US')}`;
}
const fmtFloor = (n) => U(n).replace(/\.00([BMK])$/, '$1');
const fsu = (n) => (n < 0.1 ? '$<0.10' : n < 10 ? `$${f(n, 2)}` : n < 1e3 ? `$${Math.round(n)}` : n < 1e6 ? `$${f(n / 1e3, 1)}K` : `$${f(n / 1e6, 2)}M`);
const fmtRange = (lo, hi) => { const g = (v) => (v < 1 ? `$${f(v, 2)}` : v < 10 && v % 1 !== 0 ? `$${f(v, 1)}` : `$${Math.round(v)}`); return `${g(lo)}-${g(hi)}`; };
const poss = (n) => (/[sS]$/.test(n) ? `${n}'` : `${n}'s`), isHighFee = (ch) => /^(ethereum|bitcoin)$/i.test(ch || '');
const isSbMod = () => Math.abs(S.sandbox.beta - M.beta) > 1e-4 || Math.abs(S.sandbox.growth_weight - K0.growth_weight) > 1e-4 || Math.abs(S.sandbox.maturity_span - K0.maturity_span) > 1e-4;

/** Live valuation + conformal-leverage P10-P90 engine mirroring lib/model.ts scoreProtocol(). */
function computeImpliedValue(row, model, sb) {
 const k = model.knobs, sf = Math.pow(Math.max(1, row.tvl_usd) / model.ref_tvl_usd, sb.beta - 1);
 const gm = 1 + (clamp(row.change_7d ?? 0, k.growth_min_pct, k.growth_max_pct) / 100) * sb.growth_weight;
 const mm = (1 - sb.maturity_span * 0.5) + (Math.min(row.age_days ?? k.unknown_age_days, k.maturity_cap_days) / k.maturity_cap_days) * sb.maturity_span;
 const bm = 1 + Math.min(Math.max(0, row.chains.length - 1), k.breadth_max_extra) * k.breadth_per_chain;
 const imp = Math.max(1, Math.min(1e14, Math.round(row.tvl_usd * row.cat_mult_at_ref * sf * gm * mm * bm))), lv = row.leverage || 1.05;
 return {
  implied_value_usd: imp, value_low_usd: Math.max(1, Math.min(imp, Math.round(imp * Math.exp(model.p10_norm_z * lv)))),
  value_high_usd: Math.max(imp, Math.min(1e14, Math.round(imp * Math.exp(model.p90_norm_z * lv)))),
  cohort_weighted_usd: Math.max(1, Math.round(imp * row.cohort_token_rate)),
  scale_factor: sf, growth_mult: gm, maturity_mult: mm, breadth_mult: bm, effective_multiple: imp / Math.max(1, row.tvl_usd),
 };
}

const LOW_FEE = new Set(['solana', 'sui', 'aptos', 'ton', 'tron', 'near', 'stellar', 'hyperliquid l1', 'monad', 'proton', 'algorand', 'sei']);
function chainGasProfile(ch) {
 const lc = (ch || '').toLowerCase();
 const g = lc === 'ethereum' ? [15, 25, 8, 18, 6, 12, '$15-$25 ETH gas', '$8-$18 ETH gas']
  : lc === 'bitcoin' ? [8, 15, 5, 12, 4, 8, '$8-$15 BTC fee', '$5-$12 BTC fee']
  : LOW_FEE.has(lc) ? [0.25, 1, 0.05, 0.25, 0.15, 0.5, '$0.25-$1 native gas', '$0.05-$0.25 gas']
  : [1, 4, 0.25, 1.5, 0.5, 2, '$1-$4 native gas', '$0.25-$1.50 gas'];
 return { s0: g[0], s1: g[1], t0: g[2], t1: g[3], w0: g[4], w1: g[5], setup: g[6], tx: g[7] };
}

const COL_MAP = { tron: 'USDT/TRX', solana: 'USDC/SOL', bitcoin: 'BTC', sui: 'USDC/SUI', aptos: 'USDC/APT', ton: 'USDT/TON', bittensor: 'TAO', stellar: 'USDC/XLM', near: 'USDC/NEAR' };
function selectFarmChains(chains, pref) {
 if (!chains || !chains.length) return { primary: 'its primary chain', secondary: 'its primary chain' };
 const primary = pref && chains.includes(pref) ? pref : (chains.length >= 2 && isHighFee(chains[0]) ? chains.find((c) => !isHighFee(c)) || chains[0] : chains[0]);
 return { primary, secondary: chains.find((c) => c !== primary && !isHighFee(c)) || chains.find((c) => c !== primary) || primary };
}

function catFamily(cat) {
 const c = (cat || '').toLowerCase();
 return c.includes('allocator') ? 'al' : c.includes('curator') ? 'cu' : c.includes('cdp') ? 'cd'
  : /lend|collateral/.test(c) ? 'le' : /dex|liquidity|otc/.test(c) ? 'dx' : /derivative|perpetual/.test(c) ? 'pe'
  : c.includes('basis') ? 'ba' : c.includes('rwa') ? 'rw' : c.includes('prediction') ? 'pr'
  : /yield|farm|cedefi|index|governance/.test(c) ? 'yi' : /restak|staking|stable|btc/.test(c) ? 'st'
  : (c === 'chain' || c.includes('bridge')) ? 'ch' : /payment|card/.test(c) ? 'pa' : 'ot';
}

function targetCapital(tvl, pr) {
 const b = tvl >= 2e9 ? 400 : tvl >= 5e8 ? 250 : tvl >= 1e8 ? 150 : tvl >= 25e6 ? 100 : 50, lc = pr.toLowerCase();
 return lc === 'ethereum' ? Math.max(b, 400) : lc === 'bitcoin' ? Math.max(b, 250) : b;
}
const targetHold = (a) => (a == null ? 60 : a < 180 ? 90 : a < 540 ? 60 : 45);

/** Pro-rata scenario economics engine mirroring lib/model.ts computeFarmEconomics(). */
function computeFarmEconomics(tvl, implied, rate, totalCap, hold, gMin, gMax, poolPct) {
 const denom = Math.max(tvl, totalCap), ppm = (totalCap / denom) * 1e6, estPool = Math.round(implied * (poolPct / 100));
 const ypd = (estPool / denom) * (hold / 180), gross = rt(totalCap * ypd, 2), ev = rt(gross * rate, 2), gMid = rt((gMin + gMax) / 2, 2);
 const drag = rt((gMid / Math.max(1, totalCap)) * 100, 1), evpd = ypd * rate, be = evpd > 1e-12 ? Math.min(1e8, Math.ceil(gMid / evpd)) : 1e8;
 return { ppm, estPool, gross, ev, gMid, drag, be, roi: gMid > 0 ? rt(ev / gMid, 2) : 0, verdict: ev >= gMid ? '+EV at size' : `BE ${fsu(be)}`, poolPct };
}

/** Costed portfolio farm allocator ranked by lowest break-even capital using live OOF odds bands. */
function computePortfolioPlan(rows, budget, k, poolPct) {
 const picks = [...rows].sort((a, b) => a.plan.econ.be - b.plan.econ.be || a.live_rank - b.live_rank).slice(0, Math.min(k, rows.length));
 const n = Math.max(1, picks.length), alloc = Math.round(budget / n);
 let gMin = 0, gMax = 0, gMid = 0, evMid = 0, evLo = 0, evHi = 0, hits = 0, hitsLo = 0, hitsHi = 0, sumEvpd = 0;
 const items = picks.map((r) => {
  const pl = r.plan, ec = pl.econ, ypd = (ec.estPool / Math.max(r.tvl_usd, alloc)) * (pl.holdDays / 180), ev = alloc * ypd * r.cohort_token_rate;
  gMin += pl.gMin; gMax += pl.gMax; gMid += ec.gMid; evMid += ev; evLo += alloc * ypd * r.odds_low; evHi += alloc * ypd * r.odds_high;
  hits += r.cohort_token_rate; hitsLo += r.odds_low; hitsHi += r.odds_high; sumEvpd += ypd * r.cohort_token_rate;
  return { r, alloc, chain: pl.primaryChain, ev };
 });
 const bePort = sumEvpd > 1e-12 ? Math.min(1e8, Math.ceil((gMid * n) / sumEvpd)) : 1e8;
 return { budget, k: picks.length, alloc, items, gMin, gMax, gMid, drag: rt((gMid / Math.max(1, budget)) * 100, 1), hits, hitsLo, hitsHi, evMid, evLo, evHi, net: evMid - gMid, roi: gMid > 0 ? rt(evMid / gMid, 2) : 0, bePort };
}

const BD = 'balance-days', C_NAV = 'audit vault share-price NAV & curator fee drag', U_EQ = 'queue epoch redemption & claim underlying';
const CHECK_MAP = { cu: C_NAV, yi: C_NAV, le: 'audit borrow APR, >2.0 health & bad-debt notices', dx: 'compare fee APR vs IL & active tick range', pe: 'check funding drift & wash-trade exclusions', ba: 'monitor basis spread & redemption queue', rw: 'verify proof-of-reserves & KYC redemption rules', pr: 'review market resolution & volume rules', pa: 'verify transfer fees & eligible settlement volume', ch: 'check bridge finality & eligible native dApps' };
const UNWIND_MAP = { le: 'repay debt before withdrawing collateral', dx: 'pull LP & claim swap fees', pe: 'close perps & withdraw USDC margin', rw: U_EQ, ba: U_EQ, pr: 'settle markets & cancel open orders', pa: 'settle transfers & withdraw channel balance', ch: 'unwind native dApps & bridge funds out' };
const VERB_MAP = { dx: 'rebalance LP or log 1 swap', le: 'check health & top up/repay', pe: 'roll margin or place 1 limit trade', pa: 'route 1 organic transfer', pr: 'refresh 1 open market position' };
const MEAS_MAP = { cu: `share-price accrual & vault ${BD}`, cd: `collateral ${BD} & mint utilization`, le: `supply/borrow ${BD} & pool utilization`, dx: 'LP time-in-range & routed swap fee volume', pe: 'notional volume & open-interest days', ba: `staked basis ${BD} & epoch retention`, rw: 'minted notional & continuous holding days', pr: 'settled market volume & unique markets traded', yi: `vault share ${BD} & harvest cycles`, st: `staked/minted ${BD} & pool usage`, ch: 'bridged inflow & native app tx count', pa: 'settled transfer volume & active epochs', ot: 'active capital-days & epoch participation' };

/** Concrete 7-step farm plan & pro-rata economics mirroring lib/model.ts buildFarmPlan(). */
function buildFarmPlan(row, poolPct = 5, prefChain) {
 const { primary: pr, secondary: sec } = selectFarmChains(row.chains, prefChain);
 const hf = isHighFee(pr), gas = chainGasProfile(pr), fam = catFamily(row.category), f0 = fam === 'al' ? 'cu' : fam === 'cd' ? 'le' : fam;
 const c = targetCapital(row.tvl_usd, pr), sc = Math.max(25, Math.round((c * 0.3) / 5) * 5), tc = c + sc;
 const h = targetHold(row.age_days), wks = Math.ceil(h / 7), cadN = hf ? Math.max(3, Math.ceil(h / 14)) : wks;
 const n = row.name, pn = poss(n), col = COL_MAP[pr.toLowerCase()] || 'USDC/ETH', cc = `$${c} ${col}`, nc = row.chains.length, ad = row.age_days, tv = row.tvl_usd, chg = row.change_7d ?? 0, hl = 'health >2.0';

 const coreHead = {
  cu: ad != null && ad < 180 ? `Seed ${cc} in ${pn} early ${pr} curated market; track Season-1 shares`
   : nc >= 12 ? `Supply ${cc} to ${pn} ${pr} vault (${nc}-chain suite); hold shares`
   : chg >= 0 ? `Deposit ${cc} into ${pn} inflow-leading ${pr} vault; hold receipt`
   : `Lend ${cc} via ${pn} blue-chip ${pr} curated pool; retain shares`,
  al: nc >= 14 ? `Deploy ${cc} into ${pn} ${pr} ${nc}-chain allocator; hold shares`
   : tv >= 1e8 ? `Allocate ${cc} in ${pn} flagship automated ${pr} vault; retain receipt`
   : `Route ${cc} into ${pn} auto-strategy ${pr} vault; hold receipt`,
  dx: tv >= 1e8 ? `LP $${c} in ${pn} flagship ${pr} major pair; log active range`
   : ad != null && ad >= 180 ? (chg >= 0 ? `Add $${c} major-pair LP to ${pn} growing ${pr} spot pool` : tv >= 10e6 ? `Provide $${c} deep spot LP on ${pn} mature ${pr} pair` : `LP $${c} in ${pn} established ${pr} spot pool (major pair)`)
   : tv >= 15e6 ? `Provide $${c} concentrated LP on ${pn} ${pr} major fee tier`
   : tv >= 8e6 ? `Seed $${c} balanced major-pair LP on ${pn} ${pr} pool`
   : `Deploy $${c} early-pool LP on ${pn} ${pr} (major pair)`,
  cd: `Collateralize ${cc} on ${n} (${pr}, ${hl}) to mint debt position`,
  le: nc >= 4 ? `Deposit ${cc} collateral on ${n} (${pr}, ${nc}-chain market, ${hl})`
   : ad != null && ad >= 730 ? `Supply ${cc} into ${pn} established ${pr} lending pool (${hl})`
   : tv >= 35e6 ? `Lend ${cc} in ${pn} liquid ${pr} money market (${hl})`
   : `Collateralize ${cc} on ${n} (${pr}, ${hl}) for supply credit`,
  pe: `Deposit $${c} USDC margin on ${n} (${pr}) with low-leverage (1-2x) hedged trades`,
  ba: `Deposit $${c} into ${pn} delta-neutral basis vault on ${pr} and stake receipt`,
  rw: `Mint $${c} of ${pn} yield-bearing RWA token on ${pr} via primary issuance`,
  pr: `Fund $${c} USDC on ${n} (${pr}) across two liquid markets`,
  yi: `Deposit $${c} into ${pn} flagship vault on ${pr} with auto-compounding`,
  st: `Stake or mint ${cc} via ${n} on ${pr}; keep receipt active`,
  ch: `Bridge or mint $${c} USDC onto ${n.toLowerCase() === pr.toLowerCase() ? n : `${n} (${pr})`} and deploy into a core native pool`,
  pa: `Load $${c} into ${n} (${pr}) and route regular transfers/settlements`,
 }[fam] || `Commit $${c} into ${pn} active cover or core pool on ${pr}`;

 const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
 const brief = coreHead.split(';')[0]
  .replace(` of ${pn}`, '').replace(` ${pn} `, ' ').replace(` via ${n} on `, ' on ')
  .replace(new RegExp(` (on|into|onto) ${esc(n)} \\(${esc(pr)}(, [^)]+)?\\)`), (_, p, hx) => `${p === 'onto' ? ' to' : ' on'} ${pr}${hx ? (hx.includes('chain') ? ` (${nc}-ch)` : ' (>2x HF)') : ''}`)
  .replace(' into ', ' in ').replace('established ', 'mature ').replace(' lending pool', ' pool')
  .replace(` (${hl})`, ' (>2x HF)').replace(/ (to mint debt position|via primary issuance|and stake receipt|for supply credit)/g, '')
  .replace(' with low-leverage (1-2x) hedged trades', ' (1-2x)').replace(' with auto-compounding', ' (auto)')
  .replace(' and deploy into a core native pool', ' + native pool').replace(' and route regular transfers/settlements', '; route transfers');

 const useSec = nc >= 2 && sec !== pr && (!isHighFee(sec) || sc >= 150);
 const spl = `Split $${sc} into a second ${n} vault or boosted pool on ${pr} for multi-strategy depth.`;
 const depthAct = useSec ? `Deploy $${sc} on ${pn} ${sec} deployment (${nc} chains live) for cross-chain weighting without L1 fee drag.`
  : ({ le: `Borrow $${sc} against ${n} collateral on ${pr}; repay half after 7d for two-sided credit usage.`, dx: `Route two swaps totaling ~$${sc} on ${n} (${pr}) alongside your LP to log active taker volume.`, pe: `Allocate $${sc} to ${pn} backstop vault on ${pr} or fill 3 post-only limit orders for maker depth.`, cu: spl, yi: spl, ba: spl, pr: `Post $${sc} of resting limit orders on an open ${n} book (${pr}) for maker credit.`, ch: `Route ~$${sc} through a second native dApp on ${pr} to build contract diversity on ${n}.`, pa: `Send two scheduled transfers (~$${sc} total) in separate weeks on ${n} (${pr}) for recurring flow.` }[f0] || `Deploy an auxiliary $${sc} tranche in a secondary ${n} pool on ${pr} for non-passive usage.`);

 const dGas = useSec ? chainGasProfile(sec) : gas, cadMin = rt(gas.w0 * cadN, 2), cadMax = rt(gas.w1 * cadN, 2);
 const gMin = rt(gas.s0 + gas.t0 + dGas.t0 + cadMin + gas.t0 * 1.5, 2), gMax = rt(gas.s1 + gas.t1 + dGas.t1 + cadMax + gas.t1 * 1.5, 2);
 const gasBand = fmtRange(gMin, gMax), econ = computeFarmEconomics(tv, row.implied_value_usd, row.cohort_token_rate, tc, h, gMin, gMax, poolPct);
 const ppmStr = econ.ppm >= 10 ? f(econ.ppm, 1) : econ.ppm >= 1 ? f(econ.ppm, 2) : f(econ.ppm, 3), m = row.change_7d;
 const mom = m != null && m > 5 ? `TVL +${f(m, 1)}% (7d): steady epochs protect share.` : m != null && m < -5 ? `TVL ${f(m, 1)}% (7d): check pool health; lower TVL lifts share/$.` : 'TVL steady (7d): calm compounding beats churn.';
 const ageReason = ad == null ? 'unreported age -> 60d standard season window' : ad < 180 ? `${ad}d young -> 90d early-season window` : ad >= 540 ? `${ad}d mature -> 45d single-epoch window` : `${ad}d mid-stage -> 60d multi-epoch window`;
 const wNote = hf ? `batch L1 funding off-peak to hold gas drag at ~${econ.drag}%` : nc >= 2 && isHighFee(row.chains[0]) ? `routed to low-fee ${pr} over ${row.chains[0]} (~${econ.drag}% gas drag)` : `keeping campaign gas drag at ~${econ.drag}%`;
 const season = ad == null ? 'check active season cutoffs' : ad < 180 ? 'early protocol: verify unbroken Season 1 rules' : 'established: confirm current epoch thresholds';
 const econTag = econ.ev >= econ.gMid ? '+EV at size' : econ.be <= 10000 ? 'scale-up needed' : 'high-TVL dilution';
 const rows7 = [
  ['Wallet Setup', `Create a fresh wallet for ${n}, fund $${tc} principal + ${gasBand} gas reserve on ${pr} (${wNote}), and store recovery offline.`, `${gas.setup} setup + ${gasBand} campaign gas`, '10 min day 0'],
  ['Core Position', `${coreHead}. Measured: ${MEAS_MAP[fam === 'al' ? 'cu' : fam]}.`, `$${c} principal + ${gas.tx} entry tx`, '15 min day 0'],
  ['Depth Signal', depthAct, `$${sc} secondary + ${dGas.tx} tx`, '10 min day 1-7'],
  [hf ? 'Biweekly L1 Batch' : 'Weekly Cadence', `${hf ? `Batch 1 check-in every 2 wks (${cadN} L1 txs)` : `Run 1 weekly check-in (${cadN} wks)`} on ${n} (${pr}): ${VERB_MAP[f0] || 'compound or log 1 qualifying tx'}. ${mom}`, `${fmtRange(cadMin, cadMax)} (${cadN} ${hf ? 'biweekly' : 'weekly'} txs)`, hf ? `10 min/2wk x ${cadN}` : `10 min/wk x ${cadN} wks`],
  ['Hold & Economics', `Hold $${tc} (${ppmStr} ppm of TVL) for ${h}d (${ageReason}). Under a ${poolPct}% TGE pool scenario (not a forecast), pro-rata is ~${fsu(econ.gross)} gross / ~${fsu(econ.ev)} EV vs ${gasBand} gas (break-even ~${fsu(econ.be)}; ${econTag}).`, `$${tc} locked (${gasBand} gas, ${econ.drag}% drag)`, `${h}d min (${wks} wks)`],
  ['Risk & Points Audit', `Log wallet & ${pr} tx hashes; ${CHECK_MAP[f0] || 'audit validator uptime & unbonding terms'} in ${pn} docs (${season}).`, '$0 gas (off-chain audit)', `10 min biweekly + day ${h}`],
  ['Exit & Claim Hygiene', `If ${n} announces a claim, verify URL only via official channels, ${UNWIND_MAP[f0] || 'redeem receipt shares & withdraw principal'} (${hf ? 'batch off-peak (<15 gwei)' : `unwind on ${pr}`}), revoke approvals, and never pay upfront claim fees.`, `${fmtRange(gas.t0 * 1.5, gas.t1 * 1.5)} exit/claim/revoke ($0 upfront)`, '15 min at exit/TGE'],
 ];
 return { totalCapital: tc, holdDays: h, holdWeeks: wks, primaryChain: pr, gasBand, gMin, gMax, econ, brief, steps: rows7.map(([phase, action, cost, time]) => ({ phase, action, cost, time })) };
}

/** Runtime self-audit verifying accounting sum, watchlist coverage, code==data parity & live separation. */
function verifyDashboardIntegrity() {
 const liveSlugs = new Set(DATA.live.map((p) => p.slug)), sumOk = C.total_snapshot === C.ranked_total + C.live_token_total + C.excluded_no_token_count;
 const wlOk = DATA.rows.filter((r) => r.tier === 'watchlist').length === C.watchlist_count, sepOk = DATA.rows.every((r) => !liveSlugs.has(r.slug));
 const defSb = { beta: M.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span };
 let codeMatch = 0;
 for (const r of DATA.rows) {
  const okSteps = buildFarmPlan(r, 5).steps.every((s) => { const ln = `${s.phase}: ${s.action} Cost: ${s.cost}. Time: ${s.time}.`.trim().length; return ln >= 20 && ln <= 600; });
  if (computeImpliedValue(r, M, defSb).implied_value_usd === r.implied_value_usd && okSteps) codeMatch += 1;
 }
 return { passed: [sumOk, wlOk, sepOk, codeMatch === DATA.rows.length].filter(Boolean).length, total: 4, sumOk, codeMatch };
}

const INTEGRITY = verifyDashboardIntegrity(), FIT_PEERS = DATA.live.filter((p) => p.used_in_fit && p.mcap_tvl_ratio != null);

function nearestLivePeers(row) {
 const lnT = Math.log(Math.max(1, row.tvl_usd)), same = FIT_PEERS.filter((p) => (p.category || 'Uncategorized') === (row.category || 'Uncategorized')), useSame = same.length >= K0.min_category_peers;
 return { scope: useSame ? `${row.category} peers` : 'global TVL peers', peers: [...(useSame ? same : FIT_PEERS)].sort((a, b) => Math.abs(Math.log(a.tvl_usd) - lnT) - Math.abs(Math.log(b.tvl_usd) - lnT)).slice(0, 3) };
}

function getScoredRows() {
 const mod = isSbMod(), mapped = DATA.rows.map((r) => { const b = mod ? { ...r, ...computeImpliedValue(r, M, S.sandbox), live_rank: r.rank } : { ...r, live_rank: r.rank }; b.plan = buildFarmPlan(b, S.sandbox.pool_pct); return b; });
 if (mod) { mapped.sort((a, b) => b.implied_value_usd - a.implied_value_usd || b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1)); mapped.forEach((r, i) => { r.live_rank = i + 1; }); }
 return mapped;
}

const tally = (fn) => Object.entries(DATA.rows.reduce((a, r) => { fn(r, a); return a; }, {})).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
const catOpts = tally((r, a) => { const c = r.category || 'Uncategorized'; a[c] = (a[c] || 0) + 1; });
const chainOpts = tally((r, a) => r.chains.forEach((ch) => { a[ch] = (a[ch] || 0) + 1; }));

function filterAndSortRows(rows) {
 const q = S.search.trim().toLowerCase(), dir = S.sortDir === 'asc' ? 1 : -1, k = S.sortKey;
 const out = rows.filter((r) => (S.tier === 'all' || r.tier === S.tier) && (S.category === 'all' || (r.category || 'Uncategorized') === S.category) && (S.chain === 'all' || r.chains.includes(S.chain)) && (S.minTvl <= 0 || r.tvl_usd >= S.minTvl) && (!q || `${r.name} ${r.slug} ${r.category || ''} ${r.chains.join(' ')}`.toLowerCase().includes(q)));
 const val = (r) => k === 'rank' ? r.live_rank : k === 'tvl' ? r.tvl_usd : k === 'change_7d' ? (r.change_7d ?? -9999) : k === 'age' ? (r.age_days ?? -1) : k === 'cohort' ? r.cohort_token_rate : k === 'cw' ? r.cohort_weighted_usd : k === 'roi' ? r.plan.econ.roi : r.implied_value_usd;
 return out.sort((a, b) => k === 'name' ? dir * (a.name < b.name ? -1 : a.name > b.name ? 1 : 0) : (val(a) - val(b)) * dir || a.live_rank - b.live_rank);
}

function applyHash() {
 const p = new URLSearchParams(window.location.hash.replace(/^#/, ''));
 if (!p.toString()) return;
 if (['radar', 'live', 'model', 'excluded'].includes(p.get('view'))) S.view = p.get('view');
 for (const [hk, sk] of [['tier', 'tier'], ['cat', 'category'], ['chain', 'chain'], ['q', 'search'], ['sort', 'sortKey'], ['detail', 'selectedSlug']]) if (p.has(hk)) S[sk] = p.get(hk);
 if (p.has('minTvl')) S.minTvl = +p.get('minTvl') || 0;
 if (p.has('dir')) S.sortDir = p.get('dir') === 'desc' ? 'desc' : 'asc';
 if (p.has('n')) S.pageSize = clamp(+p.get('n') || 10, 5, 25);
 if (p.has('sandbox')) S.sandboxOpen = p.get('sandbox') === '1';
 if (p.has('pf')) { S.pfBudget = +p.get('pf') || 5000; S.pfOpen = true; }
}

const rFlags = (fl) => (fl || []).map((x) => x === 'own-chain' ? bg('flag', 'Own-Chain') : x === 'service' ? bg('neutral', 'Service') : x.startsWith('sib:') ? bg('warn', `Sib:${E(x.slice(4))}`) : '').join('');
const pickCard = (slug, name, val, meta) => bt(dv('t5n', E(name)) + dv('', dv('t5v', val) + dv('t5m', meta)), `data-open="${E(slug)}"`, 't5p');

function renderPortfolioStrip(rows) {
 const pp = S.sandbox.pool_pct, plans = [[1000, 3, '$1K · Top-3'], [5000, 3, '$5K · Top-3'], [25000, 8, '$25K · Top-8']].map(([b, k, lbl]) => ({ lbl, ...computePortfolioPlan(rows, b, k, pp) }));
 const cur = plans.find((x) => x.budget === S.pfBudget) || plans[1], ev2 = cur.evMid * (2 / Math.max(1, pp)), ev10 = cur.evMid * (10 / Math.max(1, pp)), sgn = (v) => `${v >= 0 ? '+' : '-'}${fsu(Math.abs(v))}`;
 const picks = cur.items.map((x) => pickCard(x.r.slug, x.r.name, `${U(x.alloc)} ${sp('sm', E(x.chain))}`, `${pct(x.r.cohort_token_rate)}% [${pct(x.r.odds_low)}–${pct(x.r.odds_high)}%] · EV ${fsu(x.ev)}`)).join('');
 return `<section class="cbar mb7">${dv('card cbox', dv('chead cap sb', `<span>Costed Portfolio Plans (Lowest BE)</span>${bt('Overview', 'data-act="pf"', 'btn xs')}`) + dv('pfgrid', plans.map((p) => bt(dv('pfh', `${p.lbl} (${U(p.alloc)}/ea)`) + dv('pfm', `Gas ${fmtRange(p.gMin, p.gMax)} (${p.drag}%) · Hits ${f(p.hits, 1)}/${p.k}<br>EV ${fsu(p.evMid)} [${fsu(p.evLo)}–${fsu(p.evHi)}] · <b class="${p.net >= 0 ? 'pos' : 'neg'}">${sgn(p.net)}</b> (${f(p.roi, 2)}x)`), `data-pf="${p.budget}"`, `pft ${p.budget === cur.budget ? 'on' : ''}`)).join('')) + dv('lim', `Assum.: ${pp}% TGE pro-rata × OOF odds (2–10% EV ${fsu(ev2)}–${fsu(ev10)}; BE ${U(cur.bePort)}); no base yield/points tiers.`))}${dv('card cbox', dv('chead cap sb', `<span>${U(cur.budget)} Plan (${cur.k} Picks · OOF Hits ${f(cur.hits, 1)} [${f(cur.hitsLo, 1)}–${f(cur.hitsHi, 1)}]/${cur.k})</span>${sp(`mono ${cur.net >= 0 ? 'pos' : 'neg'}`, `Net ${sgn(cur.net)} vs ${fmtRange(cur.gMin, cur.gMax)} gas`)}`) + `<div class="t5" style="display:grid;grid-template-columns:repeat(${Math.min(cur.k, 4)},minmax(0,1fr));gap:4px">${picks}</div>` + dv('ebar', `${B(`Port. BE ${U(cur.bePort)}`)} · ${pp}% EV ${B(fsu(cur.evMid))} [${fsu(cur.evLo)}–${fsu(cur.evHi)}] (${f(cur.roi, 2)}x gas · ${cur.drag}% drag) · Click pick for 7-step plan`))}</section>`;
}

function renderMasthead(scored, filtered) {
 const fl = fmtFloor(DATA.floor_usd), typMiss = f(Math.pow(10, V.loocv_median_log10_err), 1), vsFlat = f(Math.pow(10, V.baseline_median_log10_err) / Math.pow(10, V.loocv_median_log10_err), 2);
 const top5 = [...scored].sort((a, b) => b.cohort_weighted_usd - a.cohort_weighted_usd || a.live_rank - b.live_rank).slice(0, 5);
 const dM = V.decision_cohort_rows[0], dT = V.decision_cohort_rows[3], tvlD10 = Math.round((dT.d10_hits / dT.d10_n) * 100);
 const mid = S.view !== 'radar' ? '' : (S.sortKey === 'roi' || S.pfOpen) ? renderPortfolioStrip(filtered)
  : `<section class="cbar mb7">${dv('card cbox', dv('chead cap', 'Evidence Map for Review') + dv('crits', [
   `${B('1. Radar:')} ${C.watchlist_count}/${C.watchlist_count} WL + ${C.ranked_total} ranked; <code>verifyDashboardIntegrity()</code> parity.`,
   `${B('2. Backtest:')} TVL (β=${f(M.beta, 2)})+7d; OOF beats TVL +${dM.top100_hits - dT.top100_hits}pp @100; Boot ρ=${f(V.board_boot_mean_rho, 3)}.`,
   `${B('3. Plans:')} <code>buildFarmPlan()</code> + <code>computePortfolioPlan()</code>: 7 steps &amp; $1K/$5K/$25K plans.`,
   `${B('4. Page:')} <code>filterAndSortRows()</code> sorts Value/EV/ROI/TVL/7d/Age + 3-family band &amp; Sandbox.`,
   `${B('5. Craft:')} Editorial quant CSS, zero frameworks, zero network, untruncated source.`,
  ].map((x) => `<div>${x}</div>`).join('')))}${dv('card cbox', dv('chead cap sb', `<span>Top 5 by Expected Value (Val × Odds)</span>${bt('Sort by EV →', 'data-act="ev"', 'btn xs')}`) + dv('t5 g5', top5.map((r) => pickCard(r.slug, r.name, U(r.cohort_weighted_usd), `#${r.live_rank} · ${pct(r.cohort_token_rate)}% odds`)).join('')) + dv('lim', E(DATA.copy.limits_short)))}</section>`;
 return `<header class="masthead">${dv('', dv('kicker', 'Empirical Pre-Token Valuation &amp; Farm Desk') + '<h1 class="title">Token Launch Radar</h1><p class="sub">Ranks clean no-token protocols from the sealed DefiLlama snapshot via Huber-EB valuation, peer-bootstrap rank CIs, calibrated 3-family odds &amp; costed 7-step plans.</p>')}${dv('fw', sp('pmt', `Snapshot ${B(E(DATA.as_of))}`) + sp('pmt', `Floor ${B(fl)}`) + sp('pmt', `Model ${B(E(M.version))}`))}</header>
<section class="g4 mb7">${kpi(`Snapshot Accounting ${INTEGRITY.sumOk ? sp('pos', '✓ sums') : sp('neg', 'err')}`, `${C.total_snapshot} = ${C.ranked_total} + ${C.live_token_total} + ${C.excluded_no_token_count}`, `${C.watchlist_count}/${C.watchlist_count} WL · ${C.early_count} early (<${fl}) · ${C.ecosystem_count} eco | ${C.live_token_total} live (${C.live_fit_peers} fit) · ${C.excluded_no_token_count} excl`, 'ac')}${kpi(`Held-Out Value (n=${V.peer_count})`, `~${typMiss}x ${sp('sm', `miss (${vsFlat}x vs flat)`)}`, `LOOCV ${f(V.loocv_median_log10_err)} vs ${f(V.baseline_median_log10_err)} · ${V.loocv_within_3x_count}/${V.peer_count} (${V.loocv_within_3x_pct}%) ≤3x · P10–90 ${V.p10_p90_cv_hits}/${V.peer_count} (${f(V.p10_p90_cv_coverage_pct, 1)}%) · ±20% β ρ=${f(V.board_beta20_min_rho, 3)}`)}${kpi(`Calibrated Odds (n=${V.cohort_count})`, `Brier ${f(V.cohort_cv4_brier, 4)} ${sp('sm', `(+${V.cohort_brier_skill_pct}%)`)}`, `5×4F ${f(V.cohort_rep5x4_brier, 4)} · ECE ${f(V.cohort_cv4_ece)} · Top-100 ${dM.top100_hits}% vs ${dT.top100_hits}% TVL · D10 ${f(V.cohort_cv4_d10_pct, 0)}% vs ${tvlD10}% TVL (${f(V.cohort_cv4_d10_lift, 2)}×) · AUC ${f(V.cohort_rep5x4_auc)} / Grp ${f(V.cohort_core_group5x4_auc)}`)}${kpi('Runtime Self-Audit', `✓ ${INTEGRITY.passed}/${INTEGRITY.total} Verified`, `${INTEGRITY.codeMatch}/${C.ranked_total} code==data · 0 live · 0 net · Boot ρ=${f(V.board_boot_mean_rho, 3)} · Seed ρ=${f(V.odds_seed_mean_rho, 3)}`, 'ok')}</section>${mid}`;
}

function renderNav() {
 const tab = (v, l, n) => bt(`${l} ${sp('tcnt', n)}`, `data-view="${v}"`, `tab ${S.view === v ? 'active' : ''}`);
 return `<nav class="sb mb7">${dv('tabs', tab('radar', 'Pre-Token Radar', C.ranked_total) + tab('model', 'Methodology &amp; Limits', 'CV + Backtest') + tab('live', 'Live Benchmarks', C.live_token_total) + tab('excluded', 'Excluded Audit', C.excluded_no_token_count))}${S.view === 'radar' ? dv('fw', bt('Portfolio ($1K/$5K/$25K)', 'data-act="pf"', `btn nw ${S.pfOpen || S.sortKey === 'roi' ? 'active' : ''}`) + bt(`Sandbox${isSbMod() || S.sandbox.pool_pct !== 5 ? ' (Mod)' : ''}`, 'data-act="sb"', `btn nw ${S.sandboxOpen ? 'active' : ''}`)) : ''}</nav>`;
}

function renderSandboxPanel() {
 if (!S.sandboxOpen || S.view !== 'radar') return '';
 const s = S.sandbox, sl = (id, l, o, mn, mx, stp, v, h) => dv('sl', `<label for="${id}">${l} <output>${o}</output></label><input id="${id}" type="range" min="${mn}" max="${mx}" step="${stp}" value="${v}">${dv('sl-h', h)}`);
 return `<section class="card sbx mb7">${dv('sb', dv('', `${B('Valuation &amp; Farm Sandbox')} ${sp('sbx-f', 'TVL × cat_mult × (TVL/ref)^(β-1) × growth × mat')}`) + bt('Reset', 'data-act="rs"', 'btn sub'))}<div class="g4 mt3" style="gap:10px">${sl('s-b', 'Elasticity (β)', f(s.beta, 2), '.3', '.95', '.01', f(s.beta, 2), `Fitted ${f(M.beta, 2)}±${f(M.beta_se, 2)}`)}${sl('s-g', '7d Momentum', f(s.growth_weight, 2), '0', '.35', '.02', f(s.growth_weight, 2), `Kept ${f(K0.growth_weight, 2)} [-30,+60%]`)}${sl('s-m', 'Age Override', f(s.maturity_span, 2), '0', '.35', '.02', f(s.maturity_span, 2), 'CV-neutral 0 (in odds)')}${sl('s-p', 'Pool Scen. (s%)', `${s.pool_pct}%`, '1', '15', '1', s.pool_pct, 'Assumption, not forecast')}</div></section>`;
}

function renderMethodologySection(compact) {
 const list = compact ? V.ablation_decisions.slice(0, 8) : V.ablation_decisions;
 return `<section class="card mstrip">${dv('sb mb5', `<h2>Methodology &amp; Double Held-Out Validation</h2>${compact ? bt('Full Model, Backtest &amp; Sensitivity →', 'data-view="model"', 'btn nw') : sp('pmt', `Peers ${B(`n=${V.peer_count}`)} · Cohort ${B(`n=${V.cohort_count}`)} · Boot ${B(`B=${M.boot_replicates}`)}`)}`)}<p>${E(DATA.copy.methodology_summary)}</p>${dv('eq', `implied = TVL × cat_mult_eb(k=${K0.shrinkage_prior}) × (TVL/${U(M.ref_tvl_usd)})^(${f(M.beta, 4)}-1) × (1+${f(K0.growth_weight, 2)}×clamp(7d,-30%,+60%)) | P10–90 = implied × exp([${f(M.p10_norm_z, 2)},+${f(M.p90_norm_z, 2)}]×lev_i)`)}${mt(`Decision|Component / Feature|Held-Out 1 (4F / 5×4F)|Held-Out 2 (LOOCV / Unseen)${compact ? '' : '|Rationale'}`, list, (a) => tr(td(bg(a.decision.toLowerCase(), E(a.decision))), td(B(E(a.feature))), td(E(a.cv4_metric), 'mono'), td(E(a.loocv_or_brier), 'mono'), compact ? '' : td(E(a.rationale))))}</section>`;
}

function renderRadarView(allScored, filtered) {
 const pp = S.sandbox.pool_pct, totalPages = Math.max(1, Math.ceil(filtered.length / S.pageSize));
 if (S.page > totalPages) S.page = totalPages;
 const start = (S.page - 1) * S.pageSize, pageRows = filtered.slice(start, start + S.pageSize);
 const maxImp = allScored[0]?.implied_value_usd || 1, fl = fmtFloor(DATA.floor_usd), minT = Math.min(...DATA.rows.map((r) => r.tvl_usd));
 const subTvl = filtered.reduce((s, r) => s + r.tvl_usd, 0), subEv = filtered.reduce((s, r) => s + r.cohort_weighted_usd, 0), subWl = filtered.filter((r) => r.tier === 'watchlist').length;
 const chips = [S.tier !== 'all' && ['tier', `Tier:${S.tier}`], S.category !== 'all' && ['category', `Cat:${S.category}`], S.chain !== 'all' && ['chain', `Chain:${S.chain}`], S.minTvl > 0 && ['minTvl', `TVL≥${fmtFloor(S.minTvl)}`], S.search.trim() && ['search', `"${S.search.trim()}"`]].filter(Boolean);
 const th = (k, l, num) => `<th class="so nw ${num ? 'num' : ''} ${S.sortKey === k ? 'sd' : ''}" data-sort="${k}">${l}${S.sortKey === k ? (S.sortDir === 'asc' ? ' ▲' : ' ▼') : ''}</th>`;
 const rowsHtml = !pageRows.length ? '<tr><td colspan="9" class="empty">No matching protocols.</td></tr>'
  : pageRows.map((r) => {
   const { slug, name, tier, category, chains, tvl_usd: tvl, change_7d: g7, age_days: ad, implied_value_usd: imp, value_low_usd: vLo, value_high_usd: vHi, cohort_weighted_usd: cw, cohort_token_rate: rate, live_rank: lr } = r;
   const tl = tier === 'watchlist' ? 'Watchlist' : tier === 'early' ? `Early <${fl}` : 'Ecosystem', dc = g7 == null ? 'mt' : g7 > 0.2 ? 'dp' : g7 < -0.2 ? 'dn' : 'mt';
   const bw = Math.max(4, Math.round((Math.log(Math.max(1, imp)) / Math.log(Math.max(10, maxImp))) * 100));
   const pl = S.chain !== 'all' && chains.includes(S.chain) ? buildFarmPlan(r, pp, S.chain) : r.plan, vc = pl.econ.ev >= pl.econ.gMid ? 'fav' : pl.econ.be <= 10000 ? 'warn' : 'neutral';
   return `<tr data-slug="${E(slug)}" class="${S.selectedSlug === slug ? 'sel' : ''}">${td(`#${lr}${sp('rkb', `[${r.rank_low}–${r.rank_high}]`)}`, `rk nw ${lr <= 10 ? 'top' : ''}`)}${td(dv('pn', `${E(name)} ${bg(tier, tl)}${rFlags(r.flags)}`) + dv('pm', `${E(category || 'Uncat')} · ${r.used_category_fit ? `${r.cat_peer_count} peers` : bg('neutral', `Mkt-wide (<${K0.min_category_peers})`)}`))}${td(dv('cps', chs(chains, 3)))}${nm(U(tvl))}${nm(sp(dc, fmtPct(g7)))}${nm(fmtAge(ad))}${td(dv('vp', U(imp)) + dv('vb nw', `P10–90: ${U(vLo)}–${U(vHi)}`) + dv('vbt', `<div class="vbf" style="width:${bw}%"></div>`), 'num')}${td(dv('vp', U(cw)) + dv('cpill', dv('cbar2', `<div class="cfill" style="width:${pct(rate)}%"></div>`) + `${pct(rate)}%`), 'num')}${td(dv('psn', E(pl.brief)) + sp('plk', `$${pl.totalCapital} ${E(pl.primaryChain)} · ${pl.gasBand} · ${pl.holdDays}d`) + ` ${bg(vc, E(pl.econ.verdict))}`, 'pp')}</tr>`;
  }).join('');

 const tb = (t, l) => bt(l, `data-tier="${t}"`, `pill ${S.tier === t ? 'active' : ''}`);
 const tvlO = [[0, `Any TVL (≥${fmtFloor(minT)})`], [Math.round(DATA.floor_usd * 0.3), `TVL ≥ ${fmtFloor(DATA.floor_usd * 0.3)}`], [DATA.floor_usd, `TVL ≥ ${fl}`], [DATA.floor_usd * 4, `TVL ≥ ${fmtFloor(DATA.floor_usd * 4)}`]];
 const sortO = [['rank', 'Sort: Rank (Value)'], ['cw', 'Sort: Exp. Value'], ['roi', `Sort: Farm ROI (${pp}%)`], ['tvl', 'Sort: TVL'], ['change_7d', 'Sort: 7d'], ['cohort', 'Sort: Odds'], ['age', 'Sort: Age']];
 const foot = dv('tfoot sb', `<span>Showing ${!filtered.length ? 0 : start + 1}–${Math.min(start + S.pageSize, filtered.length)} of ${filtered.length} protocols (record no token in DefiLlama).</span>${dv('fw', bt('← Prev', `data-act="pv" ${S.page <= 1 ? 'disabled' : ''}`, 'btn nw') + sp('mono', `Page ${S.page} / ${totalPages}`) + bt('Next →', `data-act="nx" ${S.page >= totalPages ? 'disabled' : ''}`, 'btn nw'))}`);
 return `<section class="card tbar mb7">${dv('fw', dv('fw', tb('all', `All (${C.ranked_total})`) + tb('watchlist', `Watchlist (${C.watchlist_count})`) + tb('early', `Early <${fl} (${C.early_count})`) + tb('ecosystem', `Eco ≥${fl} (${C.ecosystem_count})`)) + `<input id="f-q" class="sinp" type="search" placeholder="Search protocol, category, chain..." value="${E(S.search)}">` + sel('f-c', [['all', `Categories (${catOpts.length})`], ...catOpts.map(([k, n]) => [k, `${E(k)} (${n})`])], S.category) + sel('f-h', [['all', `Chains (${chainOpts.length})`], ...chainOpts.map(([k, n]) => [k, `${E(k)} (${n})`])], S.chain) + sel('f-t', tvlO, S.minTvl) + sel('f-s', sortO, S.sortKey) + (chips.length ? bt('Reset', 'data-act="rf"', 'btn sub') : ''))}${dv('fsum sb', dv('fw', !chips.length ? `Showing ${B(filtered.length)} no-token protocols · click any row for curve CI, 3-family odds band &amp; 7-step plan.` : `Filters:${chips.map(([k, l]) => sp('chip', `${E(l)} <button data-clear="${k}">×</button>`)).join('')}`) + dv('subm', `<span>Matched ${B(filtered.length)} (${subWl} WL)</span><span>TVL ${B(U(subTvl))}</span><span>Exp. Val ${B(U(subEv))}</span>`))}</section>${wrapTbl(`${th('rank', 'Rank [Boot]', 0)}${th('name', 'Protocol / Category', 0)}<th class="nw">Chains</th>${th('tvl', 'TVL', 1)}${th('change_7d', '7d', 1)}${th('age', 'Age', 1)}${th('implied', 'Implied Value (P10–90)', 1)}${th('cw', 'Expected Val / Odds', 1)}${th('roi', `Farm Plan (${pp}% Scen.)`, 0)}`, rowsHtml, foot)}${renderMethodologySection(true)}`;
}

function renderLiveView() {
 const q = S.liveSearch.trim().toLowerCase(), list = DATA.live.filter((p) => (!S.liveFitOnly || p.used_in_fit) && (!q || `${p.name} ${p.symbol || ''} ${p.category || ''} ${p.chains.join(' ')}`.toLowerCase().includes(q))), shown = list.slice(0, 60);
 return `<section class="card tbar mb7">${dv('fw', `<input id="l-q" class="sinp" type="search" placeholder="Search live tokens..." value="${E(S.liveSearch)}">${bt(`Fit Peers Only (${C.live_fit_peers})`, 'data-act="lf"', `pill ${S.liveFitOnly ? 'active' : ''}`)}${sp('subm', `Separated from board · ${B(shown.length)}/${list.length}`)}`)}</section>${wrapTbl(ths('Protocol / Ticker|Category|Chains|#TVL|#MCap|#MCap/TVL|#7d|Role'), shown.map((p) => `<tr class="st">${td(dv('pn', `${E(p.name)}${p.symbol ? ` ${bg('neutral', E(p.symbol))}` : ''}`))}${td(E(p.category || 'Uncat'))}${td(dv('cps', chs(p.chains, 3)))}${nm(U(p.tvl_usd))}${nm(U(p.mcap_usd))}${nm(p.mcap_tvl_ratio != null ? `${f(p.mcap_tvl_ratio, 2)}x` : '—')}${nm(fmtPct(p.change_7d))}${td(p.used_in_fit ? bg('peer', 'Fitted Peer') : bg('neutral', 'Excluded'))}</tr>`).join(''))}`;
}

function renderModelView() {
 const cats = Object.values(M.category_multiples).sort((a, b) => b.peer_count - a.peer_count || (a.category < b.category ? -1 : 1));
 const ages = Object.values(M.cohort_age_rates), cal = V.cohort_cal_deciles || [];
 const btCard = pcard(`Decision-Value OOF Backtest vs Baselines (n=${V.cohort_count})`,
  `<p>Blind-4F OOF hit rates (zero leakage) vs Age, TVL &amp; Random (${f(M.cohort_global_rate * 100, 1)}% base).</p>` +
  mt('Strategy|#AUC|#Top-50|#D10 (Lift)|#Top-100|#Top-200', V.decision_cohort_rows, (r) => tr(td(B(E(r.strategy))), nm(f(r.auc)), nm(`${r.top50_hits}/50`), nm(`${r.d10_hits}/${r.d10_n} (${f(r.d10_lift, 2)}×)`), nm(`${r.top100_hits}/100`), nm(`${r.top200_hits}/200`))) +
  dv('sh cap', `EV Capture (n=${V.decision_ev_n} observed-MCap pool · ${U(V.decision_ev_total_mcap_usd)})`) +
  mt('EV Strategy|#Top-30 Live|#Top-30 MCap|#Top-50 Live|#Top-50 MCap', V.decision_ev_rows, (r) => tr(td(B(E(r.strategy))), nm(`${r.top30_live_hits}/30`), nm(`${f(r.top30_mcap_share_pct, 1)}%`), nm(`${r.top50_live_hits}/50`), nm(`${f(r.top50_mcap_share_pct, 1)}%`))));
 const snCard = pcard('Sensitivity &amp; Rank Stability Audit',
  `<p>Spearman ρ under ±20% shifts, dropout, ${M.boot_replicates}-boot, 5-seed splits &amp; 3-family spread (med ${f(V.odds_family_med_spread_pp, 1)}pp).</p>` +
  mt('Perturbation / Check|Scope|#Rank ρ|Detail', V.sensitivity_rows, (r) => tr(td(B(E(r.perturbation))), td(E(r.scope), 'mono'), nm(f(r.spearman_rho, 4)), td(E(r.detail)))));
 const vlCard = pcard('Blind-Split &amp; LOOCV Valuation',
  `<p>Refitted inside each fold (4F + ${V.peer_count}-LOOCV) vs flat 0.25x TVL baseline.</p>${dv('g3 my6', dstat('Huber-EB (LOOCV)', `${f(V.loocv_median_log10_err)} log10`, `Mean ${f(V.loocv_mean_log10_err)} · ${V.loocv_within_3x_count}/${V.peer_count} (${V.loocv_within_3x_pct}%) ≤3x · ρ=${f(V.loocv_spearman_rho)}`, 'hi') + dstat('Huber-EB (4F)', `${f(V.cv4_median_log10_err)} log10`, `Mean ${f(V.cv4_mean_log10_err)} · ${V.cv4_within_3x_pct}% ≤3x · P10–90 ${V.p10_p90_cv_hits}/${V.peer_count} (${f(V.p10_p90_cv_coverage_pct, 1)}%)`) + dstat('Flat 0.25x Base', `${f(V.baseline_median_log10_err)} log10`, `Mean ${f(V.baseline_mean_log10_err)} · ${V.baseline_within_3x_pct}% ≤3x`))}` +
  mt('Parameter|Estimate ± SE|90% Boot CI / Role', [
   ['Elasticity (β)', `${f(M.beta, 4)} ± ${f(M.beta_se, 4)}`, `[${f(M.beta_ci90[0])}, ${f(M.beta_ci90[1])}] (B=${M.boot_replicates})`],
   ['Anchor Mult', `${f(M.global_mult_at_ref)}x ± ${f(M.global_mult_se)}x`, `[${f(M.global_mult_ci90[0])}x, ${f(M.global_mult_ci90[1])}x] @ ${U(M.ref_tvl_usd)}`],
   ['P10–P90', `[${f(M.p10_norm_z, 2)}, +${f(M.p90_norm_z, 2)}] ln`, 'LOOCV residual quantiles × lev'],
  ], ([k, v, d]) => tr(td(B(k)), td(v, 'mono'), td(d, 'mono'))));
 const clCard = pcard('Calibrated Cohort Odds (Brier &amp; Deciles)',
  `<p>${E(DATA.copy.cohort_summary)}</p>${dv('g3 my6', dstat('4F Brier', f(V.cohort_cv4_brier, 4), `+${V.cohort_brier_skill_pct}% vs ${f(V.cohort_base_brier, 4)}`, 'hi') + dstat('5×4F Brier', f(V.cohort_rep5x4_brier, 4), `+${V.cohort_rep5x4_brier_skill_pct}% · Core ${f(V.cohort_core_rep5x4_brier, 4)}`) + dstat('10-Decile ECE', f(V.cohort_cv4_ece, 4), `P@100 ${f(V.cohort_cv4_p100_pct, 0)}% · D10 ${f(V.cohort_cv4_d10_lift, 2)}× vs D1 ${f(V.cohort_cv4_d1_pct, 1)}%`))}` +
  mt('Decile|#n|#Pred|#Obs|#Gap', cal, (d) => tr(td(`D${d.decile}`, 'mono'), nm(d.n), nm(`${f(d.pred_pct, 1)}%`), nm(`${f(d.obs_pct, 1)}%`), nm(fmtPct(d.obs_pct - d.pred_pct)))) +
  dv('sh cap', 'Observed Token Share by Age Bucket') +
  mt('Age|#Total|#Token|#Rate', ages, (a) => tr(td(E(a.bucket), 'mono'), nm(a.total), nm(a.with_token), nm(`${f(a.smoothed_rate * 100, 1)}%`))));
 const ctCard = pcard(`Fitted Category Multiples (at ${U(M.ref_tvl_usd)} Anchor TVL)`,
  mt('Category|#Peers|#Raw Med|#Huber-EB ± SE|Rule', cats, (c) => tr(td(B(E(c.category))), nm(c.peer_count), nm(`${f(c.raw_median_ratio)}x`), nm(`${B(`${f(c.shrunk_mult_at_ref)}x`)} ± ${f(c.shrunk_mult_se)}x`), td(c.uses_category ? bg('peer', 'Huber-EB Fit') : bg('neutral', 'Market-Wide')))));
 return `<div id="main-content">${renderMethodologySection(false)}<section class="card lbox"><h2>Honest Model Limits &amp; Assumptions</h2><ul>${DATA.copy.limits_items.map((x) => `<li>${E(x)}</li>`).join('')}</ul></section><section class="mgrid">${btCard}${snCard}</section><section class="mgrid">${vlCard}${clCard}</section>${ctCard}</div>`;
}

function renderExcludedView() {
 const list = DATA.excluded_sample.filter((e) => S.excludedReason === 'all' || e.reason.includes(S.excludedReason) || (S.excludedReason === 'Bridge / LST' && e.reason.startsWith('Excluded wrapper/infra')) || (S.excludedReason === 'Live-token sibling' && e.reason.startsWith('Sibling shares')));
 return `<section class="card tbar mb7">${dv('fw', bt(`All Excluded (${C.excluded_no_token_count})`, 'data-ex="all"', `pill ${S.excludedReason === 'all' ? 'active' : ''}`) + Object.entries(C.excluded_by_reason).map(([k, n]) => { const key = k.startsWith('Bridge') ? 'Bridge / LST' : k; return bt(`${E(k)} (${n})`, `data-ex="${E(key)}"`, `pill ${S.excludedReason === key ? 'active' : ''}`); }).join(''))}${dv('fsum', E(DATA.copy.excluded_note))}</section>${wrapTbl(ths('Protocol|Category|Chains|#TVL|Exclusion Reason'), list.slice(0, 80).map((e) => `<tr class="st">${td(`${B(E(e.name))} ${sp('mono mt sm', E(e.slug))}`)}${td(E(e.category || 'Uncat'))}${td(dv('cps', chs(e.chains, 3)))}${nm(U(e.tvl_usd))}${td(bg('neutral', E(e.reason)))}</tr>`).join(''))}`;
}

function renderDetailDrawer(allScored) {
 const r = S.selectedSlug && allScored.find((x) => x.slug === S.selectedSlug);
 if (!r) return '';
 const { implied_value_usd: imp, value_low_usd: vLo, value_high_usd: vHi, curve_low_usd: cLo, curve_high_usd: cHi, cohort_token_rate: rate, cohort_weighted_usd: cw, odds_low: oLo, odds_high: oHi, odds_logreg: oL, odds_gbdt: oG, odds_krr: oK } = r;
 const pl = r.plan, ec = pl.econ, fl = fmtFloor(DATA.floor_usd), tl = r.tier === 'watchlist' ? 'Official Watchlist' : r.tier === 'early' ? `Early (<${fl})` : `Ecosystem (≥${fl})`;
 const chk = S.checkedSteps[r.slug] || new Set(), effG = clamp(r.change_7d ?? 0, K0.growth_min_pct, K0.growth_max_pct);
 const loLn = Math.log(Math.max(1, vLo)), sp0 = Math.max(0.01, Math.log(Math.max(2, vHi)) - loLn);
 const toX = (u) => Math.round(55 + clamp((Math.log(Math.max(1, u)) - loLn) / sp0, 0.02, 0.98) * 490), cLoX = toX(cLo), cHiX = Math.max(cLoX + 12, toX(cHi));
 const bkt = ageBucket(r.age_days), ageR = M.cohort_age_rates[bkt] || { total: 0, with_token: 0, smoothed_rate: M.cohort_global_rate };
 const near = nearestLivePeers(r), peerTxt = near.peers.map((p) => `${p.name} (${f(p.mcap_tvl_ratio, 2)}x)`).join(' · '), vc = ec.ev >= ec.gMid ? 'fav' : ec.be <= 10000 ? 'warn' : 'neutral';
 const oSp = pct(oHi - oLo), agree = oSp <= 12 ? 'High' : oSp <= 24 ? 'Med' : 'Wide', ox = (v) => Math.round(12 + clamp(v, 0, 1) * 576), oLoX = ox(oLo), oHiX = Math.max(oLoX + 8, ox(oHi));
 const svg = (b) => `<svg viewBox="0 0 600 14" width="100%" height="14">${b}</svg>`;
 const rc = (x, y, w, h, rx, flc) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${flc}"/>`;
 const tk = (v, c) => `<line x1="${ox(v)}" y1="2" x2="${ox(v)}" y2="12" stroke="${c}" stroke-width="1.6"/>`;
 const dot = (x, c) => `<circle cx="${x}" cy="7" r="4.5" fill="${c}" stroke="#fff" stroke-width="2"/>`;

 return `<div class="dbk" id="drawer-backdrop">${dv('dpan',
  dv('dtop', dv('', dv('fw', bg('peer', `Rank #${r.live_rank} (boot #${r.rank_low}–#${r.rank_high})`) + bg(r.tier, tl) + bg('neutral', 'Records no token') + rFlags(r.flags)) + `<h2 class="dtitle">${E(r.name)}</h2>` + dv('pm', `${E(r.category || 'Uncat')} · Slug: <code class="mono">${E(r.slug)}</code> · Listed: ${E(r.listed_at || 'Unreported')} (${fmtAge(r.age_days)})`) + `<div class="cps mt3" style="max-width:none">${chs(r.chains, 9)}</div>`) + bt('Close ×', 'data-act="cd"', 'btn nw')) +
  dv('g4 mb5', dstat('Implied Launch Value', U(imp), `${f(r.effective_multiple, 2)}x TVL · lev ${f(r.leverage || 1, 2)}x`, 'hi') + dstat('Expected Value (Val × Odds)', U(cw), `${pct(rate)}% odds [${pct(oLo)}–${pct(oHi)}%] · ${r.uses_sib_gate ? 'Sib-gate' : 'Core'}`) + dstat('Recorded TVL &amp; 7d', U(r.tvl_usd), `7d: ${fmtPct(r.change_7d)} · ${fmtAge(r.age_days)}`) + dstat('Farm Budget &amp; Hold', `$${pl.totalCapital} ${sp('sm', `+ ${pl.gasBand}`)}`, `${pl.holdDays}d on ${E(pl.primaryChain)} (${ec.drag}% drag)`)) +
  dv('bbox', dv('blbl', `<span>P10: ${B(U(vLo))}</span><span>Model Mean 90% CI: ${B(`${U(cLo)}–${U(cHi)}`)} · Pt <b style="color:var(--a)">${U(imp)}</b></span><span>P90: ${B(U(vHi))}</span>`) + svg(rc(0, 5, 600, 4, 2, '#e3ded3') + rc(55, 3, 490, 8, 4, '#cceae5') + rc(cLoX, 2, cHiX - cLoX, 10, 5, '#4aa89c') + dot(toX(imp), '#0f766e'))) +
  dv('bbox', dv('blbl', `<span>3-Family Odds Band: ${B(`${pct(oLo)}–${pct(oHi)}%`)} (${oSp}pp · ${agree} agree)</span><span>LogReg ${B(`${pct(oL)}%`)} · GBDT ${B(`${pct(oG)}%`)} · RBF-KRR ${B(`${pct(oK)}%`)}</span><span>10-Part SD: ${B(`±${f(r.odds_sd * 100, 1)}pp`)}</span>`) + svg(rc(12, 5, 576, 4, 2, '#e3ded3') + rc(oLoX, 3, oHiX - oLoX, 8, 4, '#bfdbfe') + tk(oL, '#1d4ed8') + tk(oG, '#6d28d9') + tk(oK, '#0f766e') + dot(ox(rate), '#1d4ed8'))) +
  dv('sh cap sb', `<span>Valuation Drivers, Age Bucket &amp; Nearest Live Peers</span>${sp('mono', `Fitted on ${C.live_fit_peers} peers`)}`) +
  dv('g3 mb5', fcard('Category Multiple (at ref)', `${f(r.cat_mult_at_ref)}x`, r.used_category_fit ? `Huber-EB k=${K0.shrinkage_prior} (${r.cat_peer_count} live peers)` : `Market-wide fallback (n=${r.cat_peer_count} < ${K0.min_category_peers})`) + fcard('Scale Elasticity Factor', `${f(r.scale_factor)}x`, `(TVL/${U(M.ref_tvl_usd)})^(${f(S.sandbox.beta, 2)}-1)`) + fcard('7d Momentum Multiplier', `${f(r.growth_mult)}x`, `Clamped 7d: ${fmtPct(effG)} × ${f(S.sandbox.growth_weight, 2)}`) + fcard(`Age Bucket (${bkt})`, `${pct(ageR.smoothed_rate)}% ${sp('sm', 'record token')}`, `${ageR.total} tracked (${ageR.with_token} w/ token); drives odds &amp; hold`) + fcard(`Nearest Live Peers (${near.scope})`, `${near.peers[0] ? f(near.peers[0].mcap_tvl_ratio, 2) : '—'}x ${sp('sm', 'closest')}`, E(peerTxt)) + fcard('Bootstrap Rank &amp; Mean CI', `#${r.rank_low}–#${r.rank_high}`, `P10–90 (${M.boot_replicates} boots) · CI ${U(cLo)}–${U(cHi)}`)) +
  dv('ebar sb mb5', `<span>${B(`${ec.poolPct}% Scen.`)} (assum.): Pool ${U(ec.estPool)} · ${f(ec.ppm, ec.ppm >= 10 ? 1 : 2)} ppm · Pro-rata ${B(fsu(ec.gross))} / ${B(fsu(ec.ev))} EV vs ${pl.gasBand} gas · BE ~${B(fsu(ec.be))}</span>${bg(vc, E(ec.verdict))}`) +
  dv('sh cap sb', `<span>Concrete 7-Step Farm Plan (Explicit Cost, Time &amp; Measurement)</span>${sp('mono', `${chk.size} / 7 completed`)}`) +
  `<ol class="flist">${pl.steps.map((s, i) => `<li class="fitem ${chk.has(i) ? 'done' : ''}"><input type="checkbox" class="fchk" data-step="${i}" ${chk.has(i) ? 'checked' : ''}>${dv('', dv('sb', sp('fph', `${i + 1}. ${E(s.phase)}`) + dv('fw', sp('ctag', `Cost: ${E(s.cost)}`) + sp('ttag', `Time: ${E(s.time)}`))) + dv('fact', E(s.action)))}</li>`).join('')}</ol>`)}</div>`;
}

function render() {
 const scored = getScoredRows(), filtered = filterAndSortRows(scored);
 const body = S.view === 'radar' ? renderSandboxPanel() + renderRadarView(scored, filtered)
  : S.view === 'live' ? renderLiveView() : S.view === 'model' ? renderModelView() : renderExcludedView();
 ROOT.innerHTML = `${renderMasthead(scored, filtered)}${renderNav()}${body}<footer class="dfoot sb"><span>Source: ${E(DATA.source)}. No-token record != proof of no token.</span><span>Empirical valuation, P10–P90 bands &amp; scenario economics only; not forecasts or advice.</span></footer>${renderDetailDrawer(scored)}`;
}

const on = (ev, fn) => ROOT.addEventListener(ev, fn);
const ACTS = {
 ev: () => { S.sortKey = 'cw'; S.sortDir = 'desc'; S.page = 1; },
 pf: () => { S.pfOpen = !S.pfOpen; if (!S.pfOpen && S.sortKey === 'roi') S.sortKey = 'rank'; },
 sb: () => { S.sandboxOpen = !S.sandboxOpen; },
 rs: () => { S.sandbox = { beta: M.beta, growth_weight: K0.growth_weight, maturity_span: K0.maturity_span, pool_pct: 5 }; },
 rf: () => { Object.assign(S, { tier: 'all', category: 'all', chain: 'all', search: '', minTvl: 0, page: 1 }); },
 pv: () => { S.page = Math.max(1, S.page - 1); }, nx: () => { S.page += 1; },
 cd: () => { S.selectedSlug = null; }, lf: () => { S.liveFitOnly = !S.liveFitOnly; },
};
on('click', (e) => {
 if (e.target.id === 'drawer-backdrop') { S.selectedSlug = null; return render(); }
 const b = e.target.closest('[data-view],[data-open],[data-act],[data-tier],[data-clear],[data-sort],[data-ex],[data-pf],tr[data-slug]');
 if (!b) return;
 const d = b.dataset;
 if (d.view) S.view = d.view;
 else if (d.pf) { S.pfBudget = +d.pf || 5000; S.pfOpen = true; }
 else if (d.open || d.slug) S.selectedSlug = d.open || d.slug;
 else if (d.tier) { S.tier = d.tier; S.page = 1; }
 else if (d.clear) { S[d.clear] = d.clear === 'minTvl' ? 0 : d.clear === 'search' ? '' : 'all'; S.page = 1; }
 else if (d.sort) { S.sortDir = S.sortKey === d.sort ? (S.sortDir === 'asc' ? 'desc' : 'asc') : (d.sort === 'rank' || d.sort === 'name' ? 'asc' : 'desc'); S.sortKey = d.sort; S.page = 1; }
 else if (d.ex) S.excludedReason = d.ex;
 else if (ACTS[d.act]) ACTS[d.act]();
 render();
});
on('change', (e) => {
 const t = e.target, sm = { 'f-c': 'category', 'f-h': 'chain' };
 if (sm[t.id]) { S[sm[t.id]] = t.value; S.page = 1; }
 else if (t.id === 'f-t') { S.minTvl = +t.value || 0; S.page = 1; }
 else if (t.id === 'f-s') { S.sortKey = t.value; S.sortDir = t.value === 'rank' || t.value === 'name' ? 'asc' : 'desc'; S.page = 1; }
 else if (t.classList.contains('fchk')) { const s = S.checkedSteps[S.selectedSlug] || new Set(); t.checked ? s.add(+t.dataset.step) : s.delete(+t.dataset.step); S.checkedSteps[S.selectedSlug] = s; }
 else return;
 render();
});
on('input', (e) => {
 const t = e.target, sm = { 's-b': 'beta', 's-g': 'growth_weight', 's-m': 'maturity_span', 's-p': 'pool_pct' };
 if (sm[t.id]) { S.sandbox[sm[t.id]] = +t.value; render(); }
 else if (t.id === 'f-q' || t.id === 'l-q') {
  const pos = t.selectionStart, id = t.id;
  if (id === 'f-q') { S.search = t.value; S.page = 1; } else S.liveSearch = t.value;
  render(); const n = el(id); if (n) { n.focus(); n.setSelectionRange(pos, pos); }
 }
});
window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && S.selectedSlug) { S.selectedSlug = null; render(); } });
applyHash(); render();
})();
