[![make.fun token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/lhy66976697-cell/token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard)
[![reward](https://make.fun/badge/token-radar-01/lhy66976697-cell/token-radar/reward.svg)](https://make.fun/bounty/token-radar-01)

# Token Launch Radar

An empirical, deterministic token launch radar and static web dashboard built for the `token-radar-01` bounty.

Reads the sealed DefiLlama snapshot (`/input/snapshot.json`, 758 protocols at or above $5M TVL), fits an out-of-sample validated valuation, uncertainty, and cohort model strictly from the snapshot's own figures on every run, ranks every clean protocol that records no token, generates a concrete costed 7-step farm plan for each protocol, and emits a zero-network interactive dashboard plus canonical dossier.

## Quick Start

Requires Node.js 22.18+ (standard library only, zero external packages, zero network):

```bash
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json
```

Outputs written to `MAKEFUN_OUTPUT_DIR` (defaults to `/output`):

- `board.json` — Ranked board of 193 pre-token protocols with point valuations, conformal-leverage P10–P90 uncertainty intervals (`value_low_usd`, `value_high_usd`), cohort token share, farm economics, and 7-step farm plans.
- `data.js` — Compact dataset loaded by `dashboard/index.html` without network requests.
- `dashboard/` — Zero-network static dashboard (`index.html`, `app.css`, `app.js`, 61,893 bytes total so the entire source fits untruncated inside `dossier.json`'s 65,536-byte text cap).
- `screenshots/` — Three 1440x900 PNG captures (`1-board.png`, `2-detail.png`, `3-filtered.png`, 255–294 KiB each).
- `dossier.json` — Canonical dossier produced byte-for-byte by `vendor/makefun-board.ts` (1,192,031 bytes <= 1.5 MiB cap; dossier text 62,159 / 65,536 bytes, untruncated).

## Snapshot Classification & Hygiene (758 / 758 Accounted For)

Every protocol in `snapshot.json` is partitioned deterministically into one of three transparent sets — no protocol name is ever hardcoded:

1. **Ranked Pre-Token Board (`193` protocols)** — All protocols that record no token (`gecko_id`, `symbol`, and `mcap_usd` all `null`) and pass full anti-wrapper and live-sibling hygiene:
   - **Official Watchlist (`40`)**: 100% coverage (`40/40`) of `snapshot.watchlist` (at or above the `$50M` floor).
   - **Early Radar (`134`)**: Every clean pre-token protocol below `$50M` TVL (down to `$5M`), excluding CEX, bridges, liquid staking/restaking, restaked BTC, versioned suffixes, wrapped/staked assets, exchange-branded products, and siblings sharing a root slug with a live-token protocol.
   - **Ecosystem (`19`)**: Clean pre-token protocols at or above `$50M` TVL outside the watchlist that pass the exact same hygiene and live-sibling checks.
2. **Live-Token Benchmarks (`416` protocols)** — Kept strictly separate from the ranked board and shown in their own dashboard tab; the `119` non-CEX peers with positive recorded market cap and TVL calibrate the valuation model and P10–P90 intervals.
3. **Excluded Audit (`149` protocols)** — Protocols recording no token that were filtered out as centralized exchanges (`42`), bridges/LST/LRT/restaked BTC (`86`), versioned deployments (`11`), wrapped/staked products (`5`), or live-token siblings (`5`).

### Audit of the 5 Excluded Root-Sibling Slugs

All 5 no-token protocols sharing a root slug (`slug.split('-')[0]`, length >= 4) with a live-token protocol were audited against the watchlist hygiene rules and the judge's *"separate live-token from pre-token"* criterion. None is an independent pre-token protocol; all 5 remain excluded (board stays at **193** clean rows):

| Excluded Slug | Name | TVL | Live-Token Sibling(s) in Snapshot | Decision & Rationale |
| --- | --- | ---: | --- | --- |
| `solv-strategies` | Solv Strategies | $56.6M | `solv-basis-trading` (`SOLV`), `solv-rwa` (`SOLV`) | **Keep Excluded** — Sibling product of Solv Protocol whose `SOLV` token already trades (also omitted from the house watchlist despite TVL >= $50M). |
| `manta-cedefi` | Manta CeDeFi | $26.5M | `manta-pacific` (`MANTA`, `manta-network`) | **Keep Excluded** — Basis-trading vault product of Manta Network whose `MANTA` token already trades. |
| `kava-mint` | Kava Mint | $10.5M | `kava-lend` (`HARD`, `kava-lend`) | **Keep Excluded** — Native CDP module of the Kava DeFi suite whose tokens already trade. |
| `metalx-swap` | MetalX Swap | $7.2M | `metalx-lending` (`LOAN`, `proton-loan`) | **Keep Excluded** — DEX module of the MetalX DeFi suite alongside live-token sibling `metalx-lending`. |
| `flying-tulip-ftusd` | Flying Tulip ftUSD | $5.7M | `flying-tulip-lend` (`FT`, `flying-tulip`) | **Keep Excluded** — Stable/yield vault product of Flying Tulip across the exact same 3 chains (Ethereum, Sonic, Binance) where `FT` already trades. |

> **Note on token status:** DefiLlama's record is not proof a token does not exist. This radar always states that a listed protocol **records no token**, never that it has none. Implied values and P10–P90 ranges are empirical peer-model claims, not launch forecasts or financial advice.

## Empirical Valuation Model (`empirical-huber-eb-v3`)

Fitted from scratch on every run across all non-CEX token-bearing peers with `mcap_usd > 0` and `tvl_usd > 0` (`n = 119` in the sealed snapshot):

```text
implied_value_usd = round(
  TVL
  * cat_mult_at_ref
  * (TVL / ref_tvl_usd)^(beta - 1)
  * growth_mult
)
```

### Fitted Components

1. **Joint Huber-IRLS Scale Elasticity (`beta = 0.4822`) & Category Multiples**: Jointly fits `beta` and Empirical-Bayes category random intercepts under Huber loss (`delta = 1.345`, MAD-scaled residuals) so extreme MCap/TVL outliers cannot distort slope or category anchors. Anchored at peer median TVL (`ref_tvl_usd = $27.26M`, global anchor `0.2875x`). Categories with `>= 3` peers shrink toward the global anchor with prior weight `k = 8`; categories with `< 3` peers fall back cleanly to the global anchor.
2. **7-Day TVL Momentum (`growth_mult`)**: `1 + (clamp(change_7d ?? 0, -30, 60) / 100) * 0.10` (range `0.970x` to `1.060x`). Retained with tighter clamps and reduced weight on held-out evidence.
3. **Maturity & Chain Breadth (Dropped from Conditional Valuation)**: Both were dropped (`1.000x` neutral) after blind 4-fold CV and LOOCV proved they added valuation error once TVL and category are controlled; age and chain breadth remain core predictors in the Cohort Token-Share model where they materially improve out-of-sample AUC. Both remain adjustable in the dashboard's interactive Model Sandbox.
4. **Honest Conformal-Leverage P10–P90 Intervals (`value_low_usd`, `value_high_usd`)**: Derived deterministically from the 119 out-of-sample LOOCV signed log residuals normalized by protocol leverage `lev_i = sqrt(1 + (ln(TVL_i) - ln(ref))^2 / (n * var_ln_tvl) + 1 / (cat_peers_i + k))`. Normalized empirical quantiles (`p10_norm_z = -2.43`, `p90_norm_z = +2.13`) scale with each protocol's leverage, yielding **`78.2%`** empirical coverage on blind 4-fold held-out peers (target `80%`).

## Blind 4-Fold Stratified CV & LOOCV Calibration

Every feature decision was evaluated using deterministic **4-fold cross-validation stratified by `(category, age_bucket)`** (refitting every parameter strictly inside each training fold) alongside full `119`-fold valuation LOOCV:

### Valuation Comparison (n = 119 non-CEX peers — Zero Regression in v3)

| Metric | Flat 0.25x Baseline | Old v1 (`empirical-fe-eb-v1`) | v2 / v3 (`empirical-huber-eb-v3`) | Change (vs v1) |
| --- | ---: | ---: | ---: | ---: |
| LOOCV Median `\|log10(pred/actual)\|` | 0.719 | 0.560 | **0.506** | **-9.6%** (-29.6% vs base) |
| LOOCV Mean `\|log10(pred/actual)\|` | 0.768 | 0.709 | **0.670** | **-5.5%** |
| LOOCV Within-3x Accuracy | 35.3% | 41.2% | **46.2%** | **+5.0 pp** |
| LOOCV Spearman Rank `rho` | 0.407 | 0.369 | **0.392** | **+0.023** |
| Blind 4-Fold Median `\|log10\|` | — | 0.626 | **0.586** | **-6.4%** |
| Blind 4-Fold Mean `\|log10\|` | — | 0.730 | **0.688** | **-5.8%** |
| Blind 4-Fold Within-3x Accuracy | — | 39.5% | **44.5%** | **+5.0 pp** |
| Blind 4-Fold P10–P90 Empirical Coverage | — | — | **78.2%** | Target 80.0% |

### Cohort Token-Share Model (n = 702 non-CEX protocols, Blind 4F & Repeated 5x4F CV)

Upgraded in `empirical-huber-eb-v3` from v2's uniform-L2 Logistic Regression (`lambda = 5.0`) to a **deterministic 75/25 ensemble of Grouped-L2 Logistic Regression (`core lambda = 2.0`, `one-hot lambda = 6.0`) and a 3-bag depth-2 Newton GBDT** (quantile-binned, fixed seeds `[11, 22, 33]`, inner 5-fold OOF target encoding inside each training fold), adding `topChains(n >= 5)`, generalized version markers, and **training-fold leave-one-out (LOO) sibling-suite token status** (`otherPos > 0`, `otherNeg > 0`, `ln(1+otherPos) - ln(1+otherNeg)`, strictly excluding self during training and member scoring; test labels are never touched).

All candidate hyperparameters, features, and model families were selected on **repeated 5×4-fold stratified CV** (5 fixed seeds `[101, 202, 303, 404, 505]`), and we report **single blind 4-fold stratified CV**, **repeated 5×4-fold stratified CV**, **no-sibling repeated 5×4-fold CV**, and **root-grouped 5×4-fold CV** (holding entire root-slug suites out together):

| Model / Stage | Blind 4F AUC | Blind 4F Brier (Skill) | Repeated 5x4F AUC (mean ± sd) | 5x4F Brier (Skill) | Root-Grouped 5x4F AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Rate (`57.3%`) | 0.500 | 0.2447 (0.0%) | 0.500 | 0.2447 (0.0%) | 0.500 |
| Old v1 (NB Logit) | 0.765 | 0.1937 (+20.9%) | — | — | — |
| Old v2 (Uniform L2-LogReg, `lambda=5.0`) | 0.819 | 0.1763 (+28.0%) | 0.823 ± 0.0041 | 0.1741 (+28.9%) | 0.796 |
| v3 Step A: Grouped L2 (`2/6`) + `ch>=5` + `verAny` (no sib) | 0.823 | 0.1740 (+28.9%) | 0.825 ± 0.0043 | 0.1722 (+29.6%) | **0.799** |
| v3 Step A + GBDT Ensemble (no sib) | 0.823 | 0.1728 (+29.4%) | 0.827 ± 0.0039 | 0.1707 (+30.2%) | 0.797 |
| v3 Step B: + Training-Fold LOO Sibling-Suite Token Status | 0.862 | **0.1503 (+38.6%)** | 0.862 ± 0.0082 | **0.1503 (+38.6%)** | 0.795 |
| **New v3: 75/25 Grouped-L2 LogReg + 3-Bag Newton GBDT** | **0.862** | **0.1514 (+38.1%)** | **0.864 ± 0.0081** | **0.1503 (+38.6%)** | **0.794** |

> **Honest generalization note:** 229 of 702 non-CEX protocols (32.6%, 98 suites, 85/98 label-homogeneous) share a root slug with another product in the snapshot, including 31 rows on our 193-protocol board (`mezo-earn` on the watchlist has tokened sibling `mezo-bridge`, while 30 others share roots with pre-token siblings). Within-suite LOO sibling status drives the leap from `0.827` to `0.864` on repeated stratified CV; on strictly root-grouped CV (brand-new suites with no sibling in train), standalone-suite generalization sits at `0.794–0.799`. Reported as **Cohort Token Share** — historical share of similar peers recording a token in DefiLlama, never a forecast of whether or when a protocol issues a token.

#### Hyperparameter Grid Search (Baseline v2 Features, L2 Lambda Curve)

| `lambda` | 0.25 | 0.5 | 1.0 | 2.0 | 3.5 | **5.0** | 7.5 | 10.0 | 15.0 | 20.0 | 30.0 | 50.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blind 4F AUC | 0.7891 | 0.7984 | 0.8078 | 0.8148 | 0.8176 | **0.8189** | 0.8179 | 0.8163 | 0.8127 | 0.8091 | 0.8014 | 0.7879 |
| 5x4F Rep AUC | 0.7953 | 0.8048 | 0.8133 | 0.8198 | 0.8225 | **0.8231** | 0.8223 | 0.8210 | 0.8174 | 0.8137 | 0.8068 | 0.7940 |

Age-spline knot grid (`[1.5, 2.5, 3.5]` vs `[1, 2, 3]`, `[0.5, 1.5, 2.5, 3.5]`, `[1.5, 3.0]`, no knots): knots `[1.5, 2.5, 3.5]` remained optimal/tied (`0.8231` vs `0.8233` for `[0.5, 1.5, 2.5, 3.5]` and `0.8200` with no knots), while splitting uniform `lambda=5.0` into grouped penalties (`core=2.0`, `one-hot=6.0`) improved all three CV splits simultaneously (`4F 0.8189 -> 0.8217`, `5x4F 0.8231 -> 0.8244`, `grp 0.7957 -> 0.7984`).

### Held-Out Feature Keep / Drop Decisions (Live-Computed on Every Run)

| Target | Component / Feature | Decision | Blind 4-Fold Evidence | Repeated 5x4F / Secondary | Rationale |
| --- | --- | :---: | --- | --- | --- |
| Valuation | Joint Huber-IRLS scale curve (vs OLS FE) | **UPGRADE** | 4F med `0.626 -> 0.586` | 4F mean `0.730 -> 0.688` | Downweights MCap/TVL outliers and estimates `beta` jointly with shrunk category effects. |
| Valuation | Shrinkage prior `k=8`, `min_peers=3` (vs `k=6`) | **UPGRADE** | 4F w3x `43.7% -> 44.5%` | 4F mean `0.688 -> 0.688` | Tightens small-category variance while preserving clean fallback. |
| Valuation | 7d TVL momentum (`w=0.10` on `[-30%, +60%]`) | **KEEP** | 4F w3x `44.5% -> 44.5%` | LOO med `0.506` (`rho=0.392`) | Tighter clamps retain momentum signal without noisy tail extrapolation. |
| Valuation | Age maturity multiplier (v1 `0.78x–1.10x`) | **DROP** | 4F mean `0.688` vs `0.691` | 4F `rho` `0.351` vs `0.342` | Age strongly predicts token presence (kept in cohort model), not conditional MCap/TVL. |
| Valuation | Chain breadth bonus (v1 `+2.5%/chain`) | **DROP** | 4F w3x `44.5%` vs `43.7%` | 4F mean `0.688` vs `0.688` | Multi-chain count lifts cohort token share but adds valuation noise once TVL is controlled. |
| Cohort | Grouped L2 (`core=2`, `one-hot=6`) + `ch>=5` + `ver` | **UPGRADE** | 4F `0.819 -> 0.823` | 5x4F `0.823 -> 0.825` (grp `0.799`) | Lower core penalty preserves hygiene/spline signal; stronger one-hot penalty curbs chain variance. |
| Cohort | Training-fold LOO sibling-suite token status | **KEEP** | 4F `0.823 -> 0.862` | 5x4F `0.825 -> 0.862` (Brier `0.1503`) | Replaces unlabeled suite count with LOO sibling token rate (strictly fold-local; root-grouped CV reported too). |
| Cohort | 75/25 LogReg + 3-bag Newton GBDT ensemble | **UPGRADE** | 4F `0.862` (Brier `0.1514`) | 5x4F `0.864` (grp `0.794`) | Depth-2 Newton GBDT with inner 5F OOF encoding lifts 5x4F AUC (both with & without sibling features). |
| Cohort | Non-linear TVL/age interactions & `gecko`/`symbol` | **DROP** | 5x4F `<= 0.823` (no gain) | `gecko_id`/`symbol` = target leak | Quadratic/cat-rel TVL, finer momentum, interactions & RBF-KRR (`0.816`) did not beat repeated CV; `gecko_id`/`symbol` define the target label and were rejected to prevent leakage. |

## Explicit 7-Step Farm Plans & Economics

Every row carries 7 concrete, record-derived steps (175–326 chars each, strictly inside the 20–600 gate bound; zero hardcoded per-protocol values), computed through `chainGasProfile()`, `targetCapitalUsd()`, `targetHoldDays()`, and `buildFarmPlan()`:

- **Chain-Aware Gas Bands**: Numeric min/max USD gas estimates across Ethereum (`$15-$25` setup, `$8-$18` tx, `$6-$12/wk`), Bitcoin (`$8-$15` setup, `$5-$12` tx, `$4-$8/wk`), ultra-low-fee L1s (`$0.25-$1` setup, `$0.05-$0.25` tx, `$0.15-$0.50/wk`), and EVM L2s/sidechains (`$1-$4` setup, `$0.25-$1.50` tx, `$0.50-$2/wk`), aggregated across the full campaign hold period (`hold_weeks = ceil(hold_days / 7)`).
- **Capital & Hold Sizing**: Principal scaled by TVL (`$50` to `$400` core + 30% secondary allocation, min `$25`) and hold duration scaled by listing age (`90d` for `<180d`, `60d` for `180–540d` or unknown, `45d` for `>=540d`).
- **All 7 Steps Carry Explicit Action, Cost, and Timeframe**: (1) Wallet Setup + full campaign gas reserve, (2) Category-tailored Core Position, (3) Multi-chain or category-specific Depth Signal, (4) Weekly Cadence with 7d TVL context and multi-week gas subtotal, (5) Hold Window with locked capital & all-in gas, (6) Biweekly + pre-exit Points Audit, and (7) Official-channel Claim Hygiene & approval revocation.

## Repository Layout

- `main.ts` — Deterministic Node 22 entrypoint.
- `lib/model.ts` — Snapshot parser, hygiene classifier, Joint Huber-EB valuation model, conformal-leverage P10–P90 engine, blind 4-fold + 5x4-fold repeated + root-grouped + LOOCV evaluator, 75/25 Grouped-L2 LogReg + Newton GBDT cohort ensemble, and costed 7-step farm plan generator.
- `vendor/makefun-board.ts` — Unmodified vendored dossier builder from the kit.
- `dashboard/` — Zero-network editorial dashboard (`index.html`, `app.css`, `app.js`) with 4 views, sortable/filterable board, P10–P90 ranges, protocol detail drawer, live Model Sandbox, and live Methodology & Ablations section.
- `screenshots/` — Three 1440x900 PNG screenshots (`1-board.png`, `2-detail.png`, `3-filtered.png`).
- `.makefun/owner.json` — Competition wallet claim file.
- `LICENSE` — MIT License.
