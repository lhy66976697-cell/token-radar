// Token Launch Radar entrypoint (Node 22, standard library only, deterministic, no network).
//
// Reads the sealed DefiLlama snapshot (/input/snapshot.json or --input <path>),
// fits the empirical valuation & cohort model on every run, writes:
//   - <out>/board.json        (ranked pre-token board with 7-step farm plans)
//   - <out>/data.js           (dashboard dataset beside dashboard/)
//   - <out>/dashboard/*       (static zero-network dashboard)
//   - <out>/screenshots/*     (4 rendered 1440x900 screenshots)
//   - <out>/dossier.json      (canonical dossier via vendor/makefun-board.ts)
//
// Local invocation:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json

import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildRadarDataset,
  parseSnapshot,
  serializeDataScript,
  verifyBoardInvariants,
} from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const ROOT_DIR = fileURLToPath(new URL('.', import.meta.url));
const DOSSIER_TEXT_CAP = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };
const DASHBOARD_CAPS = { max_files: 400, max_bytes: 4 * 1024 * 1024 };
const PLAIN_FILENAME_RE = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

function cliFlag(flag: string, defaultValue: string): string {
  const eqPrefix = `--${flag}=`;
  for (let i = 2; i < process.argv.length; i++) {
    const token = process.argv[i]!;
    if (token === `--${flag}` && i + 1 < process.argv.length) return process.argv[i + 1]!;
    if (token.startsWith(eqPrefix)) return token.slice(eqPrefix.length);
  }
  return defaultValue;
}

function cmpName(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** Recursively copy plain regular files in deterministic name order, skipping dot-entries. */
function copyDirectoryPlain(srcDir: string, dstDir: string): string[] {
  if (!existsSync(srcDir)) return [];
  mkdirSync(dstDir, { recursive: true });
  const copied: string[] = [];
  const entries = readdirSync(srcDir, { withFileTypes: true }).sort((a, b) => cmpName(a.name, b.name));
  for (const entry of entries) {
    if (entry.name.startsWith('.')) continue;
    const srcPath = join(srcDir, entry.name);
    const dstPath = join(dstDir, entry.name);
    if (entry.isDirectory()) {
      for (const rel of copyDirectoryPlain(srcPath, dstPath)) {
        copied.push(`${entry.name}/${rel}`);
      }
    } else if (entry.isFile()) {
      if (!PLAIN_FILENAME_RE.test(entry.name)) {
        throw new Error(`Invalid filename in ${srcDir}: ${entry.name}`);
      }
      copyFileSync(srcPath, dstPath);
      copied.push(entry.name);
    }
  }
  return copied;
}

function run(): void {
  const inputTarget = cliFlag('input', '/input');
  const snapshotPath = inputTarget.endsWith('.json') ? inputTarget : join(inputTarget, 'snapshot.json');
  if (!existsSync(snapshotPath)) {
    process.stderr.write(`Error: snapshot file not found at ${snapshotPath}\n`);
    process.exit(2);
  }

  const outputDir = cliFlag('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
  const snapshot = parseSnapshot(readFileSync(snapshotPath, 'utf8'));
  const { board, payload } = buildRadarDataset(snapshot);

  const invariantError = verifyBoardInvariants(board, snapshot);
  if (invariantError !== null) {
    process.stderr.write(`Error: board failed invariant check: ${invariantError}\n`);
    process.exit(1);
  }

  mkdirSync(outputDir, { recursive: true });
  writeFileSync(
    join(outputDir, 'board.json'),
    `${JSON.stringify({ as_of: snapshot.as_of, model_version: payload.model.version, rows: board })}\n`,
  );
  writeFileSync(join(outputDir, 'data.js'), serializeDataScript(payload));

  const dashFiles = copyDirectoryPlain(join(ROOT_DIR, 'dashboard'), join(outputDir, 'dashboard'));
  if (!dashFiles.includes('index.html')) {
    process.stderr.write('Error: dashboard/index.html is missing\n');
    process.exit(1);
  }

  const shotFiles = copyDirectoryPlain(join(ROOT_DIR, 'screenshots'), join(outputDir, 'screenshots'));
  if (shotFiles.length < 3 || shotFiles.length > 4) {
    process.stderr.write(`Error: screenshots/ must contain 3 to 4 images (found ${shotFiles.length})\n`);
    process.exit(1);
  }
  for (const name of shotFiles) {
    const size = statSync(join(outputDir, 'screenshots', name)).size;
    if (size > SCREENSHOT_CAPS.max_bytes) {
      process.stderr.write(`Error: screenshots/${name} is ${size} bytes (max ${SCREENSHOT_CAPS.max_bytes})\n`);
      process.exit(1);
    }
  }

  const dossierBytes = buildDossier(outputDir, {
    text_max_bytes: DOSSIER_TEXT_CAP,
    screenshots: SCREENSHOT_CAPS,
    dashboard: DASHBOARD_CAPS,
  });
  writeFileSync(join(outputDir, 'dossier.json'), dossierBytes);

  const c = payload.counts;
  const v = payload.model.validation;
  process.stdout.write(
    `token-launch-radar: snapshot=${snapshot.as_of} (${c.total_snapshot} total: ${c.ranked_total} ranked [${c.watchlist_count} watchlist, ${c.early_count} early, ${c.ecosystem_count} ecosystem], ${c.excluded_no_token_count} excluded, ${c.live_token_total} live)\n` +
      `token-launch-radar: fitted beta=${payload.model.beta}, ref_mult=${payload.model.global_mult_at_ref}x, 4F med|log10|=${v.cv4_median_log10_err} (LOOCV ${v.loocv_median_log10_err} vs baseline ${v.baseline_median_log10_err}), P10-P90 cov=${v.p10_p90_cv_coverage_pct}%, cohort 4F AUC=${v.cohort_cv4_auc} (5x4F ${v.cohort_rep5x4_auc}, grp ${v.cohort_group5x4_auc})\n` +
      `token-launch-radar: wrote board.json, data.js, dashboard/ (${dashFiles.length} files), screenshots/ (${shotFiles.length} images), dossier.json (${dossierBytes.length} bytes)\n`,
  );
}

run();
