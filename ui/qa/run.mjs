import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { mkdirSync, readFileSync, writeFileSync, existsSync, rmSync } from 'node:fs';
import { fingerprint, baselineFingerprint } from './support/evidence.mjs';
import { createHash } from 'node:crypto';

const hashFile = path => createHash('sha256').update(readFileSync(path)).digest('hex');

const mode = process.argv[2] ?? 'all';
const root = fileURLToPath(new URL('..', import.meta.url));
const evidenceDir = new URL('./evidence/', import.meta.url);
if (mode === 'status') {
  const current = fingerprint(root);
  const validResults = {};
  for (const name of ['selftest', 'smoke', 'a11y', 'visual', 'all']) {
    const path = new URL(`${name}.json`, evidenceDir);
    if (!existsSync(path)) { console.log(`${name}: NOT RUN`); continue; }
    const result = JSON.parse(readFileSync(path, 'utf8'));
    const matches = result.schemaVersion === 2 && result.fingerprint === current && result.manifest
      && (result.baselineFingerprint === null || result.baselineFingerprint === baselineFingerprint(root))
      && existsSync(result.manifest.path) && hashFile(result.manifest.path) === result.manifest.sha256;
    console.log(`${name}: ${matches ? result.status : 'STALE'} (${result.recordedAt}, ${result.tests} tests)`);
    validResults[name] = matches && result.status === 'passed';
  }
  // A complete app run covers all three suites; separate suite runs also qualify.
  const appVerified = validResults.all || (validResults.smoke && validResults.a11y && validResults.visual);
  process.exit(appVerified ? 0 : 1);
}
const modes = new Set(['selftest', 'smoke', 'a11y', 'visual', 'all']);
if (!modes.has(mode)) throw new Error(`Unknown QA mode: ${mode}`);
const before = fingerprint(root);
const usesBaselines = ['selftest', 'visual', 'all'].includes(mode);
const baselinesBefore = usesBaselines ? baselineFingerprint(root) : null;
const manifestPath = mode === 'selftest'
  ? fileURLToPath(new URL('./fixtures/routes.json', import.meta.url))
  : process.env.QA_MANIFEST ?? fileURLToPath(new URL('./routes.json', import.meta.url));
const manifestBefore = hashFile(manifestPath);
rmSync(new URL('./test-results/results.json', import.meta.url), { force: true });
const args = ['test', '--config', 'playwright.config.mjs'];
if (mode !== 'all' && mode !== 'selftest') args.push('--grep', `@${mode}`);
args.push(...process.argv.slice(3));
const result = spawnSync(process.execPath, [fileURLToPath(import.meta.resolve('@playwright/test/cli')), ...args], {
  cwd: fileURLToPath(new URL('.', import.meta.url)),
  env: {
    ...process.env,
    QA_SELFTEST: mode === 'selftest' ? '1' : '0',
    QA_MANIFEST: manifestPath,
  },
  stdio: 'inherit',
});
if (result.error) throw result.error;
const after = fingerprint(root);
const baselinesAfter = usesBaselines ? baselineFingerprint(root) : null;
const baselineRun = process.argv.some(arg => arg.startsWith('--update-snapshots'));
const partialRun = process.argv.slice(3).length > 0;
const manifestAfter = existsSync(manifestPath) ? hashFile(manifestPath) : null;
let report;
try { report = JSON.parse(readFileSync(new URL('./test-results/results.json', import.meta.url), 'utf8')); } catch { /* An early config failure has no report. */ }
// Never reuse an old report after an early failure; exit status is authoritative.
const passed = result.status === 0 && before === after && baselinesBefore === baselinesAfter && manifestBefore === manifestAfter && !baselineRun && !partialRun
  && report?.stats?.expected > 0 && report.stats.unexpected === 0
  && report.stats.flaky === 0 && report.stats.skipped === 0;
mkdirSync(evidenceDir, { recursive: true });
writeFileSync(new URL(`${mode}.json`, evidenceDir), JSON.stringify({
  schemaVersion: 2, mode, status: passed ? 'passed' : baselineRun ? 'baseline-generation' : 'failed',
  recordedAt: new Date().toISOString(), fingerprint: after,
  baselineFingerprint: baselinesAfter,
  manifest: { path: manifestPath, sha256: manifestAfter },
  command: [process.execPath, ...process.argv.slice(1)],
  target: mode === 'selftest' ? 'synthetic fixture, not a product app' : process.env.QA_BASE_URL ?? null,
  tests: result.status === 0 ? report?.stats?.expected ?? 0 : 0,
}, null, 2) + '\n');
if (baselineRun) { console.log('Baseline generation is not a passing QA run. Review images, then rerun without update flags.'); process.exit(result.status ?? 1); }
if (before !== after) console.error('Source changed during QA. Rerun against a stable worktree.');
if (result.status === 0 && !passed) console.error('QA gate requires a stable worktree and at least one test, with no skips or flakes.');
process.exit(passed ? 0 : result.status || 1);
