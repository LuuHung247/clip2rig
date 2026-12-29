import { spawnSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { realpathSync } from 'node:fs';
import { digest, loadContract } from './support/goal-contract.mjs';

// Explicit argv only. The contract contains evidence mappings, never shell commands.
const args = process.argv.slice(2);
const divider = args.indexOf('--');
const [name, ids] = args.slice(0, divider);
if (divider !== 2 || !/^[a-z][a-z0-9-]*$/.test(name ?? '') || !ids || args.length <= divider + 1) {
  throw new Error('Usage: npm run verify:record -- report-name criterion-id[,id] -- command args');
}
const root = realpathSync(fileURLToPath(new URL('..', import.meta.url)));
const before = loadContract(root);
const criteria = ids.split(',');
if (!criteria.every(id => before.contract.criteria.some(item => item.id === id && item.method === 'automated'))) {
  throw new Error('Command evidence must map to existing automated criteria');
}
const command = args.slice(divider + 1);
const result = spawnSync(command[0], command.slice(1), { cwd: root, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024, shell: false });
process.stdout.write(result.stdout ?? '');
process.stderr.write(result.stderr ?? '');
const log = `${result.stdout ?? ''}${result.stderr ?? ''}${result.error?.message ?? ''}`;
const after = loadContract(root);
const stable = before.sourceFingerprint === after.sourceFingerprint && before.contractFingerprint === after.contractFingerprint;
const purpose = command.some(arg => arg.startsWith('--update-snapshots')) ? 'baseline-generation' : 'verification';
mkdirSync(new URL('./evidence/checks/', import.meta.url), { recursive: true });
const logPath = `qa/evidence/checks/${name}.log`;
writeFileSync(new URL(`../${logPath}`, import.meta.url), log);
const passed = !result.error && result.status === 0 && stable && purpose === 'verification';
writeFileSync(new URL(`./evidence/checks/${name}.json`, import.meta.url), JSON.stringify({
  schemaVersion: 1, kind: 'automated', criteria, status: passed ? 'passed' : 'failed', purpose,
  projectRoot: root, sourceFingerprint: after.sourceFingerprint, contractFingerprint: after.contractFingerprint,
  recordedAt: new Date().toISOString(), command, exitCode: result.status,
  artifacts: [{ path: logPath, sha256: digest(log) }],
}, null, 2) + '\n');
if (!stable) console.error('Verification inputs changed. Rerun with stable code and contract.');
process.exit(passed ? 0 : result.status || 1);
