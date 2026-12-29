import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('./check-bundle.mjs', import.meta.url));
const budget = JSON.parse(await readFile(new URL('./bundle-budget.json', import.meta.url), 'utf8'));
/** Text gzip cannot shrink below about 3/4 of its length. */
const noise = length => randomBytes(length).toString('base64').slice(0, length);

async function run(files) {
  const dist = await mkdtemp(join(tmpdir(), 'bundle-'));
  await mkdir(join(dist, 'assets'));
  await writeFile(join(dist, 'index.html'), '<script type="module" crossorigin src="/assets/index.js"></script>');
  for (const [name, text] of Object.entries(files)) await writeFile(join(dist, 'assets', name), text);
  const result = spawnSync(process.execPath, [script, dist], { encoding: 'utf8' });
  await rm(dist, { recursive: true });
  return result;
}
const bytes = (result, key) => Number(result.stdout.match(new RegExp(`^${key}: (\\d+)`, 'm'))[1]);

test('counts the entry and its static imports apart from chunks loaded on demand', async () => {
  const big = noise(3000);
  const result = await run({
    'index.js': 'import{a}from"./shared.js";const lazy=()=>import("./screen.js");',
    'shared.js': 'export const a=1;',
    'screen.js': `import{a}from"./index.js";export const b="${big}";`,
  });
  assert.equal(result.status, 0, result.stderr);
  assert.ok(bytes(result, 'javascriptGzipBytes') < 300);
  assert.ok(bytes(result, 'lazyJavascriptGzipBytes') > 1000);
});

test('fails when either group is over its own limit', async () => {
  const over = noise(budget.lazyJavascriptGzipBytes * 3);
  assert.equal((await run({ 'index.js': 'const x=()=>import("./screen.js");', 'screen.js': over })).status, 1);
  assert.equal((await run({ 'index.js': 'import"./shared.js";', 'shared.js': noise(budget.javascriptGzipBytes * 3) })).status, 1);
});
