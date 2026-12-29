import { readdir, readFile } from 'node:fs/promises';
import { join, posix, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const root = resolve(process.argv[2] ?? fileURLToPath(new URL('../dist/', import.meta.url)));
// The reasons stand beside the numbers, in bundle-budget.json.
const budget = JSON.parse(await readFile(new URL('./bundle-budget.json', import.meta.url), 'utf8'));
const size = async path => gzipSync(await readFile(join(root, path))).length;
const all = (await readdir(root, { recursive: true })).map(path => path.replaceAll('\\', '/'));
const scripts = all.filter(path => path.endsWith('.js'));
if (!scripts.length) throw new Error('Missing production JavaScript. Run the production build first.');

// At start: what index.html loads, and everything that imports statically. `import(...)` is on demand.
const html = await readFile(join(root, 'index.html'), 'utf8');
const atStart = new Set([...html.matchAll(/<script[^>]*\ssrc="\/?([^"]+\.js)"/g)].map(match => match[1]));
if (!atStart.size) throw new Error('index.html loads no script.');
for (const path of atStart) {
  const text = await readFile(join(root, path), 'utf8');
  for (const [, from] of text.matchAll(/(?:\bfrom|\bimport)\s*["'](\.{1,2}\/[^"']+\.js)["']/g)) {
    const found = posix.join(posix.dirname(path), from);
    if (scripts.includes(found)) atStart.add(found);
  }
}

const total = async paths => (await Promise.all(paths.map(size))).reduce((sum, bytes) => sum + bytes, 0);
const totals = {
  javascriptGzipBytes: await total(scripts.filter(path => atStart.has(path))),
  lazyJavascriptGzipBytes: await total(scripts.filter(path => !atStart.has(path))),
  cssGzipBytes: await total(all.filter(path => path.endsWith('.css'))),
};
for (const [key, bytes] of Object.entries(totals)) {
  const limit = budget[key];
  if (!Number.isSafeInteger(limit) || limit <= 0) throw new Error(`Invalid budget: ${key}`);
  console.log(`${key}: ${bytes} / ${limit} bytes`);
  if (bytes > limit) process.exitCode = 1;
}
