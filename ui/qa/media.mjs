// npm run media:ref -- <image url | page url> [...]
// Collects real reference photographs into .agent-local/media-refs/ (with sources.json) so a
// generated image can be grounded in life: open them with view_image, then generate with
// imagegen from at least two references. A page url saves its largest visible image. These are
// study material kept local; ship only generated, client or licensed (credited) images.
import { chromium } from '@playwright/test';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const dir = `${root}.agent-local/media-refs/`;
const MAX_URLS = 20;
const LOAD_TIMEOUT_MS = 30000;
const SETTLE_MS = 1500;
const urls = process.argv.slice(2).filter(arg => /^https?:\/\//.test(arg)).slice(0, MAX_URLS);
if (!urls.length) { console.error('Usage: npm run media:ref -- <image or page urls>'); process.exit(1); }
mkdirSync(dir, { recursive: true });
const slug = url => {
  const parsed = new URL(url);
  return `${parsed.hostname.replace(/^www\./, '')}-${parsed.pathname.split('/').filter(Boolean).pop() ?? 'image'}`
    .replace(/\.(jpe?g|png|webp|avif|gif)$/i, '').replace(/[^a-z0-9.-]+/gi, '-').toLowerCase().slice(0, 70);
};
const EXT = { 'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp', 'image/avif': 'avif', 'image/gif': 'gif' };

async function largestImage(browser, url, base) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: LOAD_TIMEOUT_MS });
    await page.waitForTimeout(SETTLE_MS);
    let best = null;
    for (const handle of await page.$$('img')) {
      const box = await handle.boundingBox();
      if (box && box.width * box.height > (best?.area ?? 0)) best = { handle, area: box.width * box.height };
    }
    if (!best) throw new Error('no visible image on the page');
    const file = `${base}.png`;
    await best.handle.screenshot({ path: `${dir}${file}` });
    return file;
  } finally {
    await page.close();
  }
}

const log = existsSync(`${dir}sources.json`) ? JSON.parse(readFileSync(`${dir}sources.json`, 'utf8')) : [];
let browser = null;
for (const url of urls) {
  try {
    const base = slug(url);
    const response = await fetch(url, { headers: { 'user-agent': 'Mozilla/5.0 (reference study)' } });
    const type = (response.headers.get('content-type') ?? '').split(';')[0];
    let file;
    if (response.ok && EXT[type]) {
      file = `${base}.${EXT[type]}`;
      writeFileSync(`${dir}${file}`, Buffer.from(await response.arrayBuffer()));
    } else {
      browser ??= await chromium.launch();
      file = await largestImage(browser, url, base);
    }
    log.push({ url, file: `.agent-local/media-refs/${file}`, fetchedAt: new Date().toISOString() });
    console.log(`saved .agent-local/media-refs/${file}  <- ${url}`);
  } catch (error) {
    console.error(`could not fetch ${url}: ${error.message.split('\n')[0]}`);
  }
}
await browser?.close();
writeFileSync(`${dir}sources.json`, JSON.stringify(log, null, 2) + '\n');
console.log('Open each with view_image, then generate from at least two of them; list them in concept media.assets[].refs.');
