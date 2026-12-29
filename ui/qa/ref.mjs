// npm run design:ref -- --scan <url> [<url> ...]   skim a longlist (up to 40 per call)
// npm run design:ref -- <url> [<url> ...]          measure a shortlist (up to 8 per call)
// The reference funnel (docs/design/references.md): search wide, scan the longlist into one
// numbered contact sheet (.agent-local/refs/contact-sheet.png) to skim, then measure the
// shortlist: desktop/mid/mobile frames plus type, palette, spacing, layout and motion in
// .agent-local/refs/<site>/ref.json. Both steps append to .agent-local/refs/funnel.json, the
// receipt concept:check reads. Study the logic of a reference, do not copy its look.
import { chromium } from '@playwright/test';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { feedback } from './support/browser-probe.mjs';
import { refSlug, summarizeRef } from './support/ref-summary.mjs';
import { FUNNEL_RECEIPT, mergeFunnel, readFunnel } from './support/ref-funnel.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const MAX_URLS = 8;
const MAX_SCAN_URLS = 40;
const SCAN_CONCURRENCY = 4;
const SCAN_SETTLE_MS = 1500;
const SHEET_COLUMNS = 4;
const LOAD_TIMEOUT_MS = 30000;
const SETTLE_MS = 2000;
const SCROLL_PROBE_MS = 160;
const MAX_NODES = 2500;
const scanMode = process.argv.includes('--scan');
const urls = [...new Set(process.argv.slice(2).filter(arg => /^https?:\/\//.test(arg)))].slice(0, scanMode ? MAX_SCAN_URLS : MAX_URLS);
if (!urls.length) {
  console.error(`Usage: npm run design:ref -- --scan <urls, up to ${MAX_SCAN_URLS}>  |  npm run design:ref -- <urls, up to ${MAX_URLS}>`);
  process.exit(1);
}
const refsDir = `${root}.agent-local/refs/`;
const saveFunnel = (stage, entries) => {
  mkdirSync(refsDir, { recursive: true });
  writeFileSync(`${root}${FUNNEL_RECEIPT}`, JSON.stringify(mergeFunnel(readFunnel(root), stage, entries), null, 2) + '\n');
};

// Runs in the page: text runs, painted colors, gaps and content width.
function measure(maxNodes) {
  const visible = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const text = [];
  const colors = [];
  const gaps = [];
  const nodes = [...document.body.querySelectorAll('*')].slice(0, maxNodes);
  for (const el of nodes) {
    if (!visible(el)) continue;
    const s = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const area = r.width * r.height;
    const ownText = [...el.childNodes].some(node => node.nodeType === 3 && node.textContent.trim().length > 2);
    if (ownText) {
      const heading = /^H[1-6]$/.test(el.tagName) || el.getAttribute('role') === 'heading';
      text.push({ family: s.fontFamily, size: Math.round(parseFloat(s.fontSize)), weight: Number(s.fontWeight) || 400, area, heading });
      colors.push({ value: s.color, area: area * 0.3, kind: 'text' });
    }
    if (s.backgroundColor && !['rgba(0, 0, 0, 0)', 'transparent'].includes(s.backgroundColor)) colors.push({ value: s.backgroundColor, area, kind: 'background' });
    for (const value of [s.rowGap, s.columnGap, s.paddingTop, s.marginBottom]) {
      const px = parseFloat(value);
      if (px > 0 && px < 400) gaps.push(px);
    }
  }
  const body = getComputedStyle(document.body).backgroundColor;
  if (body && body !== 'rgba(0, 0, 0, 0)') colors.push({ value: body, area: window.innerWidth * document.documentElement.scrollHeight * 0.5, kind: 'background' });
  const paragraphs = [...document.querySelectorAll('p, h1, h2')].filter(visible).map(el => el.parentElement.getBoundingClientRect().width).sort((a, b) => a - b);
  const contentWidth = paragraphs.length ? Math.round(paragraphs[Math.floor(paragraphs.length / 2)]) : null;
  return { text, colors, gaps, contentWidth, viewport: window.innerWidth };
}

const runningAnimations = () => document.getAnimations().filter(animation => animation.playState === 'running').map(animation => {
  const target = animation.effect?.target;
  return target ? `${target.tagName}.${String(target.className).slice(0, 40)}` : 'unknown';
});

async function walk(page) {
  const moving = new Set(await page.evaluate(runningAnimations));
  let animations = moving.size;
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  const step = await page.evaluate(() => window.innerHeight * 0.8);
  for (let y = 0; y < height; y += step) {
    await page.evaluate(top => window.scrollTo(0, top), y);
    await page.waitForTimeout(SCROLL_PROBE_MS);
    const now = await page.evaluate(runningAnimations);
    animations += now.length;
    now.forEach(item => moving.add(item));
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  return { movingOnScroll: moving.size, animations };
}

async function capture(browser, url) {
  const slug = refSlug(url);
  const dir = `${root}.agent-local/refs/${slug}/`;
  mkdirSync(dir, { recursive: true });
  const desktop = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await desktop.newPage();
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: LOAD_TIMEOUT_MS });
  await page.waitForTimeout(SETTLE_MS);
  await page.screenshot({ path: `${dir}desktop.png` });
  const scroll = await walk(page);
  await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight * 0.4));
  await page.waitForTimeout(600);
  await page.screenshot({ path: `${dir}desktop-mid.png` });
  await page.evaluate(() => window.scrollTo(0, 0));
  const raw = await page.evaluate(measure, MAX_NODES);
  const hover = await feedback(page);
  await desktop.close();
  const mobile = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });
  const mobilePage = await mobile.newPage();
  await mobilePage.goto(url, { waitUntil: 'domcontentloaded', timeout: LOAD_TIMEOUT_MS });
  await mobilePage.waitForTimeout(SETTLE_MS);
  await mobilePage.screenshot({ path: `${dir}mobile.png` });
  await mobile.close();
  const summary = summarizeRef({ ...raw, motion: { ...hover, ...scroll } });
  writeFileSync(`${dir}ref.json`, JSON.stringify({ url, capturedAt: new Date().toISOString(), summary }, null, 2) + '\n');
  return { slug, summary };
}

// Longlist: one viewport frame per site, fast, in parallel, then a numbered contact sheet.
async function scanOne(browser, url) {
  const slug = refSlug(url);
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  try {
    const page = await context.newPage();
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: LOAD_TIMEOUT_MS });
    await page.waitForTimeout(SCAN_SETTLE_MS);
    mkdirSync(`${refsDir}_scan/`, { recursive: true });
    await page.screenshot({ path: `${refsDir}_scan/${slug}.jpg`, type: 'jpeg', quality: 55 });
    return { url, slug, title: (await page.title()).slice(0, 80) };
  } finally {
    await context.close();
  }
}

async function contactSheet(browser) {
  const items = (readFunnel(root)?.scanned ?? []).filter(item => existsSync(`${refsDir}_scan/${item.slug}.jpg`));
  const cells = items.map((item, index) => `<figure><img src="data:image/jpeg;base64,${readFileSync(`${refsDir}_scan/${item.slug}.jpg`).toString('base64')}"><figcaption>${index + 1}. ${item.slug}</figcaption></figure>`).join('');
  const page = await browser.newPage({ viewport: { width: 1800, height: 900 } });
  await page.setContent(`<!doctype html><style>body{margin:0;padding:16px;background:#222;color:#eee;font:13px monospace;display:grid;grid-template-columns:repeat(${SHEET_COLUMNS},1fr);gap:14px}figure{margin:0}img{width:100%;display:block;border:1px solid #555}figcaption{padding:4px 0}</style>${cells}`, { waitUntil: 'load' });
  await page.screenshot({ path: `${refsDir}contact-sheet.png`, fullPage: true });
  await page.close();
  return items.length;
}

async function scan(browser) {
  const queue = [...urls];
  const done = [];
  await Promise.all(Array.from({ length: SCAN_CONCURRENCY }, async () => {
    while (queue.length) {
      const url = queue.shift();
      try { done.push(await scanOne(browser, url)); } catch (error) { console.error(`  could not scan ${url}: ${error.message.split('\n')[0]}`); }
    }
  }));
  saveFunnel('scanned', done);
  const total = await contactSheet(browser);
  console.log(`Scanned ${done.length}/${urls.length}. Longlist now ${total} sites: .agent-local/refs/contact-sheet.png (numbered). Skim it, shortlist the strongest for the brief, then measure them: npm run design:ref -- <shortlist urls>`);
  return done.length ? 0 : 1;
}

async function measureAll(browser) {
  let failed = 0;
  const measured = [];
  for (const url of urls) {
    try {
      const { slug, summary } = await capture(browser, url);
      measured.push({ url, slug });
      const { type, palette, spacing, layout, motion } = summary;
      console.log(`\n${url}\n  saved .agent-local/refs/${slug}/ (desktop.png, desktop-mid.png, mobile.png, ref.json)`);
      console.log(`  type: body ${type.body?.family ?? '?'} ${type.body?.size ?? '?'}px, heading ${type.heading?.family ?? '?'}, scale ${type.scale.join('/')}, heading/body ${type.ratio ?? '?'}x`);
      console.log(`  palette: ${palette.map(item => `${item.value} ${Math.round(item.share * 100)}%`).join(', ')}`);
      console.log(`  spacing: base ${spacing.base ?? '?'}px, common ${spacing.common.slice(0, 5).join('/')}; content ${layout.contentWidth ?? '?'}px (${layout.contentShare ?? '?'} of width)`);
      console.log(`  motion: feedback ${motion.feedbackShare ?? '?'}, hover ${motion.hoverShare ?? '?'}, elements moving on scroll ${motion.movingOnScroll}`);
    } catch (error) {
      failed += 1;
      console.error(`\n${url}\n  could not capture: ${error.message.split('\n')[0]}`);
    }
  }
  saveFunnel('measured', measured);
  console.log('\nJudge each against the brief and record research.shortlist { url, kind, verdict, why }; keep the few that answer your questions as references { source, role, takeaway, avoid }.');
  return failed === urls.length ? 1 : 0;
}

const browser = await chromium.launch();
let code = 0;
try {
  code = scanMode ? await scan(browser) : await measureAll(browser);
} finally {
  await browser.close();
}
process.exit(code);
