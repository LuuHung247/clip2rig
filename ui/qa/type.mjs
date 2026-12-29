// npm run type:find -- [words] [--tag playful,loud] [--category display] [--axis wdth] [--subset cyrillic] [--text "<copy>"] [--limit 30]
// npm run type:specimen -- --text "<real headline>" [--body "<real paragraph>"] "Family A" "Family B" "Family C" [...]
//
// find: filters qa/data/type-catalog.json (every Fontsource font, its scripts, Google Fonts
//   voice/theme tags, variable axes). Required scripts come from --subset, else from --text,
//   else from the concept brief; they are detected from real text, never assumed. Families
//   already used by sibling projects are marked so you can tell a choice from a habit.
// specimen: sets your real headline and paragraph in each candidate with files from the
//   Fontsource CDN, checks which letters fall back to a system font, and writes
//   .agent-local/type/specimen.png plus specimen.json (the receipt concept:check reads).
import { chromium } from '@playwright/test';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { platformFonts } from './support/browser-probe.mjs';
import { filterFonts, fontUsage, SPECIMEN_RECEIPT, subsetsForText, unknownTags } from './support/type.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const catalog = JSON.parse(readFileSync(new URL('./data/type-catalog.json', import.meta.url), 'utf8')).fonts;
const FONT_API = id => `https://api.fontsource.org/v1/fonts/${id}`;
const DEFAULT_LIMIT = 30;
const SPECIMEN_WIDTH = 1440;
const HEAVY_WEIGHT = 700;
const REGULAR_WEIGHT = 400;

function parseArgs(argv) {
  const options = { words: [] };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg.startsWith('--')) options[arg.slice(2)] = argv[index + 1] ?? '';
    if (arg.startsWith('--')) index += 1;
    else options.words.push(arg);
  }
  return options;
}

const list = value => String(value ?? '').split(',').map(item => item.trim()).filter(Boolean);
const shortTag = tag => tag.split('/').pop().toLowerCase();

function conceptText() {
  const path = join(root, '.agent-local/concept.json');
  if (!existsSync(path)) return '';
  try { return JSON.parse(readFileSync(path, 'utf8')).brief ?? ''; } catch { return ''; }
}

function requiredSubsets(options) {
  if (options.subset) return { subsets: list(options.subset), from: '--subset' };
  if (options.text) return { subsets: subsetsForText(options.text), from: '--text' };
  const brief = conceptText();
  return brief ? { subsets: subsetsForText(brief), from: 'concept brief' } : { subsets: [], from: 'none (pass --text with your real copy)' };
}

function find(options) {
  const { subsets, from } = requiredSubsets(options);
  const usage = fontUsage(dirname(root.replace(/\/$/, '')), basename(root.replace(/\/$/, '')));
  const rows = filterFonts(catalog, {
    category: options.category, subsets, tags: list(options.tag), axes: list(options.axis), query: options.words.join(' '), usage,
  });
  const { unknown, vocabulary } = unknownTags(catalog, list(options.tag));
  if (unknown.length) console.log(`Unknown tag(s): ${unknown.join(', ')}. Use the catalog vocabulary: ${vocabulary.join(', ')}\n`);
  const limit = Number(options.limit) || DEFAULT_LIMIT;
  console.log(`Scripts required: ${subsets.join(', ') || 'any'} (from ${from}). ${rows.length} fonts match; showing ${Math.min(limit, rows.length)}.`);
  console.log('Tags: voice (playful, loud, rugged, vintage, calm, sophisticated, futuristic...), theme (stencil, inline, distressed, woodtype, brush, pixel, art deco...), class (geometric, humanist, didone, slab, handwritten...).\n');
  for (const font of rows.slice(0, limit)) {
    const tags = Object.entries(font.tags ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([tag, value]) => `${shortTag(tag)} ${value}`).join(', ');
    const range = font.variable ? `variable ${Object.keys(font.variable).join('/') || 'wght'}` : `weights ${font.weights.join('/')}`;
    const used = font.usedBy.length ? `  USED IN ${font.usedBy.join(', ')}` : '';
    console.log(`${font.family} [${font.category}] ${range}; ${tags || 'untagged'}; ${font.license}${used}`);
  }
  console.log('\nNext: npm run type:specimen -- --text "<real headline>" --body "<real paragraph>" "<family>" "<family>" "<family>"');
}

const nearest = (weights, target) => weights.reduce((best, weight) => (Math.abs(weight - target) < Math.abs(best - target) ? weight : best), weights[0]);

async function faceRules(font, subsets) {
  const response = await fetch(FONT_API(font.id));
  if (!response.ok) throw new Error(`${font.family}: Fontsource API HTTP ${response.status}`);
  const data = await response.json();
  const weights = [...new Set([nearest(font.weights, REGULAR_WEIGHT), nearest(font.weights, HEAVY_WEIGHT)])];
  const rules = [];
  for (const weight of weights) {
    for (const subset of subsets) {
      const url = data.variants?.[weight]?.normal?.[subset]?.url?.woff2;
      if (!url) continue;
      rules.push(`@font-face{font-family:"${font.family}";font-weight:${weight};src:url(${url}) format("woff2");unicode-range:${data.unicodeRange?.[subset] ?? 'U+0-10FFFF'};}`);
    }
  }
  return { rules, weights };
}

const escapeHtml = value => String(value).replace(/[&<>"]/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[char]);

function specimenHtml(candidates, headline, body) {
  const cards = candidates.map((item, index) => {
    const [regular, heavy] = [item.weights[0], item.weights.at(-1)];
    const family = `font-family:"${item.font.family}",monospace`;
    return `<section><p class="label">${index + 1}. ${escapeHtml(item.font.family)} · ${item.font.category} · ${item.weights.join('/')}</p>
      <h1 style='${family};font-weight:${heavy}'>${escapeHtml(headline)}</h1>
      <h2 style='${family};font-weight:${regular};text-transform:uppercase'>${escapeHtml(headline)}</h2>
      <p class="body" style='${family};font-weight:${regular}'>${escapeHtml(body)}</p>
      <span data-probe="${index}-h" class="probe" style='${family};font-weight:${heavy}'>${escapeHtml(item.chars)}</span>
      <span data-probe="${index}-u" class="probe" style='${family};font-weight:${heavy};text-transform:uppercase'>${escapeHtml(item.chars)}</span>
      <span data-probe="${index}-r" class="probe" style='${family};font-weight:${regular}'>${escapeHtml(item.chars)}</span></section>`;
  }).join('\n');
  return `<!doctype html><meta charset="utf-8"><style>${candidates.flatMap(item => item.rules).join('\n')}
    body{margin:0;padding:40px 56px;background:#f6f4ef;color:#111;width:${SPECIMEN_WIDTH - 112}px}
    section{border-top:1px solid #0003;padding:24px 0 32px}
    .label{font:600 14px/1.4 monospace;margin:0 0 12px;color:#555}
    h1{font-size:76px;line-height:1.05;margin:0 0 12px}
    h2{font-size:34px;line-height:1.15;margin:0 0 14px}
    .body{font-size:19px;line-height:1.55;max-width:68ch;margin:0}
    .probe{position:absolute;left:-9999px;top:0;font-size:40px}</style>${cards}`;
}

async function specimen(options) {
  const families = options.words;
  const headline = options.text;
  const body = options.body || headline;
  if (!headline || families.length < 2) {
    console.error('Usage: npm run type:specimen -- --text "<real headline>" [--body "<real paragraph>"] "Family A" "Family B" "Family C"');
    process.exit(1);
  }
  const subsets = [...new Set([...subsetsForText(`${headline} ${body}`), 'latin'])];
  const chars = [...new Set(`${headline}${body}`.normalize('NFC'))].filter(char => /[\p{L}\p{M}]/u.test(char)).join('');
  const candidates = [];
  for (const name of families) {
    const font = catalog.find(item => item.family.toLowerCase() === name.toLowerCase());
    if (!font) { console.error(`Not in the catalog: ${name} (npm run type:find -- ${name})`); process.exit(1); }
    const missing = subsets.filter(subset => !font.subsets.includes(subset));
    candidates.push({ font, chars, missing, ...(await faceRules(font, subsets.filter(subset => font.subsets.includes(subset)))) });
  }
  const outDir = join(root, dirname(SPECIMEN_RECEIPT));
  mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: SPECIMEN_WIDTH, height: 900 } });
    await page.setContent(specimenHtml(candidates, headline, body), { waitUntil: 'networkidle' });
    await page.evaluate(() => document.fonts.ready);
    const used = await platformFonts(page, '[data-probe]', 'data-probe');
    await page.screenshot({ path: join(outDir, 'specimen.png'), fullPage: true });
    const results = candidates.map((item, index) => {
      const fonts = ['h', 'u', 'r'].flatMap(kind => used[`${index}-${kind}`] ?? []);
      const fallback = [...new Set(fonts.filter(font => !font.isCustomFont && font.glyphCount > 0).map(font => font.familyName))];
      return { family: item.font.family, id: item.font.id, category: item.font.category, weights: item.weights, missingSubsets: item.missing, fallback, coverage: fallback.length || item.missing.length ? 'fallback' : 'ok' };
    });
    writeFileSync(join(root, SPECIMEN_RECEIPT), JSON.stringify({ recordedAt: new Date().toISOString(), text: headline, body, subsets, image: join(dirname(SPECIMEN_RECEIPT), 'specimen.png'), candidates: results }, null, 2) + '\n');
    console.log(`Specimen for scripts ${subsets.join(', ')}: ${join(dirname(SPECIMEN_RECEIPT), 'specimen.png')} (open it and compare voice, rhythm, diacritics or script shapes).`);
    for (const item of results) {
      const note = item.coverage === 'ok' ? 'all shown letters covered' : `falls back${item.fallback.length ? ` to ${item.fallback.join(', ')}` : ''}${item.missingSubsets.length ? `; no ${item.missingSubsets.join(', ')} subset` : ''}`;
      console.log(`  - ${item.family} (${item.weights.join('/')}): ${note}`);
    }
  } finally {
    await browser.close();
  }
}

const [command, ...rest] = process.argv.slice(2);
const options = parseArgs(rest);
if (command === 'find') find(options);
else if (command === 'specimen') await specimen(options);
else { console.error('Usage: node qa/type.mjs find|specimen ...'); process.exit(1); }
