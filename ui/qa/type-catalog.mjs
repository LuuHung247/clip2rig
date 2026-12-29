// npm run type:catalog  (maintainers; refreshes qa/data/type-catalog.json)
// Every Fontsource font with the scripts (subsets) it covers, its category, weights, styles and
// variable axes, joined with the Google Fonts classification tags (expressive voice, theme,
// classification; 0-100). type:find filters this snapshot offline; type:specimen fetches
// the actual files from the Fontsource CDN when rendering candidates.
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const out = fileURLToPath(new URL('./data/type-catalog.json', import.meta.url));
const FONTS_API = 'https://api.fontsource.org/v1/fonts';
const MAX_TAGS = 8;
const VARIABLE_API = id => `https://api.fontsource.org/v1/variable/${id}`;
const TAGS_CSV = 'https://raw.githubusercontent.com/google/fonts/main/tags/all/families.csv';
const MIN_TAG = 20;
const CONCURRENCY = 8;

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} -> HTTP ${response.status}`);
  return response.json();
}

async function tagsByFamily() {
  const response = await fetch(TAGS_CSV);
  if (!response.ok) throw new Error(`${TAGS_CSV} -> HTTP ${response.status}`);
  const tags = new Map();
  for (const line of (await response.text()).split('\n')) {
    const [family, , tag, raw] = line.split(',');
    const score = Number(raw);
    if (!family || !tag?.startsWith('/') || tag.startsWith('/Quality') || tag.startsWith('/Seasonal') || !(score >= MIN_TAG)) continue;
    const entry = tags.get(family) ?? {};
    entry[tag] = Math.max(entry[tag] ?? 0, Math.round(score));
    tags.set(family, entry);
  }
  return tags;
}

async function axesFor(fonts) {
  const axes = new Map();
  const queue = fonts.filter(font => font.variable);
  await Promise.all(Array.from({ length: CONCURRENCY }, async () => {
    while (queue.length) {
      const font = queue.shift();
      try {
        const data = await json(VARIABLE_API(font.id));
        axes.set(font.id, Object.fromEntries(Object.entries(data.axes ?? {}).map(([axis, range]) => [axis, { min: Number(range.min), max: Number(range.max) }])));
      } catch { axes.set(font.id, {}); }
    }
  }));
  return axes;
}

const [fonts, tags] = await Promise.all([json(FONTS_API), tagsByFamily()]);
const axes = await axesFor(fonts);
const catalog = fonts
  .map(font => ({
    id: font.id, family: font.family, category: font.category, subsets: font.subsets, weights: font.weights, styles: font.styles,
    variable: font.variable ? axes.get(font.id) ?? {} : false, license: font.license,
    tags: Object.fromEntries(Object.entries(tags.get(font.family) ?? {}).sort((a, b) => b[1] - a[1]).slice(0, MAX_TAGS)),
  }))
  .sort((a, b) => a.family.localeCompare(b.family));
mkdirSync(new URL('./data/', import.meta.url), { recursive: true });
writeFileSync(out, JSON.stringify({
  builtAt: new Date().toISOString().slice(0, 10),
  sources: { fonts: FONTS_API, tags: TAGS_CSV, files: 'https://cdn.jsdelivr.net/fontsource/fonts/' },
  fonts: catalog,
}) + '\n');
console.log(`type catalog: ${catalog.length} fonts (${catalog.filter(font => Object.keys(font.tags).length).length} tagged, ${catalog.filter(font => font.variable).length} variable) -> qa/data/type-catalog.json`);
