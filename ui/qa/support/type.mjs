// Typography decisions with evidence, the way a designer picks type: filter a catalog by the
// voice the concept needs, set the real headline in several candidates, choose with a reason.
// The catalog (qa/data/type-catalog.json) is every Fontsource font with the scripts (subsets)
// it covers, joined with Google Fonts classification tags. The scripts a page needs are read
// from its real text, never assumed. Only objective failures block: missing
// decisions, no rendered comparison, fallback glyphs, missing licenses. Whether a face fits
// the brief or is a house habit is for the critic, fed by typeSignals.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';

export const TYPE_SOURCES = ['catalog', 'modified', 'lettering', 'system'];
export const MIN_TYPE_CANDIDATES = 3;
export const SPECIMEN_RECEIPT = '.agent-local/type/specimen.json';
const MIN_TAG_SCORE = 40;
const HOUSE_FONT_PROJECTS = 2;
const MAX_SCAN_FILES = 400;

const text = value => typeof value === 'string' && value.trim().length > 0;
const key = family => String(family ?? '').trim().toLowerCase();

// Fontsource subset names, detected per letter from the text the page will actually show.
const SCRIPT_RANGES = [
  ['vietnamese', /[\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01A0\u01A1\u01AF\u01B0\u1EA0-\u1EF9]/u],
  ['latin', /[A-Za-z\u00C0-\u00FF]/u],
  ['latin-ext', /[\u0100-\u024F\u1E00-\u1EFF]/u],
  ['cyrillic', /[\u0400-\u052F]/u],
  ['greek', /[\u0370-\u03FF\u1F00-\u1FFF]/u],
  ['kana', /[\u3040-\u30FF]/u],
  ['korean', /[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]/u],
  ['han', /[\u3400-\u4DBF\u4E00-\u9FFF]/u],
  ['thai', /[\u0E00-\u0E7F]/u],
  ['arabic', /[\u0600-\u06FF]/u],
  ['hebrew', /[\u0590-\u05FF]/u],
  ['devanagari', /[\u0900-\u097F]/u],
];

export function subsetsForText(sample) {
  const found = new Set();
  for (const char of String(sample ?? '').normalize('NFC')) {
    if (!/[\p{L}\p{M}]/u.test(char)) continue;
    const match = SCRIPT_RANGES.find(([, range]) => range.test(char));
    if (match) found.add(match[0]);
  }
  if (found.has('han')) {
    found.delete('han');
    if (!found.has('kana') && !found.has('korean')) found.add('chinese-simplified');
  }
  if (found.has('kana')) { found.delete('kana'); found.add('japanese'); }
  return [...found].sort();
}

export function filterFonts(catalog, { category, subsets = [], tags = [], axes = [], query, usage = {}, minTag = MIN_TAG_SCORE } = {}) {
  const terms = tags.map(key).filter(Boolean);
  const scored = [];
  for (const font of catalog) {
    if (category && font.category !== category) continue;
    if (!subsets.every(subset => (font.subsets ?? []).includes(subset))) continue;
    if (query && !key(font.family).includes(key(query))) continue;
    if (axes.length && !axes.every(axis => font.variable && font.variable[axis])) continue;
    let score = 0;
    let matchesAll = true;
    for (const term of terms) {
      const hits = Object.entries(font.tags ?? {}).filter(([tag, value]) => key(tag).includes(term) && value >= minTag);
      if (!hits.length) { matchesAll = false; break; }
      score += Math.max(...hits.map(([, value]) => value));
    }
    if (!matchesAll) continue;
    scored.push({ ...font, score, usedBy: usage[key(font.family)] ?? [] });
  }
  return scored.sort((a, b) => b.score - a.score || a.family.localeCompare(b.family));
}

const GENERIC = new Set(['serif', 'sans-serif', 'monospace', 'cursive', 'fantasy', 'system-ui', 'ui-sans-serif', 'ui-serif',
  'ui-monospace', 'ui-rounded', 'emoji', 'math', 'fangsong', '-apple-system', 'blinkmacsystemfont', 'inherit', 'initial', 'unset', 'revert']);
const FAMILY_TOKEN = /^[a-z][a-z0-9 -]*$/;
const LOOKS_LIKE_FONT_LIST = /["']|\b(serif|sans-serif|monospace|system-ui|cursive)\b/i;

function familiesFromList(value) {
  return value.split(',').map(part => key(part.replace(/["']/g, ''))).filter(name => FAMILY_TOKEN.test(name) && !GENERIC.has(name));
}

// Families named in CSS: font-family, the font shorthand and font-list custom properties.
export function familiesFromCss(css) {
  const found = [];
  const declaration = /(--[\w-]+|font-family|font)\s*:\s*([^;{}]+)/gi;
  for (const [, property, raw] of css.matchAll(declaration)) {
    let value = raw.trim();
    if (value.includes('var(')) continue;
    if (property.startsWith('--') && !LOOKS_LIKE_FONT_LIST.test(value)) continue;
    if (property.toLowerCase() === 'font') {
      const quoted = value.search(/["']/);
      value = quoted >= 0 ? value.slice(quoted) : value.split(/\s+/).filter(token => !/\d/.test(token)).join(' ');
    }
    for (const name of familiesFromList(value)) if (!found.includes(name)) found.push(name);
  }
  return found;
}

function stylesheets(dir, out = []) {
  if (!existsSync(dir) || out.length >= MAX_SCAN_FILES) return out;
  for (const entry of readdirSync(dir)) {
    if (entry === 'node_modules' || entry.startsWith('.')) continue;
    const path = join(dir, entry);
    const stat = statSync(path);
    if (stat.isDirectory()) stylesheets(path, out);
    else if (/\.(css|scss)$/.test(entry)) out.push(path);
  }
  return out;
}

function projectFamilies(dir) {
  const families = new Set();
  const sources = [...stylesheets(join(dir, 'src')), join(dir, 'index.html')].filter(path => existsSync(path));
  for (const path of sources) for (const name of familiesFromCss(readFileSync(path, 'utf8'))) families.add(name);
  try {
    const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));
    for (const dep of Object.keys({ ...pkg.dependencies, ...pkg.devDependencies })) {
      const id = dep.match(/^@fontsource(?:-variable)?\/(.+)$/)?.[1];
      if (id) families.add(id.replace(/-/g, ' '));
    }
  } catch { /* no package.json */ }
  return families;
}

// Family -> other projects (created from this template) in the same parent folder using it.
export function fontUsage(parentDir, selfName) {
  const usage = {};
  if (!existsSync(parentDir)) return usage;
  for (const name of readdirSync(parentDir).sort()) {
    const dir = join(parentDir, name);
    if (name === selfName || !existsSync(join(dir, 'skills.lock.json')) || !statSync(dir).isDirectory()) continue;
    for (const family of projectFamilies(dir)) (usage[family] ??= []).push(name);
  }
  return usage;
}

function checkFace(role, face, issues) {
  if (!face || !text(face.family) || !TYPE_SOURCES.includes(face.source) || !text(face.reason)) {
    issues.push(`typography.${role} needs family, source (${TYPE_SOURCES.join('/')}) and a reason tied to the concept`);
    return;
  }
  if (face.source !== 'modified') return;
  if (!text(face.base) || key(face.base) === key(face.family)) {
    issues.push(`typography.${role}: a modified OFL font must rename the family (OFL Reserved Font Names) and name its base font`);
  }
  if (!text(face.license)) issues.push(`typography.${role}: a modified font must ship its license file (path in license)`);
}

function checkSpecimen(typography, root, issues) {
  const receipt = resolve(root, SPECIMEN_RECEIPT);
  const command = 'npm run type:specimen -- --text "<your real headline>" "Family A" "Family B" "Family C"';
  if (!existsSync(receipt)) {
    issues.push(`Compare type candidates in a rendered specimen before choosing: ${command}, then open the PNG`);
    return;
  }
  let rendered = [];
  try { rendered = (JSON.parse(readFileSync(receipt, 'utf8')).candidates ?? []).map(item => key(item.family)); } catch { /* unreadable */ }
  const compared = (typography.candidates ?? []).filter(family => rendered.includes(key(family)));
  if (compared.length < MIN_TYPE_CANDIDATES) {
    issues.push(`The specimen shows ${compared.length} of the listed candidates; render at least ${MIN_TYPE_CANDIDATES} of them with the real headline (${command})`);
  }
}

export function typographyIssues(concept, { root } = {}) {
  const typography = concept?.typography;
  if (!typography || typeof typography !== 'object') {
    return ['typography needs display and body faces with source and reason, plus the candidates you compared (npm run type:find, then npm run type:specimen)'];
  }
  const issues = [];
  checkFace('display', typography.display, issues);
  checkFace('body', typography.body, issues);
  const candidates = new Set((Array.isArray(typography.candidates) ? typography.candidates : []).filter(text).map(key));
  if (candidates.size < MIN_TYPE_CANDIDATES) {
    issues.push(`typography.candidates needs at least ${MIN_TYPE_CANDIDATES} families compared for this concept (found ${candidates.size})`);
  }
  if (root && candidates.size >= MIN_TYPE_CANDIDATES) checkSpecimen(typography, root, issues);
  return issues;
}

export function typeSignals(concept, usage, minProjects = HOUSE_FONT_PROJECTS) {
  const signals = [];
  for (const role of ['display', 'body']) {
    const family = concept?.typography?.[role]?.family;
    const projects = usage[key(family)] ?? [];
    if (text(family) && projects.length >= minProjects) {
      signals.push(`Typography: "${family}" (${role}) is already used in ${projects.join(', ')}; the critic judges whether it is a house habit or the right call for this brief`);
    }
  }
  return signals;
}

// Samples from the rendered page: the non-ASCII letters of an element set in its own font, with
// the platform fonts Chromium actually used (CSS.getPlatformFontsForNode).
export function assessGlyphs(samples) {
  const issues = [];
  for (const sample of samples) {
    if (!sample.webFont) continue;
    const fallback = (sample.platform ?? []).filter(font => !font.isCustomFont && font.glyphCount > 0);
    if (!fallback.length) continue;
    issues.push(`Letters in ${sample.selector} (${sample.chars}) render in ${fallback.map(font => font.familyName).join(', ')} instead of ${sample.family}; choose a face that covers this script at this weight, or load the missing subset`);
  }
  return issues;
}

const FONT_FILE = /\.(woff2?|ttf|otf)$/i;
const LICENSE_FILE = /(licen[cs]e|ofl|copying)/i;

export function fontLicenseIssues(files) {
  const byDir = new Map();
  for (const file of files) {
    const dir = dirname(file);
    const entry = byDir.get(dir) ?? { fonts: 0, license: false };
    if (FONT_FILE.test(file)) entry.fonts += 1;
    else if (LICENSE_FILE.test(file.slice(dir.length + 1))) entry.license = true;
    byDir.set(dir, entry);
  }
  return [...byDir].filter(([, entry]) => entry.fonts && !entry.license)
    .map(([dir]) => `Font files in ${dir} have no license file next to them (OFL.txt or LICENSE)`);
}

// Tags the catalog does not know (agents guess words like "elegant"), plus the real vocabulary.
export function unknownTags(catalog, tags) {
  const vocabulary = [...new Set(catalog.flatMap(font => Object.keys(font.tags ?? {}).map(tag => tag.split('/').pop().toLowerCase())))].sort();
  const unknown = tags.map(key).filter(term => term && !vocabulary.some(word => word.includes(term)));
  return { unknown, vocabulary };
}
