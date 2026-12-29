import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  TYPE_SOURCES, MIN_TYPE_CANDIDATES, assessGlyphs, familiesFromCss, filterFonts, fontLicenseIssues,
  fontUsage, subsetsForText, typeSignals, typographyIssues,
} from '../support/type.mjs';
import { validateConcept } from '../support/concept.mjs';
import { research, writeFunnel } from './research-fixture.mjs';

// A slice of qa/data/type-catalog.json: Fontsource fonts with the scripts (subsets) they cover,
// joined with Google Fonts classification tags (0-100) and variable axes.
const catalog = [
  { id: 'bangers', family: 'Bangers', subsets: ['latin', 'latin-ext', 'vietnamese'], category: 'display', weights: [400], variable: false, tags: { '/Expressive/Loud': 90, '/Expressive/Playful': 70, '/Theme/Wacky': 40 } },
  { id: 'big-shoulders-stencil', family: 'Big Shoulders Stencil', subsets: ['latin', 'latin-ext', 'vietnamese'], category: 'display', weights: [100, 900], variable: { wght: { min: 100, max: 900 } }, tags: { '/Theme/Stencil': 100, '/Expressive/Rugged': 60 } },
  { id: 'be-vietnam-pro', family: 'Be Vietnam Pro', subsets: ['latin', 'latin-ext', 'vietnamese'], category: 'sans-serif', weights: [400, 700], variable: false, tags: { '/Expressive/Business': 80, '/Sans/Neo Grotesque': 70 } },
  { id: 'roboto-flex', family: 'Roboto Flex', subsets: ['latin', 'latin-ext', 'cyrillic', 'greek', 'vietnamese'], category: 'sans-serif', weights: [100, 1000], variable: { wght: { min: 100, max: 1000 }, wdth: { min: 25, max: 151 } }, tags: { '/Expressive/Competent': 60 } },
  { id: 'patrick-hand', family: 'Patrick Hand', subsets: ['latin', 'latin-ext', 'vietnamese'], category: 'handwriting', weights: [400], variable: false, tags: { '/Script/Handwritten': 90, '/Expressive/Playful': 50 } },
];

test('detects the scripts a text needs instead of assuming one language', () => {
  assert.deepEqual(subsetsForText('Open a new page'), ['latin']);
  assert.deepEqual(subsetsForText('Mở trang mới. Bật thế giới!'), ['latin', 'vietnamese']);
  assert.deepEqual(subsetsForText('Straße, garçon, łódź'), ['latin', 'latin-ext']);
  assert.deepEqual(subsetsForText('Привет, мир'), ['cyrillic']);
  assert.deepEqual(subsetsForText('Καλημέρα'), ['greek']);
  assert.deepEqual(subsetsForText('新しいページを開く'), ['japanese']);
  assert.deepEqual(subsetsForText('새로운 페이지'), ['korean']);
  assert.deepEqual(subsetsForText('ยินดีต้อนรับ'), ['thai']);
  assert.deepEqual(subsetsForText('Comic 漫画 club'), ['chinese-simplified', 'latin']);
});

test('type:find keeps only fonts that cover the scripts of the content', () => {
  assert.deepEqual(filterFonts(catalog, { subsets: ['cyrillic'] }).map(font => font.family), ['Roboto Flex']);
  assert.equal(filterFonts(catalog, { subsets: ['latin', 'vietnamese'] }).length, catalog.length);
  assert.deepEqual(filterFonts(catalog, { subsets: ['japanese'] }), []);
});

test('type:find filters the catalog by category, tag, variable axis and name', () => {
  assert.deepEqual(filterFonts(catalog, { category: 'display' }).map(font => font.family), ['Bangers', 'Big Shoulders Stencil']);
  assert.deepEqual(filterFonts(catalog, { tags: ['playful'] }).map(font => font.family), ['Bangers', 'Patrick Hand']);
  assert.deepEqual(filterFonts(catalog, { tags: ['stencil'] }).map(font => font.family), ['Big Shoulders Stencil']);
  assert.deepEqual(filterFonts(catalog, { axes: ['wdth'] }).map(font => font.family), ['Roboto Flex']);
  assert.deepEqual(filterFonts(catalog, { query: 'hand' }).map(font => font.family), ['Patrick Hand']);
});

test('type:find marks families already used by other projects so the agent can avoid a house font', () => {
  const usage = { 'be vietnam pro': ['gom', 'ngua', 'comic'], bangers: ['comic'] };
  const rows = filterFonts(catalog, { category: 'sans-serif', usage });
  assert.deepEqual(rows.find(row => row.family === 'Be Vietnam Pro').usedBy, ['gom', 'ngua', 'comic']);
  assert.deepEqual(rows.find(row => row.family === 'Roboto Flex').usedBy, []);
});

test('reads font families from CSS declarations, custom properties and @font-face, ignoring generics', () => {
  const css = `
    :root { --display: "Barlow Condensed", Impact, sans-serif; --body: 'Be Vietnam Pro', system-ui, sans-serif; }
    @font-face { font-family: "Comic Ink"; src: url(/fonts/ink.woff2); }
    h1 { font-family: var(--display); }
    .quote { font-family: Georgia, serif; }
    .ui { font: 600 1rem/1.4 "Space Grotesk", sans-serif; }`;
  assert.deepEqual(familiesFromCss(css), ['barlow condensed', 'impact', 'be vietnam pro', 'comic ink', 'georgia', 'space grotesk']);
});

test('counts which sibling projects created from the template use each family', () => {
  const parent = mkdtempSync(join(tmpdir(), 'type-usage-'));
  const project = (name, css, extra = {}) => {
    mkdirSync(join(parent, name, 'src'), { recursive: true });
    writeFileSync(join(parent, name, 'skills.lock.json'), '{}');
    writeFileSync(join(parent, name, 'package.json'), JSON.stringify({ dependencies: extra }));
    writeFileSync(join(parent, name, 'src', 'index.css'), css);
  };
  try {
    project('gom', 'body { font-family: "Be Vietnam Pro", sans-serif }');
    project('ngua', ':root { --body: "Be Vietnam Pro"; --display: Manrope }');
    project('comic', 'h1 { font-family: Bangers }', { '@fontsource/patrick-hand': '5.0.0' });
    project('current', 'body { font-family: "Be Vietnam Pro" }');
    mkdirSync(join(parent, 'not-a-template-project', 'src'), { recursive: true });
    writeFileSync(join(parent, 'not-a-template-project', 'src', 'a.css'), 'body { font-family: Lobster }');
    const usage = fontUsage(parent, 'current');
    assert.deepEqual(usage['be vietnam pro'], ['gom', 'ngua']);
    assert.deepEqual(usage['patrick hand'], ['comic']);
    assert.equal(usage.lobster, undefined);
  } finally {
    rmSync(parent, { recursive: true, force: true });
  }
});

const typography = {
  display: { family: 'Bangers', source: 'catalog', reason: 'Loud hand-lettered caps like comic sound effects' },
  body: { family: 'Roboto Flex', source: 'catalog', reason: 'Readable Vietnamese body with a width axis for captions' },
  candidates: ['Bangers', 'Big Shoulders Stencil', 'Patrick Hand', 'Roboto Flex'],
  specimen: '.agent-local/type/specimen.json',
};

test('the concept records the type direction: display and body, its source, candidates and reasons', () => {
  assert.deepEqual(typographyIssues({ typography }), []);
  assert.ok(typographyIssues({}).some(issue => issue.includes('typography')));
  const few = { typography: { ...typography, candidates: ['Bangers', 'Roboto Flex'] } };
  assert.ok(typographyIssues(few).some(issue => issue.includes(`${MIN_TYPE_CANDIDATES}`)));
  const badSource = { typography: { ...typography, display: { ...typography.display, source: 'ai' } } };
  assert.ok(typographyIssues(badSource).some(issue => issue.includes(TYPE_SOURCES.join('/'))));
  const noReason = { typography: { ...typography, body: { family: 'Roboto Flex', source: 'catalog' } } };
  assert.ok(typographyIssues(noReason).some(issue => issue.includes('reason')));
});

test('a modified OFL font is renamed, names its base font and keeps the license', () => {
  const modified = { typography: { ...typography, display: { family: 'Bangers', base: 'Bangers', source: 'modified', reason: 'Inline cut for the wordmark' } } };
  assert.ok(typographyIssues(modified).some(issue => issue.includes('rename')));
  const renamed = { typography: { ...typography, display: { family: 'BAT Inline', base: 'Bangers', source: 'modified', reason: 'Inline cut', license: 'public/fonts/OFL.txt' } } };
  assert.deepEqual(typographyIssues(renamed), []);
  const unlicensed = { typography: { ...typography, display: { ...renamed.typography.display, license: '' } } };
  assert.ok(typographyIssues(unlicensed).some(issue => issue.includes('license')));
});

test('candidates must be compared in a rendered specimen before choosing', () => {
  const root = mkdtempSync(join(tmpdir(), 'type-specimen-'));
  try {
    assert.ok(typographyIssues({ typography }, { root }).some(issue => issue.includes('type:specimen')));
    mkdirSync(join(root, '.agent-local', 'type'), { recursive: true });
    writeFileSync(join(root, '.agent-local', 'type', 'specimen.json'), JSON.stringify({ candidates: [{ family: 'Bangers' }, { family: 'Roboto Flex' }] }));
    assert.ok(typographyIssues({ typography }, { root }).some(issue => issue.includes('specimen')));
    writeFileSync(join(root, '.agent-local', 'type', 'specimen.json'), JSON.stringify({ candidates: typography.candidates.map(family => ({ family })) }));
    assert.deepEqual(typographyIssues({ typography }, { root }), []);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('typography is a core concept decision in open mode', () => {
  const concept = {
    schemaVersion: 1, mode: 'open', brief: 'Web interface with a comic theme concept', surface: 'narrative',
    register: { level: 'expressive', reason: 'Entertainment' },
    references: [{ source: 'Comics Kingdom', role: 'primary', takeaway: 'Paper ground' }, { source: 'Fonts In Use: comics', role: 'type', takeaway: 'Lettering' }],
    directions: [{ name: 'Paper', thesis: 'Indie comic shop' }, { name: 'Manga', thesis: 'Black and white night' }],
    chosen: { name: 'Paper', reason: 'Fits the brief' },
    research: research(),
    vfx: { signature: 'Speed lines', techniques: ['gsap', 'svg'], load: 'Cover pops', scroll: 'Panels open', interaction: 'VUT on pointer', reducedMotion: 'Static', intro: 'BAT pops then wipes' },
    rounds: [],
  };
  assert.ok(validateConcept(concept).some(issue => issue.includes('typography')));
  assert.deepEqual(validateConcept({ ...concept, typography }), []);
});

test('the critic is told when the chosen faces repeat earlier projects', () => {
  const usage = { 'be vietnam pro': ['gom', 'ngua', 'pickleball'], bangers: [] };
  const signals = typeSignals({ typography: { ...typography, body: { family: 'Be Vietnam Pro', source: 'catalog', reason: 'Vietnamese body' } } }, usage);
  assert.equal(signals.length, 1);
  assert.match(signals[0], /Be Vietnam Pro/);
  assert.match(signals[0], /gom, ngua, pickleball/);
  assert.deepEqual(typeSignals({ typography }, usage), []);
});

test('blocks when shown letters render in a fallback system font instead of the chosen web font, in any script', () => {
  const samples = [
    { selector: 'h1', family: 'Bangers', webFont: true, chars: 'ẶẪỜ', platform: [{ familyName: 'Bangers', isCustomFont: true, glyphCount: 3 }] },
    { selector: '.lede', family: 'Comic Ink', webFont: true, chars: 'ặữ', platform: [{ familyName: 'Comic Ink', isCustomFont: true, glyphCount: 1 }, { familyName: 'DejaVu Sans', isCustomFont: false, glyphCount: 1 }] },
    { selector: '.quote', family: 'Georgia', webFont: false, chars: 'ơ', platform: [{ familyName: 'DejaVu Serif', isCustomFont: false, glyphCount: 1 }] },
    { selector: '.jp', family: 'Dela Gothic One', webFont: true, chars: '漫画', platform: [{ familyName: 'Noto Sans CJK JP', isCustomFont: false, glyphCount: 2 }] },
  ];
  const issues = assessGlyphs(samples);
  assert.equal(issues.length, 2);
  assert.match(issues[1], /\.jp/);
  assert.match(issues[0], /\.lede/);
  assert.match(issues[0], /Comic Ink/);
  assert.match(issues[0], /DejaVu Sans/);
});

test('every directory that ships font files also ships their license', () => {
  const files = ['public/fonts/bangers.woff2', 'public/fonts/OFL.txt', 'src/assets/type/ink.ttf', 'public/brand/logo.svg'];
  const issues = fontLicenseIssues(files);
  assert.equal(issues.length, 1);
  assert.match(issues[0], /src\/assets\/type/);
  assert.deepEqual(fontLicenseIssues(['public/fonts/a.woff2', 'public/fonts/LICENSE.md']), []);
});

import { unknownTags } from '../support/type.mjs';

test('type:find names tags that match nothing and lists the real vocabulary', () => {
  const { unknown, vocabulary } = unknownTags(catalog, ['elegant', 'playful', 'STENCIL']);
  assert.deepEqual(unknown, ['elegant']);
  assert.ok(vocabulary.includes('playful') && vocabulary.includes('stencil') && vocabulary.includes('loud'));
});
