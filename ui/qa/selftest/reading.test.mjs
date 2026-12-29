import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { readingPlan, paginate, recordPage, readingIssues, READING_MAP } from '../support/reading.mjs';

function project() {
  const root = mkdtempSync(join(tmpdir(), 'reading-'));
  const all = new Set();
  for (const phase of Object.values(READING_MAP)) for (const list of Object.values(phase)) for (const file of list) all.add(file);
  for (const file of all) {
    mkdirSync(join(root, file, '..'), { recursive: true });
    writeFileSync(join(root, file), `# ${file}\n` + 'line of guidance\n'.repeat(400));
  }
  return root;
}

const notes = files => Array.from({ length: 5 }, (_, index) => ({ rule: `Apply rule ${index} to this brief`, source: files[index % files.length] }));

test('reading notes must distil at least five rules with a source from the phase', () => {
  const root = project();
  try {
    const concept = { mode: 'guided', register: { level: 'restrained' }, surface: 'workspace' };
    const plan = readingPlan(root, 'build', concept);
    const pages = paginate(root, plan);
    for (let index = 1; index <= pages.length; index += 1) recordPage(root, plan, index, pages.length);
    concept.readingNotes = { build: [{ rule: 'Short', source: 'somewhere-else.md' }] };
    assert.ok(readingIssues(root, concept, ['build']).some(issue => issue.includes('readingNotes.build')));
    concept.readingNotes = { build: notes(plan.files) };
    assert.deepEqual(readingIssues(root, concept, ['build']), []);
  } finally { rmSync(root, { recursive: true, force: true }); }
});

const expressive = { mode: 'guided', register: { level: 'expressive' }, surface: 'narrative' };
const restrained = { mode: 'guided', register: { level: 'restrained' }, surface: 'workspace' };

test('the build and motion reading lists follow the register', () => {
  const root = project();
  try {
    const loud = readingPlan(root, 'build', expressive).files;
    const calm = readingPlan(root, 'build', restrained).files;
    assert.ok(calm.some(file => file.includes('harden')));
    assert.ok(loud.some(file => file.includes('typography')) && calm.some(file => file.includes('typography')));
    const loudMotion = readingPlan(root, 'motion', expressive).files;
    const calmMotion = readingPlan(root, 'motion', restrained).files;
    assert.ok(loudMotion.some(file => file.includes('ambient-section-particles')) && !calmMotion.some(file => file.includes('ambient-section-particles')));
    assert.ok(calmMotion.some(file => file.includes('gsap-scrolltrigger')), 'every register learns GSAP motion, since motion is mandatory');
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('pages stay under the size limit and cover every line once', () => {
  const root = project();
  try {
    const plan = readingPlan(root, 'concept', expressive);
    const pages = paginate(root, plan, 8000);
    assert.ok(pages.length > 1);
    for (const page of pages) assert.ok(page.text.length <= 8000 + 400);
    const total = pages.map(page => page.text).join('').split('line of guidance').length - 1;
    assert.equal(total, plan.files.length * 400);
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('a phase counts as read only when every page was printed for the current files and register', () => {
  const root = project();
  try {
    const concept = { ...expressive };
    assert.ok(readingIssues(root, concept, ['concept']).some(issue => issue.includes('design:read -- concept')));
    const plan = readingPlan(root, 'concept', concept);
    const pages = paginate(root, plan);
    for (let index = 0; index < pages.length - 1; index += 1) recordPage(root, plan, index + 1, pages.length);
    assert.ok(readingIssues(root, concept, ['concept']).some(issue => issue.includes('page')));
    recordPage(root, plan, pages.length, pages.length);
    assert.ok(readingIssues(root, concept, ['concept']).some(issue => issue.includes('readingNotes')));
    concept.readingNotes = { concept: notes(plan.files) };
    assert.deepEqual(readingIssues(root, concept, ['concept']), []);
    writeFileSync(join(root, plan.files[0]), '# changed guidance\n');
    assert.ok(readingIssues(root, concept, ['concept']).some(issue => issue.includes('changed')));
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('changing the register after reading requires reading the new build list', () => {
  const root = project();
  try {
    const plan = readingPlan(root, 'build', expressive);
    const pages = paginate(root, plan);
    for (let index = 1; index <= pages.length; index += 1) recordPage(root, plan, index, pages.length);
    assert.deepEqual(readingIssues(root, { ...expressive, readingNotes: { build: notes(plan.files) } }, ['build']), []);
    assert.ok(readingIssues(root, restrained, ['build']).length > 0);
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('a code-only checkout without the agent bundle is not gated', () => {
  const root = mkdtempSync(join(tmpdir(), 'reading-empty-'));
  try {
    assert.deepEqual(readingIssues(root, expressive, ['concept', 'build', 'finish']), []);
  } finally { rmSync(root, { recursive: true, force: true }); }
});


// Craft references: copy tells for every page, cinematic moments and effects for expressive
// pages, product-UI cards and micro-interactions for business pages.
test('required reading routes craft references by register: copy for all, cinematic for expressive, product UI for business', () => {
  const T = '.agents/skills/design-craft/references';
  assert.ok(READING_MAP.concept.all.includes(`${T}/copy-tells.md`));
  for (const file of ['moments.md', 'effects-creative.md']) assert.ok(READING_MAP.motion.expressive.includes(`${T}/${file}`), file);
  for (const file of ['cards.md', 'motion.md']) assert.ok(READING_MAP.motion.restrained.includes(`${T}/${file}`), file);
  assert.ok(!READING_MAP.motion.restrained.includes(`${T}/moments.md`), 'no cinematic moments forced on a task page');
});
