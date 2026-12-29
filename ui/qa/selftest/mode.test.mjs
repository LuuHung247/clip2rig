import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { conceptSignals, designMode, validateConcept } from '../support/concept.mjs';
import { assessScenesByMode } from '../support/scene-rules.mjs';
import { readingIssues, READING_MAP } from '../support/reading.mjs';
import { research, writeFunnel } from './research-fixture.mjs';

// Open mode: hard gates only for what is objectively wrong; design heuristics become
// signals for the critic so a capable agent can freestyle. Guided mode keeps every check.
const references = [
  { source: 'https://carbondesignsystem.com/data-visualization/dashboards/', role: 'primary', takeaway: 'Dashboard layout and data states' },
  { source: 'Shopify Admin inventory screens', role: 'field', takeaway: 'Per-location stock and transfer flow' },
];

function openConcept() {
  return {
    schemaVersion: 1,
    mode: 'open',
    research: research(), typography: { display: { family: 'Bangers', source: 'catalog', reason: 'Loud display for the brief' }, body: { family: 'Roboto Flex', source: 'catalog', reason: 'Readable Vietnamese body' }, candidates: ['Bangers', 'Big Shoulders Stencil', 'Roboto Flex'] },
    vfx: { signature: 'Embers rise and ignite the headline', techniques: ['gsap timeline', 'canvas particles'], load: 'Title burns in', scroll: 'Pinned chapters scrub snow', interaction: 'Ember cursor trail', reducedMotion: 'Static final frames', intro: 'One ember flares and wipes open into the hero' },
    brief: 'A stock dashboard for a chain of grocery stores',
    surface: 'workspace',
    register: { level: 'restrained', reason: 'Staff use it daily and stock errors have consequences' },
    directions: [{ name: 'Stock ledger', thesis: 'The table is the centre' }, { name: 'Dispatch desk', thesis: 'Alerts drive the work' }],
    chosen: { name: 'Stock ledger', reason: 'Fast and correct lookup' },
    references,
    rounds: [],
  };
}

test('open mode is the default and blocks only the core decisions', () => {
  const concept = openConcept();
  delete concept.mode;
  assert.equal(designMode(concept), 'open');
  assert.deepEqual(validateConcept(concept), []);
  assert.ok(conceptSignals(concept).length > 0, 'missing scenes, moments and experience still surface as signals');
  concept.references = [references[0]];
  assert.ok(validateConcept(concept).some(issue => issue.includes('references')));
  concept.references = [{ source: 'x', takeaway: '' }, { source: '', takeaway: 'y' }];
  assert.ok(validateConcept(concept).some(issue => issue.includes('references')));
});

test('open mode still needs a real choice between at least two directions', () => {
  const concept = openConcept();
  concept.directions = [concept.directions[0]];
  assert.ok(validateConcept(concept).some(issue => issue.includes('direction')));
});

test('open mode completion needs a critique loop but no motion inventory quota', () => {
  const root = mkdtempSync(join(tmpdir(), 'open-'));
  try {
    mkdirSync(join(root, 'qa/evidence'), { recursive: true });
    writeFileSync(join(root, 'qa/evidence/a.png'), 'png');
    mkdirSync(join(root, '.agent-local/refs/carbondesignsystem.com-data-visualization-dashboards'), { recursive: true });
    writeFileSync(join(root, '.agent-local/refs/carbondesignsystem.com-data-visualization-dashboards/ref.json'), '{}');
    writeFunnel(root);
    mkdirSync(join(root, '.agent-local/type'), { recursive: true });
    writeFileSync(join(root, '.agent-local/type/specimen.json'), JSON.stringify({ candidates: [{ family: 'Bangers' }, { family: 'Big Shoulders Stencil' }, { family: 'Roboto Flex' }] }));
    const concept = openConcept();
    assert.ok(validateConcept(concept, { root, stage: 'complete' }).some(issue => issue.includes('slice')));
    concept.rounds = [
      { stage: 'slice', artifacts: ['qa/evidence/a.png'], weaknesses: [{ scene: 'table', issue: 'Rows too dense', fix: 'More padding', status: 'fixed' }] },
      { stage: 'full', artifacts: ['qa/evidence/a.png'], weaknesses: [] },
    ];
    assert.deepEqual(validateConcept(concept, { root, stage: 'complete' }), []);
    assert.ok(conceptSignals(concept, { root, stage: 'complete' }).some(issue => issue.includes('motionPass')));
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('guided mode keeps every check blocking', () => {
  const concept = { ...openConcept(), mode: 'guided' };
  assert.ok(validateConcept(concept).length > 0);
  assert.deepEqual(conceptSignals(concept), []);
});

test('rendered heuristics are signals in open mode, loops under reduced motion still block', () => {
  const concept = { ...openConcept(), surface: 'narrative', register: { level: 'expressive', reason: 'Campaign' }, scenes: [{ id: 'a' }, { id: 'b' }] };
  const signature = { columns: 2, mediaRatio: 0.4, bg: 'x|none', align: 'left', headingSize: 60, height: 1, hasVisual: true, headingDevice: 'eyebrow+num|multi' };
  const render = { viewports: [{ name: 'desktop', width: 1440, scenes: [{ id: 'a', signature }, { id: 'b', signature }, { id: 'c', signature }], moments: [], infiniteUnderReduce: ['.ticker'] }] };
  const open = assessScenesByMode(concept, render);
  assert.ok(open.blocking.some(issue => issue.includes('.ticker')));
  assert.ok(open.signals.some(issue => issue.includes('nearly the same layout')));
  assert.ok(!open.blocking.some(issue => issue.includes('nearly the same layout')));
  const guided = assessScenesByMode({ ...concept, mode: 'guided' }, render);
  assert.ok(guided.blocking.some(issue => issue.includes('nearly the same layout')));
});

test('the core reading is required in every mode; later phases only in guided mode', () => {
  const root = mkdtempSync(join(tmpdir(), 'open-read-'));
  try {
    const file = READING_MAP.concept.all[0];
    mkdirSync(join(root, file, '..'), { recursive: true });
    writeFileSync(join(root, file), '# guide\n');
    assert.ok(readingIssues(root, openConcept(), ['concept']).some(issue => issue.includes('design:read -- concept')));
    assert.deepEqual(readingIssues(root, openConcept(), ['build', 'motion', 'finish']), []);
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('in open mode a static page shows up as motion signals for the critic', () => {
  const concept = { ...openConcept(), scenes: [{ id: 'a' }] };
  const signature = { columns: 1, mediaRatio: 0, bg: 'x|none', align: 'left', headingSize: 30, height: 1, hasVisual: false, headingDevice: 'bare|single' };
  const motion = { interactive: 43, withTransition: 0, hoverSampled: 7, hoverChanged: 5, animatedScenes: [] };
  const result = assessScenesByMode(concept, { viewports: [{ name: 'desktop', width: 1440, scenes: [{ id: 'a', signature }], moments: [], motion, infiniteUnderReduce: [] }] });
  assert.ok(result.signals.some(signal => signal.includes('0/43')));
  assert.deepEqual(result.blocking, []);
});

test('references name their role: exactly one primary direction, the rest borrow narrow details', () => {
  const concept = openConcept();
  concept.references = references.map(item => ({ ...item, role: 'pattern' }));
  assert.ok(validateConcept(concept).some(issue => issue.includes('primary')));
  concept.references = references.map(item => ({ ...item, role: 'primary' }));
  assert.ok(validateConcept(concept).some(issue => issue.includes('primary')));
  concept.references = [references[0], { ...references[1], role: 'vibes' }];
  assert.ok(validateConcept(concept).some(issue => issue.includes('role')));
});

test('a primary reference given as a URL must be measured with design:ref before UI code', () => {
  const root = mkdtempSync(join(tmpdir(), 'primary-ref-'));
  try {
    const concept = openConcept();
    assert.ok(validateConcept(concept, { root }).some(issue => issue.includes('design:ref')));
    const dir = join(root, '.agent-local/refs/carbondesignsystem.com-data-visualization-dashboards');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'ref.json'), '{}');
    writeFunnel(root);
    mkdirSync(join(root, '.agent-local/type'), { recursive: true });
    writeFileSync(join(root, '.agent-local/type/specimen.json'), JSON.stringify({ candidates: [{ family: 'Bangers' }, { family: 'Big Shoulders Stencil' }, { family: 'Roboto Flex' }] }));
    assert.deepEqual(validateConcept(concept, { root }), []);
    concept.references = [{ ...references[0], source: 'IBM Carbon dashboards guidance' }, references[1]];
    assert.deepEqual(validateConcept(concept, { root }), [], 'named sources without a URL need no own measurement');
    rmSync(dir, { recursive: true, force: true });
    assert.ok(validateConcept(concept, { root }).some(issue => issue.includes('Measure every shortlisted')), 'shortlisted urls stay measured');
  } finally { rmSync(root, { recursive: true, force: true }); }
});
