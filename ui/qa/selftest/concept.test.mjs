import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { validateConcept } from '../support/concept.mjs';
import { assessScenes } from '../support/scene-rules.mjs';
import { research, writeFunnel } from './research-fixture.mjs';

const direction = (name, extra = '') => ({
  name, thesis: `Thesis ${name}${extra}`, composition: `Composition ${name}`, typography: `Type ${name}`,
  color: `Color ${name}`, media: `Media ${name}`, motion: `Motion ${name}`, risk: `Risk ${name}`,
});
const scene = (id, archetype, media = 'generated still') => ({
  id, purpose: `Purpose ${id}`, archetype, media, motion: `Motion ${id}`, content: `Content ${id}`,
});
function narrative() {
  return {
    schemaVersion: 1,
    mode: 'guided',
    research: research(), typography: { display: { family: 'Bangers', source: 'catalog', reason: 'Loud display for the brief' }, body: { family: 'Roboto Flex', source: 'catalog', reason: 'Readable Vietnamese body' }, candidates: ['Bangers', 'Big Shoulders Stencil', 'Roboto Flex'] },
    vfx: { signature: 'Embers rise and ignite the headline', techniques: ['gsap timeline', 'canvas particles'], load: 'Title burns in', scroll: 'Pinned chapters scrub snow', interaction: 'Ember cursor trail', reducedMotion: 'Static final frames', intro: 'One ember flares and wipes open into the hero' },
    brief: 'A rider crosses frozen wilderness toward an uncertain tomorrow',
    motionPrinciples: { durations: 'feedback 150ms, entrances 700ms', easing: 'ease-out', style: 'heavy, slow, wind-driven' },
    surface: 'narrative',
    register: { level: 'expressive', reason: 'A cinematic campaign whose job is to make visitors feel the journey' },
    experience: { audience: 'Visitors', feel: 'Cold dread turning into resolve', arc: ['isolation', 'struggle', 'resolve'], memorable: 'Snow that clears as you advance' },
    directions: [direction('Whiteout'), direction('Ledger of scars'), direction('Night march')],
    chosen: { name: 'Whiteout', reason: 'Best expresses the arc' },
    briefSignals: [{ phrase: 'frozen wilderness', expression: 'Snow and fog layers' }, { phrase: 'uncertain tomorrow', expression: 'Dawn that warms late' }],
    overrides: [{ default: 'No dark glow', decision: 'Use ember glow once', reason: 'Brief asks for darkness with a sliver of hope' }],
    scenes: [scene('opening', 'full-bleed media'), scene('trail', 'sticky narrative'), scene('scars', 'editorial column', 'none'), scene('dawn', 'single statement')],
    moments: [
      { id: 'snow', scene: 'opening', kind: 'expressive', trigger: 'scroll', signal: 'frozen wilderness', behavior: 'Snow layer parallax', why: 'Hostile weather', reducedMotion: 'Static frame' },
      { id: 'thaw', scene: 'dawn', kind: 'expressive', trigger: 'scroll', signal: 'uncertain tomorrow', behavior: 'Color warms on reach', why: 'Resolve', reducedMotion: 'Warm state shown' },
    ],
    motionPass: expressiveMotion(),
    rounds: [],
  };
}

function motionItem(layer, trigger, durationMs, target = `${layer} target`) {
  return { target, effect: `${layer} effect on ${target}`, trigger, durationMs, layer };
}
function expressiveMotion() {
  return {
    reducedMotion: 'Entrances appear instantly, signature shows its final frame',
    inventory: [
      motionItem('feedback', 'hover', 180, 'buttons'), motionItem('feedback', 'press', 120, 'cards'),
      motionItem('entrance', 'scroll', 700, 'trail'), motionItem('entrance', 'scroll', 700, 'scars'), motionItem('entrance', 'scroll', 900, 'dawn'),
      motionItem('transition', 'input', 320, 'route tabs'), motionItem('transition', 'scroll', 400, 'header'),
      motionItem('signature', 'scroll', 2400, 'snow'), motionItem('feedback', 'focus', 150, 'links'), motionItem('entrance', 'load', 800, 'hero title'),
    ],
  };
}
function restrainedMotion() {
  return {
    reducedMotion: 'Counters show final values, panels appear without sliding',
    inventory: [
      motionItem('feedback', 'hover', 150, 'table rows'), motionItem('feedback', 'press', 100, 'buttons'),
      motionItem('entrance', 'load', 900, 'KPI count-up'), motionItem('entrance', 'load', 700, 'chart bars grow'),
      motionItem('transition', 'input', 220, 'detail panel slide'), motionItem('transition', 'data', 600, 'updated row highlight'),
    ],
  };
}

test('a complete plan with divergent directions and a varied scene score is accepted', () => {
  assert.deepEqual(validateConcept(narrative()), []);
});

test('fewer than three directions or near-identical directions are rejected', () => {
  const two = narrative(); two.directions.pop();
  assert.ok(validateConcept(two).some(issue => issue.includes('three directions')));
  const same = narrative(); same.directions[2] = { ...direction('Night march'), thesis: same.directions[0].thesis };
  assert.ok(validateConcept(same).some(issue => issue.includes('distinct')));
});

test('a chosen direction must be one of the explored directions', () => {
  const concept = narrative(); concept.chosen.name = 'Something else';
  assert.ok(validateConcept(concept).some(issue => issue.includes('chosen')));
});

test('repeated consecutive archetypes and text-only narratives are rejected', () => {
  const concept = narrative();
  concept.scenes = [scene('a', 'Split', 'none'), scene('b', 'split', 'none'), scene('c', 'split', 'none'), scene('d', 'grid', 'none')];
  const issues = validateConcept(concept);
  assert.ok(issues.some(issue => issue.includes('consecutive')));
  assert.ok(issues.some(issue => issue.includes('distinct archetypes')));
  assert.ok(issues.some(issue => issue.includes('visual media')));
});

test('workspace surfaces need region priority and states, not cinematic variety', () => {
  const concept = narrative();
  concept.surface = 'workspace';
  concept.scenes = [
    { ...scene('alerts', 'queue', 'none'), priority: 'primary', states: ['live', 'stale'] },
    { ...scene('detail', 'queue', 'none'), priority: 'secondary', states: ['empty', 'loaded'] },
  ];
  concept.register = { level: 'restrained', reason: 'Analysts triage under pressure' };
  concept.moments = [{ id: 'arrive', scene: 'alerts', kind: 'functional', behavior: 'New alert slides in without moving focus', why: 'Freshness', reducedMotion: 'Instant insert with highlight' }];
  assert.deepEqual(validateConcept(concept), []);
  delete concept.scenes[1].states;
  assert.ok(validateConcept(concept).some(issue => issue.includes('states')));
});

test('moments must belong to a declared scene', () => {
  const concept = narrative(); concept.moments[0].scene = 'missing';
  assert.ok(validateConcept(concept).some(issue => issue.includes('unknown scene')));
});

test('completion requires a slice critique round before a full round, with no open weaknesses', () => {
  const root = mkdtempSync(join(tmpdir(), 'ui-concept-'));
  try {
    mkdirSync(join(root, 'qa/evidence'), { recursive: true });
    writeFileSync(join(root, 'qa/evidence/slice.png'), 'png');
    writeFileSync(join(root, 'qa/evidence/full.png'), 'png');
    writeFunnel(root);
    mkdirSync(join(root, '.agent-local/type'), { recursive: true });
    writeFileSync(join(root, '.agent-local/type/specimen.json'), JSON.stringify({ candidates: [{ family: 'Bangers' }, { family: 'Big Shoulders Stencil' }, { family: 'Roboto Flex' }] }));
    const concept = narrative();
    assert.ok(validateConcept(concept, { root, stage: 'complete' }).some(issue => issue.includes('slice')));
    const weakness = (status, extra = {}) => ({ scene: 'opening', issue: 'Title fights the image', fix: 'Move title to quiet sky', status, ...extra });
    concept.rounds = [
      { stage: 'slice', artifacts: ['qa/evidence/slice.png'], weaknesses: [weakness('fixed'), weakness('fixed'), weakness('open')] },
      { stage: 'full', artifacts: ['qa/evidence/full.png'], weaknesses: [] },
    ];
    assert.ok(validateConcept(concept, { root, stage: 'complete' }).some(issue => issue.includes('open')));
    concept.rounds[0].weaknesses[2] = weakness('accepted');
    assert.ok(validateConcept(concept, { root, stage: 'complete' }).some(issue => issue.includes('reason')));
    concept.rounds[0].weaknesses[2] = weakness('accepted', { reason: 'Kept on purpose for tension' });
    assert.deepEqual(validateConcept(concept, { root, stage: 'complete' }), []);
    concept.rounds[0].weaknesses = [weakness('fixed')];
    assert.ok(validateConcept(concept, { root, stage: 'complete' }).some(issue => issue.includes('at least 3')));
    concept.rounds[0].weaknesses = [weakness('fixed'), weakness('fixed'), weakness('fixed')];
    concept.rounds[1].artifacts = ['qa/evidence/missing.png'];
    assert.ok(validateConcept(concept, { root, stage: 'complete' }).some(issue => issue.includes('missing artifact')));
  } finally { rmSync(root, { recursive: true, force: true }); }
});

const sig = overrides => ({ columns: 2, mediaRatio: 0.4, bg: 'rgb(10, 10, 10)|none', align: 'left', headingSize: 64, height: 1, hasVisual: true, ...overrides });
function render(scenes, moments = [], extra = {}) {
  return { viewports: [{ name: 'desktop', width: 1440, scenes, moments, infiniteUnderReduce: [], ...extra }] };
}

test('rendered scenes that look the same back to back are reported', () => {
  const concept = narrative();
  const scenes = [
    { id: 'opening', signature: sig({ columns: 1, mediaRatio: 0.9 }) },
    { id: 'trail', signature: sig() },
    { id: 'scars', signature: sig({ headingSize: 66, hasVisual: false, mediaRatio: 0.38 }) },
    { id: 'dawn', signature: sig({ columns: 1, align: 'center', bg: 'rgb(200, 120, 60)|none' }) },
  ];
  const moments = [{ id: 'snow', found: true, animated: true }, { id: 'thaw', found: true, animated: true }];
  const issues = assessScenes(concept, render(scenes, moments));
  assert.ok(issues.some(issue => issue.includes('trail') && issue.includes('scars')));
  concept.allowSimilar = [{ scenes: ['trail', 'scars'], reason: 'Deliberate diptych' }];
  assert.deepEqual(assessScenes(concept, render(scenes, moments)), []);
});

test('missing scenes, undeclared scenes, claimed media and dead moments are reported', () => {
  const concept = narrative();
  const scenes = [
    { id: 'opening', signature: sig({ hasVisual: false, mediaRatio: 0 }) },
    { id: 'trail', signature: sig({ columns: 3 }) },
    { id: 'extra', signature: sig({ columns: 1, align: 'center' }) },
  ];
  const moments = [{ id: 'snow', found: true, animated: false }, { id: 'thaw', found: false, animated: false }];
  const issues = assessScenes(concept, render(scenes, moments, { infiniteUnderReduce: ['.ticker'] }));
  for (const expected of ['scars', 'dawn', 'extra', 'opening', 'snow', 'thaw', '.ticker']) {
    assert.ok(issues.some(issue => issue.includes(expected)), `missing report for ${expected}: ${issues.join(' | ')}`);
  }
});

test('workspace surfaces are not penalized for consistent regions', () => {
  const concept = narrative();
  concept.surface = 'workspace';
  concept.scenes = [
    { ...scene('alerts', 'queue', 'none'), priority: 'primary', states: ['live', 'stale'] },
    { ...scene('detail', 'panel', 'none'), priority: 'secondary', states: ['empty', 'loaded'] },
  ];
  concept.register = { level: 'restrained', reason: 'Analysts triage under pressure' };
  concept.moments = [{ id: 'arrive', scene: 'alerts', kind: 'functional', behavior: 'Slide in', why: 'Freshness', reducedMotion: 'Instant' }];
  const scenes = [{ id: 'alerts', signature: sig({ hasVisual: false }) }, { id: 'detail', signature: sig({ hasVisual: false }) }];
  assert.deepEqual(assessScenes(concept, render(scenes, [{ id: 'arrive', found: true, animated: true }])), []);
});

// Register: the agent decides how expressive the interface should be, with a reason.
function restrainedService() {
  return {
    ...narrative(),
    brief: 'Public service portal where citizens file medical claims online',
    register: { level: 'restrained', reason: 'Citizens under stress complete a legal health task; trust and clarity outrank spectacle' },
    scenes: [scene('intro', 'editorial column', 'none'), scene('steps', 'editorial column', 'none'), scene('form', 'conversion form', 'none'), scene('help', 'editorial column', 'none')],
    moments: [],
  };
}

test('a register level with a reason is required', () => {
  const concept = narrative(); delete concept.register;
  assert.ok(validateConcept(concept).some(issue => issue.includes('register')));
  concept.register = { level: 'loud', reason: 'x' };
  assert.ok(validateConcept(concept).some(issue => issue.includes('register')));
});

test('restrained interfaces need no motion, media or archetype variety', () => {
  assert.deepEqual(validateConcept(restrainedService()), []);
});

test('restrained interfaces reject expressive moments but allow functional feedback', () => {
  const concept = restrainedService();
  concept.moments = [{ id: 'saved', scene: 'form', kind: 'functional', behavior: 'Inline confirmation after save', why: 'Users must know the record was stored', reducedMotion: 'Same, without fade' }];
  assert.deepEqual(validateConcept(concept), []);
  concept.moments.push({ id: 'parallax', scene: 'intro', kind: 'expressive', behavior: 'Hero parallax', why: 'Looks nice', reducedMotion: 'Static' });
  assert.ok(validateConcept(concept).some(issue => issue.includes('restrained')));
});

test('expressive interfaces need at least one expressive moment; balanced needs one moment of any kind', () => {
  const concept = narrative();
  concept.moments = concept.moments.map(moment => ({ ...moment, kind: 'functional' }));
  assert.ok(validateConcept(concept).some(issue => issue.includes('expressive moment')));
  concept.register = { level: 'balanced', reason: 'Product marketing for a regulated bank' };
  concept.moments = [concept.moments[0]];
  assert.deepEqual(validateConcept(concept), []);
  concept.moments = [];
  assert.ok(validateConcept(concept).some(issue => issue.includes('moment')));
});

test('moment kind must be expressive, functional or instant', () => {
  const concept = narrative(); concept.moments[0].kind = 'sparkle';
  assert.ok(validateConcept(concept).some(issue => issue.includes('kind')));
});

test('instant moments only need to exist in the rendered page', () => {
  const concept = restrainedService();
  concept.moments = [{ id: 'filter', scene: 'steps', kind: 'instant', behavior: 'Filter applies immediately', why: 'Frequent task', reducedMotion: 'Same' }];
  const scenes = concept.scenes.map(item => ({ id: item.id, signature: sig({ hasVisual: false, mediaRatio: 0 }) }));
  assert.deepEqual(assessScenes(concept, render(scenes, [{ id: 'filter', found: true, animated: false }])), []);
});

test('restrained pages are not penalized for consistent, text-led sections', () => {
  const concept = restrainedService();
  const scenes = concept.scenes.map(item => ({ id: item.id, signature: sig({ hasVisual: false, mediaRatio: 0 }) }));
  assert.deepEqual(assessScenes(concept, render(scenes, [])), []);
});

test('expressive moments must name the brief signal they carry and a trigger', () => {
  const concept = narrative();
  concept.moments[0].signal = 'something the brief never said';
  delete concept.moments[1].trigger;
  const issues = validateConcept(concept);
  assert.ok(issues.some(issue => issue.includes('snow') && issue.includes('briefSignals')));
  assert.ok(issues.some(issue => issue.includes('thaw') && issue.includes('trigger')));
});

test('an expressive register cannot rest on page-load entrances alone', () => {
  const concept = narrative();
  concept.moments = concept.moments.map(moment => ({ ...moment, trigger: 'load' }));
  assert.ok(validateConcept(concept).some(issue => issue.includes('entrance')));
  concept.moments[1].trigger = 'pointer';
  assert.deepEqual(validateConcept(concept), []);
});

test('a numbered eyebrow heading formula repeated across scenes is flagged on narrative pages', () => {
  const concept = narrative();
  const device = 'eyebrow+num|multi';
  const scenes = [
    { id: 'opening', signature: sig({ columns: 1, mediaRatio: 0.9, headingDevice: 'bare|single' }) },
    { id: 'trail', signature: sig({ columns: 2, mediaRatio: 0.4, headingDevice: device }) },
    { id: 'scars', signature: sig({ columns: 3, mediaRatio: 0, bg: 'rgb(240, 240, 240)|none', headingDevice: device }) },
    { id: 'dawn', signature: sig({ columns: 1, mediaRatio: 0.6, align: 'center', headingSize: 120, headingDevice: device }) },
  ];
  const moments = [{ id: 'snow', found: true, animated: true }, { id: 'thaw', found: true, animated: true }];
  const issues = assessScenes(concept, render(scenes, moments));
  assert.ok(issues.some(issue => issue.includes('heading') && issue.includes('trail')));
  const varied = scenes.map((item, index) => ({ ...item, signature: { ...item.signature, headingDevice: ['bare|single', 'eyebrow|multi', 'bare|multi', 'eyebrow+accent|single'][index] } }));
  assert.deepEqual(assessScenes(concept, render(varied, moments)), []);
});

test('repeated heading devices are fine on restrained pages', () => {
  const concept = restrainedService();
  const scenes = concept.scenes.map(item => ({ id: item.id, signature: sig({ headingDevice: 'eyebrow+num|single' }) }));
  assert.ok(!assessScenes(concept, render(scenes, [])).some(issue => issue.includes('heading')));
});

test('a two-line heading with an accent second line on most scenes is flagged even when eyebrows vary', () => {
  const concept = narrative();
  const devices = ['bare+accent|multi', 'eyebrow+accent|multi', 'bare+accent|multi', 'bare|single'];
  const scenes = concept.scenes.map((item, index) => ({ id: item.id, signature: sig({ columns: index + 1, mediaRatio: index * 0.3, bg: `rgb(${index}, 0, 0)|none`, headingDevice: devices[index] }) }));
  const moments = [{ id: 'snow', found: true, animated: true }, { id: 'thaw', found: true, animated: true }];
  assert.ok(assessScenes(concept, render(scenes, moments)).some(issue => issue.includes('accent')));
});

test('completion requires a motion pass: an inventory of chosen effects sized to the register', () => {
  const concept = narrative();
  const motionIssues = () => validateConcept(concept, { stage: 'complete' }).filter(issue => issue.toLowerCase().includes('motion'));
  assert.deepEqual(motionIssues(), []);
  delete concept.motionPass;
  assert.ok(motionIssues().some(issue => issue.includes('motionPass')));
  concept.motionPass = { reducedMotion: 'Static', inventory: expressiveMotion().inventory.slice(0, 4) };
  assert.ok(motionIssues().some(issue => issue.includes('at least 10')));
  concept.motionPass = expressiveMotion();
  concept.motionPass.inventory = concept.motionPass.inventory.map(item => (item.layer === 'signature' ? { ...item, layer: 'entrance' } : item));
  assert.ok(motionIssues().some(issue => issue.includes('signature')));
  assert.deepEqual(validateConcept(concept), validateConcept({ ...concept, motionPass: undefined }), 'plan stage ignores the motion pass');
});

test('serious registers still need feedback and a data entrance, but no signature spectacle or slow feedback', () => {
  const concept = restrainedService();
  concept.motionPass = restrainedMotion();
  const motionIssues = () => validateConcept(concept, { stage: 'complete' }).filter(issue => issue.toLowerCase().includes('motion'));
  assert.deepEqual(motionIssues(), []);
  concept.motionPass.inventory = concept.motionPass.inventory.filter(item => item.layer !== 'entrance').concat([motionItem('feedback', 'hover', 150, 'links'), motionItem('feedback', 'focus', 150, 'inputs')]);
  assert.ok(motionIssues().some(issue => issue.includes('entrance')));
  concept.motionPass = restrainedMotion();
  concept.motionPass.inventory[0] = motionItem('feedback', 'hover', 600, 'table rows');
  assert.ok(motionIssues().some(issue => issue.includes('400ms')));
  concept.motionPass = restrainedMotion();
  concept.motionPass.inventory.push(motionItem('signature', 'scroll', 2000, 'parallax hero'));
  assert.ok(motionIssues().some(issue => issue.includes('signature')));
});

test('after the motion pass, a static page is flagged: controls without feedback and scenes that never move', () => {
  const concept = narrative();
  const scenes = concept.scenes.map((item, index) => ({ id: item.id, signature: sig({ columns: index + 1, mediaRatio: index * 0.3, bg: `rgb(${index}, 9, 9)|none`, headingDevice: 'bare|single' }) }));
  const moments = [{ id: 'snow', found: true, animated: true }, { id: 'thaw', found: true, animated: true }];
  const still = { interactive: 20, withTransition: 4, hoverSampled: 8, hoverChanged: 1, animatedScenes: ['opening'] };
  const issues = assessScenes(concept, render(scenes, moments, { motion: still }));
  assert.ok(issues.some(issue => issue.includes('feedback')));
  assert.ok(issues.some(issue => issue.includes('hover')));
  assert.ok(issues.some(issue => issue.includes('scroll')));
  const alive = { interactive: 20, withTransition: 18, hoverSampled: 8, hoverChanged: 7, animatedScenes: ['opening', 'trail', 'dawn'] };
  assert.ok(!assessScenes(concept, render(scenes, moments, { motion: alive })).some(issue => issue.includes('motion')));
  const before = { ...concept, motionPass: undefined };
  assert.ok(!assessScenes(before, render(scenes, moments, { motion: still })).some(issue => issue.includes('motion')), 'not enforced before the motion pass');
});

test('a restrained page needs feedback and one data entrance, not scene choreography', () => {
  const concept = restrainedService();
  concept.motionPass = restrainedMotion();
  const scenes = concept.scenes.map(item => ({ id: item.id, signature: sig({}) }));
  const quiet = { interactive: 12, withTransition: 11, hoverSampled: 6, hoverChanged: 5, animatedScenes: ['form'] };
  assert.ok(!assessScenes(concept, render(scenes, [], { motion: quiet })).some(issue => issue.includes('motion')));
  const frozen = { ...quiet, animatedScenes: [] };
  assert.ok(assessScenes(concept, render(scenes, [], { motion: frozen })).some(issue => issue.includes('motion')));
});

import { spawnSync } from 'node:child_process';

// UI code cannot render before the concept passes: npm run dev and build run this gate first,
// so a fast model cannot skip research, type and VFX decisions and go straight to code.
test('dev and build stay locked while a started concept does not pass, and are free without one', () => {
  const gate = projectRoot => spawnSync(process.execPath, ['qa/concept.mjs', 'gate'], { env: { ...process.env, CONCEPT_ROOT: projectRoot }, encoding: 'utf8' });
  const projectRoot = mkdtempSync(join(tmpdir(), 'concept-gate-'));
  try {
    assert.equal(gate(projectRoot).status, 0, 'no concept: plain code work is not blocked');
    mkdirSync(join(projectRoot, '.agent-local'), { recursive: true });
    writeFileSync(join(projectRoot, '.agent-local/concept.json'), JSON.stringify({ schemaVersion: 1, mode: 'open', brief: 'TODO' }));
    const locked = gate(projectRoot);
    assert.equal(locked.status, 1);
    assert.match(locked.stderr, /concept:check/);
  } finally {
    rmSync(projectRoot, { recursive: true, force: true });
  }
});
