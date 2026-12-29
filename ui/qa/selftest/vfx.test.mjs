import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assessVfx, VFX_RULES } from '../support/vfx-rules.mjs';
import { validateConcept } from '../support/concept.mjs';

// Measurements come from qa/scan.mjs: changed-pixel ratios between two frames taken on load,
// on each scene's arrival and around the signature [data-vfx] element.
const alive = {
  load: { changed: 0.18 },
  arrivals: [{ id: 'trail', changed: 0.09 }, { id: 'scars', changed: 0.05 }, { id: 'dawn', changed: 0.12 }],
  vfx: [{ id: 'embers', changed: 0.07 }],
  feedback: { interactive: 20, withTransition: 17 },
};

test('a page with an orchestrated load, moving scenes, a live signature effect and feedback passes', () => {
  assert.deepEqual(assessVfx(alive), []);
});

test('a static page fails every motion and VFX rule, in any mode', () => {
  const still = {
    load: { changed: 0.001 },
    arrivals: [{ id: 'trail', changed: 0 }, { id: 'scars', changed: 0.002 }, { id: 'dawn', changed: 0 }],
    vfx: [],
    feedback: { interactive: 20, withTransition: 3 },
  };
  const issues = assessVfx(still).join('\n');
  assert.match(issues, /loads/);
  assert.match(issues, /0\/3 scenes/);
  assert.match(issues, /data-vfx/);
  assert.match(issues, /feedback/);
});

test('a declared signature effect that renders frozen is reported', () => {
  const frozen = { ...alive, vfx: [{ id: 'embers', changed: 0 }] };
  assert.ok(assessVfx(frozen).some(issue => issue.includes('embers') && issue.includes('barely moves')));
});

test('half of the scenes after the opening must animate as they arrive', () => {
  const some = { ...alive, arrivals: [{ id: 'a', changed: 0.08 }, { id: 'b', changed: 0 }, { id: 'c', changed: 0 }, { id: 'd', changed: 0 }] };
  assert.ok(assessVfx(some).some(issue => issue.includes('1/4 scenes')));
  assert.equal(VFX_RULES.arrivalShare, 0.5);
});

test('the concept must decide the motion and VFX language up front, in open and guided mode', () => {
  const concept = {
    schemaVersion: 1, mode: 'open', research: research(), typography: { display: { family: 'Bangers', source: 'catalog', reason: 'Loud display for the brief' }, body: { family: 'Roboto Flex', source: 'catalog', reason: 'Readable Vietnamese body' }, candidates: ['Bangers', 'Big Shoulders Stencil', 'Roboto Flex'] }, brief: 'A man on horseback in the frozen cold',
    surface: 'narrative', register: { level: 'expressive', reason: 'Campaign story' },
    references: [{ source: 'Godly gallery', role: 'primary', takeaway: 'Pinned cinematic scroll' }, { source: 'Codrops demos', role: 'motion', takeaway: 'Ember particles' }],
    directions: [{ name: 'Whiteout', thesis: 'Snow hides the rider' }, { name: 'Ember', thesis: 'Fire as hope' }],
    chosen: { name: 'Ember', reason: 'Matches the fiery palette' },
    rounds: [],
  };
  assert.ok(validateConcept(concept).some(issue => issue.includes('vfx')));
  concept.vfx = {
    signature: 'Embers rise from the rider and ignite the headline as the snow parts',
    techniques: ['gsap timeline with SplitText', 'canvas particles'],
    load: 'Title letters burn in, then the horse silhouette slides out of the fog',
    scroll: 'Pinned chapters scrub snow density and ember glow',
    interaction: 'Cursor leaves a short ember trail; buttons glow on press',
    reducedMotion: 'Static final frames, no particles, instant reveals',
    intro: 'A single ember drifts in the dark, then the flame wipes open into the hero',
  };
  assert.deepEqual(validateConcept(concept), []);
  concept.vfx.techniques = ['fade'];
  assert.ok(validateConcept(concept).some(issue => issue.includes('techniques')));
});

test('particle signatures are judged inside their own element against a finer threshold', () => {
  assert.equal(VFX_RULES.signature, 0.003);
  const sparse = { ...alive, vfx: [{ id: 'embers', changed: 0.0004 }] };
  assert.ok(assessVfx(sparse).some(issue => issue.includes('embers')));
  const visible = { ...alive, vfx: [{ id: 'embers', changed: 0.006 }] };
  assert.deepEqual(assessVfx(visible), []);
});

import { assessIntro, INTRO_RULES } from '../support/vfx-rules.mjs';
import { research, writeFunnel } from './research-fixture.mjs';

// Intro measurements from qa/scan.mjs: first visit, a reload in the same session, and reduced motion.
const goodIntro = { firstVisit: { shown: true, endedMs: 2100, skippable: true }, reload: { shown: false }, reduced: { shown: false } };

test('an expressive page needs a short, skippable intro on the first visit only', () => {
  const expressive = { register: { level: 'expressive' } };
  assert.deepEqual(assessIntro(expressive, goodIntro), []);
  assert.ok(assessIntro(expressive, { ...goodIntro, firstVisit: { shown: false } }).some(issue => issue.includes('data-intro')));
  assert.ok(assessIntro(expressive, { ...goodIntro, firstVisit: { shown: true, endedMs: 6000, skippable: true } }).some(issue => issue.includes(`${INTRO_RULES.maxMs}`)));
  assert.ok(assessIntro(expressive, { ...goodIntro, firstVisit: { shown: true, endedMs: 2000, skippable: false } }).some(issue => issue.includes('skip')));
  assert.ok(assessIntro(expressive, { ...goodIntro, reload: { shown: true } }).some(issue => issue.includes('session')));
  assert.ok(assessIntro(expressive, { ...goodIntro, reduced: { shown: true } }).some(issue => issue.includes('reduced motion')));
});

test('balanced pages may have an intro and restrained pages must not block the task with one', () => {
  assert.deepEqual(assessIntro({ register: { level: 'balanced' } }, { firstVisit: { shown: false }, reload: { shown: false }, reduced: { shown: false } }), []);
  assert.ok(assessIntro({ register: { level: 'restrained' } }, goodIntro).some(issue => issue.includes('restrained')));
});

test('the concept of an expressive page plans its intro', () => {
  const concept = {
    schemaVersion: 1, mode: 'open', research: research(), typography: { display: { family: 'Bangers', source: 'catalog', reason: 'Loud display for the brief' }, body: { family: 'Roboto Flex', source: 'catalog', reason: 'Readable Vietnamese body' }, candidates: ['Bangers', 'Big Shoulders Stencil', 'Roboto Flex'] }, brief: 'A man on horseback in the frozen cold', surface: 'narrative',
    register: { level: 'expressive', reason: 'Campaign story' },
    references: [{ source: 'Godly gallery', role: 'primary', takeaway: 'Cinematic scroll' }, { source: 'Codrops demos', role: 'motion', takeaway: 'Embers' }],
    directions: [{ name: 'Whiteout', thesis: 'Snow hides the rider' }, { name: 'Ember', thesis: 'Fire as hope' }],
    chosen: { name: 'Ember', reason: 'Fiery palette' },
    vfx: { signature: 'Embers', techniques: ['gsap', 'canvas'], load: 'Title burns in', scroll: 'Reveals', interaction: 'Trail', reducedMotion: 'Static' },
    rounds: [],
  };
  assert.ok(validateConcept(concept).some(issue => issue.includes('vfx.intro')));
  concept.vfx.intro = 'A single ember drifts in the dark, flares, and the flame wipes open into the hero';
  assert.deepEqual(validateConcept(concept), []);
});
