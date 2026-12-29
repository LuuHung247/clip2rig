import { hasMedia, registerOf, wantsVariety } from './concept.mjs';

// Pure rules over signatures captured from the rendered page by qa/scan.mjs.
// Heuristic by design: it flags layouts that read as the same template repeated,
// promised media or motion that never rendered, and loops that ignore reduced motion.

export const SIMILAR_MATCHES = 5;
const HEADING_TOLERANCE = 0.12;
const MEDIA_TOLERANCE = 0.15;
const HEIGHT_TOLERANCE = 0.25;

export function similarity(a, b) {
  const checks = [
    a.columns === b.columns,
    Math.abs(a.mediaRatio - b.mediaRatio) < MEDIA_TOLERANCE,
    a.bg === b.bg,
    a.align === b.align,
    Math.abs(a.headingSize - b.headingSize) <= Math.max(a.headingSize, b.headingSize) * HEADING_TOLERANCE,
    Math.abs(a.height - b.height) < HEIGHT_TOLERANCE,
  ];
  return checks.filter(Boolean).length;
}

const pairKey = (a, b) => [a, b].sort().join('|');

function sceneIssues(concept, viewport, issues) {
  const declared = (concept.scenes ?? []).map(scene => scene.id);
  const rendered = viewport.scenes.map(scene => scene.id);
  for (const id of declared) if (!rendered.includes(id)) issues.push('structure', `[${viewport.name}] scene ${id} is in the concept but has no [data-scene="${id}"] element`);
  for (const id of rendered) if (!declared.includes(id)) issues.push('score', `[${viewport.name}] scene ${id} is rendered but missing from the concept score`);
  if (!wantsVariety(concept)) return;
  for (const scene of concept.scenes ?? []) {
    const found = viewport.scenes.find(item => item.id === scene.id);
    if (found && hasMedia(scene) && !found.signature.hasVisual) {
      issues.push('media', `[${viewport.name}] scene ${scene.id} promises media (${scene.media}) but renders text only`);
    }
  }
}

function rhythmIssues(concept, viewport, issues) {
  if (!wantsVariety(concept) || viewport.width < 1024) return;
  const allowed = new Set((concept.allowSimilar ?? []).map(pair => pairKey(...pair.scenes)));
  const ordered = viewport.scenes;
  for (let index = 1; index < ordered.length; index += 1) {
    const [a, b] = [ordered[index - 1], ordered[index]];
    if (allowed.has(pairKey(a.id, b.id))) continue;
    const score = similarity(a.signature, b.signature);
    if (score >= SIMILAR_MATCHES) {
      issues.push('rhythm', `[${viewport.name}] scenes ${a.id} and ${b.id} render nearly the same layout (${score}/6 traits match); vary composition, scale, media or ground`);
    }
  }
}

// A heading device is how a scene introduces itself: eyebrow, numbering, accent split, line count.
// The same numbered eyebrow on most scenes is the most visible AI tell even when layouts differ.
function headingIssues(concept, viewport, issues) {
  if (!wantsVariety(concept) || viewport.width < 1024) return;
  const groups = new Map();
  for (const scene of viewport.scenes) {
    const device = scene.signature.headingDevice;
    if (!device || !device.startsWith('eyebrow')) continue;
    groups.set(device, [...(groups.get(device) ?? []), scene.id]);
  }
  const numbered = viewport.scenes.filter(scene => scene.signature.headingDevice?.includes('+num')).map(scene => scene.id);
  const limit = Math.max(3, Math.ceil(viewport.scenes.length * 0.5));
  for (const [device, ids] of groups) {
    if (ids.length >= limit) issues.push('heading', `[${viewport.name}] scenes ${ids.join(', ')} open with the same heading device (${device}); give each scene its own entrance`);
  }
  const accented = viewport.scenes.filter(scene => /\+accent.*\|multi/.test(scene.signature.headingDevice ?? '')).map(scene => scene.id);
  if (accented.length >= 3) {
    issues.push('heading', `[${viewport.name}] scenes ${accented.join(', ')} all use a two-line heading with the second line in an accent style; that formula reads as AI-made, keep it for one scene`);
  }
  if (numbered.length >= 3 && !issues.items.some(item => item.text.includes('+num'))) {
    issues.push('heading', `[${viewport.name}] numbered eyebrows ("01 /") introduce scenes ${numbered.join(', ')}; that heading formula reads as a template`);
  }
}

function momentIssues(concept, viewport, issues) {
  for (const moment of concept.moments ?? []) {
    const found = (viewport.moments ?? []).find(item => item.id === moment.id);
    if (!found?.found) issues.push('moment', `[${viewport.name}] moment ${moment.id} has no [data-moment="${moment.id}"] element`);
    else if (moment.kind !== 'instant' && !found.animated) issues.push('moment', `[${viewport.name}] moment ${moment.id} renders no behavior (no animation, transition, scroll timeline, canvas or video)`);
  }
  for (const selector of viewport.infiniteUnderReduce ?? []) {
    issues.push('loop', `[${viewport.name}] ${selector} keeps an infinite animation under prefers-reduced-motion`);
  }
}

// Enforced once concept.motionPass exists (the motion pass is done): measured on the
// rendered desktop page, so a page that only claims motion in the concept still fails.
const FEEDBACK_SHARE = 0.6;
const HOVER_SHARE = 0.6;
const MIN_HOVER_SAMPLE = 3;
const ENTRANCE_SHARE = { expressive: 0.5, balanced: 0.3 };

function motionIssues(concept, viewport, issues) {
  const motion = viewport.motion;
  // Guided mode waits for the motion pass; open mode always reports them as signals.
  if (!motion || viewport.width < 1024 || (concept.mode === 'guided' && !concept.motionPass)) return;
  const level = registerOf(concept);
  const tag = `[${viewport.name}] motion`;
  if (motion.interactive > 0 && motion.withTransition / motion.interactive < FEEDBACK_SHARE) {
    issues.push('motion', `${tag}: only ${motion.withTransition}/${motion.interactive} interactive elements have feedback transitions; give buttons, links, rows and inputs a designed hover, press and focus response`);
  }
  if (motion.hoverSampled >= MIN_HOVER_SAMPLE && motion.hoverChanged / motion.hoverSampled < HOVER_SHARE) {
    issues.push('motion', `${tag}: hovering ${motion.hoverSampled} sampled controls changed only ${motion.hoverChanged}; hover states are missing or invisible`);
  }
  const scenes = viewport.scenes.length;
  const animated = (motion.animatedScenes ?? []).length;
  const needed = level === 'restrained' ? 1 : Math.ceil(scenes * ENTRANCE_SHARE[level]);
  if (animated < needed) {
    issues.push('motion', level === 'restrained'
      ? `${tag}: nothing moves while scrolling the page; add at least one data entrance (KPI count-up, chart drawing in, rows arriving)`
      : `${tag}: only ${animated}/${scenes} scenes animate as they arrive on scroll; a ${level} page needs at least ${needed}`);
  }
}

// Findings carry a kind. Open mode blocks only objective failures (declared scenes that
// never render, loops that ignore reduced motion); the rest are signals for the critic.
const OPEN_BLOCKING = new Set(['structure', 'loop']);

function findings() {
  const items = [];
  return { items, push: (kind, text) => items.push({ kind, text }) };
}

function collectFindings(concept, render) {
  const issues = findings();
  for (const viewport of render.viewports ?? []) {
    sceneIssues(concept, viewport, issues);
    rhythmIssues(concept, viewport, issues);
    headingIssues(concept, viewport, issues);
    momentIssues(concept, viewport, issues);
    motionIssues(concept, viewport, issues);
  }
  return issues.items;
}

export function assessScenes(concept, render) {
  return collectFindings(concept, render).map(item => item.text);
}

export function assessScenesByMode(concept, render) {
  const all = collectFindings(concept, render);
  if (concept?.mode === 'guided') return { blocking: all.map(item => item.text), signals: [] };
  return {
    blocking: all.filter(item => OPEN_BLOCKING.has(item.kind)).map(item => item.text),
    signals: all.filter(item => !OPEN_BLOCKING.has(item.kind)).map(item => item.text),
  };
}
