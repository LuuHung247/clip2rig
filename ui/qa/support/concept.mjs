import { existsSync, realpathSync } from 'node:fs';
import { refSlug } from './ref-summary.mjs';
import { isAbsolute, relative, resolve, sep } from 'node:path';
import { typographyIssues } from './type.mjs';
import { researchIssues } from './ref-funnel.mjs';
import { mediaIssues } from './media.mjs';

// The concept file turns "think about the design first" into an inspectable artifact.
// It cannot judge taste; it rejects the shortcuts that produced flat first drafts:
// one unexamined direction, a repeated section template, media only in the hero,
// motion promised but not specified, and no critique between slice and full build.

export const SURFACES = ['narrative', 'workspace', 'mixed'];
// Register: how much the interface performs versus recedes. The agent chooses it from
// audience state, task frequency, consequence of error and the brief; the gate then
// checks consistency with that choice instead of imposing one amount of motion/media.
export const REGISTERS = ['expressive', 'balanced', 'restrained'];
export const MOMENT_KINDS = ['expressive', 'functional', 'instant'];
export const MOMENT_TRIGGERS = ['load', 'scroll', 'pointer', 'input', 'time'];
const MIN_MOMENTS = { expressive: 2, balanced: 1, restrained: 0 };
export const MIN_DIRECTIONS = 3;
export const MIN_SLICE_WEAKNESSES = 3;
const DIRECTION_FIELDS = ['name', 'thesis', 'composition', 'typography', 'color', 'media', 'motion', 'risk'];
const SCENE_FIELDS = ['id', 'purpose', 'archetype', 'media', 'motion', 'content'];
const MOMENT_FIELDS = ['id', 'scene', 'kind', 'behavior', 'why', 'reducedMotion'];
const WEAKNESS_STATUS = ['open', 'fixed', 'accepted'];
const PRIORITIES = ['primary', 'secondary', 'tertiary'];
const slug = /^[a-z][a-z0-9-]*$/;
const NO_MEDIA = /^(none|no|text|text only)$/i;

const text = value => typeof value === 'string' && value.trim().length > 0;
const norm = value => String(value ?? '').trim().toLowerCase().replace(/\s+/g, ' ');
const list = value => (Array.isArray(value) ? value : []);

export const isStory = concept => concept?.surface === 'narrative' || concept?.surface === 'mixed';
export const registerOf = concept => (REGISTERS.includes(concept?.register?.level) ? concept.register.level : 'balanced');
// Rhythm and media variety are expected only where the interface is meant to perform.
export const wantsVariety = concept => isStory(concept) && registerOf(concept) !== 'restrained';
export const hasMedia = scene => text(scene?.media) && !NO_MEDIA.test(scene.media.trim());

function fieldsPresent(item, fields) {
  return item && typeof item === 'object' && fields.every(field => text(item[field]));
}

function checkDirections(concept, issues) {
  const directions = list(concept.directions);
  if (directions.length < MIN_DIRECTIONS) issues.push(`Explore at least three directions before choosing (found ${directions.length})`);
  directions.forEach((item, index) => {
    if (!fieldsPresent(item, DIRECTION_FIELDS)) issues.push(`Direction ${index + 1} needs ${DIRECTION_FIELDS.join(', ')}`);
  });
  for (const field of ['name', 'thesis', 'composition']) {
    const values = directions.map(item => norm(item?.[field])).filter(Boolean);
    if (new Set(values).size !== values.length) issues.push(`Directions must be distinct in ${field}, not rewordings of one idea`);
  }
  const names = new Set(directions.map(item => norm(item?.name)));
  if (!text(concept.chosen?.name) || !names.has(norm(concept.chosen.name))) issues.push('The chosen direction must name one of the explored directions');
  if (!text(concept.chosen?.reason)) issues.push('The chosen direction needs a reason tied to the brief');
}

function checkScenes(concept, issues) {
  const scenes = list(concept.scenes);
  const story = isStory(concept);
  const minimum = story ? 4 : 2;
  if (scenes.length < minimum) issues.push(`A ${concept.surface} surface needs at least ${minimum} scenes/regions in the score (found ${scenes.length})`);
  const ids = new Set();
  scenes.forEach((item, index) => {
    if (!fieldsPresent(item, SCENE_FIELDS)) issues.push(`Scene ${index + 1} needs ${SCENE_FIELDS.join(', ')}`);
    if (!slug.test(item?.id ?? '') || ids.has(item.id)) issues.push(`Scene IDs must be unique slugs: ${item?.id}`);
    ids.add(item?.id);
    if (!story) {
      if (!PRIORITIES.includes(item?.priority)) issues.push(`Workspace region ${item?.id} needs priority ${PRIORITIES.join('/')}`);
      if (list(item?.states).filter(text).length < 2) issues.push(`Workspace region ${item?.id} needs at least two named states (empty, loading, stale, error, live...)`);
    }
  });
  if (!wantsVariety(concept) || scenes.length < 3) return ids;
  const archetypes = scenes.map(item => norm(item?.archetype));
  for (let index = 1; index < archetypes.length; index += 1) {
    if (archetypes[index] && archetypes[index] === archetypes[index - 1]) {
      issues.push(`Scenes ${scenes[index - 1].id} and ${scenes[index].id} use the same archetype consecutively (${archetypes[index]})`);
    }
  }
  const distinct = new Set(archetypes.filter(Boolean)).size;
  const required = Math.ceil(scenes.length * 0.6);
  if (distinct < required) issues.push(`Use at least ${required} distinct archetypes across ${scenes.length} scenes (found ${distinct})`);
  const withMedia = scenes.filter(hasMedia).length;
  if (withMedia < Math.ceil(scenes.length / 2)) issues.push(`At least half of the scenes need visual media beyond text (found ${withMedia}/${scenes.length})`);
  return ids;
}

function checkMoments(concept, sceneIds, issues) {
  const moments = list(concept.moments);
  const level = registerOf(concept);
  const minimum = MIN_MOMENTS[level];
  if (moments.length < minimum) issues.push(`A ${level} register needs at least ${minimum} moment(s) specific to the brief`);
  if (level === 'expressive' && !moments.some(item => item?.kind === 'expressive')) {
    issues.push('An expressive register needs at least one expressive moment that carries the brief');
  }
  const expressive = moments.filter(item => item?.kind === 'expressive');
  if (level === 'expressive' && expressive.length && expressive.every(item => item?.trigger === 'load')) {
    issues.push('Every expressive moment is a page-load entrance; at least one must respond to scroll, pointer, input or time, because a hero fade is not a signature moment');
  }
  const signals = new Set(list(concept.briefSignals).map(item => item?.phrase).filter(text));
  const ids = new Set();
  for (const item of moments) {
    if (item?.kind === 'expressive') {
      if (!MOMENT_TRIGGERS.includes(item.trigger)) issues.push(`Moment ${item.id} needs trigger ${MOMENT_TRIGGERS.join('/')}`);
      if (!signals.has(item.signal)) issues.push(`Moment ${item.id} needs signal set to one briefSignals phrase it expresses`);
    }
    if (!fieldsPresent(item, MOMENT_FIELDS)) issues.push(`Moment ${item?.id ?? '?'} needs ${MOMENT_FIELDS.join(', ')}`);
    if (!MOMENT_KINDS.includes(item?.kind)) issues.push(`Moment ${item?.id ?? '?'} kind must be ${MOMENT_KINDS.join('/')}`);
    if (level === 'restrained' && item?.kind === 'expressive') {
      issues.push(`Moment ${item.id} is expressive but the register is restrained; make it functional/instant or change the register with a reason`);
    }
    if (!slug.test(item?.id ?? '') || ids.has(item.id)) issues.push(`Moment IDs must be unique slugs: ${item?.id}`);
    ids.add(item?.id);
    if (text(item?.scene) && !sceneIds.has(item.scene)) issues.push(`Moment ${item.id} points to unknown scene ${item.scene}`);
  }
}

function insideProject(root, path) {
  if (!text(path) || isAbsolute(path)) return false;
  const base = realpathSync(root);
  const absolute = resolve(base, path);
  const rel = relative(base, absolute);
  return rel !== '' && !rel.startsWith(`..${sep}`) && rel !== '..' && existsSync(absolute);
}

function checkRounds(concept, root, issues, minWeaknesses = MIN_SLICE_WEAKNESSES) {
  const rounds = list(concept.rounds);
  const firstFull = rounds.findIndex(round => round?.stage === 'full');
  const firstSlice = rounds.findIndex(round => round?.stage === 'slice');
  if (firstSlice < 0 || (firstFull >= 0 && firstFull < firstSlice)) {
    issues.push('Render and critique a representative slice before the full build (missing slice round)');
  }
  if (firstFull < 0) issues.push('Critique the full rendered build at least once (missing full round)');
  const slice = rounds[firstSlice];
  if (slice && list(slice.weaknesses).length < minWeaknesses) {
    issues.push(`The slice critique must name at least ${minWeaknesses} concrete weakness(es) to act on`);
  }
  rounds.forEach((round, index) => {
    if (!['slice', 'full'].includes(round?.stage)) issues.push(`Round ${index + 1} stage must be slice or full`);
    const artifacts = list(round?.artifacts);
    if (artifacts.length === 0) issues.push(`Round ${index + 1} needs rendered artifacts`);
    for (const path of artifacts) {
      if (root && !insideProject(root, path)) issues.push(`Round ${index + 1} has a missing artifact: ${path}`);
    }
    for (const weakness of list(round?.weaknesses)) {
      if (!fieldsPresent(weakness, ['scene', 'issue', 'fix']) || !WEAKNESS_STATUS.includes(weakness.status)) {
        issues.push(`Round ${index + 1} weaknesses need scene, issue, fix and status ${WEAKNESS_STATUS.join('/')}`);
      } else if (weakness.status === 'open') {
        issues.push(`Round ${index + 1} still has an open weakness: ${weakness.issue}`);
      } else if (weakness.status === 'accepted' && !text(weakness.reason)) {
        issues.push(`Accepted weakness needs a reason: ${weakness.issue}`);
      }
    }
  });
}

// stage "plan": before implementation. stage "complete": before goal completion.
// The motion pass runs after layout and content are right: the agent walks the built page
// and decides, element by element, how it responds and enters. Every register gets one;
// the register sets its size and tone, never whether it exists.
export const MOTION_LAYERS = ['feedback', 'transition', 'entrance', 'signature'];
export const MOTION_TRIGGERS = ['load', 'scroll', 'hover', 'press', 'focus', 'input', 'data', 'time'];
const MOTION_MIN = { expressive: 10, balanced: 8, restrained: 6 };
const MOTION_ENTRANCES = { expressive: 3, balanced: 2, restrained: 1 };
const MOTION_FEEDBACK = 2;
const RESTRAINED_QUICK_MS = 400;
const MOTION_MAX_MS = 8000;

function checkMotionPass(concept, issues) {
  const level = registerOf(concept);
  const pass = concept.motionPass;
  if (!pass || typeof pass !== 'object') {
    issues.push('Add motionPass after the layout is right: { reducedMotion, inventory: [{ target, effect, trigger, durationMs, layer }] } (motion pass, see concept studio)');
    return;
  }
  if (!text(pass.reducedMotion)) issues.push('motionPass.reducedMotion must say what each motion becomes under reduced motion');
  const items = list(pass.inventory);
  for (const item of items) {
    const valid = text(item?.target) && text(item?.effect) && MOTION_TRIGGERS.includes(item?.trigger) && MOTION_LAYERS.includes(item?.layer)
      && Number.isFinite(item?.durationMs) && item.durationMs > 0 && item.durationMs <= MOTION_MAX_MS;
    if (!valid) issues.push(`motionPass item ${item?.target ?? '?'} needs target, effect, trigger (${MOTION_TRIGGERS.join('/')}), layer (${MOTION_LAYERS.join('/')}) and durationMs`);
  }
  const count = layer => items.filter(item => item?.layer === layer).length;
  if (items.length < MOTION_MIN[level]) issues.push(`motionPass for a ${level} register needs at least ${MOTION_MIN[level]} chosen effects (found ${items.length}); walk every control, state change and scene`);
  if (count('feedback') < MOTION_FEEDBACK) issues.push(`motionPass needs at least ${MOTION_FEEDBACK} feedback effects (hover, press, focus) in every register`);
  if (count('entrance') < MOTION_ENTRANCES[level]) {
    issues.push(`motionPass for a ${level} register needs at least ${MOTION_ENTRANCES[level]} entrance effect(s): scenes arriving on scroll, KPI values counting up, charts drawing in`);
  }
  if (level === 'expressive' && count('signature') < 1) issues.push('motionPass for an expressive register needs a signature motion that carries the brief');
  if (level === 'restrained') {
    if (count('signature') > 0) issues.push('motionPass signature effects are spectacle; a restrained register keeps motion to feedback, transitions and data entrances');
    const slow = items.filter(item => ['feedback', 'transition'].includes(item?.layer) && item.durationMs > RESTRAINED_QUICK_MS && item.trigger !== 'data');
    for (const item of slow) issues.push(`motionPass ${item.target}: restrained feedback and transitions stay at or under ${RESTRAINED_QUICK_MS}ms`);
  }
}

// Open (default): block only the decisions a designer must make and the critique loop;
// everything else is reported as signals for the critic, so a capable agent can freestyle.
// Guided: every check blocks, for weaker models or when the user asks for the full process.
export const MODES = ['open', 'guided'];
export const designMode = concept => (concept?.mode === 'guided' ? 'guided' : 'open');
// Motion and VFX are decided with the concept, not added at the end. Every brief needs them.
const VFX_FIELDS = ['signature', 'load', 'scroll', 'interaction', 'reducedMotion'];
export const MIN_VFX_TECHNIQUES = 2;

function checkVfx(concept, issues) {
  const vfx = concept.vfx;
  if (!fieldsPresent(vfx, VFX_FIELDS)) {
    issues.push(`vfx needs ${VFX_FIELDS.join(', ')}: the opening choreography, scroll choreography, interaction motion and the signature effect for this brief`);
    return;
  }
  if (registerOf(concept) === 'expressive' && !text(vfx.intro)) {
    issues.push('vfx.intro is required for an expressive page: the short opening sequence before the hero (what plays, how it resolves into the page, skip and reduced-motion behavior)');
  }
  if (list(vfx.techniques).filter(text).length < MIN_VFX_TECHNIQUES) {
    issues.push(`vfx.techniques needs at least ${MIN_VFX_TECHNIQUES} techniques (GSAP timeline, SplitText, ScrollTrigger scrub, canvas particles, SVG filter, mask reveal...)`);
  }
}

export const MIN_REFERENCES = 2;
// primary: the one visual and interaction direction; the others lend narrow details.
export const REFERENCE_ROLES = ['primary', 'pattern', 'field', 'motion', 'data', 'media', 'type'];

// Domain knowledge comes from professional sources the agent finds for this brief
// (docs/design/references.md, real products in the field), not from the template.
function checkReferences(concept, issues, root) {
  const all = list(concept.references);
  const usable = all.filter(item => text(item?.source) && text(item?.takeaway));
  if (usable.length < MIN_REFERENCES) {
    issues.push(`references needs at least ${MIN_REFERENCES} professional sources researched for this brief, each { source, role, takeaway } (found ${usable.length})`);
  }
  const badRole = all.filter(item => !REFERENCE_ROLES.includes(item?.role));
  if (badRole.length) issues.push(`Each reference needs a role: ${REFERENCE_ROLES.join('/')} (missing or unknown on ${badRole.length})`);
  const primaries = all.filter(item => item?.role === 'primary');
  if (primaries.length !== 1) issues.push(`Choose exactly one primary reference for the direction and borrow narrow details from the rest (found ${primaries.length})`);
  if (root && primaries.length === 1) checkMeasured(primaries[0], root, issues);
}

// Decide from evidence: a primary reference with a URL must be captured and measured first.
function checkMeasured(primary, root, issues) {
  const url = String(primary.source ?? '').match(/https?:\/\/\S+/)?.[0];
  if (!url) return;
  let slug;
  try { slug = refSlug(url); } catch { return; }
  if (!existsSync(resolve(root, '.agent-local/refs', slug, 'ref.json'))) {
    issues.push(`Measure the primary reference before choosing: npm run design:ref -- ${url} (then look at its frames and ref.json)`);
  }
}

function coreIssues(concept, { root, stage = 'plan' } = {}) {
  const issues = [];
  if (!concept || typeof concept !== 'object') return ['Concept must be a JSON object'];
  if (concept.schemaVersion !== 1) issues.push('Concept schemaVersion must be 1');
  if (!text(concept.brief) || concept.brief.trim().length < 10) issues.push('Concept needs the verbatim user brief');
  if (!SURFACES.includes(concept.surface)) issues.push(`Concept surface must be one of ${SURFACES.join(', ')}`);
  if (!REGISTERS.includes(concept.register?.level) || !text(concept.register?.reason)) {
    issues.push(`Concept register needs level ${REGISTERS.join('/')} and a reason from audience, task, risk and brief`);
  }
  const directions = list(concept.directions).filter(item => text(item?.name) && text(item?.thesis));
  const names = new Set(directions.map(item => norm(item.name)));
  if (names.size < 2) issues.push('Explore at least two genuinely different directions (name and thesis) before choosing');
  if (!text(concept.chosen?.name) || !names.has(norm(concept.chosen.name)) || !text(concept.chosen?.reason)) {
    issues.push('The chosen direction must name one of the explored directions, with a reason tied to the brief');
  }
  checkReferences(concept, issues, root);
  issues.push(...researchIssues(concept, { root }));
  checkVfx(concept, issues);
  issues.push(...typographyIssues(concept, { root }));
  issues.push(...mediaIssues(concept, { root }));
  if (stage === 'complete') checkRounds(concept, root, issues, 1);
  return issues;
}

export function validateConcept(concept, options = {}) {
  return designMode(concept) === 'guided' ? guidedIssues(concept, options) : coreIssues(concept, options);
}

// Advisory findings in open mode: the full guided checklist minus what already blocks.
export function conceptSignals(concept, options = {}) {
  if (designMode(concept) === 'guided') return [];
  const blocking = new Set(coreIssues(concept, options));
  return guidedIssues(concept, options).filter(issue => !blocking.has(issue));
}

function guidedIssues(concept, { root, stage = 'plan' } = {}) {
  const issues = [];
  if (!concept || typeof concept !== 'object') return ['Concept must be a JSON object'];
  if (concept.schemaVersion !== 1) issues.push('Concept schemaVersion must be 1');
  if (!text(concept.brief) || concept.brief.trim().length < 10) issues.push('Concept needs the verbatim user brief');
  if (!SURFACES.includes(concept.surface)) issues.push(`Concept surface must be one of ${SURFACES.join(', ')}`);
  if (!REGISTERS.includes(concept.register?.level) || !text(concept.register?.reason)) {
    issues.push(`Concept register needs level ${REGISTERS.join('/')} and a reason from audience, task, risk and brief`);
  }
  const experience = concept.experience ?? {};
  if (!fieldsPresent(experience, ['audience', 'feel', 'memorable'])) issues.push('Experience needs audience, feel and memorable');
  if (list(experience.arc).filter(text).length < 3) issues.push('Experience arc needs at least three beats');
  checkDirections(concept, issues);
  issues.push(...researchIssues(concept, { root }));
  checkVfx(concept, issues);
  issues.push(...typographyIssues(concept, { root }));
  issues.push(...mediaIssues(concept, { root }));
  if (!Array.isArray(concept.overrides)) issues.push('List overrides of skill/template defaults (empty array if none)');
  for (const item of list(concept.overrides)) {
    if (!fieldsPresent(item, ['default', 'decision', 'reason'])) issues.push('Each override needs default, decision and reason');
  }
  const sceneIds = checkScenes(concept, issues);
  checkMoments(concept, sceneIds, issues);
  for (const pair of list(concept.allowSimilar)) {
    if (list(pair?.scenes).length !== 2 || !text(pair?.reason)) issues.push('allowSimilar entries need two scene IDs and a reason');
  }
  if (stage === 'complete') {
    checkRounds(concept, root, issues);
    checkMotionPass(concept, issues);
  }
  return issues;
}
