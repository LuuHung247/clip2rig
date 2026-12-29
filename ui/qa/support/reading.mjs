import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Runs showed agents opening SKILL.md entrypoints but never the references that hold the
// craft (motion, spatial, interaction, copy, edge states), and batching reads until the
// output was cut in the middle. design:read prints the guidance for each phase in pages
// sized to survive output limits and records a receipt that the gates check.

const FD = '.agents/skills/frontend-design';
const SK = '.agents/skills';
// Craft references measured from professional sites (copy, moments, effects, cards, motion, photos).
const TR = '.agents/skills/design-craft/references';

export const READING_MAP = {
  concept: {
    all: [`${FD}/SKILL.md`, 'docs/project-profiles.md', 'docs/design/product-analysis.md', `${TR}/copy-tells.md`],
  },
  build: {
    all: [
      `${FD}/reference/typography.md`, `${FD}/reference/color-and-contrast.md`, `${FD}/reference/spatial-design.md`,
      `${FD}/reference/responsive-design.md`, `${FD}/reference/interaction-design.md`, `${FD}/reference/ux-writing.md`,
      'docs/design/design-system.md',
    ],
    expressive: [`${TR}/copy-registers.md`, `${TR}/copy-voice.md`, `${TR}/photos.md`],
    balanced: [`${TR}/copy-registers.md`, `${TR}/copy-moves.md`, `${TR}/photos.md`],
    restrained: [`${SK}/harden/SKILL.md`, `${SK}/clarify/SKILL.md`, `${TR}/copy-moves.md`],
  },
  // Read when layout and content are right, right before the motion pass.
  // Required in every mode: motion and VFX are mandatory, so their craft is core reading.
  motion: {
    all: [
      `${SK}/animation-systems/SKILL.md`, `${SK}/gsap-core/SKILL.md`, `${SK}/gsap-timeline/SKILL.md`,
      `${SK}/gsap-scrolltrigger/SKILL.md`, `${SK}/gsap-plugins/SKILL.md`, `${SK}/gsap-react/SKILL.md`,
    ],
    // Cinematic pages: award-site moments, effects as part of the page, grounds.
    expressive: [`${SK}/cinematic-scroll-storytelling/SKILL.md`, `${SK}/ambient-section-particles/SKILL.md`, `${TR}/moments.md`, `${TR}/effects-creative.md`, `${TR}/backgrounds.md`],
    balanced: [`${SK}/cinematic-scroll-storytelling/SKILL.md`, `${TR}/moments.md`, `${TR}/motion.md`, `${TR}/cards.md`],
    // Business pages: product-UI panels at the x.ai/Figma craft level and quiet micro-interactions.
    restrained: [`${FD}/reference/motion-design.md`, `${TR}/motion.md`, `${TR}/cards.md`],
  },
  finish: {
    all: [
      `${SK}/critique/SKILL.md`, `${SK}/polish/SKILL.md`, `${SK}/audit/SKILL.md`, `${SK}/break-ui/SKILL.md`,
      `${SK}/break-ui/CATALOG.md`, `${SK}/review-animations/SKILL.md`,
    ],
    expressive: [`${SK}/bolder/SKILL.md`],
    restrained: [`${SK}/adapt/SKILL.md`],
  },
};

export const PHASES = Object.keys(READING_MAP);
export const PAGE_CHARS = 7000;
const RECEIPT = '.agent-local/reading.json';
const sha = text => createHash('sha256').update(text).digest('hex');
const levelOf = concept => concept?.register?.level ?? 'balanced';

export function readingPlan(root, phase, concept) {
  const map = READING_MAP[phase];
  if (!map) throw new Error(`Unknown reading phase ${phase}; use ${PHASES.join(', ')}`);
  const register = phase === 'concept' ? 'any' : levelOf(concept);
  const listed = [...(map.all ?? []), ...(phase === 'concept' ? [] : map[register] ?? [])];
  const files = listed.filter(file => existsSync(join(root, file)));
  const key = sha(JSON.stringify([phase, register, files.map(file => [file, sha(readFileSync(join(root, file)))])]));
  return { phase, register, files, key };
}

export function paginate(root, plan, size = PAGE_CHARS) {
  const pages = [];
  let current = '';
  const flush = () => { if (current) pages.push({ text: current }); current = ''; };
  for (const file of plan.files) {
    const header = `\n----- FILE: ${file} -----\n`;
    if (current.length + header.length > size) flush();
    current += header;
    for (const line of readFileSync(join(root, file), 'utf8').split('\n')) {
      const piece = `${line}\n`;
      if (current.length + piece.length > size && current.length > 0) { flush(); current = `----- FILE: ${file} (continued) -----\n`; }
      current += piece;
    }
  }
  flush();
  return pages;
}

function loadReceipts(root) {
  const path = join(root, RECEIPT);
  if (!existsSync(path)) return {};
  try { return JSON.parse(readFileSync(path, 'utf8')).phases ?? {}; } catch { return {}; }
}

export function recordPage(root, plan, page, total) {
  const phases = loadReceipts(root);
  const previous = phases[plan.phase];
  const read = previous?.key === plan.key ? new Set(previous.read) : new Set();
  read.add(page);
  phases[plan.phase] = { key: plan.key, register: plan.register, total, read: [...read].sort((a, b) => a - b), files: plan.files };
  mkdirSync(join(root, '.agent-local'), { recursive: true });
  writeFileSync(join(root, RECEIPT), JSON.stringify({ schemaVersion: 1, phases }, null, 2) + '\n');
  return phases[plan.phase];
}

// Distilled rules survive context compaction and show the reading was applied, not skimmed.
export const MIN_NOTES = 5;
function noteIssues(concept, phase, files) {
  const notes = Array.isArray(concept?.readingNotes?.[phase]) ? concept.readingNotes[phase] : [];
  const valid = notes.filter(note => typeof note?.rule === 'string' && note.rule.trim().length >= 12 && files.includes(note.source));
  if (valid.length >= MIN_NOTES) return [];
  return [`concept.json readingNotes.${phase} needs at least ${MIN_NOTES} rules you will apply to this brief, each { "rule": "...", "source": "<file from this phase>" } (found ${valid.length})`];
}

export function readingIssues(root, concept, phases) {
  // The core (concept phase) is read in every mode, since agents skip it otherwise; the
  // later phases are required reading only in guided mode and open on demand in open mode.
  const required = concept?.mode === 'guided' ? phases : phases.filter(phase => phase === 'concept' || phase === 'motion');
  const receipts = loadReceipts(root);
  const issues = [];
  for (const phase of required) {
    const plan = readingPlan(root, phase, concept);
    if (plan.files.length === 0) continue;
    const receipt = receipts[phase];
    const command = `npm run design:read -- ${phase}`;
    if (!receipt) issues.push(`The ${phase} guidance has not been read. Run ${command} until it reports the phase complete`);
    else if (receipt.key !== plan.key) {
      issues.push(receipt.register !== plan.register
        ? `The register is now ${plan.register} but the ${phase} guidance was read for ${receipt.register}. Run ${command}`
        : `The ${phase} guidance changed since it was read. Run ${command}`);
    } else if (receipt.read.length < receipt.total) {
      const missing = Array.from({ length: receipt.total }, (_, index) => index + 1).filter(page => !receipt.read.includes(page));
      issues.push(`The ${phase} guidance is unfinished: page(s) ${missing.join(', ')} of ${receipt.total} not read. Run ${command}`);
    } else {
      issues.push(...noteIssues(concept, phase, plan.files));
    }
  }
  return issues;
}
