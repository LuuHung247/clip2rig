// npm run concept:start -- "<user brief verbatim>"   print the concept studio guide, create .agent-local/concept.json
// npm run concept:check [-- --complete]              validate the concept (plan stage, or completion stage)
// node qa/concept.mjs gate                            run before dev/build: UI stays locked while a started concept fails
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { conceptSignals, validateConcept } from './support/concept.mjs';
import { PHASES, readingIssues } from './support/reading.mjs';

const root = process.env.CONCEPT_ROOT ? `${process.env.CONCEPT_ROOT.replace(/\/$/, '')}/` : fileURLToPath(new URL('..', import.meta.url));
const conceptPath = `${root}.agent-local/concept.json`;
const guidePath = `${root}docs/design/concept-studio.md`;
const [command, ...rest] = process.argv.slice(2);

const TODO = 'TODO';
const direction = () => ({ name: TODO, thesis: TODO, composition: TODO, typography: TODO, color: TODO, media: TODO, motion: TODO, risk: TODO });
const scene = id => ({ id, purpose: TODO, archetype: TODO, media: TODO, motion: TODO, content: TODO });

// Open mode (default) asks only for the decisions a designer makes before drawing; scenes,
// moments and art direction are optional notes. `npm run concept:start -- --guided "<brief>"`
// creates the full guided skeleton instead.
function openSkeleton(brief) {
  return {
    schemaVersion: 1,
    mode: 'open',
    brief,
    surface: 'narrative | workspace | mixed',
    register: { level: 'expressive | balanced | restrained', reason: TODO },
    research: {
      queries: [TODO, TODO, TODO],
      shortlist: [{ url: TODO, kind: 'gallery | product | system | article | demo | media | type | other', verdict: 'keep | reject', why: TODO }],
    },
    references: [{ source: TODO, role: 'primary', takeaway: TODO, avoid: TODO }, { source: TODO, role: 'pattern | field | motion | data | media | type', takeaway: TODO }],
    directions: [{ name: TODO, thesis: TODO }, { name: TODO, thesis: TODO }, { name: TODO, thesis: TODO }],
    chosen: { name: TODO, reason: TODO },
    media: {
      assets: [{ id: TODO, source: 'generated | photo | client | code', use: TODO, refs: [TODO, TODO] }],
    },
    typography: {
      display: { family: TODO, source: 'catalog | modified | lettering | system', reason: TODO },
      body: { family: TODO, source: 'catalog | system', reason: TODO },
      candidates: [TODO, TODO, TODO],
    },
    vfx: {
      signature: TODO,
      techniques: [TODO, TODO],
      load: TODO,
      scroll: TODO,
      interaction: TODO,
      reducedMotion: TODO,
    },
    notes: {},
    rounds: [],
  };
}

function skeleton(brief) {
  return {
    schemaVersion: 1,
    mode: 'guided',
    brief,
    research: {
      queries: [TODO, TODO, TODO],
      shortlist: [{ url: TODO, kind: 'gallery | product | system | article | demo | media | type | other', verdict: 'keep | reject', why: TODO }],
    },
    media: {
      assets: [{ id: TODO, source: 'generated | photo | client | code', use: TODO, refs: [TODO, TODO] }],
    },
    typography: {
      display: { family: TODO, source: 'catalog | modified | lettering | system', reason: TODO },
      body: { family: TODO, source: 'catalog | system', reason: TODO },
      candidates: [TODO, TODO, TODO],
    },
    vfx: {
      signature: TODO,
      techniques: [TODO, TODO],
      load: TODO,
      scroll: TODO,
      interaction: TODO,
      reducedMotion: TODO,
    },
    surface: 'narrative | workspace | mixed',
    register: { level: 'expressive | balanced | restrained', reason: TODO },
    experience: { audience: TODO, feel: TODO, arc: [TODO, TODO, TODO], memorable: TODO },
    briefSignals: [{ phrase: 'exact words from the brief', expression: 'how a scene/moment renders it (form, not only copy)' }],
    directions: [direction(), direction(), direction()],
    chosen: { name: TODO, reason: TODO },
    overrides: [],
    artDirection: { imagery: TODO, typePairing: TODO, palette: TODO, texture: TODO },
    scenes: [scene('opening'), scene('scene-2'), scene('scene-3'), scene('closing')],
    moments: [
      { id: 'moment-1', scene: 'opening', kind: 'expressive | functional | instant', trigger: 'load | scroll | pointer | input | time', signal: 'briefSignals phrase this expresses (expressive kind)', behavior: TODO, why: TODO, reducedMotion: TODO },
      { id: 'moment-2', scene: 'scene-3', kind: 'expressive | functional | instant', trigger: 'load | scroll | pointer | input | time', signal: 'briefSignals phrase this expresses (expressive kind)', behavior: TODO, why: TODO, reducedMotion: TODO },
    ],
    readingNotes: { concept: [], build: [], motion: [], finish: [] },
    allowSimilar: [],
    rounds: [],
  };
}

function printIssues(issues) {
  if (issues.length === 0) { console.log('Concept check passed.'); return; }
  console.error(`Concept has ${issues.length} issue(s):`);
  for (const issue of issues) console.error(`  - ${issue}`);
}

const read = () => JSON.parse(readFileSync(conceptPath, 'utf8'));

function conceptIssues(concept, stage) {
  const issues = [...validateConcept(concept, { root, stage }), ...readingIssues(root, concept, stage === 'complete' ? PHASES : ['concept'])];
  const todo = JSON.stringify(concept).includes(`"${TODO}"`) || /"[a-z]+ \| [a-z]+/.test(JSON.stringify(concept));
  if (todo) issues.unshift('Concept still contains TODO placeholders');
  return issues;
}

if (command === 'start') {
  const guided = rest.includes('--guided');
  const brief = rest.filter(word => word !== '--guided').join(' ').trim();
  if (existsSync(conceptPath)) {
    console.log(`Concept already exists: .agent-local/concept.json (not overwritten).`);
  } else {
    if (brief.length < 10) {
      console.error('Pass the user brief verbatim: npm run concept:start -- "<exact user words>"');
      process.exit(1);
    }
    mkdirSync(`${root}.agent-local`, { recursive: true });
    writeFileSync(conceptPath, JSON.stringify(guided ? skeleton(brief) : openSkeleton(brief), null, 2) + '\n');
    console.log('Created .agent-local/concept.json with the verbatim brief. Fill every TODO before writing UI code.');
  }
  if (existsSync(guidePath)) {
    const guide = readFileSync(guidePath, 'utf8');
    console.log(`\n${guide.trim()}\n`);
    console.log(`=== END OF CONCEPT STUDIO GUIDE (${guide.split('\n').length} lines). If this marker was not visible, the output was truncated: reread docs/design/concept-studio.md in parts. ===`);
  } else {
    console.log('docs/design/concept-studio.md is not present in this checkout (code-only clone). Follow AGENTS.md if available.');
  }
} else if (command === 'gate') {
  // No concept means plain code work; a started concept must pass before any UI renders.
  if (!existsSync(conceptPath)) process.exit(0);
  const issues = conceptIssues(read(), 'plan');
  if (issues.length) {
    console.error(`UI is locked: the concept in .agent-local/concept.json does not pass yet (${issues.length} issue(s)). Finish it, then npm run concept:check:`);
    for (const issue of issues) console.error(`  - ${issue}`);
    process.exit(1);
  }
} else if (command === 'check') {
  if (!existsSync(conceptPath)) { console.error('Missing .agent-local/concept.json. Run npm run concept:start -- "<brief>"'); process.exit(1); }
  const stage = rest.includes('--complete') ? 'complete' : 'plan';
  const concept = read();
  const issues = conceptIssues(concept, stage);
  printIssues(issues);
  const signals = conceptSignals(concept, { root, stage });
  if (signals.length) {
    console.log(`\nSignals (${signals.length}, not blocking in open mode; weigh them, skip what does not serve this brief):`);
    for (const signal of signals) console.log(`  - ${signal}`);
  }
  process.exit(issues.length ? 1 : 0);
} else {
  console.error('Usage: npm run concept:start -- "<brief>" | npm run concept:check [-- --complete]');
  process.exit(1);
}
