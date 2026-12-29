// npm run design:read -- <concept|build|finish> [page]
// Prints the guidance for a phase one page at a time (the next unread page by default) and
// records a receipt in .agent-local/reading.json. concept:check, design:scan and goal:check
// refuse to pass until the phases they depend on have been read for the current register.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { PHASES, paginate, readingPlan, recordPage } from './support/reading.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const conceptPath = `${root}.agent-local/concept.json`;
const [phase, pageArg] = process.argv.slice(2);

if (!PHASES.includes(phase)) {
  console.error(`Usage: npm run design:read -- <${PHASES.join('|')}> [page]`);
  process.exit(1);
}
const concept = existsSync(conceptPath) ? JSON.parse(readFileSync(conceptPath, 'utf8')) : {};
const level = concept?.register?.level;
if (phase !== 'concept' && !['expressive', 'balanced', 'restrained'].includes(level)) {
  console.error('Choose register.level in .agent-local/concept.json first; the build and finish reading depends on it.');
  process.exit(1);
}

const plan = readingPlan(root, phase, concept);
if (plan.files.length === 0) {
  console.log('No guidance files in this checkout (code-only clone); nothing to read.');
  process.exit(0);
}
const pages = paginate(root, plan);
const receiptPath = `${root}.agent-local/reading.json`;
const receipt = existsSync(receiptPath) ? JSON.parse(readFileSync(receiptPath, 'utf8')).phases?.[phase] : undefined;
const done = receipt?.key === plan.key ? new Set(receipt.read) : new Set();
const nextUnread = pages.findIndex((_, index) => !done.has(index + 1)) + 1;
const page = pageArg ? Number(pageArg) : nextUnread || 1;
if (!Number.isInteger(page) || page < 1 || page > pages.length) {
  console.error(`Page must be between 1 and ${pages.length}`);
  process.exit(1);
}

console.log(`=== DESIGN READING: ${phase} (register ${plan.register}) page ${page}/${pages.length} ===`);
console.log('Use max_output_tokens of at least 8000 for this command. Read this page fully and apply it; it is guidance for this project, not optional background.');
console.log(`Files in this phase: ${plan.files.join(', ')}`);
console.log(pages[page - 1].text);
const saved = recordPage(root, plan, page, pages.length);
const left = pages.length - saved.read.length;
console.log(`=== END OF PAGE ${page}/${pages.length}. If any \"tokens truncated\" marker appeared inside this page, you did not read it: rerun npm run design:read -- ${phase} ${page} with max_output_tokens 8000 or more. ===`);
console.log(left > 0
  ? `${left} page(s) left. Next: npm run design:read -- ${phase}`
  : `Phase ${phase} complete for register ${plan.register}. Now write concept.json readingNotes.${phase}: at least 5 { "rule", "source" } entries naming what you will apply to THIS brief (source = one of the files above). They are checked and they survive context compaction.`);
