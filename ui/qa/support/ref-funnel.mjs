// Reference research as a designer's funnel, for every kind of reference a page needs (visual
// direction, field products, patterns, motion, data, media art direction, type in use):
//   search wide (queries) -> scan a large longlist (design:ref --scan, contact sheet)
//   -> measure a shortlist (design:ref) -> judge each -> keep a few as references.
// Earlier runs picked two sites from memory and measured them afterwards; that passes no more.
// Receipts written by qa/ref.mjs prove the scan and the measurements; judging is the agent's.
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { refSlug } from './ref-summary.mjs';

export const FUNNEL_RECEIPT = '.agent-local/refs/funnel.json';
export const MIN_QUERIES = 3;
export const MIN_LONGLIST = 20;
export const MIN_SHORTLIST = 5;
export const MIN_KINDS = 2;
export const SOURCE_KINDS = ['gallery', 'product', 'system', 'article', 'demo', 'media', 'type', 'other'];
const VERDICTS = ['keep', 'reject'];

const text = value => typeof value === 'string' && value.trim().length > 0;
const urlIn = value => String(value ?? '').match(/https?:\/\/\S+/)?.[0];
const slugOf = url => { try { return refSlug(url); } catch { return null; } };

export function mergeFunnel(funnel, stage, entries) {
  const current = funnel ?? { scanned: [], measured: [] };
  const seen = new Set((current[stage] ?? []).map(item => item.slug));
  const added = entries.filter(item => item.slug && !seen.has(item.slug) && seen.add(item.slug));
  return { scanned: [...(current.scanned ?? [])], measured: [...(current.measured ?? [])], [stage]: [...(current[stage] ?? []), ...added] };
}

export function readFunnel(root) {
  try { return JSON.parse(readFileSync(resolve(root, FUNNEL_RECEIPT), 'utf8')); } catch { return null; }
}

function checkShortlist(shortlist, issues) {
  if (shortlist.length < MIN_SHORTLIST) {
    issues.push(`research.shortlist needs at least ${MIN_SHORTLIST} candidates measured with design:ref and judged (found ${shortlist.length})`);
  }
  const unjudged = shortlist.filter(item => !urlIn(item?.url) || !SOURCE_KINDS.includes(item?.kind) || !VERDICTS.includes(item?.verdict) || !text(item?.why));
  if (unjudged.length) {
    issues.push(`Each shortlist entry needs url, kind (${SOURCE_KINDS.join('/')}), verdict (keep/reject) and why (${unjudged.length} incomplete)`);
  }
  const kinds = new Set(shortlist.map(item => item?.kind).filter(kind => SOURCE_KINDS.includes(kind)));
  if (shortlist.length && kinds.size < MIN_KINDS) {
    issues.push(`Shortlist from at least ${MIN_KINDS} source kinds (for example a gallery and real products in the field); found kinds: ${[...kinds].join(', ') || 'none'}`);
  }
}

function checkReceipts(shortlist, root, issues) {
  const funnel = readFunnel(root);
  const scanned = new Set((funnel?.scanned ?? []).map(item => item.slug));
  if (!funnel || scanned.size === 0) {
    issues.push(`Scan a longlist before choosing: npm run design:ref -- --scan <${MIN_LONGLIST}+ candidate urls> (captures each site and a contact sheet to skim)`);
  } else if (scanned.size < MIN_LONGLIST) {
    issues.push(`The longlist has ${scanned.size} scanned sites; search wider and scan at least ${MIN_LONGLIST} (npm run design:ref -- --scan <urls>)`);
  }
  const measured = new Set((funnel?.measured ?? []).map(item => item.slug));
  const missing = shortlist.map(item => urlIn(item?.url)).filter(Boolean)
    .filter(url => { const slug = slugOf(url); return !slug || !measured.has(slug) || !existsSync(resolve(root, '.agent-local/refs', slug, 'ref.json')); });
  if (missing.length) issues.push(`Measure every shortlisted candidate: npm run design:ref -- ${missing.join(' ')}`);
}

function checkKept(concept, shortlist, issues) {
  const kept = new Set(shortlist.filter(item => item?.verdict === 'keep').map(item => slugOf(urlIn(item.url))).filter(Boolean));
  const listed = new Set(shortlist.map(item => slugOf(urlIn(item?.url))).filter(Boolean));
  for (const reference of Array.isArray(concept.references) ? concept.references : []) {
    const url = urlIn(reference?.source);
    if (!url) continue;
    const slug = slugOf(url);
    if (!listed.has(slug)) issues.push(`Reference ${url} did not come through the research shortlist; add it as a candidate, measure and judge it with the others`);
    else if (!kept.has(slug)) issues.push(`Reference ${url} is used but its shortlist verdict is not keep`);
  }
}

export function researchIssues(concept, { root } = {}) {
  const research = concept?.research;
  if (!research || typeof research !== 'object') {
    return [`research needs the reference funnel: queries (${MIN_QUERIES}+ searches), a longlist scanned with design:ref --scan (${MIN_LONGLIST}+ sites) and a shortlist of ${MIN_SHORTLIST}+ measured candidates with verdicts (the ref_scout agent can run it)`];
  }
  const issues = [];
  const queries = (Array.isArray(research.queries) ? research.queries : []).filter(text);
  if (queries.length < MIN_QUERIES) issues.push(`research.queries needs at least ${MIN_QUERIES} different web searches framed from the brief (found ${queries.length})`);
  const shortlist = Array.isArray(research.shortlist) ? research.shortlist : [];
  checkShortlist(shortlist, issues);
  if (root) checkReceipts(shortlist, root, issues);
  checkKept(concept, shortlist, issues);
  return issues;
}
