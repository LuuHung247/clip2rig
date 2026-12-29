import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  MIN_LONGLIST, MIN_QUERIES, MIN_SHORTLIST, SOURCE_KINDS, mergeFunnel, researchIssues,
} from '../support/ref-funnel.mjs';
import { research, SHORTLIST_URLS, writeFunnel } from './research-fixture.mjs';

// A designer's funnel: search wide, skim a large longlist, measure a shortlist, then choose.
// References picked from memory and measured afterwards do not pass.
const concept = (overrides = {}) => ({
  references: [
    { source: SHORTLIST_URLS[0], role: 'primary', takeaway: 'Layout and states' },
    { source: SHORTLIST_URLS[1], role: 'field', takeaway: 'Stock per location' },
  ],
  research: research(),
  ...overrides,
});

test('the funnel is recorded: search queries and a judged shortlist across source kinds', () => {
  assert.deepEqual(researchIssues(concept()), []);
  assert.ok(researchIssues(concept({ research: undefined })).some(issue => issue.includes('research')));
  const fewQueries = concept({ research: { ...research(), queries: ['one'] } });
  assert.ok(researchIssues(fewQueries).some(issue => issue.includes(`${MIN_QUERIES}`)));
  const small = concept({ research: { ...research(), shortlist: research().shortlist.slice(0, 3) } });
  assert.ok(researchIssues(small).some(issue => issue.includes(`${MIN_SHORTLIST}`)));
  const oneKind = concept({ research: { ...research(), shortlist: research().shortlist.map(item => ({ ...item, kind: 'gallery' })) } });
  assert.ok(researchIssues(oneKind).some(issue => issue.includes('kinds')));
  const unjudged = concept({ research: { ...research(), shortlist: research().shortlist.map(item => ({ ...item, why: '' })) } });
  assert.ok(researchIssues(unjudged).some(issue => issue.includes('verdict')));
  assert.ok(SOURCE_KINDS.includes('gallery') && SOURCE_KINDS.includes('product'));
});

test('a reference must come out of the shortlist with a keep verdict, not from memory', () => {
  const fromMemory = concept({ references: [{ source: 'https://palia.com/', role: 'primary', takeaway: 'Cozy world' }, concept().references[1]] });
  assert.ok(researchIssues(fromMemory).some(issue => issue.includes('palia.com')));
  const rejected = concept({ references: [{ source: SHORTLIST_URLS[2], role: 'primary', takeaway: 'x' }, concept().references[1]] });
  assert.ok(researchIssues(rejected).some(issue => issue.includes('keep')));
});

test('the longlist is scanned and every shortlisted candidate is measured before choosing', () => {
  const root = mkdtempSync(join(tmpdir(), 'ref-funnel-'));
  try {
    assert.ok(researchIssues(concept(), { root }).some(issue => issue.includes('--scan')));
    writeFunnel(root, { scanned: MIN_LONGLIST - 1 });
    assert.ok(researchIssues(concept(), { root }).some(issue => issue.includes(`${MIN_LONGLIST}`)));
    writeFunnel(root, { measured: SHORTLIST_URLS.slice(0, 3) });
    const unmeasured = researchIssues(concept(), { root });
    assert.ok(unmeasured.some(issue => issue.includes('tympanus.net') && issue.includes('fontsinuse.com') && !issue.includes('godly')));
    writeFunnel(root);
    assert.deepEqual(researchIssues(concept(), { root }), []);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('funnel receipts merge without duplicates or mutation', () => {
  const start = { scanned: [{ url: 'https://a.com/', slug: 'a.com' }], measured: [] };
  const next = mergeFunnel(start, 'scanned', [{ url: 'https://a.com/', slug: 'a.com' }, { url: 'https://b.com/', slug: 'b.com' }]);
  assert.deepEqual(next.scanned.map(item => item.slug), ['a.com', 'b.com']);
  assert.equal(start.scanned.length, 1);
  assert.deepEqual(mergeFunnel(undefined, 'measured', [{ url: 'https://c.com/', slug: 'c.com' }]).measured.map(item => item.slug), ['c.com']);
});
