import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MEDIA_SOURCES, MIN_GENERATION_REFS, mediaIssues } from '../support/media.mjs';

// Generated imagery is grounded in real reference photographs (media:ref) and labelled as
// illustration; the truth of a real product or place comes from client or licensed photos.
const plan = (assets) => ({ media: { assets } });
const generated = { id: 'hero', source: 'generated', use: 'Hero: hills of Cau Dat at dawn', refs: ['.agent-local/media-refs/cau-dat-hills.jpg', '.agent-local/media-refs/coffee-cherries.jpg'] };

test('no imagery planned is fine (a dashboard), but a planned asset needs a known source and use', () => {
  assert.deepEqual(mediaIssues({}), []);
  assert.deepEqual(mediaIssues(plan([generated])), []);
  assert.ok(mediaIssues(plan([{ id: 'x', source: 'ai', use: 'hero' }])).some(issue => issue.includes(MEDIA_SOURCES.join('/'))));
});

test('a generated image names at least two real reference photographs it was grounded in', () => {
  const thin = plan([{ ...generated, refs: [generated.refs[0]] }]);
  assert.ok(mediaIssues(thin).some(issue => issue.includes(`${MIN_GENERATION_REFS}`) && issue.includes('media:ref')));
});

test('reference files must exist when checked in the project', () => {
  const root = mkdtempSync(join(tmpdir(), 'media-refs-'));
  try {
    assert.ok(mediaIssues(plan([generated]), { root }).some(issue => issue.includes('cau-dat-hills.jpg')));
    mkdirSync(join(root, '.agent-local/media-refs'), { recursive: true });
    for (const file of generated.refs) writeFileSync(join(root, file), 'jpg');
    assert.deepEqual(mediaIssues(plan([generated]), { root }), []);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('a licensed photograph carries its credit and licence', () => {
  const photo = { id: 'farm', source: 'photo', use: 'Farm detail', credit: 'Nguyen Van A / Unsplash', license: 'Unsplash License', url: 'https://unsplash.com/photos/x' };
  assert.deepEqual(mediaIssues(plan([photo])), []);
  assert.ok(mediaIssues(plan([{ ...photo, credit: '' }])).some(issue => issue.includes('credit')));
});
