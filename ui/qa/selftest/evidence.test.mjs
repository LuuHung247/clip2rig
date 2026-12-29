import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { execFileSync } from 'node:child_process';
import { fingerprint, baselineFingerprint } from '../support/evidence.mjs';

function fixture(run) {
  const root = mkdtempSync(join(tmpdir(), 'ui-template-evidence-'));
  try {
    execFileSync('git', ['init', '-q', root]);
    writeFileSync(join(root, '.gitignore'), readFileSync(new URL('../../.gitignore', import.meta.url)));
    const put = (name, text) => {
      const path = join(root, name);
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, text);
    };
    run(root, put);
  } finally { rmSync(root, { recursive: true, force: true }); }
}

test('source fingerprint ignores local agent context and generated artifacts', () => fixture((root, put) => {
  put('src/evidence/model.js', 'export const value = 1;');
  const initial = fingerprint(root);
  for (const path of ['HANDOFF.md', 'DESIGN.md', 'PRODUCT.md', 'AGENTS.md', 'README.md',
    'docs/design/notes.md', '.agent-local/chat.json', '.agents/skills/example/SKILL.md',
    'skills.lock.json', 'qa/evidence/smoke.json', 'qa/__screenshots__/test.png',
    'qa/test-results/trace.zip', 'screenshots/debug.png']) put(path, 'local update');
  assert.equal(fingerprint(root), initial);
}));

test('source, product media/content, tests and configuration invalidate evidence', () => fixture((root, put) => {
  for (const path of ['src/evidence/model.js', 'public/logo.svg', 'content/guide.md',
    'qa/fixtures/data.json', 'qa/tests/flow.spec.mjs', 'qa/routes.json', 'package-lock.json', '.gitignore']) {
    const before = fingerprint(root);
    put(path, path === '.gitignore' ? '# changed ignore policy\n' : 'changed product input');
    assert.notEqual(fingerprint(root), before, path);
  }
}));

test('tracked source deletion and ignored tracked notes are handled correctly', () => fixture((root, put) => {
  put('src/app.js', 'export const app = true;');
  put('HANDOFF.md', 'local context');
  execFileSync('git', ['-C', root, 'add', 'src/app.js']);
  execFileSync('git', ['-C', root, 'add', '-f', 'HANDOFF.md']);
  const before = fingerprint(root);
  put('HANDOFF.md', 'changed context');
  assert.equal(fingerprint(root), before);
  rmSync(join(root, 'src/app.js'));
  assert.notEqual(fingerprint(root), before);
}));

test('visual baseline changes have a separate evidence binding', () => fixture((root, put) => {
  const source = fingerprint(root);
  const empty = baselineFingerprint(root);
  put('qa/__screenshots__/chromium-390/example.png', 'first baseline');
  const initial = baselineFingerprint(root);
  assert.notEqual(initial, empty);
  put('qa/__screenshots__/chromium-390/example.png', 'reviewed replacement');
  assert.notEqual(baselineFingerprint(root), initial);
  assert.equal(fingerprint(root), source);
}));

test('unversioned workspaces fail explicitly instead of hashing unknown local files', () => {
  const root = mkdtempSync(join(tmpdir(), 'ui-template-no-git-'));
  try { assert.throws(() => fingerprint(root), /Git repository root/); }
  finally { rmSync(root, { recursive: true, force: true }); }
});
