import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync, cpSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { assessGoal, loadContract, digest } from '../support/goal-contract.mjs';

let root;
const put = (path, value) => { mkdirSync(join(root, path, '..'), { recursive: true }); writeFileSync(join(root, path), typeof value === 'string' ? value : JSON.stringify(value)); };
const read = path => JSON.parse(readFileSync(join(root, path), 'utf8'));
function report(kind, id) {
  const current = loadContract(root);
  const artifact = `qa/evidence/${id}.txt`;
  put(artifact, `Observed ${id}`);
  return {
    schemaVersion: 1, kind, criteria: [id], status: 'passed', projectRoot: root,
    sourceFingerprint: current.sourceFingerprint, contractFingerprint: current.contractFingerprint,
    recordedAt: new Date().toISOString(), command: ['node', '--test'], exitCode: 0, purpose: 'verification',
    reviewer: 'test fixture', observation: 'Fixture observations, not a real product review', findings: [],
    artifacts: [{ path: artifact, sha256: digest(`Observed ${id}`) }],
  };
}
function complete() {
  put('qa/evidence/code.json', report('automated', 'code'));
  put('qa/evidence/review.json', report('review', 'review'));
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'ui-goal-'));
  spawnSync('git', ['init', '-q', root]);
  put('.gitignore', '.agent-local/\nqa/evidence/\ndocs/\n');
  put('src/entry.js', 'export {};\n');
  put('docs/brief.md', 'A user-defined workflow with no known project label.');
  put('.agent-local/goal.json', {
    schemaVersion: 1, objective: 'Complete an unfamiliar task with verified acceptance', constraints: ['Preserve source truth'],
    inputs: ['docs/brief.md'],
    criteria: [
      { id: 'code', requirement: 'Behavior checks pass', method: 'automated', evidence: ['qa/evidence/code.json'] },
      { id: 'review', requirement: 'Output meets the brief', method: 'review', evidence: ['qa/evidence/review.json'] },
    ],
    coverage: [{ concern: 'Unknown domain, task-specific invariants', decision: 'included', reason: 'Derived from actual request', criteria: ['code', 'review'] }],
  });
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

test('missing evidence and code-only success cannot finish the goal', () => {
  assert.equal(assessGoal(root).issues.length, 2);
  put('qa/evidence/code.json', report('automated', 'code'));
  assert.equal(assessGoal(root).ready, false);
});
test('matching automated and attributed review evidence can complete an unfamiliar use case', () => {
  complete(); assert.equal(assessGoal(root).ready, true);
});
test('source changes invalidate evidence', () => {
  complete(); put('src/entry.js', 'export const changed = true;\n');
  assert.ok(assessGoal(root).issues.every(item => item.problem === 'Evidence is stale'));
});
test('changing requirements cannot silently keep the old pass', () => {
  complete(); const goal = read('.agent-local/goal.json'); goal.constraints.push('New user constraint'); put('.agent-local/goal.json', goal);
  assert.equal(assessGoal(root).ready, false);
});
test('declared local brief changes invalidate evidence despite Git ignore', () => {
  complete(); put('docs/brief.md', 'The actual requirement changed');
  assert.equal(assessGoal(root).ready, false);
});
test('changed artifacts and unresolved review findings prevent completion', () => {
  complete(); put('qa/evidence/code.txt', 'replaced output');
  assert.equal(assessGoal(root).ready, false);
  complete(); const review = read('qa/evidence/review.json'); review.findings.push('Primary outcome still broken'); put('qa/evidence/review.json', review);
  assert.equal(assessGoal(root).ready, false);
});
test('a failed exit, wrong coverage or baseline creation is not a passing check', () => {
  for (const change of [{ exitCode: 1 }, { criteria: ['other'] }, { purpose: 'baseline-generation' }]) {
    complete(); const result = read('qa/evidence/code.json'); put('qa/evidence/code.json', { ...result, ...change });
    assert.equal(assessGoal(root).ready, false);
  }
});
test('old reports cannot pass simply because source is unchanged', () => {
  complete(); const result = read('qa/evidence/code.json'); result.recordedAt = '2000-01-01T00:00:00Z'; put('qa/evidence/code.json', result);
  assert.equal(assessGoal(root).ready, false);
});
test('empty criteria, missing mappings and duplicate IDs are rejected', () => {
  const original = read('.agent-local/goal.json');
  for (const change of [{ criteria: [] }, { coverage: [] }, { criteria: [original.criteria[0], original.criteria[0]] }]) {
    put('.agent-local/goal.json', { ...original, ...change }); assert.throws(() => loadContract(root));
  }
});
test('evidence from another project and escaping input paths are rejected', () => {
  complete(); const result = read('qa/evidence/code.json'); result.projectRoot = tmpdir(); put('qa/evidence/code.json', result);
  assert.equal(assessGoal(root).ready, false);
  symlinkSync('/etc/hosts', join(root, 'outside'));
  const goal = read('.agent-local/goal.json'); goal.inputs = ['outside']; put('.agent-local/goal.json', goal);
  assert.throws(() => loadContract(root), /escapes project/);
});
test('recorder runs explicit argv and reports command failures without auto-passing', () => {
  cpSync(new URL('../support/', import.meta.url), join(root, 'qa/support'), { recursive: true });
  cpSync(new URL('../verify.mjs', import.meta.url), join(root, 'qa/verify.mjs'));
  for (const exitCode of [0, 7]) {
    const result = spawnSync(process.execPath, ['qa/verify.mjs', 'code', 'code', '--', process.execPath, '-e', `console.log('check output'); process.exit(${exitCode})`], { cwd: root, encoding: 'utf8' });
    assert.equal(result.status, exitCode, result.stderr);
    const evidence = read('qa/evidence/checks/code.json');
    assert.equal(evidence.status, exitCode === 0 ? 'passed' : 'failed');
    assert.equal(evidence.exitCode, exitCode);
    assert.equal(readFileSync(join(root, evidence.artifacts[0].path), 'utf8').trim(), 'check output');
  }
});
test('a command that mutates verification inputs cannot certify the result', () => {
  cpSync(new URL('../support/', import.meta.url), join(root, 'qa/support'), { recursive: true });
  cpSync(new URL('../verify.mjs', import.meta.url), join(root, 'qa/verify.mjs'));
  const command = "require('node:fs').writeFileSync('src/entry.js', 'changed')";
  const result = spawnSync(process.execPath, ['qa/verify.mjs', 'code', 'code', '--', process.execPath, '-e', command], { cwd: root, encoding: 'utf8' });
  assert.equal(result.status, 1);
  assert.equal(read('qa/evidence/checks/code.json').status, 'failed');
});

function questionReview() {
  const goal = read('.agent-local/goal.json');
  goal.criteria[1].reviewQuestions = ['Does the output carry the intended meaning?', 'Does the hierarchy fit the audience?'];
  put('.agent-local/goal.json', goal);
  complete();
  const review = read('qa/evidence/review.json');
  review.assessment = goal.criteria[1].reviewQuestions.map(question => ({
    question, observation: 'Concrete fixture observation for this question', verdict: 'passed', evidence: ['qa/evidence/review.txt'],
  }));
  put('qa/evidence/review.json', review);
  return review;
}
test('declared review questions require actual per-question assessment', () => {
  questionReview();
  assert.equal(assessGoal(root).ready, true);
  const review = read('qa/evidence/review.json'); delete review.assessment; put('qa/evidence/review.json', review);
  assert.equal(assessGoal(root).ready, false);
});
test('missing, duplicate or unrelated question answers cannot pass a review', () => {
  for (const mutate of [r => r.assessment.pop(), r => { r.assessment[1] = r.assessment[0]; }, r => { r.assessment[0].question = 'Different question'; }]) {
    const review = questionReview(); mutate(review); put('qa/evidence/review.json', review);
    assert.equal(assessGoal(root).ready, false);
  }
});
test('review questions need observations, a passing verdict and real artifact mapping', () => {
  for (const change of [{ observation: '' }, { verdict: 'unverified' }, { verdict: 'failed' }, { evidence: [] }, { evidence: ['unreviewed.png'] }]) {
    const review = questionReview(); Object.assign(review.assessment[0], change); put('qa/evidence/review.json', review);
    assert.equal(assessGoal(root).ready, false);
  }
});
test('empty, duplicate questions and automated criteria pretending to be reviews are rejected', () => {
  const original = read('.agent-local/goal.json');
  for (const questions of [[], ['same', 'same']]) {
    const goal = structuredClone(original); goal.criteria[1].reviewQuestions = questions; put('.agent-local/goal.json', goal);
    assert.throws(() => loadContract(root), /review questions/);
  }
  const goal = structuredClone(original); goal.criteria[0].reviewQuestions = ['not a command check']; put('.agent-local/goal.json', goal);
  assert.throws(() => loadContract(root), /review questions/);
});

const DESIGN = ['brief-fidelity', 'distinctiveness', 'composition-rhythm', 'typography', 'media', 'motion-interaction', 'finish'];
function rubricReview(overrides = {}) {
  const goal = read('.agent-local/goal.json');
  goal.criteria[1].rubric = 'design';
  put('.agent-local/goal.json', goal);
  complete();
  const review = read('qa/evidence/review.json');
  Object.assign(review, {
    reviewerContext: 'independent-agent',
    swapTest: 'Without the hero image and copy, the torn ledger grid and thaw sequence still read as this brief',
    weakestScene: 'scars: still the least specific section',
    scores: Object.fromEntries(DESIGN.map(name => [name, { score: 4, observation: `Concrete ${name} observation` }])),
  }, overrides);
  put('qa/evidence/review.json', review);
  return review;
}
test('a design rubric review needs every dimension scored at least 4 with observations', () => {
  rubricReview();
  assert.equal(assessGoal(root).ready, true);
  for (const mutate of [r => { r.scores.media.score = 3; }, r => { delete r.scores.typography; }, r => { r.scores.finish.observation = ''; }, r => { r.swapTest = ''; }, r => { r.weakestScene = ''; }]) {
    const review = rubricReview(); mutate(review); put('qa/evidence/review.json', review);
    assert.equal(assessGoal(root).ready, false);
  }
});
test('a design rubric review cannot be a plain self-review unless independence was unavailable', () => {
  rubricReview({ reviewerContext: 'self' });
  assert.equal(assessGoal(root).ready, false);
  rubricReview({ reviewerContext: 'self', independentUnavailable: 'Runtime has no subagent tool in this session' });
  assert.equal(assessGoal(root).ready, true);
});
test('a declared concept must exist and pass its completion checks', () => {
  complete();
  const goal = read('.agent-local/goal.json'); goal.concept = '.agent-local/concept.json'; put('.agent-local/goal.json', goal);
  assert.throws(() => loadContract(root), /concept/i);
  put('.agent-local/concept.json', { schemaVersion: 1 });
  complete();
  const result = assessGoal(root);
  assert.equal(result.ready, false);
  assert.ok(result.issues.some(issue => issue.criterion === 'concept'));
});
test('restrained interfaces are judged on clarity, trust and state feedback instead of spectacle', async () => {
  const { designDimensions } = await import('../support/goal-contract.mjs');
  const restrained = designDimensions('restrained');
  for (const name of ['clarity', 'hierarchy', 'state-feedback', 'trust']) assert.ok(restrained.includes(name), name);
  for (const name of ['distinctiveness', 'motion-interaction']) assert.ok(!restrained.includes(name), name);
  assert.deepEqual(designDimensions('expressive'), DESIGN);
  assert.ok(designDimensions('balanced').includes('clarity'));
});
