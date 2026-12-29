import { createHash } from 'node:crypto';
import { readFileSync, realpathSync } from 'node:fs';
import { isAbsolute, relative, resolve, sep } from 'node:path';
import { fingerprint } from './evidence.mjs';
import { registerOf, validateConcept } from './concept.mjs';
import { PHASES, readingIssues } from './reading.mjs';

export const digest = value => createHash('sha256').update(value).digest('hex');
const text = value => typeof value === 'string' && value.trim().length > 0;
const idPattern = /^[a-z][a-z0-9-]*$/;
function require(condition, message) { if (!condition) throw new Error(message); }

// Design rubric: each dimension is scored 1-5 with an observation; all must reach 4.
// Dimensions follow the register chosen in concept.json: an expressive campaign is
// judged on distinctiveness and motion, a restrained government or clinical service on
// clarity, trust and truthful state feedback. Both are judged on fidelity and finish.
const RUBRICS = {
  expressive: ['brief-fidelity', 'distinctiveness', 'composition-rhythm', 'typography', 'media', 'motion-interaction', 'finish'],
  balanced: ['brief-fidelity', 'clarity', 'composition-rhythm', 'typography', 'media', 'motion-interaction', 'finish'],
  restrained: ['brief-fidelity', 'clarity', 'hierarchy', 'typography', 'state-feedback', 'trust', 'finish'],
};
export const designDimensions = level => RUBRICS[level] ?? RUBRICS.balanced;
export const DESIGN_DIMENSIONS = RUBRICS.expressive;
export const DESIGN_PASS_SCORE = 4;
const REVIEWER_CONTEXTS = ['independent-agent', 'user', 'self'];

function checkDesignRubric(report, level) {
  require(REVIEWER_CONTEXTS.includes(report.reviewerContext), `reviewerContext must be one of ${REVIEWER_CONTEXTS.join(', ')}`);
  require(report.reviewerContext !== 'self' || text(report.independentUnavailable),
    'Design review must come from a fresh critic agent or the user; self-review needs independentUnavailable');
  require(text(report.swapTest), 'Design review needs a swap test: what stays specific without the hero media and copy');
  require(text(report.weakestScene), 'Design review must name the weakest scene');
  for (const name of designDimensions(level)) {
    const entry = report.scores?.[name];
    require(entry && Number.isInteger(entry.score) && entry.score >= 1 && entry.score <= 5 && text(entry.observation),
      `Design score ${name} needs an integer 1-5 and an observation`);
    require(entry.score >= DESIGN_PASS_SCORE, `Design score ${name} is ${entry.score}; iterate until at least ${DESIGN_PASS_SCORE}`);
  }
}

export function localFile(root, name) {
  require(text(name) && !isAbsolute(name), 'Expected a project-relative file');
  const base = realpathSync(root);
  const absolute = realpathSync(resolve(base, name));
  const path = relative(base, absolute);
  require(path !== '' && path !== '..' && !path.startsWith(`..${sep}`) && !isAbsolute(path), `File escapes project: ${name}`);
  return absolute;
}

export function loadContract(root, path = '.agent-local/goal.json') {
  const raw = readFileSync(localFile(root, path));
  const contract = JSON.parse(raw);
  require(contract.schemaVersion === 1 && text(contract.objective), 'Invalid goal version or objective');
  require(Array.isArray(contract.constraints) && contract.constraints.every(text), 'Goal constraints must be strings');
  require(Array.isArray(contract.inputs) && contract.inputs.every(text), 'Goal inputs must be file paths');
  require(Array.isArray(contract.criteria) && contract.criteria.length > 0, 'Goal needs acceptance criteria');
  const ids = new Set();
  for (const item of contract.criteria) {
    require(text(item.id) && idPattern.test(item.id) && !ids.has(item.id), 'Criterion IDs must be unique slugs');
    ids.add(item.id);
    require(item.maxAgeHours === undefined || (Number.isFinite(item.maxAgeHours) && item.maxAgeHours > 0), `Invalid evidence age: ${item.id}`);
    require(text(item.requirement) && ['automated', 'review'].includes(item.method), `Invalid criterion: ${item.id}`);
    require(item.rubric === undefined || (item.rubric === 'design' && item.method === 'review'), `Invalid rubric: ${item.id}`);
    if (item.reviewQuestions !== undefined) {
      require(item.method === 'review' && Array.isArray(item.reviewQuestions)
        && item.reviewQuestions.length > 0 && item.reviewQuestions.every(text)
        && new Set(item.reviewQuestions).size === item.reviewQuestions.length,
      `Invalid review questions: ${item.id}`);
    }
    require(Array.isArray(item.evidence) && item.evidence.length > 0 && item.evidence.every(text), `Missing evidence mapping: ${item.id}`);
  }
  require(Array.isArray(contract.coverage) && contract.coverage.length > 0, 'Goal needs a coverage review');
  const covered = new Set();
  for (const entry of contract.coverage) {
    require(text(entry.concern) && ['included', 'not-applicable'].includes(entry.decision), 'Invalid coverage decision');
    require(text(entry.reason), 'Coverage decisions need a reason');
    if (entry.decision === 'included') {
      require(Array.isArray(entry.criteria) && entry.criteria.length > 0, 'Included coverage needs criteria');
      for (const id of entry.criteria) { require(ids.has(id), `Unknown coverage criterion: ${id}`); covered.add(id); }
    }
  }
  require([...ids].every(id => covered.has(id)), 'Every criterion must map to a coverage concern');
  require(contract.concept === undefined || text(contract.concept), 'Concept must be a project-relative path');
  if (contract.concept !== undefined) {
    try { localFile(root, contract.concept); } catch { throw new Error(`Concept file is missing: ${contract.concept}. Run npm run concept:start`); }
  }
  const parts = [digest(raw)];
  for (const input of contract.inputs) parts.push(input, digest(readFileSync(localFile(root, input))));
  return { contract, contractFingerprint: digest(JSON.stringify(parts)), sourceFingerprint: fingerprint(root) };
}

export function assessGoal(root, path = '.agent-local/goal.json') {
  const current = loadContract(root, path);
  const issues = [];
  let level = 'expressive';
  if (current.contract.concept) {
    try { level = registerOf(JSON.parse(readFileSync(localFile(root, current.contract.concept), 'utf8'))); } catch { /* reported below */ }
  }
  for (const criterion of current.contract.criteria) {
    for (const name of criterion.evidence) {
      try {
        const report = JSON.parse(readFileSync(localFile(root, name), 'utf8'));
        require(report.schemaVersion === 1 && report.kind === criterion.method, 'Evidence kind does not match criterion');
        require(report.projectRoot === realpathSync(root), 'Evidence belongs to another project');
        require(report.sourceFingerprint === current.sourceFingerprint && report.contractFingerprint === current.contractFingerprint, 'Evidence is stale');
        require(report.status === 'passed', 'Evidence did not pass');
        require(Array.isArray(report.criteria) && report.criteria.includes(criterion.id), 'Evidence does not cover this criterion');
        require(text(report.recordedAt) && Number.isFinite(Date.parse(report.recordedAt)), 'Missing evidence timestamp');
        const age = Date.now() - Date.parse(report.recordedAt);
        require(age >= -300_000 && age <= (criterion.maxAgeHours ?? 24) * 3_600_000, 'Evidence expired or has a future timestamp');
        if (report.kind === 'automated') {
          require(report.exitCode === 0 && Array.isArray(report.command) && report.command.length > 0, 'Invalid command result');
          require(report.purpose === 'verification', 'Baseline creation is not verification');
        } else {
          require(text(report.reviewer) && text(report.observation), 'Review needs attribution and concrete observations');
          require(Array.isArray(report.findings) && report.findings.length === 0, 'Review has unresolved findings');
          if (criterion.rubric === 'design') checkDesignRubric(report, level);
        }
        require(Array.isArray(report.artifacts) && report.artifacts.length > 0, 'Evidence needs artifacts');
        for (const artifact of report.artifacts) {
          require(digest(readFileSync(localFile(root, artifact.path))) === artifact.sha256, `Artifact changed: ${artifact.path}`);
        }
        if (criterion.reviewQuestions) {
          require(Array.isArray(report.assessment) && report.assessment.length === criterion.reviewQuestions.length,
            'Each review question needs an assessment');
          const assessed = new Set();
          for (const answer of report.assessment) {
            require(criterion.reviewQuestions.includes(answer.question) && !assessed.has(answer.question),
              'Review assessment does not match the questions');
            assessed.add(answer.question);
            require(text(answer.observation) && answer.verdict === 'passed', 'Review question is unresolved or lacks observations');
            require(Array.isArray(answer.evidence) && answer.evidence.length > 0
              && answer.evidence.every(path => report.artifacts.some(artifact => artifact.path === path)),
            'Review assessment needs mapped artifacts');
          }
        }
      } catch (error) { issues.push({ criterion: criterion.id, evidence: name, problem: error.message }); }
    }
  }
  if (current.contract.concept) {
    let concept;
    try { concept = JSON.parse(readFileSync(localFile(root, current.contract.concept), 'utf8')); } catch (error) { concept = null; issues.push({ criterion: 'concept', evidence: current.contract.concept, problem: error.message }); }
    if (concept) {
      for (const problem of [...validateConcept(concept, { root, stage: 'complete' }), ...readingIssues(root, concept, PHASES)]) {
        issues.push({ criterion: 'concept', evidence: current.contract.concept, problem });
      }
    }
  }
  return { ready: issues.length === 0, objective: current.contract.objective, criteria: current.contract.criteria.length, issues };
}
