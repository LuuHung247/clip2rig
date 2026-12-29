import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

function requireValue(condition, message) {
  if (!condition) throw new Error(message);
}

function targetIsValid(target) {
  return target && typeof target.role === 'string' && target.role.length > 0
    && (target.name === undefined || typeof target.name === 'string');
}

export function validateManifest(manifest) {
  requireValue(Array.isArray(manifest?.routes) && manifest.routes.length > 0,
    'QA is not configured: add real routes and an asserted primary flow to qa/routes.json.');
  const names = new Set();
  let flows = 0;
  for (const route of manifest.routes) {
    requireValue(typeof route.name === 'string' && /^[a-z0-9-]+$/.test(route.name) && !names.has(route.name), 'Route names must be unique lowercase slugs.');
    names.add(route.name);
    requireValue(typeof route.path === 'string' && route.path.startsWith('/') && !route.path.startsWith('//')
      && !/[\\\r\n]/.test(route.path), `Route ${route.name} must use a local absolute path.`);
    requireValue(typeof route.heading === 'string' && route.heading.length > 0, `Route ${route.name} needs an expected heading.`);
    requireValue(route.maskSelectors === undefined || (Array.isArray(route.maskSelectors) && route.maskSelectors.every(s => typeof s === 'string' && s.length > 0)), 'Invalid screenshot masks.');
    const steps = route.steps ?? [];
    requireValue(Array.isArray(steps), 'steps must be an array.');
    requireValue(steps.length > 0 || route.readOnly === true, `Route ${route.name} needs a flow or an explicit readOnly flag.`);
    for (const step of steps) {
      requireValue(['click', 'fill', 'press', 'check', 'selectOption'].includes(step.action) && targetIsValid(step.target), 'Invalid flow action or target.');
      if (['fill', 'press', 'selectOption'].includes(step.action)) requireValue(typeof step.value === 'string', 'This action requires a string value.');
      if (step.expect) requireValue(
        (targetIsValid(step.expect.target) && typeof step.expect.text === 'string' && step.expect.text.length > 0)
        || (typeof step.expect.urlPath === 'string' && step.expect.urlPath.startsWith('/') && !step.expect.urlPath.startsWith('//')),
        'A flow outcome must assert visible text or a local URL path.',
      );
    }
    if (steps.length > 0) {
      requireValue(Boolean(steps.at(-1).expect), `Route ${route.name} needs a final asserted outcome.`);
      flows += 1;
    }
  }
  requireValue(flows > 0, 'Configure at least one primary interaction flow; page loads alone are not sufficient.');
  return manifest;
}

export function loadManifest() {
  const filename = process.env.QA_MANIFEST ?? fileURLToPath(new URL('../routes.json', import.meta.url));
  return validateManifest(JSON.parse(readFileSync(filename, 'utf8')));
}
