import { expect } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';

export function target(page, spec) {
  return page.getByRole(spec.role, spec.name === undefined ? {} : { name: spec.name, exact: true });
}

export function observeErrors(page) {
  const errors = [];
  page.on('pageerror', error => errors.push(`pageerror: ${error.message}`));
  page.on('console', message => { if (message.type() === 'error') errors.push(`console: ${message.text()}`); });
  page.on('requestfailed', request => errors.push(`request failed: ${request.url()} (${request.failure()?.errorText})`));
  page.on('response', response => { if (response.status() >= 400) errors.push(`HTTP ${response.status()}: ${response.url()}`); });
  return errors;
}

export async function checkPage(page, route) {
  const response = await page.goto(route.path, { waitUntil: 'domcontentloaded' });
  expect(response?.ok(), 'The route must return a successful document response').toBeTruthy();
  const main = page.getByRole('main');
  await expect(main).toBeVisible();
  await expect(main.getByRole('heading', { name: route.heading, exact: true })).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  await expect(page.locator('body')).not.toContainText(/[\u2013\u2014]/);
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), {
    message: 'The page must not overflow horizontally',
  }).toBeLessThanOrEqual(1);
}

export async function runFlow(page, route) {
  for (const step of route.steps ?? []) {
    const element = target(page, step.target);
    await element[step.action](...(['fill', 'press', 'selectOption'].includes(step.action) ? [step.value] : []));
    if (step.expect?.target) {
      const outcome = target(page, step.expect.target);
      await expect(outcome).toBeVisible();
      await expect(outcome).toContainText(step.expect.text);
    }
    if (step.expect?.urlPath) await expect.poll(() => new URL(page.url()).pathname).toBe(step.expect.urlPath);
  }
}

export async function checkAccessibility(page) {
  const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']).analyze();
  expect(results.violations, JSON.stringify(results.violations, null, 2)).toEqual([]);
  return results;
}
