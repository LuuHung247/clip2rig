import { test, expect } from '@playwright/test';
import { validateManifest } from '../support/manifest.mjs';
import { checkPage, checkAccessibility, observeErrors, runFlow } from '../support/checks.mjs';

const route = {
  name: 'fixture', path: '/', heading: 'Test harness check',
  steps: [
    { action: 'fill', target: { role: 'textbox', name: 'Email' }, value: 'demo@example.com' },
    { action: 'press', target: { role: 'button', name: 'Send request' }, value: 'Enter', expect: { target: { role: 'status' }, text: 'Request received' } },
  ],
};

test('rejects empty, external and unasserted route contracts', () => {
  expect(() => validateManifest({ routes: [] })).toThrow('not configured');
  expect(() => validateManifest({ routes: [{ ...route, path: '//external.example' }] })).toThrow('local absolute path');
  expect(() => validateManifest({ routes: [{ ...route, steps: [{ action: 'click', target: { role: 'button' } }] }] })).toThrow('asserted outcome');
  expect(() => validateManifest({ routes: [{ ...route, steps: [], readOnly: true }] })).toThrow('primary interaction');
});

test('fixture passes smoke, keyboard flow and accessibility', async ({ page }, testInfo) => {
  validateManifest({ routes: [route] });
  const errors = observeErrors(page);
  await checkPage(page, route);
  await checkAccessibility(page);
  await page.keyboard.press('Tab');
  await expect(page.getByRole('textbox', { name: 'Email' })).toBeFocused();
  await runFlow(page, route);
  await checkAccessibility(page);
  await testInfo.attach('fixture-rendered', { body: await page.screenshot({ fullPage: true }), contentType: 'image/png' });
  expect(errors).toEqual([]);
});

test('detects horizontal overflow', async ({ page }) => {
  await expect(checkPage(page, { ...route, path: '/?fault=overflow' })).rejects.toThrow('overflow');
});

test('detects browser and failed HTTP responses', async ({ page }) => {
  const errors = observeErrors(page);
  await page.goto('/?fault=console');
  await expect.poll(() => errors.some(error => error.includes('fixture error'))).toBe(true);
  await page.goto('/?fault=http');
  await expect.poll(() => errors.some(error => error.includes('HTTP 500'))).toBe(true);
});

test('detects an unlabeled form field', async ({ page }) => {
  await page.goto('/?fault=a11y');
  await expect(checkAccessibility(page)).rejects.toThrow();
});

test('detects forbidden punctuation in rendered copy', async ({ page }) => {
  await expect(checkPage(page, { ...route, path: '/?fault=copy' })).rejects.toThrow();
});

test('a shell heading cannot substitute for missing route content', async ({ page }) => {
  await expect(checkPage(page, { ...route, path: '/?fault=shell-heading' })).rejects.toThrow();
});

test('visual baseline catches a changed layout', async ({ page }) => {
  await checkPage(page, route);
  await expect(page).toHaveScreenshot('fixture.png', { fullPage: true });
  // Compare the same baseline after an intentional visible regression.
  await page.getByRole('heading').evaluate(element => { element.style.fontSize = '60px'; });
  await expect(expect(page).toHaveScreenshot('fixture.png', { fullPage: true, timeout: 1000 })).rejects.toThrow();
});
