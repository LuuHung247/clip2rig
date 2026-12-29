import { test, expect } from '@playwright/test';
import { loadManifest } from '../support/manifest.mjs';
import { checkPage, checkAccessibility, observeErrors, runFlow } from '../support/checks.mjs';

const { routes } = loadManifest();
for (const route of routes) {
  test(`${route.name} @smoke`, async ({ page }, testInfo) => {
    const errors = observeErrors(page);
    await checkPage(page, route);
    await runFlow(page, route);
    await testInfo.attach('rendered-page', { body: await page.screenshot({ fullPage: true }), contentType: 'image/png' });
    expect(errors, 'Unexpected browser or HTTP failures').toEqual([]);
  });

  test(`${route.name} @a11y`, async ({ page }, testInfo) => {
    await checkPage(page, route);
    const initial = await checkAccessibility(page);
    await testInfo.attach('axe-initial.json', { body: JSON.stringify(initial), contentType: 'application/json' });
    if (route.steps?.length) {
      await page.keyboard.press('Tab');
      expect(await page.evaluate(() => document.activeElement !== document.body), 'Keyboard focus must reach a control').toBeTruthy();
      await runFlow(page, route);
      const after = await checkAccessibility(page);
      await testInfo.attach('axe-after-flow.json', { body: JSON.stringify(after), contentType: 'application/json' });
    }
  });

  test(`${route.name} @visual`, async ({ page }) => {
    await checkPage(page, route);
    await expect(page).toHaveScreenshot(`${route.name}.png`, {
      fullPage: true,
      mask: (route.maskSelectors ?? []).map(selector => page.locator(selector)),
    });
    if (route.steps?.length) {
      await runFlow(page, route);
      await expect(page).toHaveScreenshot(`${route.name}-after-flow.png`, {
        fullPage: true,
        mask: (route.maskSelectors ?? []).map(selector => page.locator(selector)),
      });
    }
  });
}
