import { defineConfig } from '@playwright/test';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const selftest = process.env.QA_SELFTEST === '1';
const baseURL = selftest ? 'http://127.0.0.1:43179' : process.env.QA_BASE_URL;
if (!baseURL) throw new Error('Set QA_BASE_URL to the local app URL and configure qa/routes.json before running product QA.');
const url = new URL(baseURL);
if (!['http:', 'https:'].includes(url.protocol)) throw new Error('QA_BASE_URL must use HTTP or HTTPS.');
if (!['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)) {
  throw new Error('This template runs action tests on localhost only. Configure authorized staging tests separately.');
}

export default defineConfig({
  testDir: '.',
  testMatch: selftest ? ['**/selftest/**/*.spec.mjs', '**/tests/**/*.spec.mjs'] : '**/tests/**/*.spec.mjs',
  outputDir: './test-results',
  snapshotPathTemplate: '{testDir}/__screenshots__/{projectName}/{arg}{ext}',
  updateSnapshots: 'none',
  forbidOnly: true,
  failOnFlakyTests: true,
  retries: 0,
  workers: 1,
  timeout: 30_000,
  expect: { timeout: 5_000, toHaveScreenshot: { animations: 'disabled', maxDiffPixelRatio: 0.001 } },
  reporter: [['list'], ['html', { outputFolder: 'playwright-report', open: 'never' }], ['json', { outputFile: 'test-results/results.json' }]],
  use: {
    baseURL,
    browserName: 'chromium',
    ...(process.env.QA_CHANNEL ? { channel: process.env.QA_CHANNEL } : {}),
    reducedMotion: 'reduce',
    colorScheme: 'light',
    locale: 'en-GB',
    timezoneId: 'Asia/Ho_Chi_Minh',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [390, 768, 1440].map(width => ({
    name: `chromium-${width}`,
    use: { viewport: { width, height: 900 } },
  })),
  ...(selftest ? {
    webServer: { command: 'node qa/fixtures/server.mjs', cwd: root, url: baseURL, reuseExistingServer: false, timeout: 15_000 },
  } : process.env.QA_SERVER_COMMAND ? {
    webServer: { command: process.env.QA_SERVER_COMMAND, cwd: root, url: baseURL, reuseExistingServer: false, timeout: 120_000 },
  } : {}),
});
