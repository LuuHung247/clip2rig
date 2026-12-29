import { test } from 'node:test';
import assert from 'node:assert/strict';
import { refSlug, summarizeRef } from '../support/ref-summary.mjs';

// Raw measurements as the browser collects them: text runs with font and size weighted by
// area, painted colors weighted by area, layout widths and motion counters.
const raw = {
  text: [
    { family: '"IBM Plex Sans", Arial, sans-serif', size: 16, weight: 400, area: 90000, heading: false },
    { family: '"IBM Plex Sans", Arial, sans-serif', size: 14, weight: 400, area: 30000, heading: false },
    { family: '"IBM Plex Serif", serif', size: 48, weight: 300, area: 20000, heading: true },
    { family: '"IBM Plex Serif", serif', size: 28, weight: 400, area: 9000, heading: true },
    { family: 'monospace', size: 13, weight: 400, area: 500, heading: false },
  ],
  colors: [
    { value: 'rgb(255, 255, 255)', area: 700000, kind: 'background' },
    { value: 'rgb(22, 22, 22)', area: 120000, kind: 'text' },
    { value: 'rgb(15, 98, 254)', area: 20000, kind: 'background' },
    { value: 'rgb(255, 255, 255)', area: 5000, kind: 'text' },
  ],
  gaps: [16, 16, 32, 16, 24, 32, 64, 16, 8],
  contentWidth: 1312,
  viewport: 1440,
  motion: { interactive: 40, withTransition: 34, hoverSampled: 8, hoverChanged: 7, movingOnScroll: 12, animations: 20 },
};

test('summarizes fonts by visual weight, separating heading and body faces', () => {
  const summary = summarizeRef(raw);
  assert.equal(summary.type.body.family, 'IBM Plex Sans');
  assert.equal(summary.type.heading.family, 'IBM Plex Serif');
  assert.deepEqual(summary.type.scale, [13, 14, 16, 28, 48]);
  assert.equal(summary.type.ratio, 3);
});

test('keeps the dominant palette by area and reports spacing rhythm and motion share', () => {
  const summary = summarizeRef(raw);
  assert.deepEqual(summary.palette.slice(0, 3).map(item => item.value), ['rgb(255, 255, 255)', 'rgb(22, 22, 22)', 'rgb(15, 98, 254)']);
  assert.equal(summary.spacing.base, 8);
  assert.deepEqual(summary.spacing.common, [16, 32]);
  assert.equal(summary.layout.contentShare, 0.91);
  assert.equal(summary.motion.feedbackShare, 0.85);
  assert.equal(summary.motion.movingOnScroll, 12);
});

test('turns a URL into a safe folder name', () => {
  assert.equal(refSlug('https://carbondesignsystem.com/data-visualization/dashboards/'), 'carbondesignsystem.com-data-visualization-dashboards');
  assert.equal(refSlug('https://www.awwwards.com/'), 'awwwards.com');
  assert.throws(() => refSlug('file:///etc/passwd'));
});
