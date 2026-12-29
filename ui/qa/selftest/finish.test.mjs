import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assessFocus, copyFindings, contrastRatio } from '../support/finish-rules.mjs';

// Objective finish checks: invisible focus blocks (WCAG 2.4.7); copy tells counted by shape
// (design-craft copy-tells) are signals for the critic.

test('a control that shows no change when reached with Tab blocks; a faint ring is a signal', () => {
  const { blocking, signals } = assessFocus([
    { selector: 'button.ok', changed: true, contrast: 4.2 },
    { selector: 'button.filter', changed: false, contrast: null },
    { selector: 'a.skip-link', changed: false, contrast: null },
    { selector: 'a.nav', changed: true, contrast: 1.6 },
  ]);
  assert.equal(blocking.length, 1);
  assert.match(blocking[0], /button\.filter/);
  assert.match(blocking[0], /a\.skip-link/);
  assert.equal(signals.length, 1);
  assert.match(signals[0], /a\.nav/);
});

test('contrast ratio follows WCAG relative luminance', () => {
  assert.equal(Math.round(contrastRatio('rgb(0, 0, 0)', 'rgb(255, 255, 255)')), 21);
  assert.ok(contrastRatio('rgb(255, 214, 0)', 'rgb(255, 255, 255)') < 3);
});

const year = 2026;

test('copy tells are counted by shape, in any language', () => {
  const texts = [
    { tag: 'h1', text: 'Mở trang mới. Bật thế giới!' },
    { tag: 'h2', text: 'Twelve rooms. Three ways to stay.' },
    { tag: 'h2', text: 'Hôm nay đọc gì?' },
    { tag: 'p', text: 'Đi thôi! Phiêu lưu nào!' },
    { tag: 'p', text: 'Mây có một chiếc xe cũ!' },
    { tag: 'small', text: '© 2024 BẬT! Comic Club' },
  ];
  const { blocking, signals } = copyFindings(texts, { year, subsets: ['latin', 'vietnamese'] });
  assert.deepEqual(blocking, []);
  assert.ok(signals.some(signal => signal.includes('two-fragment') && signal.includes('2')));
  assert.ok(signals.some(signal => signal.includes('exclamation')));
  assert.ok(signals.some(signal => signal.includes('2024')));
});

test('placeholder residue on the rendered page blocks', () => {
  const { blocking } = copyFindings([{ tag: 'p', text: 'Lorem ipsum dolor sit amet' }, { tag: 'h2', text: 'Welcome to {{brand}}' }], { year, subsets: ['latin'] });
  assert.equal(blocking.length, 1);
  assert.match(blocking[0], /lorem ipsum/i);
  assert.match(blocking[0], /\{\{brand\}\}/);
});

test('English filler words are flagged only on English pages', () => {
  const texts = [{ tag: 'p', text: 'Unlock a seamless, cutting-edge experience.' }];
  assert.ok(copyFindings(texts, { year, subsets: ['latin'] }).signals.some(signal => signal.includes('seamless')));
  assert.deepEqual(copyFindings(texts, { year, subsets: ['latin', 'vietnamese'] }).signals.filter(signal => signal.includes('seamless')), []);
});
