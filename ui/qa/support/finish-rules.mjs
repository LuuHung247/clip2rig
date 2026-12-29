// Finish checks for focus visibility and the countable copy tells of
// design-craft references/copy-tells.md, rebuilt for any language. Invisible focus
// and placeholder residue are objective failures; copy shapes are signals for the critic.

export const FOCUS_MIN_CONTRAST = 3;
const TWO_FRAGMENT_CAP = 1;
const EXCLAIM_CAP = 1;
const LIST_LIMIT = 6;

const channel = value => { const c = value / 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const rgb = color => (String(color).match(/[\d.]+/g) ?? []).slice(0, 3).map(Number);
const luminance = color => { const [r, g, b] = rgb(color); return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b); };

export function contrastRatio(a, b) {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (light + 0.05) / (dark + 0.05);
}

const listed = items => `${items.slice(0, LIST_LIMIT).join(', ')}${items.length > LIST_LIMIT ? ` and ${items.length - LIST_LIMIT} more` : ''}`;

// Samples come from pressing Tab on the rendered page: did the focused control change at all,
// and how strong is its ring against the ground (null when the change is not a ring).
export function assessFocus(samples) {
  const invisible = samples.filter(sample => !sample.changed).map(sample => sample.selector);
  const faint = samples.filter(sample => sample.changed && sample.contrast !== null && sample.contrast < FOCUS_MIN_CONTRAST).map(sample => sample.selector);
  return {
    blocking: invisible.length ? [`Focus is invisible on ${invisible.length} control(s) reached with Tab (${listed(invisible)}); give :focus-visible a ring or state change in the visual language, at least ${FOCUS_MIN_CONTRAST}:1 against its ground (WCAG 2.4.7)`] : [],
    signals: faint.length ? [`Focus ring under ${FOCUS_MIN_CONTRAST}:1 against its ground on ${listed(faint)}`] : [],
  };
}

const RESIDUE = /lorem ipsum|\{\{[^}]*\}\}|\[(company|brand|client) name\]|\bTODO\b|\*\*[^*]+\*\*|^#{1,3} /i;
const HEADING = /^h[1-6]$/;
// Two short sentences side by side ("Twelve rooms. Three ways to stay."): the house slogan.
const TWO_FRAGMENT = /^[^.!?]{2,48}[.!?]\s+[^.!?]{2,48}[.!?]?$/u;
const COPYRIGHT_YEAR = /(?:©|\(c\)|copyright)\s*(\d{4})(?!\s*[-–]\s*\d)/i;
const FILLER = ['seamless', 'cutting-edge', 'unlock', 'unleash', 'elevate', 'empower', 'supercharge', 'revolutionary', 'transformative',
  'world-class', 'best-in-class', 'game-changer', 'state-of-the-art', 'next-level', 'synergy', 'leverage', 'delve', 'tapestry', 'robust', 'unparalleled'];

export function copyFindings(texts, { year = new Date().getFullYear(), subsets = [] } = {}) {
  const blocking = [];
  const signals = [];
  const residue = [...new Set(texts.map(item => item.text.match(RESIDUE)?.[0]).filter(Boolean))];
  if (residue.length) blocking.push(`Placeholder or template residue on the page: ${listed(residue.map(item => `"${item}"`))}`);
  const twoFragment = texts.filter(item => HEADING.test(item.tag) && TWO_FRAGMENT.test(item.text.trim())).map(item => `"${item.text.trim()}"`);
  if (twoFragment.length > TWO_FRAGMENT_CAP) signals.push(`Copy: ${twoFragment.length} two-fragment headings ("X. Y."), a model house formula (cap 1): ${listed(twoFragment)}`);
  const exclaim = texts.filter(item => item.tag === 'p' && item.text.includes('!')).length;
  if (exclaim > EXCLAIM_CAP) signals.push(`Copy: exclamation marks in ${exclaim} body paragraphs; let facts carry the energy`);
  for (const item of texts) {
    const found = Number(item.text.match(COPYRIGHT_YEAR)?.[1]);
    if (found && found < year) { signals.push(`Copy: stale copyright year ${found} (now ${year})`); break; }
  }
  const englishOnly = subsets.length > 0 && subsets.every(subset => subset === 'latin');
  if (englishOnly) {
    const words = FILLER.filter(word => texts.some(item => new RegExp(`\\b${word}`, 'i').test(item.text)));
    if (words.length) signals.push(`Copy: filler words that stand in for facts (${words.join(', ')}); replace each with the fact it hides`);
  }
  return { blocking, signals };
}
