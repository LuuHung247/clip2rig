// Shared fixture: a reference research funnel that satisfies the gate, for tests whose
// subject is something else. Longlist scanned, shortlist measured, references kept.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { FUNNEL_RECEIPT, MIN_LONGLIST } from '../support/ref-funnel.mjs';
import { refSlug } from '../support/ref-summary.mjs';

export const SHORTLIST_URLS = [
  'https://carbondesignsystem.com/data-visualization/dashboards/',
  'https://www.shopify.com/admin',
  'https://godly.website/',
  'https://tympanus.net/codrops/demos/',
  'https://fontsinuse.com/',
];

export function research(keep = SHORTLIST_URLS.slice(0, 2)) {
  const kinds = ['system', 'product', 'gallery', 'demo', 'type'];
  return {
    queries: ['inventory dashboard per location stock', 'award winning game landing page', 'scroll storytelling dawn light'],
    shortlist: SHORTLIST_URLS.map((url, index) => ({
      url, kind: kinds[index], verdict: keep.includes(url) ? 'keep' : 'reject', why: `Reason ${index}`,
    })),
  };
}

export function writeFunnel(root, { scanned = MIN_LONGLIST, measured = SHORTLIST_URLS } = {}) {
  const longlist = [...SHORTLIST_URLS, ...Array.from({ length: Math.max(0, scanned - SHORTLIST_URLS.length) }, (_, index) => `https://example-${index}.com/`)].slice(0, scanned);
  mkdirSync(join(root, '.agent-local/refs'), { recursive: true });
  writeFileSync(join(root, FUNNEL_RECEIPT), JSON.stringify({
    scanned: longlist.map(url => ({ url, slug: refSlug(url) })),
    measured: measured.map(url => ({ url, slug: refSlug(url) })),
  }));
  for (const url of measured) {
    mkdirSync(join(root, '.agent-local/refs', refSlug(url)), { recursive: true });
    writeFileSync(join(root, '.agent-local/refs', refSlug(url), 'ref.json'), '{}');
  }
}
