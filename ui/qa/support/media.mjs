// Media plan: every image the page ships has a known source. Generated images are grounded in
// real reference photographs collected with `npm run media:ref` (subject, light and material
// from life, never one photo's composition copied) and are presented as illustration. Where the
// page must show the real product or place, use the client's or licensed photographs, credited.
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

export const MEDIA_SOURCES = ['generated', 'photo', 'client', 'code'];
export const MIN_GENERATION_REFS = 2;
const text = value => typeof value === 'string' && value.trim().length > 0;

export function mediaIssues(concept, { root } = {}) {
  const assets = Array.isArray(concept?.media?.assets) ? concept.media.assets : [];
  const issues = [];
  for (const asset of assets) {
    const name = asset?.id ?? '?';
    if (!MEDIA_SOURCES.includes(asset?.source) || !text(asset?.use)) {
      issues.push(`media.assets ${name} needs source (${MEDIA_SOURCES.join('/')}) and use (where it appears and what it shows)`);
      continue;
    }
    if (asset.source === 'generated') {
      const refs = (Array.isArray(asset.refs) ? asset.refs : []).filter(text);
      if (refs.length < MIN_GENERATION_REFS) {
        issues.push(`Generated image ${name} needs at least ${MIN_GENERATION_REFS} real reference photographs (npm run media:ref -- <image urls>), opened with view_image before generating`);
      } else if (root) {
        const missing = refs.filter(ref => !/^https?:/.test(ref) && !existsSync(resolve(root, ref)));
        if (missing.length) issues.push(`Generated image ${name}: reference files not found (${missing.join(', ')}); fetch them with npm run media:ref`);
      }
    }
    if (asset.source === 'photo' && (!text(asset.credit) || !text(asset.license))) {
      issues.push(`Licensed photograph ${name} needs credit and license (and its source url)`);
    }
  }
  return issues;
}
