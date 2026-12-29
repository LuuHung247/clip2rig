// Pure summaries of what qa/ref.mjs measures on a reference site, so an agent can compare
// its own page with a professional reference using numbers, not only impressions.

const TOP_COLORS = 6;
const MIN_GAP = 4;

const round = (value, places = 2) => Math.round(value * 10 ** places) / 10 ** places;
const firstFamily = stack => String(stack ?? '').split(',')[0].trim().replace(/^["']|["']$/g, '');

function dominant(runs) {
  const byFamily = new Map();
  for (const run of runs) {
    const family = firstFamily(run.family);
    byFamily.set(family, (byFamily.get(family) ?? 0) + run.area);
  }
  const [family] = [...byFamily.entries()].sort((a, b) => b[1] - a[1])[0] ?? [null];
  if (!family) return null;
  const sizes = runs.filter(run => firstFamily(run.family) === family).sort((a, b) => b.area - a.area);
  return { family, size: sizes[0].size, weight: sizes[0].weight };
}

function typeSummary(text) {
  const body = dominant(text.filter(run => !run.heading));
  const heading = dominant(text.filter(run => run.heading));
  const scale = [...new Set(text.map(run => run.size))].sort((a, b) => a - b);
  const largestHeading = Math.max(0, ...text.filter(run => run.heading).map(run => run.size));
  return { body, heading, scale, ratio: body && largestHeading ? round(largestHeading / body.size, 1) : null };
}

function paletteSummary(colors) {
  const byValue = new Map();
  for (const color of colors) byValue.set(color.value, (byValue.get(color.value) ?? 0) + color.area);
  const total = [...byValue.values()].reduce((sum, area) => sum + area, 0) || 1;
  return [...byValue.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, TOP_COLORS)
    .map(([value, area]) => ({ value, share: round(area / total) }));
}

// Grid step that most spacing values sit on; stray odd values do not drag it to 1px.
const GRID_STEPS = [8, 6, 5, 4, 2];
const GRID_SHARE = 0.7;

function spacingSummary(gaps) {
  const usable = gaps.map(Math.round).filter(gap => gap >= MIN_GAP);
  const base = usable.length ? GRID_STEPS.find(step => usable.filter(gap => gap % step === 0).length / usable.length >= GRID_SHARE) ?? null : null;
  const counts = new Map();
  for (const gap of usable) counts.set(gap, (counts.get(gap) ?? 0) + 1);
  const common = [...counts.entries()].filter(([, count]) => count >= 2).sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([gap]) => gap);
  return { base, common };
}

export function summarizeRef(raw) {
  const motion = raw.motion ?? {};
  return {
    type: typeSummary(raw.text ?? []),
    palette: paletteSummary(raw.colors ?? []),
    spacing: spacingSummary(raw.gaps ?? []),
    layout: { contentWidth: raw.contentWidth ?? null, contentShare: raw.viewport ? round((raw.contentWidth ?? 0) / raw.viewport) : null },
    motion: {
      feedbackShare: motion.interactive ? round(motion.withTransition / motion.interactive) : null,
      hoverShare: motion.hoverSampled ? round(motion.hoverChanged / motion.hoverSampled) : null,
      movingOnScroll: motion.movingOnScroll ?? 0,
      animations: motion.animations ?? 0,
    },
  };
}

export function refSlug(url) {
  const parsed = new URL(url);
  if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error(`Only http(s) references are supported: ${url}`);
  const host = parsed.hostname.replace(/^www\./, '');
  const path = parsed.pathname.split('/').filter(Boolean).join('-');
  return [host, path].filter(Boolean).join('-').replace(/[^a-z0-9.-]+/gi, '-').toLowerCase().slice(0, 80);
}
