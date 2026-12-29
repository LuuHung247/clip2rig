// Browser-side probes shared by design:scan (our page) and design:ref (reference sites).
export const HOVER_SAMPLE = 8;
export const HOVER_WAIT_MS = 380;
export const INTERACTIVE = 'a[href], button, [role="button"], [role="tab"], summary, select, input:not([type="hidden"]), textarea, [tabindex="0"]';

function feedbackCoverage(selector) {
  const visible = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const moves = el => { const s = getComputedStyle(el); return s.transitionDuration.split(',').some(d => parseFloat(d) > 0) || (s.animationName && s.animationName !== 'none'); };
  const items = [...document.querySelectorAll(selector)].filter(visible);
  return { interactive: items.length, withTransition: items.filter(el => moves(el) || [...el.children].some(moves)).length };
}

const lookOf = el => {
  const s = getComputedStyle(el);
  const child = [...el.querySelectorAll('*')].slice(0, 12).map(node => getComputedStyle(node).transform).join(',');
  return [s.backgroundColor, s.color, s.transform, s.boxShadow, s.borderColor, s.opacity, s.textDecorationLine, s.textDecorationColor, child].join('|');
};

// Share of visible controls with a feedback transition, and whether hovering a sample changes them.
export async function feedback(page) {
  const coverage = await page.evaluate(feedbackCoverage, INTERACTIVE);
  const visibleHandles = [];
  for (const handle of await page.$$(INTERACTIVE)) if (await handle.isVisible().catch(() => false)) visibleHandles.push(handle);
  const stride = Math.max(1, Math.floor(visibleHandles.length / HOVER_SAMPLE));
  const sample = visibleHandles.filter((_, index) => index % stride === 0).slice(0, HOVER_SAMPLE);
  let hoverSampled = 0;
  let hoverChanged = 0;
  for (const handle of sample) {
    await page.mouse.move(0, 0);
    await handle.scrollIntoViewIfNeeded().catch(() => {});
    const before = await handle.evaluate(lookOf).catch(() => null);
    const hovered = await handle.hover({ timeout: 1500 }).then(() => true).catch(() => false);
    if (!hovered || before === null) continue;
    await page.waitForTimeout(HOVER_WAIT_MS);
    const after = await handle.evaluate(lookOf).catch(() => null);
    hoverSampled += 1;
    if (after !== null && after !== before) hoverChanged += 1;
  }
  await page.mouse.move(0, 0);
  return { ...coverage, hoverSampled, hoverChanged };
}

// Share of pixels that differ between two PNG screenshots, decoded on a canvas in the page.
export async function frameChange(page, before, after, maxWidth = 480) {
  return page.evaluate(async ([a, b, cap]) => {
    const load = src => new Promise((resolve, reject) => { const img = new Image(); img.onload = () => resolve(img); img.onerror = reject; img.src = src; });
    const [ia, ib] = await Promise.all([load(a), load(b)]);
    const width = Math.min(ia.width, ib.width, cap);
    const height = Math.round(width * Math.min(ia.height / ia.width, ib.height / ib.width));
    if (!width || !height) return 0;
    const pixels = img => { const canvas = new OffscreenCanvas(width, height); const ctx = canvas.getContext('2d'); ctx.drawImage(img, 0, 0, width, height); return ctx.getImageData(0, 0, width, height).data; };
    const pa = pixels(ia);
    const pb = pixels(ib);
    let changed = 0;
    for (let i = 0; i < pa.length; i += 4) {
      if (Math.abs(pa[i] - pb[i]) + Math.abs(pa[i + 1] - pb[i + 1]) + Math.abs(pa[i + 2] - pb[i + 2]) > 48) changed += 1;
    }
    return changed / (pa.length / 4);
  }, [`data:image/png;base64,${before.toString('base64')}`, `data:image/png;base64,${after.toString('base64')}`, maxWidth]);
}

// Fonts Chromium actually used to draw each element matching selector (CSS.getPlatformFontsForNode),
// keyed by the element's `attr` value. Shows fallback faces that the CSS stack alone hides.
export async function platformFonts(page, selector, attr) {
  const cdp = await page.context().newCDPSession(page);
  try {
    await cdp.send('DOM.enable');
    await cdp.send('CSS.enable');
    const { root } = await cdp.send('DOM.getDocument', { depth: -1 });
    const { nodeIds } = await cdp.send('DOM.querySelectorAll', { nodeId: root.nodeId, selector });
    const results = {};
    for (const nodeId of nodeIds) {
      const { attributes } = await cdp.send('DOM.getAttributes', { nodeId });
      const index = attributes.indexOf(attr);
      const id = index >= 0 ? attributes[index + 1] : String(nodeId);
      const { fonts } = await cdp.send('CSS.getPlatformFontsForNode', { nodeId });
      results[id] = fonts.map(font => ({ familyName: font.familyName, isCustomFont: font.isCustomFont, glyphCount: font.glyphCount }));
    }
    return results;
  } finally {
    await cdp.detach().catch(() => {});
  }
}
