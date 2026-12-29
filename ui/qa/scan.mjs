// Rendered design scan: npm run design:scan (needs QA_BASE_URL and .agent-local/concept.json).
// Captures per-scene layout signatures and screenshots, then applies qa/support/scene-rules.mjs.
// A heuristic floor against repeated templates and missing media/motion; not a taste verdict.
import { chromium } from '@playwright/test';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { assessScenesByMode } from './support/scene-rules.mjs';
import { conceptSignals, validateConcept } from './support/concept.mjs';
import { readingIssues } from './support/reading.mjs';
import { feedback, frameChange, platformFonts } from './support/browser-probe.mjs';
import { assessGlyphs, fontLicenseIssues, fontUsage, subsetsForText, typeSignals } from './support/type.mjs';
import { assessFocus, contrastRatio, copyFindings } from './support/finish-rules.mjs';
import { assessIntro, assessVfx } from './support/vfx-rules.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const baseURL = process.env.QA_BASE_URL;
if (!baseURL) throw new Error('Set QA_BASE_URL to the running local app, for example http://127.0.0.1:5173');
const target = new URL(process.env.QA_SCAN_PATH ?? '/', baseURL);
if (!['localhost', '127.0.0.1', '[::1]'].includes(target.hostname)) throw new Error('Design scan runs against localhost only');
const conceptPath = process.env.QA_CONCEPT ?? `${root}.agent-local/concept.json`;
const concept = JSON.parse(readFileSync(conceptPath, 'utf8'));
const conceptRoot = fileURLToPath(new URL('..', `file://${conceptPath}`)); // project root: the folder holding .agent-local/
const planIssues = [...validateConcept(concept), ...readingIssues(conceptRoot, concept, ['concept', 'build'])];
const outDir = `${root}qa/evidence/scan/`;
mkdirSync(outDir, { recursive: true });

const VIEWPORTS = [{ name: 'desktop', width: 1440, height: 900 }, { name: 'mobile', width: 390, height: 844 }];
const SETTLE_MS = 700;

const MOTION_PROBE_MS = 140;
const LOAD_WINDOW_MS = 900;
const INTRO_LIMIT_MS = 6000;
const INTRO_POLL_MS = 100;
const INTRO_CHECK_MS = 350;

// A visible intro covers at least a quarter of the viewport and is not transparent.
function introVisible() {
  return [...document.querySelectorAll('[data-intro]')].some(el => {
    const s = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const area = Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0)) * Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0));
    return s.display !== 'none' && s.visibility !== 'hidden' && parseFloat(s.opacity) > 0.05 && area >= innerWidth * innerHeight * 0.25;
  });
}

async function waitIntroGone(page) {
  await page.waitForFunction(introVisible, null, { timeout: INTRO_LIMIT_MS, polling: INTRO_POLL_MS }).then(() => false, () => false);
  await page.waitForFunction(fn => !new Function(`return (${fn})()`)(), introVisible.toString(), { timeout: INTRO_LIMIT_MS, polling: INTRO_POLL_MS }).catch(() => {});
}

// First visit, reload in the same session, and reduced motion.
async function measureIntro(browser, viewport) {
  const size = { width: viewport.width, height: viewport.height };
  const context = await browser.newContext({ viewport: size, reducedMotion: 'no-preference' });
  const page = await context.newPage();
  const started = Date.now();
  await page.goto(target.href, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(INTRO_POLL_MS);
  const shown = await page.evaluate(introVisible);
  const firstVisit = { shown };
  if (shown) {
    firstVisit.skippable = await page.evaluate(() => [...document.querySelectorAll('[data-intro] button, [data-intro] [role="button"], [data-intro] a')].some(el => el.getBoundingClientRect().width > 0));
    await page.screenshot({ path: `${outDir}intro-start.png` });
    while (Date.now() - started < INTRO_LIMIT_MS && await page.evaluate(introVisible)) await page.waitForTimeout(INTRO_POLL_MS);
    firstVisit.endedMs = Date.now() - started;
  }
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(INTRO_CHECK_MS);
  const reload = { shown: await page.evaluate(introVisible) };
  await context.close();
  const reducedContext = await browser.newContext({ viewport: size, reducedMotion: 'reduce' });
  const reducedPage = await reducedContext.newPage();
  await reducedPage.goto(target.href, { waitUntil: 'domcontentloaded' });
  await reducedPage.waitForTimeout(INTRO_CHECK_MS);
  const reduced = { shown: await reducedPage.evaluate(introVisible) };
  await reducedContext.close();
  return { firstVisit, reload, reduced };
}

const ARRIVAL_WINDOW_MS = 650;
const VFX_WINDOW_MS = 500;

// Fresh desktop page: does the opening move, does each scene animate on arrival, does the
// signature [data-vfx] effect visibly animate? Saves frame pairs for the critic.
async function measureVfx(browser, viewport) {
  const context = await browser.newContext({ viewport: { width: viewport.width, height: viewport.height }, reducedMotion: 'no-preference' });
  const page = await context.newPage();
  // Openings often finish within a second, so sample right away and keep the largest change.
  await page.goto(target.href, { waitUntil: 'domcontentloaded' });
  const frames = [await page.screenshot()];
  for (let step = 0; step < 4; step += 1) {
    await page.waitForTimeout(LOAD_WINDOW_MS / 3);
    frames.push(await page.screenshot());
  }
  let best = { changed: 0, index: 1 };
  for (let index = 1; index < frames.length; index += 1) {
    const changed = await frameChange(page, frames[index - 1], frames[index]);
    if (changed > best.changed) best = { changed, index };
  }
  await waitIntroGone(page);
  writeFileSync(`${outDir}vfx-load-a.png`, frames[best.index - 1]);
  writeFileSync(`${outDir}vfx-load-b.png`, frames[best.index]);
  const load = { changed: best.changed };
  await page.waitForTimeout(SETTLE_MS);
  const ids = await page.evaluate(() => [...document.querySelectorAll('[data-scene]')].map(scene => scene.dataset.scene));
  const arrivals = [];
  for (const id of ids.slice(1)) {
    await page.evaluate(sceneId => {
      const scene = document.querySelector(`[data-scene="${CSS.escape(sceneId)}"]`);
      // Instant jump: smooth scrolling would count the scroll itself as scene motion.
      window.scrollTo({ top: scene.getBoundingClientRect().top + window.scrollY - window.innerHeight * 0.55, behavior: 'instant' });
    }, id);
    await page.waitForFunction(() => new Promise(done => { const y = window.scrollY; requestAnimationFrame(() => requestAnimationFrame(() => done(window.scrollY === y))); }), null, { timeout: 3000 }).catch(() => {});
    await page.waitForTimeout(40);
    const a = await page.screenshot();
    await page.waitForTimeout(ARRIVAL_WINDOW_MS);
    const b = await page.screenshot();
    const changed = await frameChange(page, a, b);
    if (changed >= 0.01) { writeFileSync(`${outDir}vfx-arrive-${id}-a.png`, a); writeFileSync(`${outDir}vfx-arrive-${id}-b.png`, b); }
    arrivals.push({ id, changed });
  }
  const vfxIds = await page.evaluate(() => [...new Set([...document.querySelectorAll('[data-vfx]')].map(el => el.dataset.vfx))]);
  const vfx = [];
  for (const id of vfxIds) {
    const handle = page.locator(`[data-vfx="${id}"]`).first();
    await handle.scrollIntoViewIfNeeded().catch(() => {});
    await page.waitForTimeout(200);
    const box = await handle.boundingBox();
    const a = await handle.screenshot().catch(() => page.screenshot());
    if (box) {
      for (let step = 0; step <= 8; step += 1) await page.mouse.move(box.x + (box.width * step) / 8, box.y + box.height / 2);
    }
    await page.waitForTimeout(VFX_WINDOW_MS);
    const b = await handle.screenshot().catch(() => page.screenshot());
    writeFileSync(`${outDir}vfx-signature-${id}-a.png`, a);
    writeFileSync(`${outDir}vfx-signature-${id}-b.png`, b);
    vfx.push({ id, changed: await frameChange(page, a, b, 1600) });
  }
  await context.close();
  return { load, arrivals, vfx };
}


// Scenes with motion in flight right now (entrances, scroll timelines, load-ins). CSS and Web
// Animations show up in getAnimations(); JS tweens such as GSAP write inline styles, so we also
// compare each scene's computed transform, opacity, clip-path and filter across a short window.
async function movingScenes() {
  const SAMPLE_GAP_MS = 120;
  const MAX_NODES = 150;
  const scenes = [...document.querySelectorAll('[data-scene]')];
  const running = scene => scene.getAnimations({ subtree: true }).some(animation => animation.playState === 'running'
    || (animation.playState === 'finished' && ['forwards', 'both'].includes(animation.effect?.getTiming?.().fill)));
  const snapshot = scene => [scene, ...scene.querySelectorAll('*')].slice(0, MAX_NODES).map(element => {
    const style = getComputedStyle(element);
    return `${style.transform}|${style.opacity}|${style.clipPath}|${style.filter}`;
  }).join(';');
  const before = scenes.map(snapshot);
  await new Promise(done => setTimeout(done, SAMPLE_GAP_MS));
  return scenes.filter((scene, index) => running(scene) || snapshot(scene) !== before[index]).map(scene => scene.dataset.scene);
}

// Typography on the rendered page. Groups visible text by its computed font settings and sets
// each group's letters (any script) in a hidden probe with the same settings, so
// CSS.getPlatformFontsForNode can show which letters fell back to a system font.
const MAX_TYPE_GROUPS = 40;

function typeProbes(maxGroups) {
  const visible = el => { const r = el.getBoundingClientRect(); const st = getComputedStyle(el); return r.width > 1 && r.height > 1 && st.visibility !== 'hidden' && st.display !== 'none'; };
  const describe = el => `${el.closest('[data-scene]') ? `[data-scene=${el.closest('[data-scene]').dataset.scene}] ` : ''}${el.tagName.toLowerCase()}${el.classList[0] ? `.${el.classList[0]}` : ''}`;
  const PROPS = ['fontFamily', 'fontWeight', 'fontStyle', 'fontStretch', 'textTransform', 'fontVariationSettings', 'fontFeatureSettings'];
  const groups = new Map();
  for (const el of document.body.querySelectorAll('*')) {
    const own = [...el.childNodes].filter(node => node.nodeType === 3).map(node => node.textContent).join('');
    if (!own.trim() || !visible(el)) continue;
    const style = getComputedStyle(el);
    const id = PROPS.map(prop => style[prop]).join('|');
    const group = groups.get(id) ?? { el, style: Object.fromEntries(PROPS.map(prop => [prop, style[prop]])), chars: new Set(), elements: 0 };
    group.elements += 1;
    for (const char of own.normalize('NFC')) if (/[\p{L}\p{M}]/u.test(char)) group.chars.add(char);
    groups.set(id, group);
  }
  const loaded = new Set([...document.fonts].map(face => face.family.replace(/["']/g, '').trim().toLowerCase()));
  const host = document.createElement('div');
  host.setAttribute('data-type-probe-root', '');
  host.style.cssText = 'position:absolute;left:-9999px;top:0;';
  document.body.append(host);
  const samples = [];
  [...groups.values()].filter(group => group.chars.size).slice(0, maxGroups).forEach((group, index) => {
    const span = document.createElement('span');
    span.setAttribute('data-type-probe', String(index));
    Object.assign(span.style, group.style, { fontSize: '32px' });
    span.textContent = [...group.chars].join('');
    host.append(span);
    const family = group.style.fontFamily.split(',')[0].replace(/["']/g, '').trim();
    samples.push({ id: String(index), selector: describe(group.el), family, webFont: loaded.has(family.toLowerCase()), chars: span.textContent, elements: group.elements });
  });
  return samples;
}

async function measureType(page) {
  const samples = await page.evaluate(typeProbes, MAX_TYPE_GROUPS);
  await page.evaluate(() => document.fonts.ready);
  const used = await platformFonts(page, '[data-type-probe]', 'data-type-probe');
  await page.evaluate(() => document.querySelector('[data-type-probe-root]')?.remove());
  return samples.map(sample => ({ ...sample, platform: used[sample.id] ?? [] }));
}

// Focus: snapshot each control unfocused, then press Tab and compare what changed on the
// focused control (ring, border, ground, colour, position) and the ring's contrast.
const FOCUS_TABS = 16;
const FOCUS_PROPS = ['outlineStyle', 'outlineWidth', 'outlineColor', 'boxShadow', 'borderColor', 'backgroundColor', 'color', 'textDecorationLine', 'transform', 'opacity', 'clipPath', 'left', 'top'];

async function measureFocus(page) {
  await page.evaluate(props => {
    document.activeElement?.blur?.();
    const focusable = [...document.querySelectorAll('a[href], button, input:not([type=hidden]), select, textarea, summary, [tabindex]:not([tabindex="-1"])')];
    window.__focusBase = new Map(focusable.map(el => {
      const look = pseudo => { const st = getComputedStyle(el, pseudo); return props.map(prop => st[prop]).join('|'); };
      return [el, `${look(null)}#${look('::before')}#${look('::after')}`];
    }));
  }, FOCUS_PROPS);
  const samples = [];
  const seen = new Set();
  for (let index = 0; index < FOCUS_TABS; index += 1) {
    await page.keyboard.press('Tab');
    const sample = await page.evaluate(props => {
      const el = document.activeElement;
      if (!el || el === document.body || !window.__focusBase.has(el)) return null;
      const look = pseudo => { const st = getComputedStyle(el, pseudo); return props.map(prop => st[prop]).join('|'); };
      const now = `${look(null)}#${look('::before')}#${look('::after')}`;
      const st = getComputedStyle(el);
      let ground = 'rgb(255, 255, 255)';
      for (let node = el.parentElement; node; node = node.parentElement) {
        const bg = getComputedStyle(node).backgroundColor;
        if (bg && !bg.startsWith('rgba(0, 0, 0, 0)') && bg !== 'transparent') { ground = bg; break; }
      }
      const ring = st.outlineStyle !== 'none' && parseFloat(st.outlineWidth) > 0 ? st.outlineColor : null;
      const selector = `${el.tagName.toLowerCase()}${el.classList[0] ? `.${el.classList[0]}` : ''}${el.textContent?.trim() ? ` "${el.textContent.trim().slice(0, 24)}"` : ''}`;
      return { selector, changed: now !== window.__focusBase.get(el), ring, ground };
    }, FOCUS_PROPS);
    if (!sample || seen.has(sample.selector)) continue;
    seen.add(sample.selector);
    samples.push({ selector: sample.selector, changed: sample.changed, contrast: sample.ring ? contrastRatio(sample.ring, sample.ground) : null });
  }
  await page.keyboard.press('Escape').catch(() => {});
  return samples;
}

const collectCopy = () => [...document.querySelectorAll('h1, h2, h3, h4, p, li, small, footer')]
  .filter(el => { const r = el.getBoundingClientRect(); return r.width > 1 && r.height > 1 && getComputedStyle(el).visibility !== 'hidden'; })
  .map(el => ({ tag: el.tagName.toLowerCase(), text: (el.innerText ?? '').replace(/\s+/g, ' ').trim() }))
  .filter(item => item.text.length > 1);

function shippedFiles(projectRoot) {
  const files = [];
  for (const dir of ['public', 'src']) {
    const base = join(projectRoot, dir);
    if (!existsSync(base)) continue;
    for (const entry of readdirSync(base, { recursive: true })) files.push(join(dir, String(entry)));
  }
  return files;
}

// Walk the page so scroll and intersection driven scenes reach their rendered state, and
// record which scenes move as they arrive. Optionally capture a frame of each first entrance.
async function settle(page, enterShots) {
  await page.waitForLoadState('load');
  await waitIntroGone(page);
  await page.evaluate(() => document.fonts.ready);
  const animated = new Set(await page.evaluate(movingScenes));
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  const step = await page.evaluate(() => window.innerHeight * 0.7);
  for (let y = 0; y < height; y += step) {
    await page.evaluate(top => window.scrollTo(0, top), y);
    await page.waitForTimeout(MOTION_PROBE_MS);
    for (const id of await page.evaluate(movingScenes)) {
      if (animated.has(id)) continue;
      animated.add(id);
      if (enterShots) await page.screenshot({ path: `${enterShots}enter-${id}.png` }).catch(() => {});
    }
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(SETTLE_MS);
  return [...animated];
}


function collect() {
  const MAX_NODES = 600;
  const visible = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const hasUrl = value => typeof value === 'string' && value.includes('url(');
  function columnsOf(scene, width) {
    let best = 1;
    for (const el of [scene, ...scene.querySelectorAll('*')].slice(0, MAX_NODES)) {
      const s = getComputedStyle(el);
      const flexRow = s.display.includes('flex') && !s.flexDirection.startsWith('column');
      if (!s.display.includes('grid') && !flexRow) continue;
      const kids = [...el.children].filter(visible).map(k => k.getBoundingClientRect()).filter(r => r.width > width * 0.15 && r.height > 40);
      if (kids.length < 2) continue;
      const first = kids[0];
      const row = kids.filter(r => r.top < first.bottom - 8 && r.bottom > first.top + 8);
      best = Math.max(best, row.length);
    }
    return best;
  }
  function mediaRatio(scene, rect) {
    let area = 0;
    const media = scene.querySelectorAll('img, picture, video, canvas, svg, [style*="url("]');
    for (const el of [...media].slice(0, MAX_NODES)) {
      if (el.closest('svg') && el.closest('svg') !== el) continue;
      if (!visible(el)) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 48 || r.height < 48) continue;
      const w = Math.max(0, Math.min(r.right, rect.right) - Math.max(r.left, rect.left));
      const h = Math.max(0, Math.min(r.bottom, rect.bottom) - Math.max(r.top, rect.top));
      area += w * h;
    }
    for (const el of [scene, ...scene.querySelectorAll('*')].slice(0, MAX_NODES)) {
      const images = [getComputedStyle(el).backgroundImage, getComputedStyle(el, '::before').backgroundImage, getComputedStyle(el, '::after').backgroundImage];
      if (images.some(hasUrl)) {
        const r = el.getBoundingClientRect();
        area += Math.max(0, Math.min(r.right, rect.right) - Math.max(r.left, rect.left)) * Math.max(0, Math.min(r.bottom, rect.bottom) - Math.max(r.top, rect.top));
      }
    }
    return Math.min(1, area / Math.max(1, rect.width * rect.height));
  }
  function ground(scene) {
    let el = scene; let color = getComputedStyle(el).backgroundColor;
    while ((color === 'rgba(0, 0, 0, 0)' || color === 'transparent') && el.parentElement) { el = el.parentElement; color = getComputedStyle(el).backgroundColor; }
    const own = [getComputedStyle(scene).backgroundImage, getComputedStyle(scene, '::before').backgroundImage, getComputedStyle(scene, '::after').backgroundImage];
    return `${color}|${own.some(v => v && v !== 'none') ? 'image' : 'none'}`;
  }
  function heading(scene, rect) {
    const h = scene.querySelector('h1, h2, h3, [role="heading"]');
    if (!h) return { headingSize: 0, align: 'none' };
    const r = h.getBoundingClientRect();
    const s = getComputedStyle(h);
    const centre = (r.left + r.width / 2 - rect.left) / Math.max(1, rect.width);
    const align = s.textAlign === 'center' && r.width > rect.width * 0.5 ? 'center' : centre < 0.4 ? 'left' : centre > 0.6 ? 'right' : 'center';
    return { headingSize: Math.round(parseFloat(s.fontSize)), align, headingDevice: headingDevice(h, s, r) };
  }
  function headingDevice(h, s, r) {
    const size = parseFloat(s.fontSize);
    let prev = h.previousElementSibling;
    if (!prev && h.parentElement) prev = h.parentElement.previousElementSibling;
    const prevText = prev?.textContent?.trim() ?? '';
    const eyebrow = !!prev && visible(prev) && prevText.length > 0 && prevText.length < 60 && parseFloat(getComputedStyle(prev).fontSize) < size * 0.5;
    const numbered = /^\s*\d{1,2}\s*([/.:|-]|$)/.test(eyebrow ? prevText : h.textContent ?? '');
    const accent = [...h.querySelectorAll('*')].some(child => child.textContent.trim() && getComputedStyle(child).color !== s.color);
    const lineHeight = parseFloat(s.lineHeight) || size * 1.2;
    const lines = Math.round(r.height / lineHeight) >= 2 ? 'multi' : 'single';
    return `${eyebrow ? 'eyebrow' : 'bare'}${numbered ? '+num' : ''}${accent ? '+accent' : ''}|${lines}`;
  }
  function animated(el) {
    if (el.getAnimations?.({ subtree: true }).length) return true;
    for (const node of [el, ...el.querySelectorAll('*')].slice(0, MAX_NODES)) {
      if (['CANVAS', 'VIDEO'].includes(node.tagName) || node.tagName.toLowerCase() === 'animate') return true;
      const s = getComputedStyle(node);
      if (s.animationName && s.animationName !== 'none') return true;
      if (s.transitionProperty !== 'none' && s.transitionDuration.split(',').some(d => parseFloat(d) > 0)) return true;
      if (s.animationTimeline && !['auto', 'none'].includes(s.animationTimeline)) return true;
    }
    return false;
  }
  const scenes = [...document.querySelectorAll('[data-scene]')].map(scene => {
    const rect = scene.getBoundingClientRect();
    const ratio = mediaRatio(scene, rect);
    const bg = ground(scene);
    return {
      id: scene.dataset.scene,
      signature: {
        columns: columnsOf(scene, rect.width), mediaRatio: Math.round(ratio * 100) / 100, bg,
        ...heading(scene, rect), height: Math.round((rect.height / window.innerHeight) * 100) / 100,
        hasVisual: ratio > 0.05 || bg.endsWith('|image') || !!scene.querySelector('canvas, video'),
      },
    };
  });
  const moments = [...new Set([...document.querySelectorAll('[data-moment]')].map(el => el.dataset.moment))].map(id => {
    const nodes = [...document.querySelectorAll(`[data-moment="${CSS.escape(id)}"]`)];
    return { id, found: nodes.length > 0, animated: nodes.some(animated) };
  });
  return { scenes, moments };
}

function infiniteLoops() {
  return document.getAnimations()
    .filter(animation => animation.playState === 'running' && animation.effect?.getComputedTiming?.().iterations === Infinity)
    .map(animation => {
      const el = animation.effect?.target;
      return el ? `${el.tagName.toLowerCase()}${el.id ? `#${el.id}` : ''}${el.classList?.length ? `.${[...el.classList].join('.')}` : ''}` : 'unknown';
    });
}

const browser = await chromium.launch();
const render = { url: target.href, viewports: [] };
try {
  for (const viewport of VIEWPORTS) {
    const context = await browser.newContext({ viewport: { width: viewport.width, height: viewport.height }, reducedMotion: 'no-preference' });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(target.href);
    const animatedScenes = await settle(page, viewport.name === 'desktop' ? outDir : null);
    const data = await page.evaluate(collect);
    if (viewport.name === 'desktop') {
      render.type = await measureType(page);
      render.copy = await page.evaluate(collectCopy);
      render.focus = await measureFocus(page);
    }
    const declaredMoments = (concept.moments ?? []).map(moment => moment.id);
    const moments = declaredMoments.map(id => data.moments.find(item => item.id === id) ?? { id, found: false, animated: false });
    await page.screenshot({ path: `${outDir}${viewport.name}-full.png`, fullPage: true });
    if (viewport.name === 'desktop') {
      for (const scene of data.scenes) {
        const handle = page.locator(`[data-scene="${scene.id}"]`).first();
        await handle.screenshot({ path: `${outDir}scene-${scene.id}.png` }).catch(() => {});
      }
    }
    const motion = { ...(await feedback(page)), animatedScenes };
    if (viewport.name === 'desktop') {
      render.intro = await measureIntro(browser, viewport);
      render.vfx = await measureVfx(browser, viewport);
    }
    await context.close();
    const reduced = await browser.newContext({ viewport: { width: viewport.width, height: viewport.height }, reducedMotion: 'reduce' });
    const reducedPage = await reduced.newPage();
    await reducedPage.goto(target.href);
    await settle(reducedPage);
    const infiniteUnderReduce = [...new Set(await reducedPage.evaluate(infiniteLoops))];
    await reduced.close();
    render.viewports.push({ ...viewport, scenes: data.scenes, moments, motion, infiniteUnderReduce, errors });
  }
} finally {
  await browser.close();
}

const rendered = assessScenesByMode(concept, render);
const desktopMotion = render.viewports.find(viewport => viewport.name === 'desktop')?.motion;
const vfxIssues = assessVfx(render.vfx ? { ...render.vfx, feedback: desktopMotion } : null).map(issue => `[vfx] ${issue}`);
const introIssues = assessIntro(concept, render.intro).map(issue => `[intro] ${issue}`);
const issues = [...planIssues.map(issue => `[concept] ${issue}`), ...rendered.blocking, ...vfxIssues, ...introIssues];
const projectRoot = conceptRoot.replace(/\/$/, '');
const usage = fontUsage(dirname(projectRoot), basename(projectRoot));
const typeIssues = [...assessGlyphs(render.type ?? []), ...fontLicenseIssues(shippedFiles(projectRoot))].map(issue => `[type] ${issue}`);
issues.push(...typeIssues);
const focus = assessFocus(render.focus ?? []);
const copy = copyFindings(render.copy ?? [], { subsets: subsetsForText((render.copy ?? []).map(item => item.text).join(' ')) });
issues.push(...focus.blocking.map(issue => `[a11y] ${issue}`), ...copy.blocking.map(issue => `[copy] ${issue}`));
const signals = [...conceptSignals(concept).map(signal => `[concept] ${signal}`), ...rendered.signals, ...typeSignals(concept, usage).map(signal => `[type] ${signal}`), ...focus.signals.map(signal => `[a11y] ${signal}`), ...copy.signals.map(signal => `[copy] ${signal}`)];
const pageFamilies = [...new Map((render.type ?? []).map(sample => [sample.family, { family: sample.family, webFont: sample.webFont, usedElsewhere: usage[sample.family.toLowerCase()] ?? [] }])).values()];
// The critic reads this: the planned type, the faces actually rendered and where else they were used.
writeFileSync(`${outDir}type.json`, JSON.stringify({ recordedAt: new Date().toISOString(), typography: concept.typography ?? null, pageFamilies, samples: render.type ?? [] }, null, 2) + '\n');
for (const viewport of render.viewports) for (const error of viewport.errors) issues.push(`[${viewport.name}] page error: ${error}`);
writeFileSync(`${outDir}report.json`, JSON.stringify({ recordedAt: new Date().toISOString(), ...render, issues, signals }, null, 2) + '\n');
// Static screenshots cannot show motion, so the critic reads this measured summary.
const motionSummary = Object.fromEntries(render.viewports.map(viewport => [viewport.name, { ...viewport.motion, scenes: viewport.scenes.length }]));
writeFileSync(`${outDir}motion.json`, JSON.stringify({ recordedAt: new Date().toISOString(), register: concept.register?.level ?? null, vfxPlan: concept.vfx ?? null, vfx: render.vfx ?? null, motionPass: concept.motionPass ?? null, measured: motionSummary }, null, 2) + '\n');

for (const viewport of render.viewports) {
  console.log(`\n${viewport.name} ${viewport.width}px`);
  for (const scene of viewport.scenes) {
    const s = scene.signature;
    console.log(`  ${scene.id.padEnd(18)} cols=${s.columns} media=${s.mediaRatio} align=${s.align} h=${s.headingSize}px ${s.headingDevice ?? "no-heading"} height=${s.height}x viewport ground=${s.bg}`);
  }
}
if (render.intro) {
  const i = render.intro;
  console.log(`\nintro: first visit ${i.firstVisit.shown ? `shown, ended ${i.firstVisit.endedMs}ms, skip ${i.firstVisit.skippable ? 'yes' : 'no'}` : 'none'}; reload ${i.reload.shown ? 'shown again' : 'skipped'}; reduced motion ${i.reduced.shown ? 'shown' : 'skipped'}`);
}
if (render.vfx) {
  const v = render.vfx;
  const pct = value => `${Math.round(value * 100)}%`;
  console.log(`\nvfx: load ${pct(v.load.changed)} changed; arrivals ${v.arrivals.map(item => `${item.id} ${pct(item.changed)}`).join(', ') || 'none'}; signature ${v.vfx.map(item => `${item.id} ${pct(item.changed)}`).join(', ') || 'none (add data-vfx)'}`);
}
if (render.type) {
  const faces = [...new Set(render.type.map(sample => `${sample.family}${sample.webFont ? '' : ' (system)'}`))];
  console.log(`\ntype: ${faces.join(', ')}; letters checked in ${render.type.length} style groups; see type.json`);
}
for (const viewport of render.viewports) {
  const m = viewport.motion ?? {};
  const moving = m.animatedScenes ?? [];
  console.log(`\nmotion ${viewport.name}: feedback ${m.withTransition}/${m.interactive} controls, hover changed ${m.hoverChanged}/${m.hoverSampled}, scenes moving on arrival ${moving.length}/${viewport.scenes.length} (${moving.join(', ') || 'none'})`);
}
console.log(`\nScreenshots: qa/evidence/scan/ (scene-*.png, enter-*.png entrance frames, desktop-full.png, mobile-full.png; motion.json for the critic). Open them; this scan is a floor, not a verdict.`);
if (signals.length) {
  console.log(`\nSignals for the critic (${signals.length}, not blocking in open mode):`);
  for (const signal of signals) console.log(`  - ${signal}`);
}
if (issues.length) {
  console.error(`\nDesign scan found ${issues.length} issue(s):`);
  for (const issue of issues) console.error(`  - ${issue}`);
  process.exit(1);
}
console.log('Design scan passed.');
