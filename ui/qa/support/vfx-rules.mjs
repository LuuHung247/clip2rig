// Mandatory motion and VFX, measured on the rendered page. Every brief gets an orchestrated
// opening, scenes that animate as they arrive, a live signature effect and designed feedback.
// The register tunes intensity and style; it never removes motion. Blocking in every mode.
// Inputs are changed-pixel ratios between two frames (qa/scan.mjs), so CSS, GSAP, SVG
// filters and canvas effects all count.

export const VFX_RULES = {
  moved: 0.01, // share of pixels that must change between two frames to count as motion
  arrivalShare: 0.5, // scenes after the opening that must animate when they arrive
  feedbackShare: 0.6, // controls with a designed hover/press/focus transition
  signature: 0.003, // signature effects are measured inside their own element at full resolution
};

const pct = value => `${Math.round(value * 100)}%`;

export function assessVfx(measure) {
  const issues = [];
  if (!measure) return issues;
  const { moved, arrivalShare, feedbackShare, signature } = VFX_RULES;
  if (!(measure.load?.changed >= moved)) {
    issues.push(`Nothing moves while the page loads (${pct(measure.load?.changed ?? 0)} of pixels changed); build an orchestrated opening: a GSAP timeline, SplitText title, clip-path or mask reveal, staged media`);
  }
  const arrivals = measure.arrivals ?? [];
  const moving = arrivals.filter(scene => scene.changed >= moved);
  if (arrivals.length && moving.length / arrivals.length < arrivalShare) {
    const still = arrivals.filter(scene => scene.changed < moved).map(scene => scene.id).join(', ');
    issues.push(`Only ${moving.length}/${arrivals.length} scenes animate as they scroll into view (static: ${still}); give each its own entrance or scroll-scrubbed motion`);
  }
  const vfx = measure.vfx ?? [];
  if (!vfx.length) {
    issues.push('No signature effect found: build the concept vfx.signature and mark its element with data-vfx="<id>" (particles, SVG filter, masked reveal, scroll-scrubbed sequence...)');
  }
  for (const effect of vfx) {
    if (!(effect.changed >= signature)) issues.push(`Signature effect ${effect.id} barely moves (${(effect.changed * 100).toFixed(2)}% of its pixels change in half a second while visible and swept by the pointer); make it clearly visible: more, larger or brighter particles, stronger motion`);
  }
  const feedback = measure.feedback;
  if (feedback?.interactive && feedback.withTransition / feedback.interactive < feedbackShare) {
    issues.push(`Only ${feedback.withTransition}/${feedback.interactive} controls have designed feedback transitions; give buttons, links, cards, rows and inputs hover, press and focus motion`);
  }
  return issues;
}

// Intro: a short opening sequence before the page appears, like a film title. Required on
// expressive pages, optional on balanced, never on restrained task pages. It must end fast,
// offer a skip, play once per session and step aside under reduced motion.
export const INTRO_RULES = { maxMs: 3500 };

export function assessIntro(concept, intro) {
  const issues = [];
  if (!intro) return issues;
  const level = concept?.register?.level ?? 'balanced';
  const shown = Boolean(intro.firstVisit?.shown);
  if (level === 'restrained') {
    if (shown) issues.push('A restrained task page must not block the task with an intro; remove the data-intro sequence');
    return issues;
  }
  if (!shown) {
    if (level === 'expressive') issues.push('Add the intro sequence planned in vfx.intro: a full-screen opening marked data-intro that resolves into the hero on the first visit');
    return issues;
  }
  if (!(intro.firstVisit.endedMs <= INTRO_RULES.maxMs)) issues.push(`The intro must finish within ${INTRO_RULES.maxMs}ms (took ${intro.firstVisit.endedMs ?? 'too long'}ms); end early once assets are ready`);
  if (!intro.firstVisit.skippable) issues.push('The intro needs a visible skip button inside data-intro');
  if (intro.reload?.shown) issues.push('The intro must play once per session; a reload in the same session should go straight to the page (sessionStorage)');
  if (intro.reduced?.shown) issues.push('Under reduced motion the intro must be skipped and the page shown at once');
  return issues;
}
