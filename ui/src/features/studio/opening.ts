/** Motion of the pages: the opening of the studio, the rows of the list, the pictures of a clip.
 *
 * Only GSAP's core is loaded: the timeline moves plain numbers that are written
 * to each element's opacity and translate, so the CSS plugin (a tenth of the
 * first download) is not needed. */
import { gsap } from 'gsap/gsap-core'

/** What rises into place: from how low and faint, how long, and when (seconds,
 * relative to the end of the one before). */
const STEPS = [
  ['[data-scene="command"]', 6, .35, .45, 0],
  ['[data-vfx="monitor"]', 10, .3, .55, '-=.28'],
  ['[data-scene="tracking"]', 8, .5, .4, '-=.26'],
] as const

export function playOpening(root: HTMLElement | null) {
  if (!root || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const styles: CSSStyleDeclaration[] = []
  const clear = (style: CSSStyleDeclaration) => { style.opacity = style.translate = '' }
  const scope = gsap.context(() => {
    const timeline = gsap.timeline()
    for (const [selector, y, opacity, duration, at] of STEPS) {
      const style = root.querySelector<HTMLElement>(selector)?.style
      if (!style) continue
      styles.push(style)
      const now = { opacity: Number(opacity), y: Number(y) }
      const paint = () => { style.opacity = String(now.opacity); style.translate = `0px ${now.y}px` }
      paint()                         // as it starts, until its turn comes
      timeline.to(now, { opacity: 1, y: 0, duration, ease: 'power2.out', onUpdate: paint, onComplete: () => clear(style) }, at)
    }
  }, root)
  return () => { scope.revert(); styles.forEach(clear) }
}

const still = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Rows come up one after the other. */
export function rise(rows: HTMLElement[]) {
  if (!rows.length || still()) return
  const clear = ({ style }: HTMLElement) => { style.opacity = style.translate = '' }
  const tweens = rows.map((row, index) => {
    const now = { opacity: 0, y: 8 }
    const paint = () => { row.style.opacity = String(now.opacity); row.style.translate = `0px ${now.y}px` }
    paint()
    return gsap.to(now, { opacity: 1, y: 0, duration: .3, delay: index * .025, ease: 'power2.out', onUpdate: paint, onComplete: () => clear(row) })
  })
  return () => { tweens.forEach(tween => tween.kill()); rows.forEach(clear) }
}

/** Seconds each picture of a clip stays. */
const STEP = .45

/** Shows the pictures of a sheet one after the other over the still one, once it is read. Returns the end of it. */
export function flip({ style }: HTMLElement, { sheetUrl, columns, tile, frames }:
  { sheetUrl: string; columns: number; tile: [number, number]; frames: number[] }) {
  if (still()) return
  const rows = Math.ceil(frames.length / columns)
  const now = { at: 0 }
  let tween: ReturnType<typeof gsap.to> | undefined
  const paint = () => {
    const at = Math.min(frames.length - 1, Math.floor(now.at))
    style.backgroundPosition = `${at % columns / Math.max(1, columns - 1) * 100}% ${Math.floor(at / columns) / Math.max(1, rows - 1) * 100}%`
  }
  const image = new Image()
  image.onload = () => {
    style.aspectRatio = `${tile[0]} / ${tile[1]}`
    style.backgroundSize = `${columns * 100}% ${rows * 100}%`
    style.backgroundImage = `url("${sheetUrl}")`
    tween = gsap.to(now, { at: frames.length, duration: frames.length * STEP, ease: 'none', repeat: -1, onStart: paint, onUpdate: paint })
  }
  image.src = sheetUrl
  return () => { image.onload = null; tween?.kill(); style.backgroundImage = '' }
}
