/** How a bone that is a guess looks, on every canvas: the numbers of tools/scene_film_look.py (a test
 * compares them). It keeps its colour; long dashes with short gaps and hollow joints tell it apart. A
 * line too short for DASHES dashes is drawn hollow instead. Lengths are in line widths. */
const DASH = 3
const GAP = 0.8
const LEAST_GAP = 5
const SPILL = 5
const SHORTEST = 0.8
const LEAST_DASH = 1.5
const DASHES = 3
const OUTLINE = 3
const WIDER = 1.4
const HOLE = 0.55

type Point = [number, number]

export const jointRadius = (width: number) => Math.max(3, Math.round(width * 0.75))

/** Dash and gap along a line of this length, or null when there is no room for them. */
export function dashes(length: number, width: number, margin = 0, closed = false) {
  const gap = Math.max(LEAST_GAP, GAP * width) + SPILL
  const room = length - 2 * margin
  const wanted = Math.max(DASH * width, 2 * gap) + gap
  for (let count = Math.max(DASHES, Math.round((room + (closed ? 0 : gap)) / wanted)); count >= DASHES; count--) {
    const dash = (room - (closed ? count : count - 1) * gap) / count
    if (dash >= Math.max(LEAST_DASH * (gap - SPILL), SHORTEST * width)) return { dash, gap }
  }
  return null
}

/** A guessed line: where to stroke it and with which dashes (round caps end where a dash does). */
export function guessedLine(a: Point, b: Point, width: number) {
  const length = Math.hypot(b[0] - a[0], b[1] - a[1])
  const margin = jointRadius(width) + 1
  const found = dashes(length, width, margin)
  if (!found) return { from: a, to: b, pattern: [] as number[], hollow: true }
  const inset = margin + width / 2
  const at = (s: number): Point => [a[0] + (b[0] - a[0]) * s / length, a[1] + (b[1] - a[1]) * s / length]
  return { from: at(inset), to: at(length - inset), pattern: [Math.max(0.1, found.dash - width), found.gap + width], hollow: false }
}

/** The same for a circle. */
export function guessedRing(radius: number, width: number) {
  const found = dashes(2 * Math.PI * radius, width, 0, true)
  return found
    ? { pattern: [Math.max(0.1, found.dash - width), found.gap + width], hollow: false }
    : { pattern: [] as number[], hollow: true }
}

/** A hollow line: the two lines beside a-b and their width. The picture shows between them; it is wider
 * than a reading and more hole than line, or a small picture shows it solid. */
export function rails(a: Point, b: Point, width: number) {
  const wide = Math.max(8, width * WIDER)
  const rail = Math.max(2, Math.round(wide * (1 - HOLE) / 2))
  const apart = Math.max((wide - rail) / 2, (rail + OUTLINE) / 2 + 1)
  const length = Math.max(Math.hypot(b[0] - a[0], b[1] - a[1]), 1e-9)
  const [dx, dy] = [(a[1] - b[1]) / length * apart, (b[0] - a[0]) / length * apart]
  const lines = [1, -1].map(side => [[a[0] + side * dx, a[1] + side * dy], [b[0] + side * dx, b[1] + side * dy]] as [Point, Point])
  return { lines, width: rail }
}

/** The radii and width of a hollow circle, as of a hollow line. */
export function ringRails(radius: number, width: number) {
  const made = rails([0, 0], [1, 0], width)
  const apart = made.lines[0]![0][1]
  return { radii: [radius + apart, Math.max(1, radius - apart)], width: made.width }
}
