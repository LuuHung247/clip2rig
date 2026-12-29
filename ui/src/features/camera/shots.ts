/** What the page says about shots and the curves it draws for them. */
import { distanceFor, eulerFromMatrix, matrixFromQuat } from './geometry'
import type { CameraDoc, Shot } from './types'

export const kindLabels: Record<Shot['kind'], string> = {
  blank: 'Empty frame',
  static: 'Still camera',
  planar: 'Flat pan and zoom',
  rotation: 'Camera turns in place',
  full3d: 'Camera moves through the scene',
  failed: 'Could not solve',
}
export const confidenceLabels: Record<Shot['confidence'], string> = {
  high: 'high', medium: 'medium', low: 'low', none: 'none',
}

export const solved = (shot: Shot) => shot.kind !== 'blank' && shot.frames.length > 0

/** Said under the confidence, when the result needs care. */
export function caution(shot: Shot): string | null {
  if (shot.kind === 'blank') return 'There is no background to solve the camera from.'
  if (!solved(shot)) return 'This shot has no camera.'
  if (shot.confidence === 'low' || shot.confidence === 'none') {
    return 'The camera of this shot may be wrong. Check it with the grid on the video before using it.'
  }
  return null
}

/** The sentence about the frames of a shot without a measured camera, counted from 1 as on screen. */
export function unmeasured(shot: Shot): string | null {
  const spells: [number, number][] = []
  for (const { frame, valid } of shot.frames) {
    if (valid) continue
    const last = spells[spells.length - 1]
    if (last && last[1] === frame) last[1] = frame + 1
    else spells.push([frame, frame + 1])
  }
  if (!spells.length) return null
  const listed = spells.map(([start, end]) => end > start + 1 ? `${start + 1}-${end}` : `${start + 1}`).join(', ')
  return `The camera could not be measured at frame ${listed}: there it is estimated, interpolated or held, not measured.`
}

export const shotAt = (doc: CameraDoc, frame: number): Shot =>
  doc.shots.find(shot => frame < shot.end) ?? doc.shots[doc.shots.length - 1]!

export type Series = { label: string; unit: string; values: number[]; floor: number }

/** Keep an angle continuous across the half turn. */
function unwrap(values: number[]) {
  let previous = values[0] ?? 0
  return values.map(value => (previous = value - 360 * Math.round((value - previous) / 360)))
}

/** Flat cameras move across the picture; the others turn. `floor` is the least
 * range a graph spans, so solver noise does not look like motion. */
export function graphSeries(shot: Shot): Series[] {
  const flat = shot.kind === 'planar' || shot.kind === 'static'
  const angles = shot.frames.map(frame => eulerFromMatrix(matrixFromQuat(frame.rotation)).map(v => v * 180 / Math.PI))
  const angle = (k: number) => unwrap(angles.map(values => values[k]!))
  // Planar units are half the picture height; shown as percent of the height.
  const move = (axis: 'x' | 'y') => shot.frames.map(frame => (frame.planar?.[axis] ?? 0) * 50)
  const first = shot.frames[0] ? distanceFor(shot.frames[0].fovY) : 1
  return [
    flat ? { label: 'Horizontal', unit: '%', values: move('x'), floor: 4 } : { label: 'Pan', unit: '°', values: angle(0), floor: 4 },
    flat ? { label: 'Vertical', unit: '%', values: move('y'), floor: 4 } : { label: 'Tilt', unit: '°', values: angle(1), floor: 4 },
    { label: 'Roll', unit: '°', values: angle(2), floor: 4 },
    { label: 'Zoom', unit: '×', values: shot.frames.map(frame => distanceFor(frame.fovY) / first), floor: .1 },
  ]
}
