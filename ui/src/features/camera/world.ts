/** The stabilised world of a shot: the background holds still and the picture frame moves. */
import type { Placement } from '@/lib/camera-slot'
import { pixelsToScreen, project, toPlane } from './geometry'
import type { Point } from './geometry'
import type { CameraDoc, Planar, Shot } from './types'

const MARGIN = .94
type Size = { width: number; height: number }

const corners = (aspect: number): Point[] => [[-aspect, 1], [aspect, 1], [aspect, -1], [-aspect, -1]]
const bounds = new WeakMap<Shot, [number, number, number, number]>()

/** Everything the frame visits in the shot, so the view does not breathe while playing. */
function reach(shot: Shot, aspect: number) {
  const cached = bounds.get(shot)
  if (cached) return cached
  const box: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity]
  for (const { planar } of shot.frames) {
    if (!planar) continue
    for (const corner of corners(aspect)) {
      const [x, y] = toPlane(planar, corner)
      box[0] = Math.min(box[0], x)
      box[1] = Math.min(box[1], y)
      box[2] = Math.max(box[2], x)
      box[3] = Math.max(box[3], y)
    }
  }
  bounds.set(shot, box)
  return box
}

function layout(planar: Planar, aspect: number, box: [number, number, number, number], marks: Point[], size: Size): Placement {
  const [left, bottom, right, top] = box
  const scale = MARGIN * Math.min(size.width / (right - left), size.height / (top - bottom))
  const onCanvas = ([x, y]: Point): Point => [
    size.width / 2 + (x - (left + right) / 2) * scale, size.height / 2 - (y - (top + bottom) / 2) * scale,
  ]
  return {
    place: (x, y, width, height) => onCanvas(toPlane(planar, pixelsToScreen([x, y], width, height))),
    outline: corners(aspect).map(corner => onCanvas(toPlane(planar, corner))),
    marks: marks.map(onCanvas),
  }
}

/** null when this frame has no 2D camera to undo. */
export function stabilise(doc: CameraDoc, shot: Shot, frame: number): ((size: Size) => Placement) | null {
  const planar = shot.frames[frame - shot.start]?.planar
  if (!planar) return null
  const aspect = doc.width / doc.height
  const box = reach(shot, aspect)
  // The first frame's screen is the background plane itself.
  const first = shot.frames[0]!
  const marks = shot.points.map(point => project(point, first.position, first.rotation, first.fovY))
    .filter((point): point is Point => !!point)
  return size => layout(planar, aspect, box, marks, size)
}
