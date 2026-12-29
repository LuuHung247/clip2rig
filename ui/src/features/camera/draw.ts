/** Canvas drawing of the solved camera: over the video, and as a 3D view. */
import { distanceFor, matrixFromEuler, matrixFromQuat, projectWith, rotate, screenToPixels } from './geometry'
import type { Matrix, Point } from './geometry'
import type { CameraDoc, CameraFrame, Shot, Vec3 } from './types'

const GRID_STEP = .5
/** Pieces per grid line, so a line partly behind the camera still shows its front part. */
const PIECES = 12
const GRID = 'rgba(205, 185, 255, .55)'
const REFERENCE = '#7dc8bf'
const POINT = '#ffcf5a'

export type Size = { width: number; height: number }
type Project = (point: Vec3) => Point | null

export function line(context: CanvasRenderingContext2D, to: Project, points: Vec3[]) {
  context.beginPath()
  let drawing = false
  for (const point of points) {
    const at = to(point)
    if (at) {
      if (drawing) context.lineTo(...at)
      else context.moveTo(...at)
    }
    drawing = !!at
  }
  context.stroke()
}

const between = (a: Vec3, b: Vec3): Vec3[] => Array.from({ length: PIECES + 1 }, (_, i) =>
  [0, 1, 2].map(k => a[k]! + (b[k]! - a[k]!) * i / PIECES) as Vec3)

/** The rectangle the first frame covers on the reference plane z = 0. */
export const reference = (aspect: number): Vec3[] => [[-aspect, 1, 0], [aspect, 1, 0], [aspect, -1, 0], [-aspect, -1, 0]]

export function outline(context: CanvasRenderingContext2D, to: Project, corners: Vec3[]) {
  corners.forEach((corner, i) => line(context, to, between(corner, corners[(i + 1) % corners.length]!)))
}

export function dots(context: CanvasRenderingContext2D, to: Project, points: Vec3[], radius: number) {
  context.fillStyle = POINT
  context.strokeStyle = 'rgba(12, 10, 20, .8)'
  context.lineWidth = 1
  for (const point of points) {
    const at = to(point)
    if (!at) continue
    context.beginPath()
    context.arc(...at, radius, 0, Math.PI * 2)
    context.fill()
    context.stroke()
  }
}

/** The reference grid and sparse points seen through the solved camera, on the
 * video's letterboxed picture. If they slide on the background, the solve is wrong. */
export function drawOverlay(context: CanvasRenderingContext2D, size: Size, doc: CameraDoc, shot: Shot, frame: CameraFrame) {
  const scale = Math.min(size.width / doc.width, size.height / doc.height)
  const left = (size.width - doc.width * scale) / 2, top = (size.height - doc.height * scale) / 2
  const matrix = matrixFromQuat(frame.rotation)
  const to: Project = point => {
    const screen = projectWith(point, frame.position, matrix, frame.fovY)
    if (!screen) return null
    const [x, y] = screenToPixels(screen, doc.width, doc.height)
    return [left + x * scale, top + y * scale]
  }
  context.save()
  context.beginPath()
  context.rect(left, top, doc.width * scale, doc.height * scale)
  context.clip()
  const reach = Math.ceil(doc.width / doc.height) + 1
  context.strokeStyle = GRID
  context.lineWidth = 1
  for (let x = -reach; x <= reach; x += GRID_STEP) line(context, to, between([x, -2, 0], [x, 2, 0]))
  for (let y = -2; y <= 2; y += GRID_STEP) line(context, to, between([-reach, y, 0], [reach, y, 0]))
  context.strokeStyle = REFERENCE
  context.lineWidth = 2
  outline(context, to, reference(doc.width / doc.height))
  dots(context, to, shot.points, 3)
  context.restore()
}

export type Orbit = { yaw: number; pitch: number; zoom: number }
export const DEFAULT_ORBIT: Orbit = { yaw: .7, pitch: -.35, zoom: 1 }
/** The viewer's own lens: narrow, so depth is readable without distortion. */
const VIEW_FOV = 35

/** The camera's picture corners where they meet the reference plane's distance. */
export function frustum(frame: CameraFrame, matrix: Matrix, aspect: number, reach: number): Vec3[] {
  const depth = distanceFor(frame.fovY)
  return [[-aspect, 1], [aspect, 1], [aspect, -1], [-aspect, -1]].map(([x, y]) => {
    const ray = rotate(matrix, [x! / depth * reach, y! / depth * reach, -reach])
    return [frame.position[0] + ray[0], frame.position[1] + ray[1], frame.position[2] + ray[2]]
  })
}

/** Centre and radius of everything worth seeing in a shot. */
export function extent(shot: Shot, aspect: number): { centre: Vec3; radius: number } {
  const all = [...reference(aspect), ...shot.frames.map(frame => frame.position), ...shot.points]
  const centre = [0, 1, 2].map(k => {
    const values = all.map(point => point[k]!)
    return (Math.min(...values) + Math.max(...values)) / 2
  }) as Vec3
  const radius = Math.max(...all.map(p => Math.hypot(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2])), 1)
  return { centre, radius }
}

/** Screen places seen by the viewer circling a centre. */
export function viewer(size: Size, centre: Vec3, radius: number, orbit: Orbit): Project {
  const matrix = matrixFromEuler(orbit.yaw, orbit.pitch, 0)
  const away = rotate(matrix, [0, 0, radius * distanceFor(VIEW_FOV) * 1.05 / orbit.zoom])
  const eye: Vec3 = [centre[0] + away[0], centre[1] + away[1], centre[2] + away[2]]
  const half = Math.min(size.width, size.height) / 2
  return point => {
    const screen = projectWith(point, eye, matrix, VIEW_FOV)
    return screen && [size.width / 2 + screen[0] * half, size.height / 2 - screen[1] * half]
  }
}

/** The camera drawn as a pyramid from its eye to its picture. */
export function glyph(context: CanvasRenderingContext2D, to: Project, eye: Vec3, corners: Vec3[]) {
  context.strokeStyle = '#e8edff'
  context.lineWidth = 1.5
  outline(context, to, corners)
  for (const corner of corners) line(context, to, [eye, corner])
  // The top edge twice as heavy, so up is never ambiguous.
  context.lineWidth = 4
  line(context, to, [corners[0]!, corners[1]!])
}

/** Frustum of the current frame, its path through the shot, and the points. */
export function drawScene(context: CanvasRenderingContext2D, size: Size, doc: CameraDoc, shot: Shot, frame: CameraFrame, orbit: Orbit) {
  const { centre, radius } = extent(shot, doc.width / doc.height)
  const to = viewer(size, centre, radius, orbit)
  const aspect = doc.width / doc.height
  context.lineWidth = 1
  context.strokeStyle = 'rgba(125, 200, 191, .7)'
  outline(context, to, reference(aspect))
  dots(context, to, shot.points, 2)
  context.strokeStyle = POINT
  context.lineWidth = 2
  line(context, to, shot.frames.map(item => item.position))
  const corners = frustum(frame, matrixFromQuat(frame.rotation), aspect, Math.hypot(...frame.position) || 1)
  glyph(context, to, frame.position, corners)
}
