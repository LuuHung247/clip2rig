/** The space view of a whole group: every shot in the world they share. */
import { dots, frustum, glyph, line, outline, reference, viewer } from './draw'
import type { Orbit, Size } from './draw'
import { matrixFromQuat } from './geometry'
import { worldCamera, worldPoints } from './place'
import type { CameraDoc, CameraFrame, Shot, Vec3 } from './types'

/** Drawn for the whole group together, so many shots stay as cheap as one. */
const POINT_BUDGET = 2400
const PATH_STEPS = 160
/** The shot being looked at keeps more of its points than its share. */
const CURRENT_POINTS = 600
/** Share of the points the view is fitted to; stray far points do not shrink it. */
const FITTED = .9

export type WorldScene = {
  shots: { shot: Shot; path: Vec3[]; points: Vec3[] }[]
  centre: Vec3
  radius: number
}

const thin = <T,>(items: T[], most: number): T[] => {
  if (items.length <= most) return items
  return Array.from({ length: most }, (_, i) => items[Math.round(i * (items.length - 1) / Math.max(1, most - 1))]!)
}

const distance = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
const quantile = (values: number[], q: number) => values[Math.round((values.length - 1) * q)]!

/** Everything that depends on the group alone: computed once, so the view holds
 * still while playing, also across cuts. */
export function worldScene(doc: CameraDoc, group: Shot[]): WorldScene {
  const each = Math.max(1, Math.floor(POINT_BUDGET / group.length))
  const shots = group.map(shot => ({
    shot,
    path: worldPoints(shot, thin(shot.frames, PATH_STEPS).map(frame => frame.position)),
    points: worldPoints(shot, thin(shot.points, each)),
  }))
  const aspect = doc.width / doc.height
  const solid = shots.flatMap(item => [...item.path, ...worldPoints(item.shot, reference(aspect))])
  const points = shots.flatMap(item => item.points)
  const centre = [0, 1, 2].map(k => {
    const sorted = points.map(point => point[k]!).sort((a, b) => a - b)
    const values = solid.map(point => point[k]!)
    if (sorted.length) values.push(quantile(sorted, 1 - FITTED), quantile(sorted, FITTED))
    return (values.reduce((a, b) => Math.min(a, b)) + values.reduce((a, b) => Math.max(a, b))) / 2
  }) as Vec3
  const far = points.map(point => distance(point, centre)).sort((a, b) => a - b)
  const radius = solid.reduce((most, point) => Math.max(most, distance(point, centre)), far.length ? quantile(far, FITTED) : 1)
  return { shots, centre, radius }
}

/** What does not change per frame: the other shots faint, the current one clear. */
export function drawWorld(context: CanvasRenderingContext2D, size: Size, doc: CameraDoc, scene: WorldScene, current: Shot, orbit: Orbit) {
  const to = viewer(size, scene.centre, scene.radius, orbit)
  context.fillStyle = 'rgba(179, 175, 194, .25)'
  for (const { shot, points } of scene.shots) {
    if (shot === current) continue
    for (const point of points) {
      const at = to(point)
      if (at) context.fillRect(at[0] - 1, at[1] - 1, 2, 2)
    }
  }
  context.strokeStyle = 'rgba(205, 185, 255, .8)'
  context.lineWidth = 1.5
  for (const { shot, path } of scene.shots) if (shot !== current) line(context, to, path)
  // Where each of the others starts, so a camera that barely moves still shows.
  context.fillStyle = '#cdb9ff'
  for (const { shot, path } of scene.shots) {
    const at = shot !== current && path[0] ? to(path[0]) : null
    if (at) context.fillRect(at[0] - 2, at[1] - 2, 4, 4)
  }
  const own = scene.shots.find(item => item.shot === current)
  if (!own) return
  context.strokeStyle = 'rgba(125, 200, 191, .7)'
  outline(context, to, worldPoints(current, reference(doc.width / doc.height)))
  dots(context, to, worldPoints(current, thin(current.points, CURRENT_POINTS)), 2)
  context.strokeStyle = '#ffcf5a'
  context.lineWidth = 2.5
  line(context, to, own.path)
}

/** The camera at the current frame; it jumps when the shot changes. */
export function drawWorldCamera(context: CanvasRenderingContext2D, size: Size, doc: CameraDoc, scene: WorldScene,
  shot: Shot, frame: CameraFrame, orbit: Orbit) {
  const to = viewer(size, scene.centre, scene.radius, orbit)
  const placed = worldCamera(shot, frame)
  // Its size follows the shot, within what reads in a view of the whole group.
  const own = (Math.hypot(...frame.position) || 1) * shot.world!.scale
  const reach = Math.max(scene.radius * .1, Math.min(scene.radius * .3, own))
  const corners = frustum(placed, matrixFromQuat(placed.rotation), doc.width / doc.height, reach)
  glyph(context, to, placed.position, corners)
}
