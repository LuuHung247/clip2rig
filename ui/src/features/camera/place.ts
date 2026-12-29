/** Shots in the one world they share; mirrors clip2rig/camera/world_place.py. */
import { matrixFromQuat, rotate } from './geometry'
import { solved } from './shots'
import type { CameraDoc, CameraFrame, Quat, Shot, Vec3 } from './types'

/** Quaternion product (w, x, y, z): second, then first. */
function turned([w1, x1, y1, z1]: Quat, [w2, x2, y2, z2]: Quat): Quat {
  const product = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2] as const
  const length = Math.hypot(...product)
  return [product[0] / length, product[1] / length, product[2] / length, product[3] / length]
}

/** Points of a shot's space in the shared world. */
export function worldPoints({ world }: Shot, points: Vec3[]): Vec3[] {
  if (!world) return points
  const matrix = matrixFromQuat(world.rotation)
  return points.map(point => {
    const [x, y, z] = rotate(matrix, point)
    const { scale, position } = world
    return [scale * x + position[0], scale * y + position[1], scale * z + position[2]]
  })
}

/** A frame's camera in the shared world; the field of view does not change. */
export function worldCamera(shot: Shot, frame: CameraFrame): CameraFrame {
  if (!shot.world) return frame
  return { ...frame, position: worldPoints(shot, [frame.position])[0]!, rotation: turned(shot.world.rotation, frame.rotation) }
}

/** The solved shots standing in the same world as this one, itself included. */
export const groupShots = (doc: CameraDoc, shot: Shot): Shot[] => shotsIn(doc, shot.world?.group)

export const shotsIn = (doc: CameraDoc, group: number | undefined): Shot[] =>
  group === undefined ? [] : doc.shots.filter(other => other.world?.group === group && solved(other))

/** More numbers than this are not read, they are counted. */
const NAMED = 4

function names(numbers: number[]) {
  if (numbers.length > NAMED) return `${numbers.slice(0, NAMED).join(', ')} and ${numbers.length - NAMED} more`
  return numbers.length > 1 ? `${numbers.slice(0, -1).join(', ')} and ${numbers[numbers.length - 1]}` : `${numbers[0]}`
}

/** One line on how this shot was placed, claiming no more than the data says.
 * The data names no partner, so "same background" is only said of a whole group
 * when nothing in it was joined by size. null for files without a world. */
export function placement(doc: CameraDoc, shot: Shot): string | null {
  const world = shot.world
  if (!world || !solved(shot)) return null
  const group = groupShots(doc, shot)
  const others = group.filter(other => other !== shot).map(other => doc.shots.indexOf(other) + 1)
  if (!others.length) return 'Not linked to other shots yet.'
  if (world.method === 'subject') return 'Linked by the size of the person; the view direction is not certain.'
  if (world.method === 'none') return `Reference shot of the world shared with shot${others.length > 1 ? 's' : ''} ${names(others)}.`
  const doubt = world.confidence === 'high' ? '' : world.confidence === 'medium' ? ' Fairly sure, not verified.' : ' Position not certain.'
  const together = group.every(other => other.world!.method === 'scene')
  return (together ? `Same set as shot${others.length > 1 ? 's' : ''} ${names(others)}.`
    : `Shared set recognised. Same world as shot${others.length > 1 ? 's' : ''} ${names(others)}.`) + doubt
}
