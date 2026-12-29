/** The part of clip2rig/camera/geometry.py the page needs; same axes, units and signs.
 * World and camera: +X right, +Y up, +Z to the viewer, a camera looks along -Z.
 * Screen: centre (0, 0), y up, half the picture height is 1. */
import type { Planar, Quat, Vec3 } from './types'

export type Matrix = [Vec3, Vec3, Vec3]
export type Point = [number, number]

export const distanceFor = (fovY: number) => 1 / Math.tan(fovY * Math.PI / 360)

export function matrixFromQuat([qw, qx, qy, qz]: Quat): Matrix {
  const length = Math.hypot(qw, qx, qy, qz)
  const w = qw / length, x = qx / length, y = qy / length, z = qz / length
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ]
}

/** [pan, tilt, roll] radians with R = Ry(pan) Rx(tilt) Rz(roll). */
export function eulerFromMatrix(m: Matrix): Vec3 {
  const tilt = Math.asin(Math.max(-1, Math.min(1, -m[1][2])))
  if (Math.abs(m[1][2]) > 1 - 1e-9) return [Math.atan2(-m[2][0], m[0][0]), tilt, 0]
  return [Math.atan2(m[0][2], m[2][2]), tilt, Math.atan2(m[1][0], m[1][1])]
}

export function matrixFromEuler(pan: number, tilt: number, roll: number): Matrix {
  const cp = Math.cos(pan), sp = Math.sin(pan), ct = Math.cos(tilt), st = Math.sin(tilt)
  const cr = Math.cos(roll), sr = Math.sin(roll)
  return [
    [cp * cr + sp * st * sr, -cp * sr + sp * st * cr, sp * ct],
    [ct * sr, ct * cr, -st],
    [-sp * cr + cp * st * sr, sp * sr + cp * st * cr, cp * ct],
  ]
}

/** A direction in camera axes, turned into world axes. */
export const rotate = (m: Matrix, [x, y, z]: Vec3): Vec3 => [
  m[0][0] * x + m[0][1] * y + m[0][2] * z,
  m[1][0] * x + m[1][1] * y + m[1][2] * z,
  m[2][0] * x + m[2][1] * y + m[2][2] * z,
]

/** World point to screen units for a camera given as a matrix; null behind it. */
export function projectWith(point: Vec3, position: Vec3, m: Matrix, fovY: number): Point | null {
  const x = point[0] - position[0], y = point[1] - position[1], z = point[2] - position[2]
  const depth = -(m[0][2] * x + m[1][2] * y + m[2][2] * z)
  if (depth <= 1e-9) return null
  const scale = distanceFor(fovY) / depth
  return [(m[0][0] * x + m[1][0] * y + m[2][0] * z) * scale, (m[0][1] * x + m[1][1] * y + m[2][1] * z) * scale]
}

export const project = (point: Vec3, position: Vec3, rotation: Quat, fovY: number) =>
  projectWith(point, position, matrixFromQuat(rotation), fovY)

export const pixelsToScreen = ([x, y]: Point, width: number, height: number): Point =>
  [(x - width / 2) / (height / 2), (height / 2 - y) / (height / 2)]

export const screenToPixels = ([x, y]: Point, width: number, height: number): Point =>
  [x * height / 2 + width / 2, height / 2 - y * height / 2]

/** Undo the planar camera (screen = scale R(-roll) (X - (x, y))): the point of
 * the still background that a screen point shows. */
export function toPlane({ x, y, scale, roll }: Planar, [sx, sy]: Point): Point {
  const c = Math.cos(roll), s = Math.sin(roll)
  return [x + (c * sx - s * sy) / scale, y + (s * sx + c * sy) / scale]
}
