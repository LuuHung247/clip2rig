/** camera.json of clip2rig/camera/schema.py, as much of it as the page reads. */
export type Vec3 = [number, number, number]
export type Quat = readonly [number, number, number, number]
export type Planar = { x: number; y: number; scale: number; roll: number }
export type CameraFrame = {
  frame: number
  valid: boolean
  /** Only ever false: the solve saw no background at all in the frame. */
  observed?: boolean
  position: Vec3
  rotation: Quat
  fovY: number
  planar: Planar | null
}
export const kinds = ['blank', 'static', 'planar', 'rotation', 'full3d', 'failed'] as const
export const confidences = ['high', 'medium', 'low', 'none'] as const
export const worldMethods = ['scene', 'subject', 'none'] as const
/** Where a shot stands in the world shots share, see docs/camera/WORLD.md:
 * X_world = scale * rotation * X_shot + position. */
export type World = {
  group: number
  scale: number
  rotation: Quat
  position: Vec3
  method: typeof worldMethods[number]
  confidence: typeof confidences[number]
}
export type Shot = {
  index: number
  /** First frame, and the frame after the last one. */
  start: number
  end: number
  kind: typeof kinds[number]
  confidence: typeof confidences[number]
  warnings: string[]
  description: { summary?: string } | null
  points: Vec3[]
  frames: CameraFrame[]
  /** First and last frames mixed with the neighbouring shot; absent means none. */
  transition?: { in: number; out: number }
  world?: World
}
export type CameraDoc = { version: 1; width: number; height: number; fps: number; frameCount: number; shots: Shot[] }
export type CameraStatus = {
  status: 'none' | 'running' | 'complete' | 'error'
  progress: number
  detail: string | null
  error: string | null
  camera: CameraDoc | null
  /** Shots solved on a full GPU, worth solving again. */
  resolveShots?: number[]
  /** For a solve that has not begun: its place among what waits, 1 next, and what is being done. */
  queuePlace?: number
  queueBehind?: string
}
export type ExportFormat = { key: string; label: string; extension: string; description: string }
