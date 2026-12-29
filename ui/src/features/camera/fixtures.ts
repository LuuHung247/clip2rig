/** A small camera.json as the API of docs/camera/SPEC.md returns it, for tests and browser mocks. */
import type { CameraDoc, CameraFrame, Shot } from './types'

const frame = (n: number, x: number, scale: number): CameraFrame => ({
  frame: n, valid: true, position: [x, 0, 2.4142136], rotation: [1, 0, 0, 0],
  fovY: 2 * Math.atan(1 / (2.4142136 * scale)) * 180 / Math.PI, planar: { x, y: 0, scale, roll: 0 },
})

const shot = (index: number, start: number, end: number, extra: Partial<Shot>): Shot => ({
  index, start, end, kind: 'blank', confidence: 'none', warnings: [], description: null, points: [], frames: [], ...extra,
})

export const cameraFixture: CameraDoc = {
  version: 1, width: 1280, height: 720, fps: 10, frameCount: 60,
  shots: [
    shot(0, 0, 20, {
      kind: 'planar', confidence: 'high', description: { summary: 'Wide shot, camera pans right' },
      points: [[0, 0, 0], [0.8, 0.4, 0]], frames: Array.from({ length: 20 }, (_, i) => frame(i, i * 0.05, 1 + i * 0.01)),
    }),
    shot(1, 20, 30, {}),
    shot(2, 30, 60, {
      kind: 'rotation', confidence: 'low', warnings: ['The background is almost fully hidden.'], description: { summary: 'Close-up, handheld camera' },
      points: [[0.2, -0.3, 0]], frames: Array.from({ length: 30 }, (_, i) => frame(30 + i, 0, 1)),
    }),
  ],
}

const [wide, gap, close] = cameraFixture.shots as [Shot, Shot, Shot]
const here = { group: 0, scale: 1, rotation: [1, 0, 0, 0] as const, position: [0, 0, 0] as [number, number, number] }

/** The same film with its first and last shot in one world, joined by the person. */
export const worldFixture: CameraDoc = {
  ...cameraFixture,
  shots: [
    { ...wide, world: { ...here, method: 'none', confidence: 'none' } },
    gap,
    { ...close, transition: { in: 5, out: 0 }, world: { ...here, scale: 0.5, position: [1, 0, 0], method: 'subject', confidence: 'low' } },
  ],
}

export const formatsFixture = [
  { key: 'blender', label: 'Blender', extension: '.py', description: 'Script that builds the camera.' },
  { key: 'moho', label: 'Moho', extension: '.moho', description: 'Keyframed Moho camera.' },
]
