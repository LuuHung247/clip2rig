import { describe, expect, it } from 'vitest'
import { groupShots, placement, worldCamera, worldPoints } from './place'
import type { CameraDoc, CameraFrame, Shot, Vec3, World } from './types'

// Frames and points of a real solve; every expected number was printed by
// world_camera and world_points of clip2rig/camera/world_place.py in the api container.
const cases = [
  {
    world: { scale: 12.94033, rotation: [1, 0, 0, 0], position: [-6.089778, 7.227865, -18.058395] },
    frame: { position: [0, 0, 2.549426], rotation: [1, 0, 0, 0] },
    points: [[-2.7039, 1.2137, -1.5504], [-2.4658, 0.9357, -1.3196]],
    camera: [[-6.089778, 7.227865, 14.93201875058], [1, 0, 0, 0]],
    placed: [[-41.07913629, 22.93354352, -38.12108263], [-37.99804371, 19.33613178, -35.13445447]],
  },
  {
    world: { scale: 13.983071, rotation: [0.99525505, 0.09223897, -0.00235562, 0.03088392], position: [-10.806934, 9.447965, -13.41372] },
    frame: { position: [0.193839, 0.273456, 2.170037], rotation: [0.59800804, -0.05126382, 0.79979647, 0.00916611] },
    points: [[-1.4705, 0.5538, 0.3073], [-1.493, 0.69, 0.2355]],
    camera: [[-8.307793975885, 7.789195168132, 17.143039834977], [0.60149999, -0.02058337, 0.79216409, 0.10124309]],
    placed: [[-31.80466804, 15.00056788, -7.98279224], [-32.23760194, 17.03429793, -8.62355648]],
  },
  {
    world: { scale: 6.256056, rotation: [0.80480214, 0.03152754, -0.58984381, 0.05817055], position: [-7.816902, 7.565975, 37.362798] },
    frame: { position: [0.391055, -0.080316, 3.683351], rotation: [0.96580365, 0.01122235, 0.05946252, -0.25211421] },
    points: [[-2.259, 1.5133, -5.1262], [-2.2609, 1.6353, -5.123]],
    camera: [[-28.816676373448, 4.455317223105, 46.666684520585], [0.82666625, 0.18473022, -0.51321639, -0.13822659]],
    placed: [[17.07146636, 19.98092313, 14.03330913], [16.94914791, 20.73441877, 14.01438595]],
  },
]

const close = (actual: ReadonlyArray<number>, expected: ReadonlyArray<number>) => {
  expect(actual).toHaveLength(expected.length)
  expected.forEach((value, i) => expect(actual[i]).toBeCloseTo(value, 6))
}

const frame: CameraFrame = { frame: 0, valid: true, position: [0, 0, 2], rotation: [1, 0, 0, 0], fovY: 40, planar: null }
const world = (extra: Partial<World>): World => ({
  group: 0, scale: 1, rotation: [1, 0, 0, 0], position: [0, 0, 0], method: 'scene', confidence: 'high', ...extra,
})
const shot = (index: number, extra?: Partial<World> | null): Shot => ({
  index, start: index, end: index + 1, kind: 'rotation', confidence: 'high', warnings: [], description: null,
  points: [], frames: [frame], ...(extra === null ? {} : { world: world(extra ?? {}) }),
})
const film = (...shots: Shot[]): CameraDoc => ({ version: 1, width: 1280, height: 720, fps: 10, frameCount: shots.length, shots })

describe('placing a shot in the shared world', () => {
  it('matches world_camera and world_points of world_place.py', () => {
    for (const item of cases) {
      const placed = shot(0, item.world as unknown as Partial<World>)
      const input = { ...frame, ...item.frame } as unknown as CameraFrame
      const camera = worldCamera(placed, input)
      close(camera.position, item.camera[0]!)
      close(camera.rotation, item.camera[1]!)
      expect(camera.fovY).toBe(input.fovY)
      const points = worldPoints(placed, item.points as Vec3[])
      points.forEach((point, i) => close(point, item.placed[i]!))
    }
  })

  it('leaves a shot without a world where it was', () => {
    expect(worldCamera(shot(0, null), frame)).toBe(frame)
    expect(worldPoints(shot(0, null), [[1, 2, 3]])).toEqual([[1, 2, 3]])
    expect(groupShots(film(shot(0, null)), shot(0, null))).toEqual([])
  })
})

describe('the line on how a shot was placed', () => {
  const line = (doc: CameraDoc, at: number) => placement(doc, doc.shots[at]!)

  it('names the shots when the whole group shows one background', () => {
    const doc = film(shot(0), shot(1, { group: 1 }), shot(2), shot(3))
    expect(line(doc, 0)).toBe('Same set as shots 3 and 4.')
    expect(line(doc, 1)).toBe('Not linked to other shots yet.')
  })

  it('does not call a shot joined by size the same background', () => {
    const doc = film(shot(0, { method: 'none', confidence: 'none' }), shot(1, { method: 'subject', confidence: 'low' }),
      shot(2, { confidence: 'low' }))
    expect(line(doc, 0)).toBe('Reference shot of the world shared with shots 2 and 3.')
    expect(line(doc, 1)).toBe('Linked by the size of the person; the view direction is not certain.')
    expect(line(doc, 2)).toBe('Shared set recognised. Same world as shots 1 and 2. Position not certain.')
  })

  it('counts instead of listing many shots, and is silent for old files', () => {
    const doc = film(...Array.from({ length: 60 }, (_, i) => shot(i, { confidence: 'medium' })))
    expect(line(doc, 0)).toBe('Same set as shots 2, 3, 4, 5 and 55 more. Fairly sure, not verified.')
    expect(line(film(shot(0, null)), 0)).toBeNull()
  })
})
