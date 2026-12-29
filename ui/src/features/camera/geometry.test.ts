import { describe, expect, it } from 'vitest'
import { distanceFor, eulerFromMatrix, matrixFromEuler, matrixFromQuat, pixelsToScreen, project, screenToPixels, toPlane } from './geometry'

// Every expected number was printed by clip2rig/camera/geometry.py in the api container.
const quat = [0.92338052, 0.10259784, -0.30779351, 0.20519567] as const

const close = (actual: ReadonlyArray<number>, expected: number[]) => {
  expect(actual).toHaveLength(expected.length)
  expected.forEach((value, i) => expect(actual[i]).toBeCloseTo(value, 6))
}

describe('camera geometry mirrors geometry.py', () => {
  it('turns a quaternion into the same matrix and angles', () => {
    const matrix = matrixFromQuat(quat)
    close(matrix.flat(), [0.72631579, -0.44210526, -0.52631579, 0.31578947, 0.89473684, -0.31578947, 0.61052632, 0.06315789, 0.78947368])
    close(eulerFromMatrix(matrix), [-0.5880026, 0.32128859, 0.33929261])
    close(matrixFromEuler(0.4, -0.2, 0.1).flat(), [0.90873587, -0.16893164, 0.3816559, 0.0978434, 0.97517033, 0.19866933, -0.40574105, -0.14319544, 0.9027011])
    close(eulerFromMatrix(matrixFromEuler(0.3, Math.PI / 2, 0)), [0.3, 1.57079633, 0])
  })

  it('projects world points and drops the ones behind the camera', () => {
    expect(distanceFor(50)).toBeCloseTo(2.14450692, 6)
    const seen = [[0, 0, 0], [1.5, -0.5, 0], [0.2, 0.3, 1]].map(point => project(point as [number, number, number], [0.3, -0.1, 2.5], quat, 50)!)
    close(seen.flat(), [-1.98809844, 0.07453842, -0.67567904, -0.90515494, -1.46974993, 0.52401341])
    expect(project([0, 0, 50], [0.3, -0.1, 2.5], quat, 50)).toBeNull()
  })

  it('inverts the planar camera that Python builds', () => {
    const planar = { x: 0.4, y: -0.25, scale: 1.3, roll: 0.15 }
    const screen = project([0.7, 0.2, 0], [0.4, -0.25, 2.41421356], [0.99718882, 0, 0, 0.07492971], 35.34644366)!
    close(screen, [0.47304203, 0.52015021])
    close(toPlane(planar, screen), [0.7, 0.2])
  })

  it('maps pixels and screen units both ways', () => {
    close(pixelsToScreen([900, 100], 1280, 720), [0.72222222, 0.72222222])
    close(screenToPixels([0.5, -0.25], 1280, 720), [820, 450])
  })
})
