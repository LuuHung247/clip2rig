import { describe, expect, it } from 'vitest'
import { cameraFixture } from './fixtures'
import { graphSeries, shotAt, unmeasured } from './shots'
import { frameAt } from '@/lib/frame-time'
import { stabilise } from './world'

describe('shot logic', () => {
  it('finds the shot and frame under the playhead', () => {
    expect(frameAt(2.0, cameraFixture.fps, cameraFixture.frameCount)).toBe(20)
    expect(frameAt(99, cameraFixture.fps, cameraFixture.frameCount)).toBe(59)
    expect(shotAt(cameraFixture, 20).index).toBe(1)
    expect(shotAt(cameraFixture, 30).index).toBe(2)
  })

  it('graphs a flat camera as moves across the picture, a turning one as angles', () => {
    const planar = graphSeries(cameraFixture.shots[0]!)
    expect(planar.map(series => series.label)).toEqual(['Horizontal', 'Vertical', 'Roll', 'Zoom'])
    expect(planar[0]!.values.at(-1)).toBeCloseTo(47.5, 1)
    expect(planar[3]!.values.at(-1)).toBeCloseTo(1.19, 3)
    expect(graphSeries(cameraFixture.shots[2]!).map(series => series.label)).toEqual(['Pan', 'Tilt', 'Roll', 'Zoom'])
  })

  it('keeps the background still so the frame moves instead', () => {
    const size = { width: 400, height: 300 }
    const first = stabilise(cameraFixture, cameraFixture.shots[0]!, 0)!(size)
    const last = stabilise(cameraFixture, cameraFixture.shots[0]!, 19)!(size)
    expect(last.marks).toEqual(first.marks)
    // The camera moved right, so the frame outline sits further right.
    expect(last.outline[0]![0]).toBeGreaterThan(first.outline[0]![0])
    // A person in the middle of the picture follows the middle of the frame.
    const [x] = last.place(640, 360, 1280, 720)
    expect(x).toBeCloseTo((last.outline[0]![0] + last.outline[1]![0]) / 2, 3)
    expect(stabilise(cameraFixture, cameraFixture.shots[1]!, 20)).toBeNull()
  })
})

describe('unmeasured', () => {
  const shot = (valid: boolean[]) => ({ frames: valid.map((ok, index) => ({ frame: 20 + index, valid: ok })) }) as never

  it('lists the ranges, counted from 1', () => {
    expect(unmeasured(shot([true, false, false, true, false]))).toContain('at frame 22-23, 25:')
  })

  it('says nothing when every frame is measured', () => {
    expect(unmeasured(shot([true, true]))).toBeNull()
  })
})
