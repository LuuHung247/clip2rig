import { render, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { headCircle, headStem } from './data'
import type { Rig } from './data'
import { PeopleCanvas } from './scene'
import { Skeleton } from './stage'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const joints = {
  neck: { x: 100, y: 200, status: 'tracked' }, nose: { x: 150, y: 120, status: 'tracked' },
}
const frame = { joints, headOffset: [0, -80] as [number, number], headRadius: 20 }

function draw(element: (rig: Rig) => React.ReactElement, pose: Rig['frames'][number]) {
  const context = {
    setTransform: vi.fn(), clearRect: vi.fn(), beginPath: vi.fn(), setLineDash: vi.fn(),
    moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), arc: vi.fn(), fill: vi.fn(),
    measureText: () => ({ width: 10 }), roundRect: vi.fn(), fillText: vi.fn(),
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as unknown as CanvasRenderingContext2D)
  vi.spyOn(HTMLCanvasElement.prototype, 'getBoundingClientRect').mockReturnValue({ width: 400, height: 300 } as DOMRect)
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  render(element({ width: 400, height: 300, fps: 30, bones: [['neck', 'nose']], frames: [pose] }))
  return context
}

const single = (rig: Rig) => <Skeleton rig={rig} frame={0} />
const scene = (rig: Rig) => <PeopleCanvas people={[{ id: 'P1', job: 'job', label: 'Person', rigUrl: '', mohoUrl: '', rig, color: '#fff' }]} time={0} overlay={false} label="scene" />

describe('head circle', () => {
  it('ends the neck line at the circle edge', () => {
    expect(headStem(headCircle(frame)!)).toEqual({ x: 100, y: 140, status: 'tracked' })
    expect(headStem(headCircle({ ...frame, headOffset: [0, -10] })!)).toBeNull()
  })

  it.each([single, scene])('draws neck to head instead of neck to nose', (element) => {
    const context = draw(element, frame)
    expect(context.lineTo).toHaveBeenCalledWith(100, 140)
    expect(context.lineTo).not.toHaveBeenCalledWith(150, 120)
  })

  it.each([single, scene])('keeps the nose line without head data', (element) => {
    expect(draw(element, { joints }).lineTo).toHaveBeenCalledWith(150, 120)
  })

  it('keeps the nose as a dot on the single-job view', () => {
    expect(draw(single, frame).arc).toHaveBeenCalledWith(150, 120, 3.4, 0, Math.PI * 2)
  })

  it('puts the scene label above the circle', () => {
    // The circle's top is at y = 100; the label box is 18 px tall.
    expect(draw(scene, frame).roundRect.mock.calls[0]?.[1]).toBeLessThanOrEqual(100 - 18)
  })
})
