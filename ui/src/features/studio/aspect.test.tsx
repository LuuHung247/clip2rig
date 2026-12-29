import { render, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Rig } from './data'
import { PeopleCanvas } from './scene'
import { Skeleton } from './stage'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

describe.each([
  { width: 640, height: 480, start: [270, 0], end: [630, 270] },
  { width: 720, height: 1280, start: [374.0625, 0], end: [525.9375, 270] },
])('canvas fitting $width x $height', ({ width, height, start, end }) => {
  it.each([false, true])('aligns single and scene skeletons in overlay=%s', (overlay) => {
    const context = {
      setTransform: vi.fn(), clearRect: vi.fn(), beginPath: vi.fn(), setLineDash: vi.fn(),
      moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), arc: vi.fn(), fill: vi.fn(),
    }
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as unknown as CanvasRenderingContext2D)
    vi.spyOn(HTMLCanvasElement.prototype, 'getBoundingClientRect').mockReturnValue({ width: 900, height: 270 } as DOMRect)
    vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
    const rig: Rig = { width, height, fps: 30, bones: [['a', 'b']], frames: [{ joints: {
      a: { x: 0, y: 0, status: 'tracked' }, b: { x: width, y: height, status: 'tracked' },
    } }] }
    render(<Skeleton rig={rig} frame={0} style={{ overlay }} />)
    expect(context.moveTo).toHaveBeenCalledWith(...start)
    expect(context.lineTo).toHaveBeenCalledWith(...end)
    context.moveTo.mockClear()
    context.lineTo.mockClear()
    render(<PeopleCanvas people={[{ id: 'P1', job: 'job', label: 'Person', rigUrl: '', mohoUrl: '', rig, color: '#fff' }]} time={0} overlay={overlay} label="scene" />)
    expect(context.moveTo).toHaveBeenCalledWith(...start)
    expect(context.lineTo).toHaveBeenCalledWith(...end)
  })
})
