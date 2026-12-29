import { render } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import type { Rig } from './data'
import { PeopleCanvas } from './scene'

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals() })

const joint = (x: number) => ({ x, y: 50, status: 'tracked' })
const rig: Rig = {
  fps: 24, width: 100, height: 100, bones: [['neck', 'left_elbow'], ['neck', 'right_elbow']],
  frames: [{ joints: { neck: joint(50), left_elbow: joint(70), right_elbow: joint(30) } }],
}

/** Every stroke as [to x, colour, width]. */
function strokes(overlay: boolean) {
  const drawn: [number, string, number][] = []
  let to = 0
  const context = {
    setTransform: vi.fn(), clearRect: vi.fn(), beginPath: vi.fn(), arc: vi.fn(), fill: vi.fn(), moveTo: vi.fn(),
    lineTo: (x: number) => { to = x }, setLineDash: vi.fn(), strokeStyle: '', lineWidth: 0,
    stroke() { drawn.push([to, this.strokeStyle, this.lineWidth]) },
    fillText: vi.fn(), measureText: () => ({ width: 10 }), roundRect: vi.fn(),
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as unknown as CanvasRenderingContext2D)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({ width: 100, height: 100 } as DOMRect)
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  const people = [{ id: 'P1', label: 'A', color: '#ffcf5a', rig }] as unknown as Parameters<typeof PeopleCanvas>[0]['people']
  render(<PeopleCanvas people={people} time={0} overlay={overlay} label="x" />)
  return drawn
}

test.each([true, false])('the sides are one filled line each, light and dark, as in the films (overlay %s)', (overlay) => {
  const drawn = strokes(overlay)
  const of = (x: number) => drawn.filter(([to]) => to === x).map(([, colour, width]) => [colour, width])
  // An outline that contrasts with the fill, then the fill; no line down the middle of either.
  expect(of(70)).toEqual([['#0a0a0e', 7], ['rgb(255, 229, 164)', 4]])
  expect(of(30)).toEqual([['#f5f5f5', 7], ['rgb(115, 93, 40)', 4]])
})
