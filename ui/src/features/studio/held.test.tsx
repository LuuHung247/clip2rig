import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import type { Rig } from './data'
import { guessedLine } from './look'
import { PeopleCanvas } from './scene'
import { HeldLine, Skeleton } from './stage'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const joint = (x: number) => ({ x, y: 50, status: 'inferred' })
const joints = { neck: joint(100), left_elbow: joint(190), right_elbow: joint(10) }
/** Frame 0 has no pose of its own; frame 1 was read. */
const rig = (drawn: boolean) => ({
  fps: 24, width: 200, height: 200, bones: [['neck', 'left_elbow'], ['neck', 'right_elbow']],
  frames: [{ joints, available: false, drawn, drawAsGuess: ['neck', 'left_elbow', 'right_elbow'] }, { joints }],
}) as unknown as Rig

/** Every bone stroke as [to x, colour, dash, opacity]. */
function record() {
  const drawn: [number, string, number[], number][] = []
  let to = 0, dash: number[] = []
  const context = {
    setTransform: vi.fn(), clearRect: vi.fn(), beginPath: vi.fn(() => { to = 0 }), arc: vi.fn(), fill: vi.fn(), moveTo: vi.fn(),
    lineTo: (x: number) => { to = x }, setLineDash: (value: number[]) => { dash = value },
    strokeStyle: '', lineWidth: 0, globalAlpha: 1,
    stroke() { if (to) drawn.push([to, this.strokeStyle, dash, this.globalAlpha]) },
    fillText: vi.fn(), measureText: () => ({ width: 10 }), roundRect: vi.fn(),
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as unknown as CanvasRenderingContext2D)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({ width: 200, height: 200 } as DOMRect)
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  return drawn
}

const scene = (made: Rig, overlay: boolean) => <PeopleCanvas overlay={overlay} time={0} label="x"
  people={[{ id: 'P1', label: 'A', color: '#ffcf5a', rig: made }] as unknown as Parameters<typeof PeopleCanvas>[0]['people']} />

test.each([true, false])('a held pose is drawn as a guess, in full and keeping its sides (overlay %s)', (overlay) => {
  for (const [view, left, right, width] of [
    [scene(rig(true), overlay), 'rgb(255, 229, 164)', 'rgb(115, 93, 40)', 4],
    [<Skeleton rig={rig(true)} frame={0} style={{ overlay }} />, '#7dc8bf', '#c2adff', overlay ? 3 : 2.5],
  ] as const) {
    const [far, near] = [guessedLine([100, 50], [190, 50], width), guessedLine([100, 50], [10, 50], width)]
    expect(far.pattern).toHaveLength(2)
    const drawn = record()
    render(view)
    expect(drawn).toContainEqual([far.to[0], left, far.pattern, 1])
    expect(drawn).toContainEqual([near.to[0], right, near.pattern, 1])
    expect(drawn.every(([, , dash, alpha]) => dash.length === 2 && alpha === 1)).toBe(true)
    cleanup()
  }
})

test('a long absence stays faint in the rig panel: it is not a held pose', () => {
  const drawn = record()
  render(scene(rig(false), false))
  expect(drawn.length).toBeGreaterThan(0)
  expect(drawn.every(([, , , alpha]) => alpha < .4)).toBe(true)
})

test('the line under the video says who is held, and keeps its place when nobody is', () => {
  const shown = render(<HeldLine people={[{ name: 'P2 Man in black', rig: rig(true), frame: 0 }, { name: 'P3', rig: rig(true), frame: 1 }]} />)
  expect(screen.getByRole('status')).toHaveTextContent(/^P2 Man in black: held$/)
  shown.rerender(<HeldLine people={[{ name: 'P2', rig: rig(true), frame: 1 }]} />)
  expect(screen.getByRole('status')).toBeEmptyDOMElement()
  shown.rerender(<HeldLine people={[{ name: '', rig: rig(true), frame: 0 }]} />)
  expect(screen.getByRole('status')).toHaveTextContent(/^held$/)
})

test('a video with no held pose has no such line', () => {
  render(<HeldLine people={[{ name: '', rig: rig(false), frame: 0 }]} />)
  expect(screen.queryByRole('status')).toBeNull()
})
