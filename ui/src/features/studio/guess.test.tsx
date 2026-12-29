import { render } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import type { Rig } from './data'
import { dashes, guessedLine } from './look'
import { PeopleCanvas } from './scene'
import { Skeleton } from './stage'

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals() })

/** Another frame's worth of rig, held without a pose of its own. */
const held = (flags: object): Rig =>
  ({ ...rig, frames: [{ ...rig.frames[0]!, available: false, ...flags }, { joints: rig.frames[0]!.joints }] })

/** Every stroke as [from x, dash, opacity]. */
function record() {
  const drawn: [number, number[], number][] = []
  let dash: number[] = [], from = 0
  const context = {
    setTransform: vi.fn(), clearRect: vi.fn(), beginPath: vi.fn(), arc: vi.fn(), fill: vi.fn(), lineTo: vi.fn(),
    moveTo: (x: number) => { from = x }, setLineDash: (value: number[]) => { dash = value }, globalAlpha: 1,
    stroke() { drawn.push([from, dash, this.globalAlpha]) },
    fillText: vi.fn(), measureText: () => ({ width: 10 }), fillRect: vi.fn(), closePath: vi.fn(), strokeText: vi.fn(), roundRect: vi.fn(),
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as unknown as CanvasRenderingContext2D)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({ width: 100, height: 100 } as DOMRect)
  return drawn
}

function strokes(rig: Rig, style = {}) {
  const drawn = record()
  render(<Skeleton rig={rig} frame={0} style={style} />)
  return drawn
}

function sceneStrokes(rig: Rig, overlay = false) {
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  const drawn = record()
  const people = [{ id: 'P1', label: 'A', color: '#fff', rig }] as unknown as Parameters<typeof PeopleCanvas>[0]['people']
  render(<PeopleCanvas people={people} time={0} overlay={overlay} label="x" />)
  return drawn
}

const joint = (x: number, status = 'tracked') => ({ x, y: 50, status })
const rig: Rig = {
  fps: 24, width: 100, height: 100, bones: [['neck', 'left_elbow'], ['left_elbow', 'left_front_paw']],
  frames: [{ joints: { neck: joint(10), left_elbow: joint(40), left_front_paw: joint(90, 'missing') },
    drawAsGuess: ['left_front_paw'] }],
}

const dashed = (dash: number[]) => dash.length === 2

test('a bone to a joint nobody saw is drawn in long dashes, in full colour', () => {
  const drawn = strokes(rig)
  const guess = guessedLine([40, 50], [90, 50], 2.5)
  expect(drawn).toContainEqual([10, [], 1])
  expect(drawn).toContainEqual([guess.from[0], guess.pattern, 1])
})

test('a guess has three dashes or more with shorter gaps, or none where there is no room', () => {
  for (const [length, width] of [[60, 2.5], [300, 4], [80, 10]] as const) {
    const made = dashes(length, width)!
    expect(made.dash).toBeGreaterThanOrEqual(made.gap - 5)
    expect(Math.round((length + made.gap) / (made.dash + made.gap))).toBeGreaterThanOrEqual(3)
  }
  expect(dashes(20, 4)).toBeNull()
  expect(guessedLine([0, 0], [20, 0], 4)).toMatchObject({ hollow: true, pattern: [] })
})

test('the video overlay keeps a pose the server says to draw, and only that', () => {
  for (const draw of [(made: Rig) => strokes(made, { overlay: true }), (made: Rig) => sceneStrokes(made, true)]) {
    expect(draw(held({ drawn: true })).length).toBeGreaterThan(0)
    expect(draw(held({ drawn: false }))).toEqual([])
  }
})

test('a body that is another member\'s is drawn in no view', () => {
  const taken = held({ drawn: false, heldByOther: true })
  expect(strokes(taken)).toEqual([])
  expect(sceneStrokes(taken)).toEqual([])
})

test('a guessed head is dashed, a read one is not', () => {
  const head = (guessed: string[]): Rig => ({ ...rig, bones: [['neck', 'nose']], frames: [{
    joints: { neck: joint(10), nose: joint(60) }, headOffset: [80, 0], headRadius: 10, drawAsGuess: guessed }] })
  for (const draw of [(made: Rig) => strokes(made), (made: Rig) => sceneStrokes(made)]) {
    expect(draw(head([])).some(([, dash]) => dashed(dash))).toBe(false)
    // The bone to the head and the circle.
    expect(draw(head(['nose'])).filter(([, dash]) => dashed(dash)).length).toBeGreaterThan(1)
  }
})

test('the scene view dashes a guessed bone', () => {
  expect(sceneStrokes(rig)).toContainEqual([expect.any(Number), guessedLine([40, 50], [90, 50], 4).pattern, 1])
})
