import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import HeadSize from './head-size'
import type { Rig } from './data'

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks() })

const seen = { joints: { neck: { x: 100, y: 200, status: 'tracked' as const } }, headOffset: [0, -80] as [number, number], headRadius: 20 }
const rig: Rig = { width: 400, height: 300, fps: 30, bones: [], frames: [seen] }

const ask = { marks: [], automatic: 20, others: [2, 3, 4], own: null, following: { ratio: null, shots: [] } }

function open(shown = rig, view: object = ask, after: object = { marks: [{}], following: { ratio: null, shots: [] } }) {
  const sent: unknown[] = []
  vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === 'POST') sent.push(JSON.parse(String(init.body)))
    return new Response(JSON.stringify(init?.method === 'POST' ? after : view), { status: 200 })
  }))
  const saved = vi.fn()
  const seek = vi.fn()
  render(<HeadSize jobId="abc" rig={shown} frame={0} onSaved={saved} onClose={() => undefined} onSeek={seek} />)
  return { sent, saved, seek }
}
const ring = () => document.querySelector('.head-ring')!
const save = () => screen.getByRole('button', { name: 'Save head size' })

it('sizes the circle from the keyboard and saves it for this shot only', async () => {
  const { sent, saved } = open()
  const handle = screen.getByRole('slider', { name: 'Head radius' })
  expect(screen.getByRole('checkbox')).not.toBeChecked()

  fireEvent.keyDown(handle, { key: 'ArrowRight', shiftKey: true })
  fireEvent.keyDown(handle, { key: 'ArrowRight' })
  // the centre rises with the radius, as the saved circle will
  expect(ring().getAttribute('cy')).toBe('117.25')
  fireEvent.keyDown(handle, { key: 'Enter' })

  await waitFor(() => expect(saved).toHaveBeenCalled())
  expect(sent).toEqual([{ frame: 0, radius: 31, centre: [100, 117.25], everywhere: false, by: 'user' }])
  expect(await screen.findByText('Head size saved for this shot.')).toBeTruthy()
})

it('says before saving what ticking does to the other shots, and after which ones it did', async () => {
  const { sent } = open(rig, ask, { marks: [{}], following: { ratio: .42, shots: [2, 3, 4] } })
  fireEvent.click(screen.getByRole('checkbox'))
  for (let step = 0; step < 12; step++) fireEvent.keyDown(screen.getByRole('slider'), { key: 'ArrowDown' })

  expect(await screen.findByText('Shots not adjusted yet are also scaled down to 40 % (3 shots)')).toBeTruthy()
  fireEvent.click(save())

  await waitFor(() => expect(sent).toMatchObject([{ radius: 8, everywhere: true }]))
  expect(await screen.findByText('Head size saved. Shots 2, 3, 4 scaled down to 42 %.')).toBeTruthy()
})

it('can save a change of the tick alone, and take back the mark of this shot only', async () => {
  const own = { id: 'm1', everywhere: true }
  const { sent } = open(rig, { ...ask, marks: [{}, {}], own }, { marks: [{}], lost: [2, 3], following: { ratio: null, shots: [] } })
  await waitFor(() => expect(screen.getByRole('checkbox')).toBeChecked())
  expect(save()).toBeDisabled()

  fireEvent.click(screen.getByRole('checkbox'))
  expect(save()).toBeEnabled()
  fireEvent.click(screen.getByRole('button', { name: "Remove this shot's size" }))

  await waitFor(() => expect(sent).toEqual([{ remove: 'm1', by: 'user' }]))
  expect(await screen.findByText('Removed the size of this shot. Back to automatic size: shots 2, 3.')).toBeTruthy()
})

it('brings itself into view on its handle when opened', async () => {
  const into = vi.fn()
  Element.prototype.scrollIntoView = into
  open()

  expect(document.activeElement).toBe(screen.getByRole('slider'))
  expect(into).toHaveBeenCalledWith({ block: 'nearest', behavior: 'smooth' })
})

it('drags the handle, which starts outside the ring with a 24 px target', () => {
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 200, height: 150 } as DOMRect)
  open()
  const handle = screen.getByRole('slider')
  const [x, target] = [Number(handle.getAttribute('cx')), Number(handle.getAttribute('r'))]
  expect(target).toBe(24)            // 12 CSS pixels at half size
  expect(x - target).toBe(100 + 20)

  fireEvent(handle, new MouseEvent('pointerdown', { bubbles: true, clientX: x / 2, clientY: 60 }))
  fireEvent(handle, new MouseEvent('pointermove', { bubbles: true, clientX: x / 2 + 15, clientY: 60 }))

  expect(Number(ring().getAttribute('r'))).toBeGreaterThan(45)
})

it.each([{ available: false }, { headState: 'inferred' }, { heldByOther: true }])(
  'offers no ring where the head is not measured (%o) and leads to where it is', change => {
    const { seek } = open({ ...rig, frames: [{ ...seen, ...change }, seen] as Rig['frames'] })

    expect(screen.queryByRole('slider')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save head size' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Go to frame 2, which has a head' }))
    expect(seek).toHaveBeenCalledWith(1)
  })

it('says why a mark is gone, and clears all of them', async () => {
  const { sent } = open(rig, { marks: [{}], note: 'Removed head size' })
  expect(await screen.findByText('Removed head size')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Remove all' }))
  await waitFor(() => expect(sent).toEqual([{ clear: true, by: 'user' }]))
})

it('stops the handle at what the server accepts for this frame', async () => {
  const { sent } = open(rig, { ...ask, range: [4, 100] })
  const handle = screen.getByRole('slider', { name: 'Head radius' })
  await waitFor(() => expect(handle.getAttribute('aria-valuemin')).toBe('4'))
  expect(handle.getAttribute('aria-valuemax')).toBe('100')

  for (let step = 0; step < 4; step++) fireEvent.keyDown(handle, { key: 'ArrowDown', shiftKey: true })
  expect(handle.getAttribute('aria-valuenow')).toBe('4')
  for (let step = 0; step < 12; step++) fireEvent.keyDown(handle, { key: 'ArrowUp', shiftKey: true })
  expect(handle.getAttribute('aria-valuenow')).toBe('100')
  fireEvent.keyDown(handle, { key: 'Enter' })

  await waitFor(() => expect(sent).toMatchObject([{ radius: 100 }]))
})

const three: Rig = { ...rig, frames: [seen, { ...seen, available: false }, seen] }

function stand() {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(ask), { status: 200 })))
  const shown = (frame: number, playing = false) => <><input aria-label="Time" />
    <HeadSize jobId="abc" rig={three} frame={frame} playing={playing} onSaved={() => undefined} onClose={() => undefined} onSeek={() => undefined} /></>
  const view = render(shown(0))
  return (frame: number, playing?: boolean) => view.rerender(shown(frame, playing))
}
const handle = () => screen.getByRole('slider', { name: 'Head radius' })

it('keeps the keyboard on the handle through a seek, a frame without a head and playing', () => {
  const go = stand()
  expect(document.activeElement).toBe(handle())

  go(2)
  expect(document.activeElement).toBe(handle())
  go(1)
  go(2)
  expect(document.activeElement).toBe(handle())
  go(2, true)
  go(0)
  expect(document.activeElement).toBe(handle())
})

it('takes the keyboard along when it seeks to a frame with a head itself', () => {
  const go = stand()
  go(1)
  screen.getByRole('button', { name: 'Go to frame 1, which has a head' }).focus()

  go(0)
  expect(document.activeElement).toBe(handle())
})

it('does not take the keyboard from another control', () => {
  const go = stand()
  screen.getByLabelText('Time').focus()

  go(2)
  expect(document.activeElement).toBe(screen.getByLabelText('Time'))
})
