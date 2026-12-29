/** Findings of a browser trial: seeks, anchors not yet run, keyboard marking, a server that is away. */
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import type { Job } from './data'
import { Studio } from './studio'

afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const media = { audio: false, width: 320, height: 200, fps: 10, frameCount: 60, duration: 6 }
const at = (frame: number, x: number) => ({ frame, points: [[x, 90]] })
const job = (extra = {}) => ({
  id: 'a', name: 'clip', status: 'complete', progress: 1, method: 'RTMPose-m + SAM 2.1', videoUrl: '/v', rigUrl: '/r',
  mohoUrl: '/m', anchorsVersion: 'v1', subjectAnchors: [at(20, 20)], media, ...extra,
}) as unknown as Job
const rig = { fps: 10, width: 320, height: 200, bones: [], frames: Array.from({ length: 60 }, () => ({ joints: {} })) }
const reply = (status: number, body: unknown) => Promise.resolve({ ok: status < 300, status, json: () => Promise.resolve(body) })

function open(answer: (url: string) => Promise<unknown> | undefined = () => undefined, product = job()) {
  vi.stubGlobal('fetch', vi.fn((url: string) => answer(url)
    ?? (url === '/api/videos/a' ? reply(200, product) : url.startsWith('/r') ? reply(200, rig) : reply(404, {}))))
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<Studio opened="a" />)
}

const click = async (name: string | RegExp) => fireEvent.click(await screen.findByRole('button', { name }))
const video = () => screen.getByLabelText<HTMLVideoElement>('Original video')
const layer = () => screen.getByRole('button', { name: /^(Choose the person on the video|Click the joint position on the video)$/ })
const leaving = () => !window.dispatchEvent(new Event('beforeunload', { cancelable: true }))
function clickVideo(x: number, y: number) {
  vi.spyOn(layer(), 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 320, height: 200 } as DOMRect)
  fireEvent.click(layer(), { clientX: x, clientY: y, detail: 1 })
}

it('every seek goes to the middle of its frame', async () => {
  open()
  await click('21')
  expect(video().currentTime).toBeCloseTo(2.05)
  expect(screen.getByText('Frame 21 / 60')).toBeInTheDocument()
  fireEvent.change(screen.getByRole('slider', { name: 'Playback position' }), { target: { value: '5' } })
  expect(video().currentTime).toBeCloseTo(.55)
})

it('a click on the video moves the point of an opened anchor, which then looks unsaved', async () => {
  open()
  expect(leaving()).toBe(false)
  await click('21')
  clickVideo(100, 50)
  await click('Save mark')
  const chip = screen.getByRole('button', { name: '21' })
  expect(chip).toHaveClass('is-unsaved')
  expect(screen.getByText(/Unsaved mark changes: 1/)).toBeInTheDocument()
  expect(leaving()).toBe(true)
})

it('a removal that was not run can be undone', async () => {
  open()
  await click('21')
  await click('Delete mark')
  expect(screen.getByText(/Unsaved mark changes: 1/)).toBeInTheDocument()
  expect(leaving()).toBe(true)
  await click('Restore mark 21')
  expect(screen.getByRole('button', { name: '21' })).not.toHaveClass('is-unsaved')
  expect(leaving()).toBe(false)
})

it('asks before opening another video over changes not run', async () => {
  open()
  await click('21')
  await click('Delete mark')
  const confirm = vi.fn(() => false)
  vi.stubGlobal('confirm', confirm)
  const file = new File(['x'], 'b.mp4', { type: 'video/mp4' })
  fireEvent.change(screen.getByLabelText('Choose a video from this computer'), { target: { files: [file] } })
  expect(confirm).toHaveBeenCalled()
  expect(screen.getByRole('button', { name: 'Restore mark 21' })).toBeInTheDocument()
})

it('shows the other person\'s marks, removes them, and says why a run needs a subject mark', async () => {
  const sent: unknown[] = []
  const product = job({ opponentAnchors: [at(30, 40)] })
  open(url => url.endsWith('/track') ? reply(202, { ...product, status: 'running', opponentAnchors: [] }) : undefined, product)
  await click('21')
  await click('Delete mark')
  expect(screen.getByText(/mark your person or delete those marks/i)).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Run tracking' })).toBeDisabled()
  await click('Restore mark 21')
  // the first click only shows the frame
  await click('Other 31')
  expect(video().currentTime).toBeCloseTo(3.05)
  const remove = screen.getByRole('button', { name: "Delete the other person's mark at frame 31" })
  remove.focus()
  fireEvent.click(remove)
  expect(screen.queryByRole('button', { name: 'Other 31' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: "Restore the other person's marks" })).toHaveFocus()
  await click("Restore the other person's marks")
  await click("Delete the other person's mark at frame 31")
  expect(leaving()).toBe(true)
  vi.mocked(fetch).mock.calls.length = 0
  await click('Run tracking')
  for (const [url, init] of vi.mocked(fetch).mock.calls) if (String(url).endsWith('/track')) sent.push(JSON.parse(init!.body as string))
  expect(sent).toMatchObject([{ by: 'user', opponentAnchors: [] }])
})

it('places a point with the keyboard and never drops focus', async () => {
  open()
  const add = await screen.findByRole('button', { name: /Mark frame/ })
  add.focus()
  const scroll = vi.fn()
  Element.prototype.scrollIntoView = scroll
  fireEvent.click(add)
  expect(layer()).toHaveFocus()
  // On a phone the controls sit far below the video: the crosshair has to come into view.
  expect(scroll.mock.contexts).toContain(layer().closest('.panel'))
  expect(scroll).toHaveBeenCalledWith({ block: 'nearest' })
  delete (Element.prototype as { scrollIntoView?: unknown }).scrollIntoView
  fireEvent.keyDown(layer(), { key: 'ArrowRight' })
  fireEvent.keyDown(layer(), { key: 'ArrowDown', shiftKey: true })
  expect(screen.getByText('Crosshair at 163, 101')).toBeInTheDocument()
  fireEvent.keyDown(layer(), { key: 'Enter' })
  expect(screen.getByRole('button', { name: 'Save mark' })).toHaveFocus()
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
  expect(screen.queryByRole('button', { name: 'Save mark' })).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: /Mark frame/ })).toHaveFocus()
})

it('an anchor chip leads to the video, not to "Delete mark"', async () => {
  open()
  const chip = await screen.findByRole('button', { name: '21' })
  chip.focus()
  fireEvent.click(chip)
  expect(layer()).toHaveFocus()
})

it('opens an uploaded video that was never run', async () => {
  open(undefined, job({ status: 'ready', subjectAnchors: [] }))
  expect(await screen.findByRole('heading', { name: 'clip' })).toBeInTheDocument()
  expect(video()).toBeInTheDocument()
  expect(document.title).toBe('clip · clip2rig')
  expect(screen.getByRole('link', { name: 'All films' })).toHaveAttribute('href', '/')
})

it('keeps asking by itself while the server is away, and then opens the video', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  let away = true
  open(url => away && url === '/api/videos/a' ? Promise.reject(new TypeError('Failed to fetch')) : undefined)
  expect(await screen.findByText(/Retrying/)).toBeInTheDocument()
  expect(screen.queryByText(/server\.py/)).not.toBeInTheDocument()
  away = false
  await act(() => vi.advanceTimersByTimeAsync(3500))
  expect(await screen.findByRole('heading', { name: 'clip' })).toBeInTheDocument()
  expect(screen.queryByText(/Retrying/)).not.toBeInTheDocument()
})

it('keeps the last skeleton when the server goes away and reads it again', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  let away = false
  open(url => away && url.startsWith('/r') ? Promise.reject(new TypeError('Failed to fetch')) : undefined)
  await screen.findByLabelText('Skeleton over the original video')
  away = true
  await click('Strong')
  expect(await screen.findByText(/Retrying/)).toBeInTheDocument()
  expect(screen.getByLabelText('Skeleton over the original video')).toBeInTheDocument()
  away = false
  await act(() => vi.advanceTimersByTimeAsync(3500))
  expect(screen.queryByText(/Retrying/)).not.toBeInTheDocument()
})

it('says an upload error beside the button', async () => {
  open(url => url === '/api/videos' ? reply(400, { error: 'This file is not a video.' }) : undefined)
  await screen.findByRole('heading', { name: 'clip' })
  fireEvent.change(screen.getByLabelText('Choose a video from this computer'), { target: { files: [new File(['x'], 'a.txt')] } })
  const error = await screen.findByText('This file is not a video.')
  expect(within(screen.getByRole('region', { name: 'Choose video' })).getByText('This file is not a video.')).toBe(error)
})

it('counts marks as saved only when the run is complete', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  let end = 'ready'
  let ran = false
  const product = job({ method: 'LocoTrack-S', subjectAnchors: [] })
  open(url => url.endsWith('/track') ? (ran = true, reply(202, { ...product, status: 'running' }))
    : url === '/api/videos/a' && ran ? reply(200, { ...product, status: end, error: end === 'ready' ? 'Processing the skeleton failed.' : null }) : undefined, product)
  await click(/Mark frame/)
  clickVideo(100, 50)
  for (let joint = 1; joint < 7; joint++) clickVideo(100 + joint * 10, 50)   // every joint shown once: the server asks for it
  await click('Save mark')
  await click('Run tracking')
  await act(() => vi.advanceTimersByTimeAsync(50))
  expect(leaving()).toBe(true)
  await act(() => vi.advanceTimersByTimeAsync(600))
  expect(await screen.findByText('Processing the skeleton failed.')).toBeInTheDocument()
  expect(leaving()).toBe(true)
  end = 'complete'
  await click('Run tracking')
  await act(() => vi.advanceTimersByTimeAsync(50))
  await act(() => vi.advanceTimersByTimeAsync(600))
  expect(leaving()).toBe(false)
})

it('keeps warning about a subject run that has not finished', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  const product = job()
  let end = 'running'
  let ran = false
  open(url => url.endsWith('/track') ? (ran = true, reply(202, { ...product, status: 'running' }))
    : url === '/api/videos/a' && ran ? reply(200, { ...product, status: end, subjectAnchors: end === 'complete' ? [] : product.subjectAnchors }) : undefined,
  job({ subjectAnchors: [at(20, 20), at(40, 30)] }))
  await click('21')
  await click('Delete mark')
  await click('Run tracking')
  await act(() => vi.advanceTimersByTimeAsync(50))
  expect(leaving()).toBe(true)
  end = 'complete'
  await act(() => vi.advanceTimersByTimeAsync(1200))
  expect(leaving()).toBe(false)
})

it('shows a lasting server error with a button, and does not keep asking', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  let asked = 0
  let broken = true
  open(url => url === '/api/videos/a' && broken ? (asked++, reply(500, { error: 'Server error.' })) : undefined)
  expect(await screen.findByText('Server error.')).toBeInTheDocument()
  expect(screen.queryByText(/Retrying/)).not.toBeInTheDocument()
  await act(() => vi.advanceTimersByTimeAsync(20_000))
  expect(asked).toBe(1)
  broken = false
  await click('Try again')
  expect(await screen.findByRole('heading', { name: 'clip' })).toBeInTheDocument()
})

it('says that a video of an old link is not there any more, and leads back to the list', async () => {
  open(url => url === '/api/videos/a' ? reply(404, null) : undefined)
  expect(await screen.findByRole('alert')).toHaveTextContent('Not found')
  expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Could not open the video')
  expect(screen.getByRole('link', { name: 'All films' })).toBeInTheDocument()
})

it('waits longer each time while the server is away', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  let asked = 0
  open(url => url === '/api/videos/a' ? (asked++, reply(503, {})) : undefined)
  await screen.findByText(/Retrying/)
  await act(() => vi.advanceTimersByTimeAsync(3200))
  expect(asked).toBe(2)
  await act(() => vi.advanceTimersByTimeAsync(3200))
  expect(asked).toBe(2)
  await act(() => vi.advanceTimersByTimeAsync(3200))
  expect(asked).toBe(3)
})
