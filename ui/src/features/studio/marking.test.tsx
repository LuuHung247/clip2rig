/** Placing marks by hand: the controls stay with the video, nothing placed is lost in silence. */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { Studio } from './studio'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const media = { audio: false, width: 320, height: 200, fps: 10, frameCount: 60, duration: 6 }
const job = (extra: object = {}) => ({ id: 'a', name: 'clip', status: 'complete', progress: 1, method: 'RTMPose-m + SAM 2.1',
  videoUrl: '/v', rigUrl: '/r', mohoUrl: '/m', subjectAnchors: [], media, ...extra })

function open(...products: ReturnType<typeof job>[]) {
  const sent: unknown[] = []
  const reply = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    if (url.endsWith('/track')) sent.push(JSON.parse(init?.body as string))
    return reply(url === '/api/videos/a' ? products[0] : { ...products[0], frames: [], bones: [], fps: 10, width: 320, height: 200 })
  }))
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<Studio opened="a" />)
  return sent
}

const click = async (name: string | RegExp) => fireEvent.click(await screen.findByRole('button', { name }))
const videoPanel = () => document.querySelector('video[aria-label="Original video"]')!.closest('.panel')!

it('keeps the prompt and the save and undo buttons with the video', async () => {
  open(job())
  const add = await screen.findByRole('button', { name: /^Mark frame/ })
  expect(videoPanel()).toContainElement(add)
  fireEvent.click(add)
  for (const name of ['Save mark', 'Undo', 'Cancel']) expect(videoPanel()).toContainElement(screen.getByRole('button', { name }))
  expect(videoPanel().querySelector('.mark-bar')).toHaveTextContent("Click the person's body on the video")
})

const layer = () => videoPanel().querySelector<HTMLButtonElement>('.mark-layer')!
const place = (x: number, y: number) => fireEvent.click(layer(), { detail: 1, clientX: x, clientY: y })

it('asks before opening another video over a point that was placed but not saved', async () => {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 320, 200))
  const confirm = vi.fn(() => false)
  vi.stubGlobal('confirm', confirm)
  open(job())
  await click(/^Mark frame/)
  place(80, 95)
  fireEvent.change(screen.getByLabelText('Choose a video from this computer'), { target: { files: [new File(['x'], 'other.mp4')] } })
  expect(confirm).toHaveBeenCalled()
  expect(screen.getByRole('button', { name: 'Save mark' })).toBeEnabled()
  const leaving = new Event('beforeunload', { cancelable: true })
  window.dispatchEvent(leaving)
  expect(leaving.defaultPrevented).toBe(true)
})

it('undoes the move of a saved point, not the point', async () => {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 320, 200))
  const sent = open(job({ subjectAnchors: [{ frame: 20, points: [[60, 90]] }] }))
  await click('21')
  expect(screen.getByRole('button', { name: 'Undo' })).toBeDisabled()
  place(80, 95)
  await click('Undo')
  await click('Save mark')
  await click('Run tracking')
  expect(sent).toMatchObject([{ anchors: [{ frame: 20, points: [[60, 90]] }] }])
})

it('takes a video dropped anywhere on the page and says beside the button why it was refused', async () => {
  open(job())
  const refused = { ...job({ id: 'n', name: 'notes.txt', status: 'error', error: 'This file is not a video.' }), media: undefined }
  const calls = vi.fn()
  const real = globalThis.fetch
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    if (url === '/api/videos' && init?.method === 'POST') { calls(); return Promise.resolve(new Response(JSON.stringify(refused), { status: 202 })) }
    return real(url, init)
  }))
  const dataTransfer = { types: ['Files'], files: [new File(['x'], 'notes.txt')] }
  const over = fireEvent.dragOver(document.body, { dataTransfer })
  expect(over).toBe(false)                        // prevented: the browser would open the file
  expect(fireEvent.drop(document.body, { dataTransfer })).toBe(false)
  const why = await screen.findByText('This file is not a video.')
  expect(calls).toHaveBeenCalledOnce()
  expect(why.closest('.command')).not.toBeNull()
  expect(screen.getAllByText('This file is not a video.')).toHaveLength(1)
})

it('names a joint hidden on every mark before the run, and lets it be placed', async () => {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 320, 200))
  const sent = open(job({ status: 'ready', method: undefined }))
  await click('Character')
  await click(/^Mark frame/)
  for (let joint = 0; joint < 7; joint++) {
    if (joint === 3) await click('Joint hidden')
    else place(40 + joint * 10, 90)
  }
  await click('Save mark')
  await click('Run tracking')
  expect(sent).toEqual([])
  expect(screen.getByText(/Joint "Right hand" is hidden in every mark/)).toBeInTheDocument()
  expect(videoPanel().querySelector('.mark-bar')).toHaveTextContent('Click the right hand on the video')
  place(200, 100)
  await click('Save mark')
  await click('Run tracking')
  expect(sent).toMatchObject([{ anchors: [{ points: { 3: [200, 100], 0: [40, 90] } }] }])
})
