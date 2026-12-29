/** Small things found in a browser trial. */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { saveFile } from '@/lib/download'
import { SceneView } from './scene'
import { Studio } from './studio'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })
const json = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body)))

it('names the reason of a download that failed without one', async () => {
  vi.stubGlobal('fetch', () => Promise.resolve(new Response('', { status: 500 })))   // what the proxy of a down server says
  await expect(saveFile('/x', 'a.moho')).rejects.toThrow('The server did not answer (error 500)')
})

it('does not say a person twice when they have no other name', async () => {
  const scene = { id: 's', name: 'Scene', videoUrl: '/v', members: [{ id: 'P1', job: 'a', label: 'P1', rigUrl: '/rig', mohoUrl: '' }] }
  vi.stubGlobal('fetch', (url: string) => json(url === '/api/scenes/s' ? scene : url === '/rig'
    ? { fps: 10, width: 320, height: 200, bones: [], frames: [{ joints: {} }] } : { formats: [] }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<SceneView id="s" />)
  const person = await screen.findByRole('button', { name: /P1/ })
  expect(person.textContent).toBe('P1')
  expect(document.body.textContent).not.toContain('P1 P1')
})

it('says once that the server is away', async () => {
  const job = { id: 'a', name: 'clip', status: 'running', progress: .5, videoUrl: '/v', rigUrl: '/r', mohoUrl: '/m',
    media: { audio: false, width: 320, height: 200, fps: 10, frameCount: 60, duration: 6 } }
  let down = false
  vi.stubGlobal('fetch', (url: string) => down ? Promise.resolve(new Response('', { status: 502 }))
    : json(url === '/api/videos/a' ? job : {}))
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<Studio opened="a" />)
  await screen.findByRole('button', { name: 'Processing...' })
  down = true
  await screen.findByText(/Cannot reach the video processor/, {}, { timeout: 3000 })
  await new Promise(done => setTimeout(done, 1200))
  expect(screen.getAllByText(/Cannot reach the video processor/)).toHaveLength(1)
}, 10_000)

const media = { audio: false, width: 320, height: 200, fps: 10, frameCount: 60, duration: 6 }
function openRun(extra: object) {
  const job = { id: 'a', name: 'clip', status: 'running', progress: 0, method: 'MediaPipe Full', mode: 'creature',
    videoUrl: '/v', rigUrl: '/r', mohoUrl: '/m', media, ...extra }
  vi.stubGlobal('fetch', (url: string) => json(url === '/api/videos/a' ? job : {}))
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<Studio opened="a" />)
}

it('says of a queued run that it waits, for what, and shows what it was asked as', async () => {
  openRun({ queuePlace: 3, queueBehind: 'camera solve a.mp4' })
  await screen.findByText('Place 3 in the queue, now running: camera solve a.mp4')
  expect(screen.getByRole('button', { name: 'Character' })).toHaveAttribute('aria-pressed', 'true')
  expect(screen.getByRole('button', { name: 'Waiting...' })).toBeDisabled()
  expect(document.body.textContent).not.toMatch(/LocoTrack|MediaPipe|Building/)
  expect(screen.queryByText('0%')).toBeNull()
})

it('says of a run at work the step the server is at', async () => {
  openRun({ progress: .1, stages: [{ key: 'follow', label: 'Tracking people', status: 'running', progress: .2, count: [30, 180], left: 90 }] })
  await screen.findByText('Tracking people 30/180 · this step: about 2 min left')
})
