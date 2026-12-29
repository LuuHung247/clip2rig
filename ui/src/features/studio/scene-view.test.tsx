import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { SceneView } from './scene'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const joints = { neck: { x: 10, y: 10, status: 'tracked' } }
const rig = (frames: object[]) => ({ fps: 10, width: 320, height: 200, bones: [], frames })
const rigs: Record<string, object> = {
  '/p1': rig([{ joints }, { joints, heldByOther: true }, { joints, available: false, drawn: false, unavailableReason: 'Fully hidden.' }]),
  '/p2': rig([{ joints }, { joints, available: false, drawn: true }, { joints, available: false, drawn: false, keptAbsent: true }]),
}
const scene = { id: 's', name: 'Fight', videoUrl: '/v', members: ['P1', 'P2'].map((id, k) => ({ id, job: id, label: id, rigUrl: `/p${k + 1}`, mohoUrl: '/m' })) }

it('steps one frame with the arrow keys, counts frames and says why somebody is not drawn', async () => {
  vi.stubGlobal('fetch', vi.fn((url: string) => Promise.resolve(new Response(JSON.stringify(url === '/api/scenes/s' ? scene : rigs[url] ?? {}), { status: rigs[url] || url === '/api/scenes/s' ? 200 : 404 }))))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<SceneView id="s" />)
  expect(await screen.findByText('Frame 1 / 3')).toBeInTheDocument()
  const video = document.querySelector('video')!
  act(() => { fireEvent.keyDown(document.body, { key: 'ArrowRight' }) })
  expect(video.currentTime).toBeCloseTo(.15)
  expect(screen.getByText('Frame 2 / 3')).toBeInTheDocument()
  fireEvent.seeked(video)
  expect(screen.getByText(/P1: The body here belongs to another person/)).toBeInTheDocument()
  // P2 is drawn, held over a short gap: said under the video, not in the note on the picture.
  expect(screen.getByText(/^P2:/)).toHaveTextContent('P2: held')
  expect(screen.getByText(/^P2:/)).toHaveClass('held-line')
  // Controls that use the arrows themselves keep them.
  const scroller = document.body.appendChild(document.createElement('div'))
  scroller.style.overflowX = 'auto'
  Object.defineProperty(scroller, 'scrollWidth', { value: 500 })
  for (const target of [video, screen.getByRole('button', { name: 'Skeleton on video' }), scroller]) {
    expect(fireEvent.keyDown(target, { key: 'ArrowRight' })).toBe(true)
  }
  scroller.remove()
  expect(screen.getByText('Frame 2 / 3')).toBeInTheDocument()
  fireEvent.keyDown(document.body, { key: 'ArrowRight' })
  fireEvent.seeked(video)
  expect(screen.getByText('P1: Fully hidden.')).toBeInTheDocument()
  expect(screen.getByText(/P2: .*not in the picture/)).toBeInTheDocument()
})
