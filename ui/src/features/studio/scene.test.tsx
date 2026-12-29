import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { hiddenSpans, type Rig } from './data'
import { SceneView } from './scene'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const why = 'Not known whether this range belongs to P1 or P2.'
const rig = (from: number, to: number) => ({
  fps: 10, width: 320, height: 200, bones: [], method: 'RTMPose-m',
  frames: Array.from({ length: 30 }, (_, i) => i >= from && i < to
    ? { joints: {}, available: false, unavailableReason: why } : { joints: {} }),
}) as unknown as Rig

it('joins the hidden frames into stretches', () => {
  expect(hiddenSpans(rig(10, 20))).toEqual([{ start: 10, end: 20, reason: why }])
  expect(hiddenSpans(rig(0, 0))).toEqual([])
})

it('says on the scene why a skeleton is gone, which frames, and jumps there', async () => {
  const scene = { id: 's', name: 'Scene', videoUrl: '/v', members: ['P1', 'P2'].map(id => ({ id, job: id, label: id, rigUrl: `/rig/${id}`, mohoUrl: '' })) }
  vi.stubGlobal('fetch', vi.fn((url: string) => Promise.resolve({ ok: true, status: 200,
    json: () => Promise.resolve(url === '/api/scenes/s' ? scene : url.startsWith('/rig/') ? rig(10, 20) : { formats: [] }) })))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<SceneView id="s" />)
  const jump = await screen.findByRole('button', { name: 'P1 · frames 11–20' })
  expect(screen.getByRole('button', { name: 'P2 · frames 11–20' })).toBeInTheDocument()
  expect(screen.queryByText(`P1: ${why}`)).not.toBeInTheDocument()
  fireEvent.click(jump)
  expect(screen.getByText(`P1: ${why}`)).toBeInTheDocument()
  expect(jump).toHaveAttribute('aria-current', 'true')
})

it('counts the open questions and says who is not in the scene yet', async () => {
  const scene = { id: 's', name: 'Scene', videoUrl: '/v', members: [{ id: 'P1', job: 'a', label: 'P1', rigUrl: '/rig/a', mohoUrl: '' }] }
  const builds = [{ id: 'b', scene: 's', people: [{ name: 'Ann', state: 'failed' }, { name: 'Ben', state: 'done' }] }]
  const reply = (url: string) => url === '/api/scenes/s' ? scene : url === '/api/scenes/s/cast' ? { status: 'ready', questions: [{}, {}] }
    : url === '/api/scene-builds' ? { builds } : url.startsWith('/rig/') ? rig(0, 0) : { formats: [] }
  vi.stubGlobal('fetch', vi.fn((url: string) => Promise.resolve(new Response(JSON.stringify(reply(url))))))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<SceneView id="s" />)
  expect(await screen.findByRole('link', { name: 'People in the scene · 2 questions left' })).toBeInTheDocument()
  expect(await screen.findByText(/Still missing from the scene: Ann\./)).toBeInTheDocument()
})
