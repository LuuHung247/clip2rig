import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { SceneView } from './scene'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const frame = { joints: { neck: { x: 100, y: 100, status: 'tracked' } }, headOffset: [0, -30], headRadius: 20 }
const rig = { fps: 10, width: 320, height: 200, bones: [], frames: [frame] }
const scene = { id: 's', name: 'Fight', videoUrl: '/v', members: ['P1', 'P2'].map((id, k) => ({ id, job: `job${k}`, label: id, rigUrl: `/p${k}`, mohoUrl: '/m' })) }

it('sets the head size of the member chosen, on the scene page', async () => {
  const posted: string[] = []
  const loaded: string[] = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === 'POST') posted.push(url)
    if (url.startsWith('/p')) loaded.push(url)
    return new Response(JSON.stringify(url === '/api/scenes/s' ? scene : url.startsWith('/p') ? rig : { marks: [], shots: 1 }), { status: 200 })
  }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined)
  render(<SceneView id="s" />)
  await screen.findByText('Frame 1 / 1')

  fireEvent.click(screen.getByRole('button', { name: 'Fix head size' }))
  fireEvent.click(screen.getByRole('button', { name: 'P2', pressed: false, description: '' }))
  fireEvent.keyDown(await screen.findByRole('slider', { name: 'Head radius' }), { key: 'ArrowRight' })
  fireEvent.click(screen.getByRole('button', { name: 'Save head size' }))

  await waitFor(() => expect(posted).toEqual(['/api/videos/job1/head-size']))
  await waitFor(() => expect(loaded).toEqual(['/p0', '/p1', '/p1']))
})

it('says in plain words what still waits after pointing', async () => {
  const waiting = { ...scene, questions: [{}], toCheck: [3, 4], stale: [{ label: 'P2' }], staleCamera: { frames: [10] },
    waitingAnswers: [{ label: 'Ann' }, { label: 'P2' }] }
  vi.stubGlobal('fetch', vi.fn(async (url: string) => new Response(
    JSON.stringify(url === '/api/scenes/s' ? waiting : url.startsWith('/p') ? rig : { marks: [], shots: 1 }), { status: 200 })))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<SceneView id="s" />)
  await screen.findByText('Open "who is where" questions by shot, waiting for a person: 1.')
  screen.getByText('Shots with agent answers not reviewed yet, so not tracked: 2.')
  screen.getByText('The skeletons of P2 were made before the cuts were corrected: track again.')
  screen.getByText('The camera was solved before the cuts were corrected: solve it again.')
  screen.getByText('The answers for Ann, P2 are not tracked yet: run rigctl.py point-answer s --run --person.')
})
