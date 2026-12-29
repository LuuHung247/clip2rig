import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cameraFixture, formatsFixture } from './fixtures'
import { useCameraSlot } from './slot'

const seek = vi.fn()

function Harness({ time = 0, jobs = ['a'] }: { time?: number; jobs?: string[] }) {
  const camera = useCameraSlot({ jobIds: jobs, name: 'clip.mp4', time, seek })
  return <>{camera.tools}{camera.timeline}{camera.section}</>
}

const reply = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status }))
const state = (status: string, extra: object = {}) => ({ status, progress: 0, detail: null, error: null, camera: null, ...extra })
const done = state('complete', { progress: 1, camera: cameraFixture })

function api(statuses: Record<string, object[]>) {
  const fetch = vi.fn((url: string, init?: RequestInit) => {
    if (url === '/api/camera/formats' || url.endsWith('/camera/formats')) return reply(formatsFixture)
    const job = url.split('/')[3]!
    if (init?.method === 'POST') return reply({}, 202)
    const queue = statuses[job]!
    return reply(queue.length > 1 ? queue.shift() : queue[0])
  })
  vi.stubGlobal('fetch', fetch)
  return fetch
}

beforeEach(() => { vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null) })
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); seek.mockReset() })

describe('Camera section', () => {
  it('offers one button when there is no camera and starts a solve', async () => {
    const fetch = api({ a: [state('none'), state('running', { progress: .25, detail: 'Shot 1/3' })] })
    const user = userEvent.setup()
    render(<Harness />)
    await user.click(await screen.findByRole('button', { name: 'Solve camera' }))
    expect(fetch).toHaveBeenCalledWith('/api/videos/a/camera', expect.objectContaining({ method: 'POST', body: '{"mode":"auto"}' }))
    expect(await screen.findByRole('progressbar', { name: 'Camera solve progress' })).toHaveAttribute('aria-valuenow', '25')
  })

  it('picks up a running solve after a reload and polls to the result', async () => {
    vi.useFakeTimers()
    api({ a: [state('none')], b: [state('running', { progress: .5, detail: 'Tracking the background' }), done] })
    render(<Harness jobs={['a', 'b']} />)
    await act(() => vi.advanceTimersByTimeAsync(10))
    expect(screen.getByText('Tracking the background')).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Solve camera' })).not.toBeInTheDocument()
    await act(() => vi.advanceTimersByTimeAsync(1100))
    expect(screen.getByText('Wide shot, camera pans right')).toBeVisible()
  })

  it('says that a queued solve waits, and in what place', async () => {
    api({ a: [state('running', { queuePlace: 2, queueBehind: 'skeleton build a.mp4' })] })
    render(<Harness />)
    expect(await screen.findByText('Waiting to solve the camera · place 2 in the queue, now running: skeleton build a.mp4')).toBeVisible()
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
  })

  it('shows the error message and retries', async () => {
    const fetch = api({ a: [state('error', { error: 'The video has no background to track.' })] })
    const user = userEvent.setup()
    render(<Harness />)
    expect(await screen.findByRole('alert')).toHaveTextContent('The video has no background to track.')
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(fetch).toHaveBeenCalledWith('/api/videos/a/camera', expect.objectContaining({ method: 'POST' }))
  })

  it('reports an unreachable processor and reads again on retry', async () => {
    const fetch = vi.fn().mockImplementation(() => reply({ error: 'Not found.' }, 404))
    vi.stubGlobal('fetch', fetch)
    const user = userEvent.setup()
    render(<Harness />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Not found.')
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(fetch).toHaveBeenCalledTimes(2)
  })

  it('shows the current shot, seeks by shot, and makes low confidence obvious', async () => {
    api({ a: [done] })
    const user = userEvent.setup()
    const view = render(<Harness />)
    expect(await screen.findByText('Flat pan and zoom')).toBeVisible()
    expect(screen.getByText('Confidence: high')).toBeVisible()
    await user.click(screen.getByRole('button', { name: /^Shot 3, .*confidence low/ }))
    expect(seek).toHaveBeenCalledWith(expect.closeTo(3.01, 2))
    view.rerender(<Harness time={3.5} />)
    expect(screen.getByText('Confidence: low')).toHaveClass('is-low')
    expect(screen.getByText(/Check it with the grid/)).toBeVisible()
    expect(screen.getByText('The background is almost fully hidden.')).toBeVisible()
    view.rerender(<Harness time={2.5} />)
    expect(screen.getByText('Empty frame')).toBeVisible()
  })

  it('puts the shot into the owner\u2019s own animation and shows a refusal', async () => {
    api({ a: [done] })
    const user = userEvent.setup()
    render(<Harness />)
    const button = await screen.findByRole('button', { name: 'Apply camera' })
    expect(button).toBeDisabled()
    await user.upload(screen.getByLabelText('Moho file'), new File(['x'], 'film.moho'))
    await user.clear(screen.getByLabelText('From frame'))
    await user.type(screen.getByLabelText('From frame'), '25')
    await user.click(screen.getByRole('checkbox', { name: 'Mirror left to right' }))
    const post = vi.fn().mockImplementation(() => reply({ error: 'This file is not a Moho project.' }, 400))
    vi.stubGlobal('fetch', post)
    await user.click(button)
    expect(await screen.findByRole('alert')).toHaveTextContent('This file is not a Moho project.')
    const [url, init] = post.mock.calls[0] as [string, { body: FormData }]
    expect(url).toBe('/api/videos/a/camera/apply')
    expect(['shot', 'at', 'strength', 'mirror', 'frames'].map(key => init.body.get(key))).toEqual(['0', '25', '1', '1', null])
  })

  it('exports for Blender by default, for the whole video or this shot', async () => {
    api({ a: [done] })
    const user = userEvent.setup()
    const view = render(<Harness />)
    await screen.findByRole('option', { name: 'Moho' })
    const link = screen.getByRole('link', { name: 'Download camera' })
    expect(screen.getByRole('combobox', { name: 'Format' })).toHaveValue('blender')
    expect(link).toHaveAttribute('href', '/api/videos/a/camera/export?format=blender')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Format' }), 'moho')
    await user.click(screen.getByRole('radio', { name: 'This shot only' }))
    expect(link).toHaveAttribute('href', '/api/videos/a/camera/export?format=moho&shot=0')
    view.rerender(<Harness time={2.5} />)
    expect(link).toHaveAttribute('aria-disabled', 'true')
    expect(link).not.toHaveAttribute('href')
  })

  it('keeps the last good camera when a new solve fails', async () => {
    api({ a: [state('error', { error: 'Out of memory.', camera: cameraFixture })] })
    render(<Harness />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Out of memory.')
    expect(screen.getByRole('link', { name: 'Download camera' })).toBeVisible()
  })

  it('reads again, without asking twice, after a start is refused', async () => {
    let busy = false
    const fetch = vi.fn((_url: string, init?: RequestInit) => {
      if (init?.method === 'POST') {
        busy = true
        return reply({ error: 'The camera of this video is being solved.' }, 409)
      }
      return reply(busy ? state('running', { detail: 'Tracking the background' }) : state('none'))
    })
    vi.stubGlobal('fetch', fetch)
    const user = userEvent.setup()
    render(<Harness />)
    await user.click(await screen.findByRole('button', { name: 'Solve camera' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('is being solved')
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('Tracking the background')).toBeVisible()
    expect(fetch.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(1)
  })

  it('rejects a camera document it cannot read', async () => {
    api({ a: [state('complete', { camera: { version: 9 } })] })
    render(<Harness />)
    expect(await screen.findByRole('alert')).toHaveTextContent('invalid')
  })
})
