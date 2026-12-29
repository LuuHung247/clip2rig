import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import CleanVideo from './clean'

const base = { status: 'none', step: null, progress: 0, detail: null, error: null, found: null, report: null, stamp: null }
const found = { ranges: [{ start: 0, end: 48 }, { start: 1440, end: 1464 }], fps: 24, frames: 1500 }
const json = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body)))
const post = (step: string) => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ step }) })

function serve(view: object) {
  let now: object = { ...base, ...view }
  const fetch = vi.fn<typeof globalThis.fetch>(() => json(now))
  vi.stubGlobal('fetch', fetch)
  return { fetch, turn: (next: object) => { now = { ...base, ...next } } }
}

afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers() })

describe('CleanVideo', () => {
  it('only offers to look, and says rig and camera keep the original', async () => {
    const { fetch } = serve({})
    render(<CleanVideo id="a" seek={vi.fn()} />)
    await userEvent.click(await screen.findByRole('button', { name: 'Find text and logos' }))
    expect(fetch).toHaveBeenCalledWith('/api/videos/a/clean', post('find'))
    expect(screen.getByText(/still read the original video/)).toBeVisible()
    expect(screen.queryByRole('button', { name: /Remove/ })).not.toBeInTheDocument()
  })

  it('shows what would be removed before removing it', async () => {
    const { fetch } = serve({ status: 'found', found, stamp: '1' })
    const seek = vi.fn()
    render(<CleanVideo id="a" seek={seek} />)
    expect(await screen.findByRole('img', { name: /outlined/ })).toHaveAttribute('src', '/api/videos/a/clean/picture?v=1')
    await userEvent.click(screen.getByRole('button', { name: '01:00.00 – 01:01.00' }))
    expect(seek).toHaveBeenCalledWith(60)
    await userEvent.click(screen.getByRole('button', { name: 'Remove outlined parts' }))
    expect(fetch).toHaveBeenCalledWith('/api/videos/a/clean', post('remove'))
  })

  it('says when there is nothing to remove', async () => {
    serve({ status: 'found', found: { ...found, ranges: [] } })
    render(<CleanVideo id="a" seek={vi.fn()} />)
    expect(await screen.findByText(/No logo, text or health bar found/)).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Remove outlined parts' })).not.toBeInTheDocument()
  })

  it('follows the run, then plays and offers the cleaned video', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const { turn } = serve({ status: 'running', step: 'remove', progress: .25, detail: 'Removing', found })
    render(<CleanVideo id="a" seek={vi.fn()} />)
    expect(await screen.findByRole('status')).toHaveTextContent('Removing · 25%')
    expect(screen.getByRole('progressbar', { name: 'Cleaning progress' })).toHaveAttribute('aria-valuenow', '25')
    turn({ status: 'complete', found, report: { underPeople: 12 }, stamp: '2' })
    await act(() => vi.advanceTimersByTimeAsync(1500))
    expect(screen.getByLabelText('Cleaned video')).toHaveAttribute('src', '/api/videos/a/clean/video?v=2')
    expect(screen.getByRole('link', { name: 'Download cleaned video' })).toHaveAttribute('href', '/api/videos/a/clean/video?download=1')
    expect(screen.getByText(/covers a person: 12/)).toBeVisible()
  })

  it('shows why a run failed and lets it be tried again', async () => {
    serve({ status: 'error', error: 'Cleaning the video failed.', found })
    render(<CleanVideo id="a" seek={vi.fn()} />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Cleaning the video failed.')
    expect(screen.getByRole('button', { name: 'Remove outlined parts' })).toBeVisible()
  })
})
