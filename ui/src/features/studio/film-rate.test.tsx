import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import type { Job } from './data'
import { FilmRate } from './film-rate'

afterEach(() => { cleanup(); localStorage.clear(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const media = { audio: false, width: 320, height: 200, fps: 60, frameCount: 600, duration: 10,
  filmRate: { fps: 23.976, repeated: .6, moving: 2, at: [1.6, 40] } }
const job = { id: 'a', name: 'clip', status: 'ready', progress: 1, videoUrl: '/v', rigUrl: '/r', mohoUrl: '/m',
  rateOpen: true, media } as unknown as Job

function shown(props: Partial<Parameters<typeof FilmRate>[0]> = {}) {
  const sent: [string, string][] = []
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    sent.push([init?.method ?? 'GET', `${url} ${init?.body ?? ''}`])
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(job) })
  }))
  const onSeek = vi.fn()
  render(<FilmRate job={job} marked={false} onJob={() => {}} onError={() => {}} onSeek={onSeek} {...props} />)
  return { sent, onSeek }
}

it('says what is gained and lost, and changes nothing until the person presses', () => {
  const { sent, onSeek } = shown()

  expect(screen.getByText(/This looks like a 24 fps film. Convert to 24 fps/)).toBeTruthy()
  expect(screen.getByText(/60% of the frames are repeats.*2\.5 times.*may be lost.*parts sampled.*: 2\./s)).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'second 1.6' }))
  expect(onSeek).toHaveBeenCalledWith(1.6)
  expect(sent).toEqual([])
  fireEvent.click(screen.getByRole('button', { name: 'Convert to 24' }))

  expect(sent).toEqual([['POST', '/api/videos/a/film-rate {"rate":"film"}']])
})

it('is not offered with marks on the page or people chosen in this browser', () => {
  shown({ marked: true })
  localStorage.setItem('clip2rig.people.a', '[{"name":"Ann","frame":30,"point":[1,1]}]')
  shown()

  expect(screen.queryByRole('button')).toBeNull()
})

it('offers to go back once the video is at the film rate', () => {
  const { sent } = shown({ job: { ...job, media: { ...media, fps: 24, filmRate: undefined, cadence: { originalFps: 60, fps: 24 } } } })

  fireEvent.click(screen.getByRole('button', { name: 'Keep the original rate' }))

  expect(sent).toEqual([['POST', '/api/videos/a/film-rate {"rate":"file"}']])
})
