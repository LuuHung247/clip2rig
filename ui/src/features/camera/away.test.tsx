import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { useCamera } from './use-camera'

afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals() })
const reply = (status: number, body: unknown) => Promise.resolve({ ok: status < 300, status, json: () => Promise.resolve(body) })

it('reads the camera again by itself after the server was away, in words', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  let asked = 0
  vi.stubGlobal('fetch', vi.fn(() => ++asked === 1 ? Promise.reject(new TypeError('Failed to fetch')) : reply(200, { status: 'none' })))
  function Probe() {
    const { state } = useCamera(['a'])
    return <p>{state.phase === 'unreachable' ? state.error : state.phase}</p>
  }
  render(<Probe />)
  expect(await screen.findByText('Cannot reach the camera solver.')).toBeInTheDocument()
  await act(() => vi.advanceTimersByTimeAsync(3500))
  expect(await screen.findByText('ready')).toBeInTheDocument()
})

it('does not call bad data a lost connection, nor keep asking for it', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  const bad = { get status(): string { throw new TypeError('x is not a function') } }
  const fetch = vi.fn(() => reply(200, bad))
  vi.stubGlobal('fetch', fetch)
  function Probe() {
    const { state } = useCamera(['a'])
    return <p>{state.phase === 'unreachable' ? state.error : state.phase}</p>
  }
  render(<Probe />)
  expect(await screen.findByText('Could not read the camera.')).toBeInTheDocument()
  await act(() => vi.advanceTimersByTimeAsync(20_000))
  expect(fetch).toHaveBeenCalledTimes(1)
})
