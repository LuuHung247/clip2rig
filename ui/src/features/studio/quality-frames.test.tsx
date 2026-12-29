import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { Quality } from './quality'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const item = { id: 'f', name: 'Jitter', meaning: '', person: 'P1', start: 48, end: 60, decision: null, reason: null, picture: null }

it.each([[10, 4.8], [undefined, undefined]])('counts frames from 1 and seeks by time only when it knows fps %s', async (fps, at) => {
  const data = { verdict: 'UNCHECKED', fps, job: { state: 'idle', progress: 0, detail: null, error: null },
    findings: [item], hidden: [{ person: 'P1', start: 48, end: 60, reason: 'hidden' }] }
  vi.stubGlobal('fetch', vi.fn(() => Promise.resolve({ ok: true, json: () => Promise.resolve(data) })))
  const seek = vi.fn()
  render(<Quality base="/b" query="" seek={seek} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Jitter · P1 · frames 49–61' }))
  fireEvent.click(screen.getByRole('button', { name: 'P1 · frames 49–61' }))
  expect(seek.mock.calls).toEqual(at === undefined ? [] : [[at], [at]])
})
