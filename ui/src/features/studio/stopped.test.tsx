import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, expect, test, vi } from 'vitest'
import { StoppedRequests } from './notices'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

const left = [{ id: 'abc', kind: 'run', reason: 'Stopped when the server restarted.' }]

function answering() {
  const fetched = vi.fn<typeof fetch>(async () => new Response('{}', { status: 202, headers: { 'Content-Type': 'application/json' } }))
  vi.stubGlobal('fetch', fetched)
  return fetched
}

test.each([['Run again', 'POST'], ['Dismiss', 'DELETE']])('%s sends %s for that request and reads the job again', async (label, method) => {
  const fetched = answering()
  const changed = vi.fn()
  render(<StoppedRequests stopped={left} changed={changed} />)
  expect(screen.getByRole('alert').textContent).toContain(left[0]!.reason)
  await userEvent.click(screen.getByRole('button', { name: label }))
  await waitFor(() => expect(changed).toHaveBeenCalled())
  expect(fetched).toHaveBeenCalledWith('/api/requests/abc', expect.objectContaining({ method }))
})

test('an outdated one says so and offers only to throw it away', () => {
  render(<StoppedRequests stopped={[{ ...left[0]!, reason: 'There is a newer correction.', outdated: true }]} changed={vi.fn()} />)
  expect(screen.getByRole('alert').textContent).toContain('There is a newer correction.')
  expect(screen.queryByRole('button', { name: 'Run again' })).toBeNull()
  expect(screen.getByRole('button', { name: 'Dismiss' })).toBeTruthy()
})
