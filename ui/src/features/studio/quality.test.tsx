import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ComparisonFilm, Quality } from './quality'

const idle = { state: 'idle', progress: 0, detail: null, error: null }
const json = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body)))
const finding = { id: 'swap:P1:48-50', name: 'Left/right swap', meaning: 'No swapped range.', person: 'P1',
  start: 48, end: 50, decision: null, reason: null, picture: 'strip_01.jpg' }

afterEach(() => vi.unstubAllGlobals())

describe('Quality', () => {
  it('says unchecked, labels the download and starts the check', async () => {
    const fetch = vi.fn<typeof globalThis.fetch>(() => json({ verdict: 'UNCHECKED', job: idle }))
    vi.stubGlobal('fetch', fetch)
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByText('Not checked')).toBeVisible()
    expect(screen.getByText(/will be labelled/)).toBeVisible()
    await userEvent.click(screen.getByRole('button', { name: 'Check' }))
    expect(fetch).toHaveBeenCalledWith('/api/scenes/s/motion/quality?format=', { method: 'POST' })
  })

  it('says each thing one can ask for and marks what the download holds', async () => {
    const no = { verdict: 'FAIL', reason: 'Camera not solved' }
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'PASS', scope: 'characters', cameraSolved: false, job: idle,
      scopes: { all: no, characters: { verdict: 'PASS' }, camera: no } })))
    const { container } = render(<Quality base="/api/scenes/s" query="scope=characters" />)
    expect(await screen.findByText('Passed')).toBeVisible()
    expect(container.querySelector('.scopes')).toHaveTextContent('Rig only: PassedRig + camera: Not checked: camera not solved')
    expect(container.querySelector('[aria-current]')).toHaveTextContent('Rig only: Passed')
    expect(screen.queryByText(/will be labelled/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Camera only/)).not.toBeInTheDocument()
  })

  it('never shows a bare pass when something could not be checked', async () => {
    const said = 'Passed, but not checked: number of people'
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'PASS', unchecked: said, job: idle, findings: [], blockers: [] })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByText(said)).toHaveAttribute('data-verdict', 'PASS')
    expect(screen.queryByText('Passed')).not.toBeInTheDocument()
    expect(screen.queryByText(/will be labelled/)).not.toBeInTheDocument()
  })

  it('shows a note about the whole clip without a frame range', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'LOOK', fps: 24, job: idle, findings: [{ ...finding,
      id: 'flow_unmeasured:P1:0-340', name: 'Arms and legs not checked against the picture', start: 0, end: 340, whole: true }] })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    const button = await screen.findByRole('button', { name: /Arms and legs not checked against the picture · P1 · whole clip/ })
    expect(button).not.toHaveTextContent('frames')
    expect(screen.getByRole('group', { name: /P1, whole clip/ })).toBeVisible()
  })

  it('tells apart two findings on the same frames, with no React complaint', async () => {
    const errors = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const same = { ...finding, start: 126, end: 126 }
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'LOOK', fps: 24, job: idle,
      findings: [{ ...same, id: 'swap:P1:126-126:hand', note: 'hand' }, { ...same, id: 'swap:P1:126-126:foot', note: 'foot' }] })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByRole('button', { name: /Left\/right swap \(hand\) · P1 · frames 127–127/ })).toBeVisible()
    expect(screen.getByRole('button', { name: /\(foot\)/ })).toBeVisible()
    expect(errors).not.toHaveBeenCalled()
    errors.mockRestore()
  })

  it('still calls a fault real when a person confirmed it before the fact changed', async () => {
    const earlier = { decision: 'confirmed', by: 'person', reason: 'seen', answer: '3:old' }
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'FAIL', fps: 24, job: idle, findings: [{ ...finding, decision: null, earlier }] })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByRole('button', { name: /^Real fault: / })).toBeVisible()
  })

  it('lists the places of a grouped finding with their answers, and says when one is a real fault', async () => {
    const seek = vi.fn()
    const places = [{ id: 'a', person: 'P1+P2', start: 24, end: 30, decision: 'confirmed', reason: 'traded at the pass' },
      { id: 'b', person: 'P1+P2', start: 96, end: 99, decision: null, reason: null }]
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'FAIL', fps: 24, job: idle,
      findings: [{ ...finding, note: '2 spots to look at: 24-30, 96-99', about: '2 spots to look at', ranges: places }] })))
    render(<Quality base="/api/scenes/s" query="format=" seek={seek} />)
    expect(await screen.findByRole('button', { name: /^Real fault: .*\(2 spots to look at\) ·/ })).toBeVisible()
    await userEvent.click(screen.getByText('2 ranges, 1 not reviewed'))
    expect(screen.getByText('traded at the pass')).toBeVisible()
    expect(screen.getByText('Not reviewed')).toBeVisible()
    await userEvent.click(screen.getByRole('button', { name: 'frames 97–100 · P1+P2' }))
    expect(seek).toHaveBeenCalledWith(4)
  })

  it('finds a check the server started by itself and says it is running', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    let job: object = idle
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'UNCHECKED', job })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByRole('button', { name: 'Check' })).toBeVisible()
    job = { state: 'running', progress: .4, detail: 'Comparing skeleton with camera', error: null }
    await act(() => vi.advanceTimersByTimeAsync(5000))
    expect(screen.getByRole('status')).toHaveTextContent('Checking: Comparing skeleton with camera · 40%')
    expect(screen.queryByRole('button', { name: 'Check' })).not.toBeInTheDocument()
    vi.useRealTimers()
  })

  it('lets a person start a check that only waits for the machine', async () => {
    const fetch = vi.fn<typeof globalThis.fetch>(() => json({ verdict: 'UNCHECKED',
      job: { state: 'running', waiting: true, progress: 0, detail: 'Waiting for the machine', error: null } }))
    vi.stubGlobal('fetch', fetch)
    render(<Quality base="/api/scenes/s" query="format=" />)
    await userEvent.click(await screen.findByRole('button', { name: 'Check' }))
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for the machine')
    expect(fetch).toHaveBeenCalledWith('/api/scenes/s/motion/quality?format=', { method: 'POST' })
  })

  it('says why a check could not be started', async () => {
    let answer = () => Promise.resolve(new Response(JSON.stringify({ error: 'Already running.' }), { status: 409 }))
    vi.stubGlobal('fetch', vi.fn((_url, init?: RequestInit) => init?.method ? answer()
      : json({ verdict: 'UNCHECKED', job: idle })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    await userEvent.click(await screen.findByRole('button', { name: 'Check' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Already running.')
    answer = () => Promise.reject(new TypeError('down'))
    await userEvent.click(screen.getByRole('button', { name: 'Check' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not send the request. Check the server.')
    answer = () => json({})
    await userEvent.click(screen.getByRole('button', { name: 'Check' }))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('lists every finding with its answer and jumps to its frame', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'LOOK', fps: 24, job: idle,
      findings: [finding, { ...finding, id: 'b', name: 'Dismissed item', decision: 'dismissed' }] })))
    const seek = vi.fn()
    render(<Quality base="/api/scenes/s" query="format=" seek={seek} />)
    await userEvent.click(await screen.findByRole('button', { name: /Left\/right swap · P1 · frames 49–51/ }))
    expect(seek).toHaveBeenCalledWith(48 / 24)
    const dismissed = screen.getByRole('button', { name: /Dismissed item/ }).closest('li')!
    expect(dismissed).toHaveAttribute('data-answer', 'dismissed')
    expect(within(dismissed).getByRole('button', { name: 'Not a fault' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getAllByRole('link', { name: 'picture' })[0]).toHaveAttribute('href', '/api/scenes/s/motion/quality/strip_01.jpg?format=')
  })
})

describe('Answering in the panel', () => {
  const row = { ...finding, severity: 'medium' }
  /** A server that keeps what is posted and answers each read with `view`. */
  function serve(view: () => object, reply: () => Response = () => new Response('{}')) {
    const posted: { url: string; body: Record<string, unknown> }[] = []
    const fetch = vi.fn((url: string, init?: RequestInit) => {
      if (init?.method !== 'POST') return json({ fps: 24, job: idle, motionSha256: 'abc', ...view() })
      posted.push({ url, body: JSON.parse(init.body as string) as Record<string, unknown> })
      return Promise.resolve(reply())
    })
    vi.stubGlobal('fetch', fetch)
    // No polling: any later read is the panel's own, not one a long wait sat out.
    vi.spyOn(window, 'setInterval').mockReturnValue(0 as unknown as ReturnType<typeof setInterval>)
    return { posted, fetch }
  }
  const panel = async () => {
    render(<Quality base="/api/scenes/s" query="format=" />)
    return screen.findByRole('group', { name: 'Answer: Left/right swap, P1, frames 49 to 51' })
  }

  it('sends a person\'s answer, reads again and can take it back', async () => {
    let view: object = { verdict: 'LOOK', findings: [row] }
    const { posted } = serve(() => view)
    const group = await panel()
    view = { verdict: 'PASS', unchecked: 'Passed, but not checked: number of people',
      findings: [{ ...row, decision: 'dismissed', by: 'person', undo: true, answer: '1:x' }] }
    await userEvent.click(within(group).getByRole('button', { name: 'Not a fault' }))
    expect(posted[0]).toEqual({ url: '/api/scenes/s/motion/quality/review?format=', body: { by: 'person',
      motionSha256: 'abc', decisions: [{ id: row.id, decision: 'dismissed',
        reason: 'Answered on the web, no reason given.' }] } })
    expect(await screen.findByText('Passed, but not checked: number of people')).toBeVisible()
    expect(within(group).getByText('you answered')).toBeVisible()
    expect(screen.getByText(/Saved "Not a fault"/)).toBeVisible()
    expect(screen.queryByText(/no reason given/)).not.toBeInTheDocument()
    await userEvent.click(within(group).getByRole('button', { name: 'Undo' }))
    expect(posted[1]!.body.decisions).toEqual([{ id: row.id, decision: 'undo', answer: '1:x' }])
    expect(within(group).getByRole('button', { name: 'It is a fault' })).toHaveFocus()
  })

  it('takes back from the line above an answer whose row has left the list', async () => {
    let view: object = { verdict: 'FAIL', findings: [row] }
    const { posted } = serve(() => view, () => new Response(JSON.stringify({ answered: { [row.id]: '2:y' } })))
    const group = await panel()
    view = { verdict: 'PASS', findings: [] }
    await userEvent.click(within(group).getByRole('button', { name: 'Not a fault' }))
    await userEvent.click(await screen.findByRole('button', { name: 'Undo this answer' }))
    expect(posted[1]!.body.decisions).toEqual([{ id: row.id, decision: 'undo', answer: '2:y' }])
  })

  it('lets a person overrule an agent, or make its answer their own', async () => {
    const { posted } = serve(() => ({ verdict: 'PASS', findings: [{ ...row, decision: 'dismissed', by: 'agent' }] }))
    const group = await panel()
    expect(within(group).getByText('agent answered')).toBeVisible()
    expect(within(group).queryByRole('button', { name: 'Undo' })).not.toBeInTheDocument()
    await userEvent.click(within(group).getByRole('button', { name: 'It is a fault' }))
    await userEvent.click(within(group).getByRole('button', { name: 'Not a fault' }))
    expect(posted.map(sent => (sent.body.decisions as { decision: string }[])[0]!.decision))
      .toEqual(['confirmed', 'dismissed'])
  })

  it('says what an agent could not tell, also on a high fault and the check it stops', async () => {
    const unsure = { reason: 'the strip does not show whose arm it is' }
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'FAIL', fps: 24, job: idle,
      blockers: [{ name: 'jumps', rule: 'r', fault: 'Skeleton is off.', detail: '', status: 'FAIL', waits: true }],
      findings: [{ ...finding, severity: 'high', unsure }] })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByText(`The agent is not sure: ${unsure.reason}`)).toBeVisible()
    expect(screen.getByText(/the agent is not sure, waiting for you/)).toBeVisible()
  })

  it('shows an answer given for what the finding used to say, asks again and can take it back', async () => {
    const earlier = { decision: 'dismissed', by: 'person', reason: 'seen', answer: '3:old' }
    const { posted } = serve(() => ({ verdict: 'LOOK', findings: [{ ...row, earlier }] }))
    const group = await panel()
    expect(within(group).getByRole('button', { name: 'Not a fault' })).toHaveAttribute('aria-pressed', 'false')
    expect(screen.getByText('This fault changed since you answered "Not a fault". Answer again.')).toBeVisible()
    await userEvent.click(within(group).getByRole('button', { name: 'Undo the old answer' }))
    expect(posted[0]!.body.decisions).toEqual([{ id: row.id, decision: 'undo', answer: '3:old' }])
  })

  it('does nothing for the answer a person already gave, and answers one row at a time', async () => {
    const places = [{ id: 'a', person: 'P1', start: 24, end: 30, decision: 'dismissed', by: 'person', reason: null },
      { id: 'b', person: 'P1', start: 96, end: 99, decision: null, reason: null }]
    const { posted } = serve(() => ({ verdict: 'LOOK', findings: [{ ...row, ranges: places }] }))
    render(<Quality base="/api/scenes/s" query="format=" />)
    await userEvent.click(await screen.findByText('2 ranges, 1 not reviewed'))
    const groups = screen.getAllByRole('group', { name: /^Answer/ })
    expect(groups).toHaveLength(2)        // one for each place, none for them all
    await userEvent.click(within(groups[0]!).getByRole('button', { name: 'Not a fault' }))
    expect(posted).toHaveLength(0)
    within(groups[1]!).getByRole('button', { name: 'It is a fault' }).focus()
    await userEvent.keyboard('{Enter}')
    expect(posted[0]!.body.decisions).toEqual([expect.objectContaining({ id: 'b', decision: 'confirmed' })])
  })

  it('offers no answer for a fault that has to be fixed', async () => {
    serve(() => ({ verdict: 'FAIL', findings: [{ ...row, severity: 'high' }] }))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByText(/the data has to be fixed/)).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Not a fault' })).not.toBeInTheDocument()
  })

  it('says why an answer was refused and reads the list again', async () => {
    const { fetch } = serve(() => ({ verdict: 'LOOK', findings: [row] }),
      () => new Response(JSON.stringify({ error: 'The motion data has changed.' }), { status: 409 }))
    const group = await panel()
    const reads = () => fetch.mock.calls.filter(([, init]) => init?.method !== 'POST').length
    const before = reads()
    await userEvent.click(within(group).getByRole('button', { name: 'It is a fault' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('The motion data has changed. The list has been reloaded.')
    await waitFor(() => expect(reads()).toBeGreaterThan(before))
  })

  it('loops the range of a finding in the player until the viewer goes elsewhere', async () => {
    serve(() => ({ verdict: 'LOOK', findings: [row] }))
    const video = document.body.appendChild(document.createElement('video'))
    video.className = 'scene-video'
    const play = vi.fn(() => Promise.resolve())
    Object.defineProperty(video, 'play', { value: play })
    Object.defineProperty(video, 'pause', { value: vi.fn() })
    const seek = vi.fn((seconds: number) => { video.currentTime = seconds })
    render(<Quality base="/api/scenes/s" query="format=" seek={seek} />)
    await userEvent.click(await screen.findByRole('button', { name: /Left\/right swap · P1 · frames 49–51/ }))
    expect(seek).toHaveBeenCalledWith(2)
    expect(play).toHaveBeenCalled()
    act(() => { video.dispatchEvent(new Event('ended')) })
    expect(video.currentTime).toBeCloseTo(48.5 / 24, 5)     // from its first frame again, aimed at its middle
    expect(screen.getByRole('button', { name: 'Stop looping' })).toBeVisible()
    act(() => { video.currentTime = 40; video.dispatchEvent(new Event('seeking')) })
    expect(screen.queryByRole('button', { name: 'Stop looping' })).not.toBeInTheDocument()
    video.remove()
  })
})

describe('blockers', () => {
  it('does not call a check that did not run a failed one', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'UNCHECKED', job: idle, findings: [], blockers: [
      { name: 'a', rule: 'Drift measured.', fault: 'Could not check: camera.', detail: 'camera missing', status: 'NOT_CHECKED' },
      { name: 'b', rule: 'Everyone present.', fault: 'Person missing.', detail: '1 missing', status: 'FAIL' }] })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByText(/^Not checked: Could not check: camera/)).toBeInTheDocument()
    expect(screen.getByText(/^Not passed: Person missing/)).toBeInTheDocument()
    expect(screen.queryByText(/Everyone present/)).not.toBeInTheDocument()
  })
})

describe('an outdated result', () => {
  it('says that it is being checked again and what it was', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'UNCHECKED', stale: true, previous: 'Not passed',
      status: { state: 'waiting', text: 'Waiting for recheck · old result: Not passed (outdated)' },
      job: { ...idle, state: 'running', waiting: true, automatic: true },
      scopes: { all: { verdict: 'UNCHECKED' } } })))
    const { container } = render(<Quality base="/api/scenes/s" query="format=" />)
    await screen.findByText(/Waiting for recheck/)
    expect(container).toHaveTextContent('Waiting for recheck · old result: Not passed (outdated)')
    expect(container).not.toHaveTextContent(/Not (re)?checked/)
  })
})

describe('people who are not members', () => {
  it('a verdict says over how many chosen people it was reached', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'PASS', chosenText: 'Checked the 2 people you chose', job: idle })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    expect(await screen.findByText('Checked the 2 people you chose.')).toBeVisible()
  })

  it('are asked about, not called a fault', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json({ verdict: 'LOOK', fps: 24, job: idle, findings: [{ ...finding,
      check: 'extra_people', name: 'Other people in the picture', person: '?', severity: 'medium' }] })))
    render(<Quality base="/api/scenes/s" query="format=" />)
    const group = await screen.findByRole('group', { name: /Other people in the picture/ })
    expect(within(group).getByRole('button', { name: 'Not needed' })).toBeVisible()
    expect(within(group).getByRole('button', { name: 'Needs a skeleton' })).toBeVisible()
  })
})

describe('ComparisonFilm', () => {
  it('offers to make the film until there is a current one', async () => {
    vi.stubGlobal('fetch', vi.fn(() => json({ ready: false, motionSha256: 'a', job: idle })))
    render(<ComparisonFilm base="/api/scenes/s" />)
    expect(await screen.findByRole('button', { name: 'Render comparison film' })).toBeVisible()
  })
})
