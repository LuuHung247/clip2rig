import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { changeAnchor, openList, refreshed, settled } from './anchor-list'
import type { Job } from './data'
import { Studio } from './studio'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const at = (frame: number, x: number, extra = {}) => ({ frame, points: [[x, 90]] as [number, number][], ...extra })
const job = (version: string, subjectAnchors: unknown[], status = 'complete') => ({
  id: 'a', name: 'clip', status, progress: 1, method: 'RTMPose-m + SAM 2.1', videoUrl: '/v', rigUrl: '/r',
  mohoUrl: '/m', anchorsVersion: version, subjectAnchors,
  media: { audio: false, width: 320, height: 200, fps: 10, frameCount: 60, duration: 6 },
}) as unknown as Job

describe('a list changed elsewhere', () => {
  const opened = openList(job('v1', [at(0, 10), at(20, 20), at(40, 30)]))

  it('keeps what the user changed and takes the rest', () => {
    const mine = changeAnchor(changeAnchor(opened, 0, at(0, 11)), 40)
    const merged = refreshed(mine, job('v2', [at(0, 10), at(20, 22), at(40, 30), at(50, 5)]))
    expect(merged.list).toEqual([at(0, 11), at(20, 22), at(50, 5)])
    expect([merged.both, merged.version]).toEqual([[], 'v2'])
  })

  it('marks a frame both changed and keeps the user\'s point until they choose', () => {
    const merged = refreshed(changeAnchor(opened, 20, at(20, 25)), job('v2', [at(0, 10), at(20, 22), at(40, 30)]))
    expect(merged.list[1]).toEqual(at(20, 25))
    expect(merged.both).toEqual([{ frame: 20, theirs: at(20, 22) }])
    expect(changeAnchor(merged, 20, at(20, 22)).both).toEqual([])
  })

  it('takes the stored list after its own run and merges after another\'s', () => {
    const after = job('v2', [at(0, 10), at(20, 20, { auto: true })])
    expect(settled({ ...changeAnchor(opened, 40), sent: true }, after).list).toEqual(after.subjectAnchors)
    expect(settled(changeAnchor(opened, 0, at(0, 11)), after).list[0]).toEqual(at(0, 11))
  })
})

function open(stored: () => Job, track: (body: { anchorsVersion?: string }) => [number, unknown], upload?: () => Job) {
  const reply = (status: number, body: unknown) => Promise.resolve({ ok: status < 300, status, json: () => Promise.resolve(body) })
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    if (upload && url === '/api/videos') return reply(202, upload())
    if (url.endsWith('/track')) return reply(...track(JSON.parse(init?.body as string)))
    return reply(200, { ...stored(), frames: [], bones: [], fps: 10, width: 320, height: 200 })
  }))
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<Studio opened={upload ? undefined : 'a'} />)
}

const click = async (name: string | RegExp) => fireEvent.click(await screen.findByRole('button', { name }))

it('after a refusal keeps the unsaved point, reads the new version and runs again', async () => {
  let now = job('v1', [at(20, 20, { auto: true })])
  const sent: unknown[] = []
  open(() => now, body => {
    sent.push(body)
    return body.anchorsVersion === 'v2' ? [202, { ...now, status: 'running' }] : [409, { error: 'stale' }]
  })
  await click('Auto 21')
  await click('Save mark')
  now = job('v2', [at(20, 20, { auto: true }), at(40, 30)])
  await click('Run tracking')
  await screen.findByText(/Your edits are kept/)
  // the figure is read again: it belongs to the anchors now shown
  await vi.waitFor(() => expect(vi.mocked(fetch).mock.calls.filter(([url]) => String(url).startsWith('/r')).length).toBe(2))
  await click('Run tracking')
  expect(sent[1]).toEqual({ mode: 'subject', by: 'user', anchorsVersion: 'v2', anchors: [at(20, 20, { confirmed: 'user' }), at(40, 30)] })
})

it('asks which point to keep when both moved one, and only then runs', async () => {
  let now = job('v1', [at(20, 20, { confirmed: 'agent' })])
  open(() => now, () => [409, { error: 'stale' }])
  await click('21')
  await click('Save mark')
  now = job('v2', [at(20, 25, { confirmed: 'agent' })])
  await click('Run tracking')
  await screen.findByText('Frame 21: this mark was also just changed somewhere else.')
  expect(screen.getByRole('button', { name: 'Run tracking' })).toBeDisabled()
  await click('Take the new mark')
  expect(screen.getByRole('button', { name: 'Run tracking' })).toBeEnabled()
})

it('says why the rig shows somebody no more and where the puppet film went', async () => {
  const stale = { ...job('v1', []), outOfDate: { reason: 'That range was hidden. Run tracking again to update.', frames: [20] },
    puppetHidden: true }
  open(() => stale, () => [202, stale])
  await screen.findByText(stale.outOfDate.reason)
  await screen.findByText(/Moho character film was made from an older skeleton/)
})

it('checks a run from the tab that uploaded the video against what an agent did meanwhile', async () => {
  const uploaded = (version: string, anchors: unknown[], status: string) => ({ ...job(version, anchors, status), method: undefined }) as Job
  let now = uploaded('v0', [], 'preparing')
  const sent: { anchorsVersion?: string; anchors: unknown[] }[] = []
  open(() => now, body => {
    sent.push(body as (typeof sent)[number])
    return body.anchorsVersion === 'v1' ? [202, { ...now, status: 'running' }] : [409, { error: 'stale' }]
  }, () => now)
  const input = document.querySelector('input[type="file"]') as HTMLInputElement
  fireEvent.change(input, { target: { files: [new File(['x'], 'clip.mp4', { type: 'video/mp4' })] } })
  now = uploaded('v0', [], 'ready')
  const run = await screen.findByRole('button', { name: 'Run tracking' })
  await vi.waitFor(() => expect(run).toBeEnabled(), { timeout: 2000 })
  await click('Lock person')
  await click('Mark frame 1')
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 320, 200))
  fireEvent.click(document.querySelector('video')!.parentElement!.querySelector('button')!, { detail: 1, clientX: 80, clientY: 95 })
  await click('Save mark')
  now = job('v1', [at(40, 30, { confirmed: 'agent' })])     // tracked by an agent
  await click('Run tracking')
  await screen.findByText(/marks changed somewhere else/)
  expect(sent[0]?.anchorsVersion).toBe('v0')
  await click('Run tracking')
  // the refused run changed nothing; the next one carries both points
  expect(sent[1]?.anchorsVersion).toBe('v1')
  expect(sent[1]?.anchors).toHaveLength(2)
  expect(sent[1]?.anchors).toContainEqual(at(40, 30, { confirmed: 'agent' }))
})

it('says that another mode removes the placed anchors, sends the version and offers them back', async () => {
  let now = job('v1', [at(20, 20, { confirmed: 'agent' })])
  const sent: unknown[] = []
  open(() => now, body => {
    sent.push(body)
    now = { ...job('v2', []), method: 'MediaPipe Full', removedAnchors: [at(20, 20, { confirmed: 'agent' })] } as Job
    return [202, now]
  })
  await click('Human')
  await screen.findByText(/deletes the person marks you placed \(1\)/)
  await click('Run tracking')
  expect(sent[0]).toMatchObject({ mode: 'human', anchorsVersion: 'v1' })
  await click('Lock person')
  await click('Restore deleted marks (1)')
  await click('Run tracking')
  expect(sent[1]).toEqual({ mode: 'subject', by: 'user', anchorsVersion: 'v2', anchors: [at(20, 20, { confirmed: 'agent' })] })
})

it('offers back a removed mark while other marks are listed', async () => {
  let now = { ...job('v1', [at(40, 30)]), removedAnchors: [at(20, 20), at(40, 7)] } as Job
  const sent: unknown[] = []
  open(() => now, body => { sent.push(body); now = job('v2', []); return [202, now] })
  await click('Restore deleted marks (1)')
  await click('Run tracking')
  expect(sent[0]).toEqual({ mode: 'subject', by: 'user', anchorsVersion: 'v1', anchors: [at(20, 20), at(40, 30)] })
})
