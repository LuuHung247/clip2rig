import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { Studio } from './studio'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const auto = { frame: 20, points: [[60, 90]], box: [20, 20, 100, 160], auto: true, match: .2 }
const job = {
  id: 'a', name: 'clip', status: 'complete', progress: 1, method: 'RTMPose-m + SAM 2.1',
  videoUrl: '/v', rigUrl: '/r', mohoUrl: '/m', subjectAnchors: [auto],
  media: { audio: false, width: 320, height: 200, fps: 10, frameCount: 60, duration: 6 },
}

function open(anchors: object[] = [auto], anchorsVersion?: string) {
  const shown = { ...job, subjectAnchors: anchors, anchorsVersion }
  const sent: unknown[] = []
  const reply = (body: unknown) => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(body) })
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    if (url.endsWith('/track')) sent.push(JSON.parse(init?.body as string))
    return reply({ ...shown, frames: [], bones: [], fps: 10, width: 320, height: 200 })
  }))
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  render(<Studio opened="a" />)
  return sent
}

it.each(['agent', 'user'])('saves a moved %s-confirmed anchor as the user\'s own point', async by => {
  const old = { frame: 20, points: [[60, 90]], box: [20, 20, 100, 160], confirmed: by }
  const sent = open([old])
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 320, 200))
  await click('21')
  await click('Undo')
  fireEvent.click(document.querySelector('video')!.parentElement!.querySelector('button')!, { detail: 1, clientX: 80, clientY: 95 })
  await click('Save mark')
  await click('Run tracking')
  expect(sent).toEqual([{ mode: 'subject', by: 'user', anchors: [{ frame: 20, points: [[80, 95]] }] }])
})

it('takes over an agent\'s confirmation when a person saves the chip unchanged', async () => {
  const old = { frame: 20, points: [[60, 90]], confirmed: 'agent' }
  const sent = open([old])
  await click('21')
  await click('Save mark')
  await click('Run tracking')
  expect(sent).toEqual([{ mode: 'subject', by: 'user', anchors: [{ ...old, confirmed: 'user' }] }])
})

const click = async (name: string | RegExp) => fireEvent.click(await screen.findByRole('button', { name }))

it('sends an automatic anchor as confirmed once its chip is saved', async () => {
  const sent = open()
  await click('Auto 21')
  await click('Save mark')
  await click('Run tracking')
  expect(sent).toEqual([{ mode: 'subject', by: 'user', anchors: [
    { frame: 20, points: [[60, 90]], box: [20, 20, 100, 160], confirmed: 'user' },
  ] }])
  expect(screen.queryByRole('button', { name: 'Auto 21' })).not.toBeInTheDocument()
})

it('confirms nothing when the chip is only looked at', async () => {
  const sent = open()
  await click('Auto 21')
  await click('Cancel')
  await click('Run tracking')
  expect(sent).toEqual([{ mode: 'subject', by: 'user', anchors: [auto] }])
})

it('sends back which reading of the anchors its list is', async () => {
  const sent = open([auto], 'v1')
  await click('Run tracking')
  expect(sent).toEqual([{ mode: 'subject', by: 'user', anchors: [auto], anchorsVersion: 'v1' }])
})
