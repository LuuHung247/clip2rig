import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fileName } from '@/lib/download'
import { ExportMenu } from './export-menu'
import { useExport } from './use-export'

const formats = [
  { key: 'json', label: 'Common format (motion.json)', extension: '.json', description: 'All the data.', carries: ['characters', 'camera'] },
  { key: 'blender', label: 'Blender (script .py)', extension: '.py', description: 'Script.', carries: ['characters', 'camera'] },
  { key: 'moho', label: 'Moho (.moho)', extension: '.moho', description: 'Bone Layer.', carries: ['characters', 'camera'] },
  { key: 'bvh', label: 'BVH (.bvh)', extension: '.bvh', description: 'Bone motion only.', carries: ['characters'], loses: 'No camera.' },
]
const scene = { key: 'all', label: 'Whole scene (2 people)', base: '/api/scenes/s', name: 'Scene' }
const solo = { key: 'P1', label: 'P1 Girl', base: '/api/videos/a', name: 'Girl' }
const person = { ...solo, base: scene.base, member: 'P1' }
const legacy = { url: '/api/videos/a/moho?smooth=2', filename: 'a-bones.moho', tools: <button type="button">Include vector art</button> }

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status })

function serve(camera: { hasCamera: boolean; stillShots?: unknown[] }, download?: () => Promise<Response>) {
  const fetch = vi.fn((url: string) => url.endsWith('/motion/formats')
    ? Promise.resolve(json({ formats, stillShots: [], ...camera }))
    : download ? download() : Promise.resolve(new Response('data', {
      headers: { 'Content-Disposition': "attachment; filename*=UTF-8''Zo%C3%AB-motion.moho" },
    })))
  vi.stubGlobal('fetch', fetch)
  return fetch
}

function Harness({ withLegacy = false, single = false }: { withLegacy?: boolean; single?: boolean }) {
  const scopes = single ? [solo] : [scene, person]
  const choice = useExport(scopes[0]!.base)
  return <ExportMenu choice={choice} scopes={scopes} options={{ smooth: 3, bones: 'measured' }} ready
    legacy={withLegacy ? legacy : undefined} />
}

const button = () => screen.getByRole('button', { name: 'Download' })
/** Opens the chooser and returns the line of a format. */
async function line(name: RegExp) {
  if (button().getAttribute('aria-expanded') === 'false') await userEvent.click(button())
  return screen.findByRole('link', { name })
}
const lines = () => screen.getAllByRole('link').map(item => item.textContent)

beforeEach(() => localStorage.clear())
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks() })

describe('ExportMenu', () => {
  it('lists the formats only when opened, Blender first, each with its use and what it cannot hold', async () => {
    serve({ hasCamera: true })
    render(<Harness />)
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
    await line(/^Moho/)
    expect(lines()).toEqual([
      'Blender (script .py)MainBlender, run it in the Scripting tab', 'BVH (.bvh)Maya, MotionBuilder: bone motion only',
      'Moho (.moho)Moho animation software',
      'Common format (motion.json)To write your own importer for another tool'])
    expect(screen.getByText('No camera.')).toBeInTheDocument()
    expect(await line(/^BVH/)).toHaveAttribute('href', '/api/scenes/s/motion/export?format=bvh&smooth=3&fixed=0')
  })

  it('marks the last format of this browser, with Blender still first', async () => {
    serve({ hasCamera: false })
    URL.createObjectURL = vi.fn(() => 'blob:x')
    URL.revokeObjectURL = vi.fn()
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)
    const user = userEvent.setup()
    const first = render(<Harness />)
    await user.click(await line(/^Common format/))
    expect(await line(/^Common format/)).toHaveTextContent('Last used')
    expect(lines()[0]).toMatch(/^Blender/)
    first.unmount()
    render(<Harness />)
    expect(await line(/^Common format/)).toHaveTextContent('Last used')
    expect(lines()[0]).toMatch(/^Blender/)
    expect(screen.getByRole('dialog', { name: 'Download Scene' })).toBeInTheDocument()
  })

  it('works with the keyboard and closes on Escape, on a click elsewhere and when the focus leaves', async () => {
    serve({ hasCamera: false })
    const user = userEvent.setup()
    render(<><Harness /><button type="button">Other</button></>)
    button().focus()
    await user.keyboard('{Enter}')
    await screen.findByRole('link', { name: /^Moho/ })
    await user.keyboard('{ArrowDown}')
    expect(await line(/^Blender/)).toHaveFocus()
    await user.keyboard('{ArrowDown}')
    expect(await line(/^BVH/)).toHaveFocus()
    await user.keyboard('{Escape}')
    expect(button()).toHaveFocus()
    expect(button()).toHaveAttribute('aria-expanded', 'false')
    await line(/^Moho/)
    await user.click(document.body)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await line(/^Moho/)
    screen.getByRole('button', { name: 'Other' }).focus()
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  })

  it('offers the preview film: a link when it is there, else a button that draws it', async () => {
    let job = { state: 'idle', progress: 0, error: null }
    let ready = false
    const reply = serve({ hasCamera: false })
    const fetch = vi.fn((url: string, init?: RequestInit) => {
      if (!url.endsWith('/motion/film')) return reply(url)
      if (init?.method === 'POST') job = { ...job, state: 'running', progress: .4 }
      return Promise.resolve(json({ ready, motionSha256: 'abc', job }))
    })
    vi.stubGlobal('fetch', fetch)
    const user = userEvent.setup()
    render(<Harness />)
    await line(/^Moho/)
    await user.click(await screen.findByRole('button', { name: /^Render preview film/ }))
    expect(await screen.findByText('Rendering preview film 40 %')).toBeVisible()
    job = { ...job, state: 'idle' }
    ready = true
    expect(await screen.findByRole('link', { name: /^Preview film/ }, { timeout: 3000 })).toHaveAttribute('href', '/api/scenes/s/motion/film/video?v=abc')
  })

  it('follows a film that waits for an idle machine until it is ready, and stops when the menu closes', async () => {
    let job = { state: 'running', progress: 0, error: null, waiting: true }
    let ready = false
    let reads = 0
    const reply = serve({ hasCamera: false })
    vi.stubGlobal('fetch', vi.fn((url: string) => {
      if (!url.endsWith('/motion/film')) return reply(url)
      reads++
      return Promise.resolve(json({ ready, motionSha256: 'abc', job }))
    }))
    const user = userEvent.setup()
    render(<Harness />)
    await line(/^Moho/)
    // It can still be asked for now, which takes the waiting one over.
    expect(await screen.findByRole('button', { name: /^Render preview film/ })).toBeEnabled()
    job = { ...job, waiting: false, progress: .6 }
    expect(await screen.findByText('Rendering preview film 60 %', undefined, { timeout: 2500 })).toBeVisible()
    job = { ...job, state: 'idle' }
    ready = true
    expect(await screen.findByRole('link', { name: /^Preview film/ }, { timeout: 2500 })).toBeVisible()
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    const then = reads
    await new Promise(done => setTimeout(done, 5500))
    expect(reads).toBe(then)
  }, 20_000)

  it('offers the camera only when one is solved and the format carries it', async () => {
    serve({ hasCamera: true, stillShots: [{ shot: 1, kind: 'failed', start: 10, end: 20 }] })
    const user = userEvent.setup()
    render(<Harness />)
    const camera = await screen.findByRole('switch', { name: 'Include camera' })
    expect(camera).toBeChecked()
    expect(screen.getByText(/No camera solved for shot 2/)).toBeVisible()
    expect(await line(/^Moho/)).toHaveAttribute('href', expect.stringContaining('&camera=1'))
    await user.click(camera)
    expect(await line(/^Moho/)).toHaveAttribute('href', expect.stringContaining('&camera=0'))
    expect(screen.queryByText(/No camera solved/)).not.toBeInTheDocument()
    expect((await line(/^BVH/)).getAttribute('href')).not.toContain('camera=')
  })

  it('says the file has no camera when none is solved', async () => {
    serve({ hasCamera: false })
    render(<Harness />)
    expect(await screen.findByText('The camera is not solved yet, so the file has no camera.')).toBeVisible()
    expect(screen.queryByRole('switch')).not.toBeInTheDocument()
  })

  it('exports one person of a scene on their own', async () => {
    serve({ hasCamera: false })
    const user = userEvent.setup()
    render(<Harness />)
    await user.selectOptions(screen.getByRole('combobox', { name: 'Export for' }), 'P1')
    expect(await line(/^Moho/)).toHaveAttribute('href', '/api/scenes/s/motion/export?format=moho&member=P1&smooth=3&fixed=0')
  })

  it('keeps the old .moho link and its options only where they apply', async () => {
    serve({ hasCamera: true })
    const user = userEvent.setup()
    render(<Harness withLegacy single />)
    const camera = await screen.findByRole('switch', { name: 'Include camera' })
    expect(screen.queryByRole('button', { name: 'Include vector art' })).not.toBeInTheDocument()
    await user.click(camera)
    expect(screen.getByRole('button', { name: 'Include vector art' })).toBeVisible()
    expect(await line(/^Moho/)).toHaveAttribute('href', legacy.url)
  })

  it('shows that a long export is working, then saves the file under the server name', async () => {
    let finish: (response: Response) => void = () => undefined
    const fetch = serve({ hasCamera: false }, () => new Promise<Response>(resolve => { finish = resolve }))
    URL.createObjectURL = vi.fn(() => 'blob:x')
    URL.revokeObjectURL = vi.fn()
    let saved = ''
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      if (this.href === 'blob:x') saved = this.download
    })
    const user = userEvent.setup()
    render(<Harness />)
    const moho = await line(/^Moho/)
    moho.focus()
    await user.keyboard('{Enter}')
    expect(await screen.findByRole('link', { name: /^Exporting/ })).toHaveAttribute('aria-disabled', 'true')
    expect(fetch.mock.calls.filter(([url]) => url.includes('/motion/export'))).toHaveLength(1)
    finish(new Response('data', { headers: { 'Content-Disposition': "attachment; filename*=UTF-8''Zo%C3%AB-motion.moho" } }))
    await waitFor(() => expect(saved).toBe('Zoë-motion.moho'))
    expect(moho).toHaveTextContent(/^Moho/)
  })

  it('shows an API error next to the button instead of saving it', async () => {
    serve({ hasCamera: false }, () => Promise.resolve(json({ error: 'This video has no solved camera yet.' }, 409)))
    const click = vi.fn()
    URL.createObjectURL = click
    const user = userEvent.setup()
    render(<Harness />)
    await user.click(await line(/^Moho/))
    expect(await screen.findByRole('alert')).toHaveTextContent('This video has no solved camera yet.')
    expect(click).not.toHaveBeenCalled()
  })

  it('opens again to show an error that came after it was closed', async () => {
    let finish!: (response: Response) => void
    serve({ hasCamera: false }, () => new Promise<Response>(resolve => { finish = resolve }))
    render(<Harness />)
    await userEvent.click(await line(/^BVH/))
    await userEvent.keyboard('{Escape}')
    expect(button()).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    finish(json({ error: 'No rig yet.' }, 409))
    expect(await screen.findByRole('alert')).toHaveTextContent('No rig yet.')
    expect(button()).toHaveAttribute('aria-expanded', 'true')
  })

  it('says so when the format list cannot be read, and keeps the old .moho link', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve(json({ error: 'Not found.' }, 404))))
    render(<Harness withLegacy single />)
    expect(await line(/^Moho/)).toHaveAttribute('href', legacy.url)
    expect(screen.getByRole('alert')).toHaveTextContent('Not found.')
    expect(screen.getByRole('button', { name: 'Reload formats' })).toBeVisible()
  })

  it('reads file names from the header', () => {
    expect(fileName('attachment; filename="a b.moho"', 'x')).toBe('a b.moho')
    expect(fileName('attachment; filename=a.zip', 'x')).toBe('a.zip')
    expect(fileName(null, 'x')).toBe('x')
  })
})
