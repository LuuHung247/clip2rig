import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { App } from './app'
import { AppProvider } from './provider'

afterEach(() => {
  window.history.replaceState({}, '', '/')
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('clip2rig composition', () => {
  const list = { products: [], broken: [], removed: 0 }

  it('starts on the list of products, with the way to add one and no empty viewer', async () => {
    vi.stubGlobal('matchMedia', vi.fn(() => ({ matches: true })))
    const fetch = vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify(list))))
    vi.stubGlobal('fetch', fetch)
    render(<AppProvider><App /></AppProvider>)
    expect(screen.getByRole('heading', { name: 'Films', level: 1 })).toBeVisible()
    expect(screen.getByRole('button', { name: 'Add video' })).toBeVisible()
    expect(await screen.findByText(/No films yet/)).toBeVisible()
    expect(screen.queryByRole('heading', { name: 'Original video' })).not.toBeInTheDocument()
    expect(fetch.mock.calls.map(([url]) => url as string)).toEqual(['/api/outputs?view=list'])
  })

  it('opens the video of the address, shows both viewers and lets users pick a tracking mode', async () => {
    vi.stubGlobal('matchMedia', vi.fn(() => ({ matches: true })))
    window.history.pushState({}, '', '/?video=clip')
    const clip = { id: 'clip', name: 'Jumping cat', status: 'ready', progress: 1, videoUrl: '/v', rigUrl: '/r', mohoUrl: '/m',
      media: { width: 720, height: 1280, fps: 25, frameCount: 240, duration: 9.6, audio: true } }
    vi.stubGlobal('fetch', vi.fn((url: string) => url === '/api/videos/clip'
      ? Promise.resolve(new Response(JSON.stringify(clip))) : Promise.reject(new Error('unexpected'))))
    const user = userEvent.setup()
    render(<AppProvider><App /></AppProvider>)
    expect(await screen.findByRole('heading', { name: 'Jumping cat', level: 1 })).toBeVisible()
    expect(screen.getByRole('heading', { name: 'Original video' })).toBeVisible()
    expect(screen.getByRole('heading', { name: '2D skeleton' })).toBeVisible()
    expect(screen.getByText('Frame 1 / 240')).toBeVisible()
    await user.click(screen.getByRole('button', { name: /^Human$/ }))
    expect(screen.getByRole('button', { name: /^Human$/ })).toHaveAttribute('aria-pressed', 'true')
    await user.click(screen.getByRole('button', { name: 'Fixed' }))
    expect(screen.getByRole('button', { name: 'Fixed' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('gives an uploaded video its own address', async () => {
    vi.stubGlobal('matchMedia', vi.fn(() => ({ matches: true })))
    const clip = { id: 'new', name: 'b.mp4', status: 'ready', progress: 1, videoUrl: '/v', rigUrl: '/r', mohoUrl: '/m' }
    vi.stubGlobal('fetch', vi.fn((url: string) => Promise.resolve(new Response(JSON.stringify(url === '/api/videos' ? clip : list)))))
    const user = userEvent.setup()
    render(<AppProvider><App /></AppProvider>)
    await user.upload(screen.getByLabelText('Choose a video from this computer'), new File(['x'], 'b.mp4', { type: 'video/mp4' }))
    expect(await screen.findByRole('heading', { name: 'b.mp4', level: 1 })).toBeVisible()
    expect(window.location.search).toBe('?video=new')
    expect(document.title).toBe('b.mp4 · clip2rig')
  })

  it('filters the skeleton on the video and exports the same filter', async () => {
    vi.stubGlobal('matchMedia', vi.fn(() => ({ matches: true })))
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
    const clip = {
      id: 'clip', name: 'Clip', status: 'complete', progress: 1, method: 'LocoTrack-B',
      media: { width: 720, height: 1280, fps: 25, frameCount: 240, duration: 9.6, audio: true },
      videoUrl: '/api/videos/clip/video', rigUrl: '/api/videos/clip/rig', mohoUrl: '/api/videos/clip/moho',
    }
    const rigPayload = {
      fps: 25, width: 720, height: 1280, bones: [['pelvis', 'neck']],
      frames: [{ joints: { pelvis: { x: 300, y: 700, status: 'tracked' }, neck: { x: 300, y: 600, status: 'inferred' } } }],
    }
    const formats = { formats: [{ key: 'moho', label: 'Moho (.moho)', extension: '.moho', description: 'd', carries: ['characters', 'camera'] }],
      hasCamera: false, stillShots: [] }
    window.history.pushState({}, '', '/?video=clip')
    const fetch = vi.fn().mockImplementation((input: string) => {
      if (input === '/api/videos/clip') return Promise.resolve(new Response(JSON.stringify(clip)))
      if (input.endsWith('/motion/formats')) return Promise.resolve(new Response(JSON.stringify(formats)))
      if (input.startsWith('/api/videos/clip/rig?')) return Promise.resolve(new Response(JSON.stringify(rigPayload), { status: 200 }))
      return Promise.reject(new Error('unexpected'))
    })
    vi.stubGlobal('fetch', fetch)
    const user = userEvent.setup()
    render(<AppProvider><App /></AppProvider>)
    expect(await screen.findByLabelText('Skeleton over the original video')).toBeInTheDocument()
    const strong = screen.getByRole('button', { name: 'Strong' })
    await user.click(strong)
    expect(strong).toHaveAttribute('aria-pressed', 'true')
    expect(fetch).toHaveBeenCalledWith('/api/videos/clip/rig?smooth=3&bones=foreshortened', expect.anything())
    const moho = async () => {
      const button = screen.getByRole('button', { name: 'Download' })
      if (button.getAttribute('aria-expanded') === 'false') await user.click(button)
      return screen.findByRole('link', { name: /^Moho/ })
    }
    await user.click(screen.getByRole('button', { name: 'Fixed' }))
    expect(await moho()).toHaveAttribute('href', '/api/videos/clip/moho?smooth=3&fixed=1')
    await user.click(screen.getByRole('button', { name: 'Include vector art' }))
    expect(await moho()).toHaveAttribute('href', '/api/videos/clip/moho?smooth=3&fixed=1&vector=0')
    await user.click(screen.getByRole('button', { name: 'Camera follows video' }))
    expect(await moho()).toHaveAttribute('href', '/api/videos/clip/moho?smooth=3&fixed=1&framing=stage&vector=0')
    await user.click(screen.getByRole('button', { name: 'Skeleton on video' }))
    expect(screen.queryByLabelText('Skeleton over the original video')).not.toBeInTheDocument()
    const video = screen.getByLabelText('Original video')
    expect(video).not.toHaveClass('video-filter-dim')
    await user.click(screen.getByRole('button', { name: 'Video filter' }))
    expect(video).toHaveClass('video-filter-dim')
    await user.click(screen.getByRole('button', { name: 'Black and white' }))
    expect(video).toHaveClass('video-filter-mono')
    await user.click(screen.getByRole('button', { name: 'Video filter' }))
    expect(video).not.toHaveClass('video-filter-mono')
  })

  it('exports a whole scene or one of its people', async () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
    vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
    localStorage.clear()
    window.history.pushState({}, '', '/?scene=s1')
    const member = (id: string, job: string, label: string) => ({ id, job, label, rigUrl: `/api/videos/${job}/rig`, mohoUrl: '' })
    const bodies: Record<string, unknown> = {
      '/api/scenes/s1': { id: 's1', name: 'Martial arts practice', videoUrl: '/v', members: [member('P1', 'a', 'Girl'), member('P2', 'b', 'Man in black')] },
      '/api/scenes/s1/motion/formats': {
        formats: [{ key: 'moho', label: 'Moho (.moho)', extension: '.moho', description: 'd', carries: ['characters', 'camera'] }],
        hasCamera: false, stillShots: [],
      },
      '/api/videos/a/rig': { fps: 25, width: 10, height: 10, bones: [], frames: [{ joints: {} }] },
    }
    bodies['/api/videos/b/rig'] = bodies['/api/videos/a/rig']
    vi.stubGlobal('fetch', vi.fn().mockImplementation((input: string) => bodies[input]
      ? Promise.resolve(new Response(JSON.stringify(bodies[input]))) : Promise.reject(new Error('unexpected'))))
    const user = userEvent.setup()
    render(<AppProvider><App /></AppProvider>)
    const moho = async () => {
      await user.click(screen.getByRole('button', { name: 'Download' }))
      return screen.findByRole('link', { name: /^Moho/ })
    }
    expect(await screen.findByRole('heading', { name: 'Martial arts practice' })).toBeVisible()
    expect(screen.getByRole('link', { name: 'P2 Man in black' })).toHaveAttribute('href', '/?video=b')
    expect(await moho()).toHaveAttribute('href', '/api/scenes/s1/motion/export?format=moho')
    await user.selectOptions(screen.getByRole('combobox', { name: 'Export for' }), 'P2')
    expect(await moho()).toHaveAttribute('href', '/api/scenes/s1/motion/export?format=moho&member=P2')
  })

  it('shows an accessible fallback when a child fails', () => {
    const report = vi.fn()
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    function BrokenFeature(): never { throw new Error('Simulated render failure') }
    render(<AppProvider onError={report}><BrokenFeature /></AppProvider>)
    expect(screen.getByRole('alert')).toHaveTextContent('Reload the page')
    expect(report).toHaveBeenCalledOnce()
  })
})
