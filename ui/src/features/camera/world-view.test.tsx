import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cameraFixture, formatsFixture, worldFixture } from './fixtures'
import { useCameraSlot } from './slot'
import type { CameraDoc } from './types'

const seek = vi.fn()

function Harness({ time = 0 }: { time?: number }) {
  const camera = useCameraSlot({ jobIds: ['a'], name: 'clip.mp4', time, seek })
  return <>{camera.timeline}{camera.section}</>
}

function api(camera: unknown) {
  const reply = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body)))
  vi.stubGlobal('fetch', vi.fn((url: string) => reply(url.endsWith('/formats') ? formatsFixture
    : { status: 'complete', progress: 1, detail: null, error: null, camera })))
}

const views = () => screen.queryByRole('group', { name: 'Space shown' })
const whole = () => screen.getByRole('button', { name: 'Whole world' })

beforeEach(() => { vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null) })
afterEach(() => { vi.unstubAllGlobals() })

describe('Camera in one world', () => {
  it('offers the world view for a shared world and keeps the choice over cuts', async () => {
    api(worldFixture)
    const user = userEvent.setup()
    const view = render(<Harness />)
    await screen.findByRole('group', { name: 'Space shown' })
    expect(screen.getByRole('button', { name: 'This shot' })).toHaveAttribute('aria-pressed', 'true')
    whole().focus()
    await user.keyboard('{Enter}')
    expect(whole()).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('Other shots in the same world')).toBeVisible()
    expect(screen.getByRole('group', { name: /^Camera in the shared world/ })).toBeVisible()
    view.rerender(<Harness time={2.5} />)
    expect(views()).not.toBeInTheDocument()
    view.rerender(<Harness time={3.5} />)
    expect(whole()).toHaveAttribute('aria-pressed', 'true')
  })

  it('says how each shot was placed and marks the strip', async () => {
    api(worldFixture)
    const view = render(<Harness />)
    expect(await screen.findByText('Reference shot of the world shared with shot 3.')).toBeVisible()
    const other = screen.getByRole('button', { name: /^Shot 3, .*same world as the current shot, first 5 frames are a transition/ })
    expect(other).toHaveAttribute('data-shared')
    expect(other).toHaveAttribute('data-mixed')
    expect(screen.getByRole('button', { name: /^Shot 2, / })).not.toHaveAttribute('data-shared')
    expect(screen.getByText(/Same world as the current shot \(2 shots\)/)).toBeVisible()
    view.rerender(<Harness time={3.5} />)
    expect(screen.getByText('Linked by the size of the person; the view direction is not certain.')).toBeVisible()
  })

  it('shows a file without these fields as before', async () => {
    api(cameraFixture)
    render(<Harness />)
    expect(await screen.findByText('Flat pan and zoom')).toBeVisible()
    expect(views()).not.toBeInTheDocument()
    expect(screen.queryByText(/world|transition|Linked by/)).not.toBeInTheDocument()
    for (const button of screen.getAllByRole('button', { name: /^Shot \d/ })) {
      expect(button).not.toHaveAttribute('data-shared')
      expect(button).not.toHaveAttribute('data-mixed')
      expect(button.getAttribute('aria-label')).not.toMatch(/world|transition/)
    }
  })

  it('refuses a world it cannot read', async () => {
    const [first, ...rest] = worldFixture.shots
    const broken: CameraDoc = { ...worldFixture, shots: [{ ...first!, world: { ...first!.world!, scale: 0 } }, ...rest] }
    api(broken)
    render(<Harness />)
    expect(await screen.findByRole('alert')).toHaveTextContent('invalid')
  })
})
