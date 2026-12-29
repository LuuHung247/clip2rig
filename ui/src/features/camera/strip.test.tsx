import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'
import { ShotStrip } from './strip'
import type { CameraDoc } from './types'

afterEach(cleanup)

it('marks on the strip the shot that was solved on a full card', () => {
  const shot = (index: number) => ({ index, start: index * 10, end: index * 10 + 10, kind: 'static', confidence: 'high', warnings: [], description: null, points: [], frames: [] })
  const doc = { version: 1, width: 320, height: 200, fps: 10, frameCount: 20, shots: [shot(0), shot(1)] } as unknown as CameraDoc
  render(<ShotStrip doc={doc} frame={0} seek={() => {}} resolve={[1]} />)
  expect(screen.getByRole('button', { name: /^Shot 2.*solved while the GPU was full/ })).toHaveAttribute('data-resolve')
  expect(screen.getByRole('button', { name: /^Shot 1/ })).not.toHaveAttribute('data-resolve')
  expect(screen.getByText(/Solve the camera again/)).toBeInTheDocument()
})
