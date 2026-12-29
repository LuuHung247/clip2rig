import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { formatDuration } from './data'
import type { Stage } from './data'
import { PipelineView } from './pipeline'

const stage = (key: string, label: string, extra: Partial<Stage>): Stage => ({
  key, label, status: 'pending', progress: 0, detail: null, startedAt: null, endedAt: null, ...extra,
})

describe('PipelineView', () => {
  it('shows each step with its state, timing and the running progress', () => {
    const stages = [
      stage('prepare', 'Normalise video', { status: 'done', progress: 1, startedAt: 100, endedAt: 140, detail: '2560×1440' }),
      stage('cuts', 'Find cuts', { status: 'done', progress: 1, startedAt: 140, endedAt: 165 }),
      stage('follow', 'Follow person', { status: 'running', progress: .4, startedAt: 165, detail: 'Mark 3/26' }),
      stage('pose', 'Read joints', {}),
    ]
    render(<PipelineView stages={stages} now={185} />)
    expect(screen.getByRole('status')).toHaveTextContent('Now: follow person')
    expect(screen.getByText('Total 1 min 25 s')).toBeVisible()
    const steps = screen.getAllByRole('listitem')
    expect(within(steps[0]!).getByText('40 s')).toHaveClass('is-slowest')
    expect(within(steps[2]!).getByText('Running 40%')).toBeVisible()
    expect(within(steps[2]!).getByRole('progressbar', { name: 'Follow person' })).toHaveAttribute('aria-valuenow', '40')
    expect(within(steps[2]!).getByText('20 s')).toBeVisible()
    expect(within(steps[3]!).getByText('Waiting')).toBeVisible()
  })

  it('names the step that failed', () => {
    render(<PipelineView now={10} stages={[
      stage('follow', 'Follow person', { status: 'error', startedAt: 1, endedAt: 3, detail: 'No person found' }),
      stage('pose', 'Read joints', { status: 'skipped' }),
    ]} />)
    expect(screen.getByRole('status')).toHaveTextContent('Stopped at: follow person')
    expect(screen.getByText('No person found')).toBeVisible()
    expect(screen.getByText('Skipped')).toBeVisible()
  })

  it('formats durations', () => {
    expect(formatDuration(42.4)).toBe('42 s')
    expect(formatDuration(185)).toBe('3 min 05 s')
  })
})
