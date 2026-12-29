import type { CSSProperties } from 'react'
import { formatDuration } from './data'
import type { Stage } from './data'

const statusText: Record<Stage['status'], string> = {
  pending: 'Waiting',
  running: 'Running',
  done: 'Done',
  error: 'Failed',
  skipped: 'Skipped',
}

function elapsed(stage: Stage, now: number): number | null {
  if (!stage.startedAt) return null
  return (stage.endedAt ?? now) - stage.startedAt
}

/** Step-by-step view of what the backend is doing for this job and how long each step took. */
export function PipelineView({ stages, now }: { stages: Stage[]; now: number }) {
  const durations = stages.map(stage => elapsed(stage, now))
  const finished = stages.flatMap((stage, index) => {
    const value = durations[index]
    return stage.status === 'done' && typeof value === 'number' ? [value] : []
  })
  const slowest = finished.length > 1 ? Math.max(...finished) : null
  const started = stages.map(stage => stage.startedAt).filter((value): value is number => !!value)
  const ended = stages.map(stage => stage.endedAt ?? (stage.status === 'running' ? now : null)).filter((value): value is number => !!value)
  const total = started.length && ended.length ? Math.max(...ended) - Math.min(...started) : null
  const running = stages.find(stage => stage.status === 'running')
  const failed = stages.find(stage => stage.status === 'error')
  const summary = failed ? `Stopped at: ${failed.label.toLowerCase()}`
    : running ? `Now: ${running.label.toLowerCase()}`
      : stages.every(stage => stage.status === 'done') ? 'Finished' : 'Not started'

  return <section className="pipeline" aria-label="Pipeline progress">
    <div className="pipeline-header">
      <div>
        <h2>Pipeline progress</h2>
        <p role="status">{summary}</p>
      </div>
      {total !== null && <span className="pipeline-total">Total {formatDuration(total)}</span>}
    </div>
    <ol className="pipeline-steps">
      {stages.map((stage, index) => {
        const duration = durations[index]
        const percent = Math.round(stage.progress * 100)
        const isSlowest = slowest !== null && duration === slowest && stage.status === 'done'
        return <li key={stage.key} className="pipeline-step" data-status={stage.status}>
          <span className="step-index" aria-hidden="true">{index + 1}</span>
          <div className="step-body">
            <div className="step-title">
              <strong>{stage.label}</strong>
              <span className="step-state">
                {statusText[stage.status]}{stage.status === 'running' && stage.progress > 0 ? ` ${percent}%` : ''}
              </span>
            </div>
            {stage.status === 'running' && (
              <div className="step-track" role="progressbar" aria-label={stage.label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
                <div className={`step-fill${stage.progress === 0 ? ' is-indeterminate' : ''}`} style={{ '--step': `${percent}%` } as CSSProperties} />
              </div>
            )}
            {stage.detail && <span className="step-detail">{stage.detail}</span>}
          </div>
          <span className={`step-time${isSlowest ? ' is-slowest' : ''}`} title={isSlowest ? 'Longest step' : undefined}>
            {typeof duration === 'number' ? formatDuration(duration) : ''}
          </span>
        </li>
      })}
    </ol>
  </section>
}
