/** How the camera moves over the current shot, one small curve per motion. */
import { useMemo } from 'react'
import { graphSeries } from './shots'
import type { Series } from './shots'
import type { Shot } from './types'

const WIDTH = 100
const HEIGHT = 32

/** The curve centred in the box, spanning at least the series' floor. */
function curve({ values, floor }: Series) {
  const low = values.reduce((a, b) => Math.min(a, b), Infinity)
  const high = values.reduce((a, b) => Math.max(a, b), -Infinity)
  const span = Math.max(high - low, floor)
  const bottom = (low + high - span) / 2
  const last = Math.max(1, values.length - 1)
  return values.map((value, i) =>
    `${(i / last * WIDTH).toFixed(2)},${(HEIGHT - 2 - (value - bottom) / span * (HEIGHT - 4)).toFixed(2)}`).join(' ')
}

export function Graphs({ shot, frame }: { shot: Shot; frame: number }) {
  const series = useMemo(() => graphSeries(shot).map(item => ({ ...item, points: curve(item) })), [shot])
  const index = Math.max(0, Math.min(shot.frames.length - 1, frame - shot.start))
  const x = index / Math.max(1, shot.frames.length - 1) * WIDTH
  return <dl className="camera-graphs">
    {series.map(item => {
      const value = item.values[index]!.toFixed(item.unit === '×' ? 2 : 1)
      return <div key={item.label}>
        <dt>{item.label}</dt>
        <dd>{value === '-0.0' ? '0.0' : value}{item.unit}</dd>
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" aria-hidden="true">
          <polyline points={item.points} />
          <line x1={x} x2={x} y1={0} y2={HEIGHT} />
        </svg>
      </div>
    })}
  </dl>
}
