/** One frame of the video and a click on a person, with the anchor tools of the studio. */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { CSSProperties } from 'react'
import { frameAt, seekFrame, usePresentedFrames } from '@/lib/frame-time'
import { Film } from './stage'
import type { Job, Point } from './data'

/** Those already chosen, where each was clicked: pale on the other frames, where they have moved on. */
function Chosen({ people, frame, width, height }: { people: Mark[]; frame: number; width: number; height: number }) {
  const size = width / 60
  return <svg className="chosen" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
    {people.map((person, k) => <g key={k} opacity={person.frame === frame ? 1 : .45} transform={`translate(${person.point[0]} ${person.point[1]})`}>
      <circle r={size} />
      <text y={-size * 1.6} fontSize={size * 2.2}>{person.name}</text>
    </g>)}
  </svg>
}

type Mark = { name: string; frame: number; point: Point }

export function PlacePerson({ job, range, verb, onPick, chosen = [] }: {
  job: Job; range?: [number, number]; verb: string; onPick: (frame: number, point: Point) => void; chosen?: Mark[]
}) {
  const video = useRef<HTMLVideoElement>(null)
  const [time, setTime] = useState(range ? (range[0] + .5) / job.media!.fps : 0)
  const [marking, setMarking] = useState<number | null>(null)
  const button = useRef<HTMLButtonElement>(null)
  const { fps, frameCount } = job.media!
  const [first, last] = range ?? [0, frameCount - 1]
  const frame = frameAt(time, fps, frameCount)
  const seek = useCallback((target: number) => {
    if (video.current) setTime(seekFrame(video.current, target, fps))
  }, [fps])
  usePresentedFrames(video, job.videoUrl, setTime)

  useEffect(() => {
    if (marking === null) return
    const layer = video.current?.parentElement?.querySelector<HTMLElement>('.mark-layer')
    layer?.focus({ preventScroll: true })
    layer?.scrollIntoView?.({ block: 'nearest' })
  }, [marking])

  const stop = () => { setMarking(null); button.current?.focus() }
  return <div className="place" onKeyDown={event => { if (event.key === 'Escape') stop() }}>
    <div className="viewer film">
      <Film url={job.videoUrl} media={job.media} player={video} subject muted
        overlay={chosen.length > 0 && <Chosen people={chosen} frame={frame} width={job.media!.width} height={job.media!.height} />}
        draft={marking === null ? null : { frame: marking, points: [] }}
        onPoint={point => { if (point && marking !== null) { setMarking(null); onPick(marking, point) } }}
        onTime={value => { setTime(value); if (range && frameAt(value, fps, frameCount) < first) seek(first) }}
        onPlaying={() => undefined} />
    </div>
    <div className="seek">
      <input type="range" aria-label="Frame" min={first} max={last} value={frame} disabled={marking !== null}
        aria-valuetext={`Frame ${frame + 1}`} style={{ '--playhead': `${(frame - first) / Math.max(1, last - first) * 100}%` } as CSSProperties}
        onChange={event => seek(event.currentTarget.valueAsNumber)} />
    </div>
    <div className="inline-actions">
      <span className="clock">Frame {frame + 1} / {frameCount}</span>
      {marking === null
        ? <button ref={button} type="button" className="button primary" onClick={() => { video.current?.pause(); seek(frame); setMarking(frame) }}>{verb} at frame {frame + 1}</button>
        : <>
          <span role="status">Click the person's body. Keyboard: arrows, then Enter.</span>
          <button type="button" className="button quiet" onClick={stop}>Cancel</button>
        </>}
    </div>
  </div>
}
