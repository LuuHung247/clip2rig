/** The head circle with a handle: somebody who sees the head says how large it
 *  is in this shot, and the other shots are corrected in the same proportion.
 *  Nothing is tracked again; the saved rig is only drawn and exported anew. */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { KeyboardEvent, PointerEvent } from 'react'
import { createPortal } from 'react-dom'
import { gsap } from 'gsap/gsap-core'
import { headCircle, request } from './data'
import type { Point, Rig } from './data'

/** As head_point.LIFT: the centre moves up the neck with the radius, and the preview with it. */
const LIFT = .25
/** Half the pointer target, in CSS pixels: 24 across with a mouse, 44 with a finger. */
const TARGET = { fine: 12, coarse: 22 }
const SIDES: Point[] = [[1, 0], [-1, 0], [0, 1], [0, -1]]

/** The head of this frame, when the person is there and it is measured, not filled in. */
function measured(frame: Rig['frames'][number] | undefined) {
  if (!frame || frame.heldByOther || frame.available === false || frame.subjectPresence === 'out_of_view') return null
  if (frame.headState !== undefined && frame.headState !== 'tracked') return null
  return headCircle(frame)
}

function nearest(rig: Rig, frame: number) {
  for (let step = 1; step < rig.frames.length; step++) {
    for (const at of [frame - step, frame + step]) if (measured(rig.frames[at])) return at
  }
  return null
}

type Props = {
  jobId: string; rig: Rig; frame: number
  /** Where the controls go, outside the picture. */
  slot?: HTMLElement | null
  onSaved: () => void; onClose: () => void; onSeek: (frame: number) => void
}

/** What the server says of the marks, shot numbers from 1. */
type View = {
  marks?: unknown[]; note?: string; automatic?: number; others?: number[]; lost?: number[]
  /** The radii the server takes on this frame. */
  range?: [number, number]
  own?: { id: string; everywhere?: boolean } | null
  following?: { ratio: number | null; shots: number[] }
}

function change(ratio: number) {
  const percent = Math.round(ratio * 100)
  return percent < 100 ? `scaled down to ${percent} %` : percent > 100 ? `scaled up to ${percent} %` : 'kept at the same size (100 %)'
}

const returned = (view: View) => view.lost?.length ? ` Back to automatic size: ${view.lost.length === 1 ? 'shot' : 'shots'} ${view.lost.join(', ')}.` : ''

/** The tool, from the moment it is opened: brought into view with the keyboard
 *  on its handle once, then redrawn for whatever frame the video stands on. */
export default function HeadSize({ playing = false, ...props }: Props & { playing?: boolean }) {
  const opened = useRef(false)
  // The keyboard was on the handle, or on the button that seeks to one, when it
  // went: the next handle takes it, unless the keyboard is somewhere else by then.
  const keep = useRef(false)
  const stay = useCallback((node: HTMLElement | SVGElement | null) => {
    if (!node) return
    if (node.classList.contains('head-handle')) {
      if (keep.current && (!document.activeElement || document.activeElement === document.body)) node.focus({ preventScroll: true })
      if (document.activeElement === node) keep.current = false
    }
    // Called while the old element is still in the page.
    return () => { if (document.activeElement === node) keep.current = true }
  }, [])
  useEffect(() => {
    if (opened.current || playing) return
    const target = document.querySelector<SVGElement>('.head-handle') ?? (props.slot ?? document).querySelector<HTMLElement>('.head-bar button')
    if (!target) return
    opened.current = true
    const behavior = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'
    ;(props.slot?.closest('.panel') ?? target).scrollIntoView?.({ block: 'nearest', behavior })
    target.focus({ preventScroll: true })
  })
  return playing ? null : <Tool key={props.frame} stay={stay} {...props} />
}

function Tool({ jobId, rig, frame, slot, onSaved, onClose, onSeek, stay }: Props & { stay: (node: HTMLElement | SVGElement | null) => void }) {
  const head = measured(rig.frames[frame])
  const [drawn, setDrawn] = useState<number | null>(null)
  // null: as the mark of this shot has it, off where there is none.
  const [ticked, setTicked] = useState<boolean | null>(null)
  const [view, setView] = useState<View>({})
  const [round, setRound] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [said, setSaid] = useState('')
  const [scale, setScale] = useState(1)
  const drag = useRef<{ radius: number; centre: Point; from: number } | null>(null)
  // The handle keeps its side while it is held.
  const [held, setHeld] = useState<Point | null>(null)
  const picture = useRef<SVGSVGElement>(null)
  const ring = useRef<SVGCircleElement>(null)
  const status = useRef<HTMLSpanElement>(null)
  const { width, height } = rig
  const url = `/api/videos/${jobId}/head-size`
  const radius = drawn ?? head?.radius ?? 0
  const everywhere = ticked ?? !!view.own?.everywhere
  const changed = drawn !== null || everywhere !== !!view.own?.everywhere
  const ratio = view.automatic ? radius / view.automatic : null
  // Until the server has said what it takes on this frame: anything in the picture.
  const [low, high] = view.range ?? [2, Math.round(height * .75)]
  const size = (value: number) => { setSaid(''); setDrawn(Math.round(Math.max(low, Math.min(high, value)) * 10) / 10) }
  let centre: Point = [0, 0]
  if (head) {
    const offset = rig.frames[frame]!.headOffset!
    const length = Math.hypot(...offset)
    const [ux, uy] = length > 1e-6 ? [offset[0] / length, offset[1] / length] : [0, -1]
    const lifted = LIFT * (radius - head.radius)
    centre = [head.x + lifted * ux, head.y + lifted * uy]
  }
  const coarse = window.matchMedia?.('(pointer: coarse)').matches
  const reach = (coarse ? TARGET.coarse : TARGET.fine) / scale
  const handleAt = ([x, y]: Point): Point => [centre[0] + x * (radius + reach), centre[1] + y * (radius + reach)]
  // Outside the ring, on a side where the picture has room for it.
  const side = held ?? SIDES.find(way => {
    const [x, y] = handleAt(way)
    return x >= reach && x <= width - reach && y >= reach && y <= height - reach
  }) ?? SIDES[0]!
  const [hx, hy] = handleAt(side)
  const handle: Point = [Math.max(reach, Math.min(width - reach, hx)), Math.max(reach, Math.min(height - reach, hy))]

  const ringShown = head !== null
  useEffect(() => {
    const element = picture.current
    if (!element) return
    const measure = () => {
      const box = element.getBoundingClientRect()
      const next = Math.min(box.width / width, box.height / height)
      if (next > 0) setScale(next)
    }
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [width, height, ringShown])

  useEffect(() => {
    const style = ring.current?.style
    if (!style || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
    const now = { opacity: 0 }
    const tween = gsap.to(now, { opacity: 1, duration: .35, ease: 'power2.out',
      onUpdate: () => { style.opacity = String(now.opacity) } })
    return () => { tween.kill(); style.opacity = '' }
  }, [])

  useEffect(() => {
    const abort = new AbortController()
    request(`${url}?frame=${frame}`, { signal: abort.signal, cache: 'no-store' }).then(value => {
      const found = value as View
      setView(found)
      if (found.note) setSaid(found.note)
    }, () => undefined)
    return () => abort.abort()
  }, [url, frame, round])

  async function send(payload: object, done: (view: View) => string) {
    setBusy(true)
    setError('')
    try {
      const found = await request(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...payload, by: 'user' }),
      }) as View
      setSaid(done(found))
      setDrawn(null)
      setTicked(null)
      setRound(value => value + 1)
      onSaved()
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const save = () => {
    if (!head || !changed || busy) return
    void send({ frame, radius: drawn ?? head.radius, centre, everywhere }, found => {
      const { ratio: by, shots } = found.following ?? { ratio: null, shots: [] }
      const others = everywhere && by && shots.length ? `Head size saved. ${shots.length === 1 ? 'Shot' : 'Shots'} ${shots.join(', ')} ${change(by)}.` : 'Head size saved for this shot.'
      return others + returned(found)
    })
  }

  // What was just saved must be read: the bar may have grown past the window.
  useEffect(() => { if (said) status.current?.scrollIntoView?.({ block: 'nearest' }) }, [said])

  const at = (event: PointerEvent<SVGElement>): Point => {
    const box = picture.current!.getBoundingClientRect()
    const shown = Math.min(box.width / width, box.height / height) || 1
    return [(event.clientX - box.left - (box.width - width * shown) / 2) / shown,
      (event.clientY - box.top - (box.height - height * shown) / 2) / shown]
  }
  const press = (event: PointerEvent<SVGElement>) => {
    event.preventDefault()
    event.currentTarget.setPointerCapture?.(event.pointerId)
    const [x, y] = at(event)
    drag.current = { radius, centre, from: Math.hypot(x - centre[0], y - centre[1]) }
    setHeld(side)
  }
  const move = (event: PointerEvent<SVGElement>) => {
    const start = drag.current
    if (!start) return
    const [x, y] = at(event)
    size(start.radius + Math.hypot(x - start.centre[0], y - start.centre[1]) - start.from)
  }
  const release = () => { drag.current = null; setHeld(null) }
  const steer = (event: KeyboardEvent) => {
    const step = ({ ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 } as Record<string, number>)[event.key]
    if (step) size(radius + step * (event.shiftKey ? 10 : 1))
    else if (event.key === 'Enter') save()
    else if (event.key === 'Escape') onClose()
    else return
    event.preventDefault()
  }

  const other = head ? null : nearest(rig, frame)
  const bar = <div className="head-bar" role="group" aria-label="Head size">
    {head
      ? <>
        <span>Drag the dot or use the arrow keys (Shift: 10 px). Radius {Math.round(radius)} px</span>
        <label><input type="checkbox" checked={everywhere} onChange={event => { setSaid(''); setTicked(event.currentTarget.checked) }} /> Also scale the shots not adjusted yet, by the same ratio</label>
        {everywhere && ratio !== null && view.others && <span className="head-preview">{view.others.length
          ? `Shots not adjusted yet are also ${change(ratio)} (${view.others.length} ${view.others.length === 1 ? 'shot' : 'shots'})` : 'Every shot has been adjusted.'}</span>}
        <button type="button" className="button secondary" disabled={!changed || busy} onClick={save}>Save head size</button>
      </>
      : <>
        <span>The head is not measured in this frame (absent or only guessed), so no size can be set here.</span>
        {other !== null && <button ref={stay} type="button" className="button secondary" onClick={() => onSeek(other)}>Go to frame {other + 1}, which has a head</button>}
      </>}
    {view.own && <button type="button" className="button quiet" disabled={busy}
      onClick={() => void send({ remove: view.own!.id }, found => 'Removed the size of this shot.' + returned(found))}>Remove this shot's size</button>}
    <button type="button" className="button quiet" disabled={busy} onClick={() => void send({ undo: true }, () => 'Undone')}>Undo</button>
    <button type="button" className="button quiet" disabled={busy || !view.marks?.length} onClick={() => void send({ clear: true }, () => 'Removed all head sizes')}>Remove all</button>
    <button type="button" className="button quiet" onClick={onClose}>Close</button>
    {said && <span ref={status} role="status">{said}</span>}
    {error && <span className="error" role="alert">{error}</span>}
  </div>

  return <>
    {head && <div className="head-size">
      <svg ref={picture} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet">
        <circle ref={ring} className="head-ring" cx={centre[0]} cy={centre[1]} r={radius} />
        <circle className="head-dot" cx={handle[0]} cy={handle[1]} r={6 / scale} />
        <circle ref={stay} className="head-handle" cx={handle[0]} cy={handle[1]} r={reach}
          role="slider" tabIndex={0} aria-label="Head radius" aria-valuemin={low} aria-valuemax={high} aria-valuenow={radius}
          aria-valuetext={`${Math.round(radius)} pixel`} onKeyDown={steer}
          onPointerDown={press} onPointerMove={move} onPointerUp={release} onPointerCancel={release} />
      </svg>
    </div>}
    {slot ? createPortal(bar, slot) : bar}
  </>
}
