import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { KeyboardEvent, MouseEventHandler, ReactNode, RefObject } from 'react'
import { noteStart, seekFrame, shownTime, frameAt, timeOf } from '@/lib/frame-time'
import { headCircle, headStem, shortHold, shotPresence } from './data'
import type { Anchor, Joint, Media, Point, Rig } from './data'
import { guessedLine, guessedRing, jointRadius, rails, ringRails } from './look'

export function LoadingState({
  title,
  detail,
  progress,
  indeterminate = false,
  variant = 'rig',
  waiting = false,
}: {
  title: string
  detail?: string
  progress?: number
  indeterminate?: boolean
  variant?: 'rig' | 'video'
  /** Nothing is being done for it yet: nothing moves. */
  waiting?: boolean
}) {
  const showBar = indeterminate || typeof progress === 'number'
  const pct = typeof progress === 'number' ? Math.max(0, Math.min(100, progress)) : 0
  const isIndeterminate = indeterminate || pct === 0
  return (
    <div className={`viewer-loading ${variant === 'rig' ? 'is-rig' : 'is-video'}`} role="status" aria-live="polite">
      {variant === 'rig' && !waiting && <div className="loading-scan" aria-hidden="true" />}
      <div className="loading-card">
        {!waiting && <div className={`rig-loader ${variant === 'rig' ? 'is-rig' : 'is-video'}`} aria-hidden="true">
          <span className="rig-ring" />
          {variant === 'rig' ? (
            <span className="rig-nodes">
              <i /><i /><i />
            </span>
          ) : (
            <span className="video-pulse" />
          )}
        </div>}
        <div className="loading-text">
          <strong>{title}</strong>
          {detail && <span>{detail}</span>}
        </div>
        {showBar && (
          <div className="loading-meter">
            <div className="loading-track">
              <div
                className={`loading-fill${isIndeterminate ? ' is-indeterminate' : ''}`}
                style={isIndeterminate ? undefined : { width: `${pct}%` }}
              />
            </div>
            {typeof progress === 'number' && !indeterminate && <span className="loading-pct">{pct}%</span>}
          </div>
        )}
      </div>
    </div>
  )
}

function fit(w: number, h: number, nativeW: number, nativeH: number) {
  const scale = Math.min(w / nativeW, h / nativeH)
  return { scale, x: (w - nativeW * scale) / 2, y: (h - nativeH * scale) / 2 }
}

type CanvasSize = { width: number; height: number; dpi: number }
export type SkeletonStyle = { overlay?: boolean; hideInferred?: boolean }

const boneColor = (end: string) => end.startsWith('left_') ? '#7dc8bf' : end.startsWith('right_') ? '#c2adff' : '#e4eaff'
// Bones the hardening step doubts on this frame (a misread or long-unmeasured limb).
const DOUBT_COLOR = '#ff5a5f'

function drawSkeleton(element: HTMLCanvasElement, size: CanvasSize, rig: Rig, frame: number, style: SkeletonStyle) {
  const context = element.getContext('2d')
  if (!context) return
  const { width, height, dpi } = size
  context.setTransform(dpi, 0, 0, dpi, 0, 0)
  context.clearRect(0, 0, width, height)
  const pose = rig.frames[frame]
  if (!pose || pose.subjectPresence === 'out_of_view' || pose.heldByOther) return
  // The rig panel can show the held export pose. The video overlay only draws
  // poses backed by joint observations, accepted recovery, or held through a
  // short absence.
  const held = pose.available === false
  const guessed = new Set(pose.drawAsGuess ?? [])
  if (held && ((style.overlay && !pose.drawn) || !shotPresence(rig)[frame])) return
  // A held pose is a guess all over; after a long gap it is faint as well.
  const faint = held && !shortHold(pose)
  const isGuess = (name: string) => held || guessed.has(name)
  context.globalAlpha = faint ? .38 : 1
  const transform = fit(width, height, rig.width, rig.height)
  const point = (joint: { x: number; y: number }): Point => [
    transform.x + joint.x * transform.scale, transform.y + joint.y * transform.scale,
  ]
  // Every bone is drawn; "measured joints only" is the viewer's own filter.
  const shown = (joint: Joint | undefined): joint is Joint =>
    !!joint && (held || !(style.hideInferred && joint.status !== 'tracked' && joint.status !== 'estimated'))
  const line = style.overlay ? 3 : 2.5
  const doubted = new Set(held ? [] : pose.uncertain ?? [])
  context.lineCap = 'round'
  // With a head point the neck leads to the head circle, not to the nose.
  const head = headCircle(pose)
  // On video, a dark halo keeps bones readable over bright and busy frames.
  for (const pass of style.overlay ? ['halo', 'bone'] as const : ['bone'] as const) {
    for (const [start, end] of rig.bones) {
      const a = pose.joints[start]
      const b = head && end === 'nose' ? headStem(head) ?? undefined : pose.joints[end]
      if (!shown(a) || !shown(b)) continue
      const guess = isGuess(end) ? guessedLine(point(a), point(b), line) : null
      const made = guess?.hollow ? rails(guess.from, guess.to, line) : null
      context.strokeStyle = pass === 'halo' ? 'rgba(12, 10, 20, .72)' : faint ? '#cfc6e4' : doubted.has(end) ? DOUBT_COLOR : boneColor(end)
      context.lineWidth = (made?.width ?? line) + (pass === 'halo' ? 3 : 0)
      context.setLineDash(guess?.pattern ?? [])
      for (const [from, to] of made?.lines ?? [[guess?.from ?? point(a), guess?.to ?? point(b)]]) {
        context.beginPath()
        context.moveTo(...from)
        context.lineTo(...to)
        context.stroke()
      }
    }
  }
  context.setLineDash([])
  if (head && shown(head)) {
    const guess = isGuess('nose') ? guessedRing(head.radius * transform.scale, line) : null
    context.setLineDash(guess?.pattern ?? [])
    const made = guess?.hollow ? ringRails(head.radius * transform.scale, line) : null
    for (const radius of made?.radii ?? [head.radius * transform.scale]) {
      context.beginPath()
      context.arc(...point(head), radius, 0, Math.PI * 2)
      // Dashes have little to show on a bright picture without the halo under them.
      if (guess && style.overlay) {
        context.strokeStyle = 'rgba(12, 10, 20, .72)'
        context.lineWidth = (made?.width ?? line) + 3
        context.stroke()
      }
      context.strokeStyle = faint ? '#cfc6e4' : boneColor('nose')
      context.lineWidth = made?.width ?? line
      context.stroke()
    }
  }
  context.setLineDash([])
  for (const [name, joint] of Object.entries(pose.joints)) {
    if (!shown(joint)) continue
    context.beginPath()
    if (isGuess(name)) {
      context.arc(...point(joint), jointRadius(line), 0, Math.PI * 2)
      context.fillStyle = 'rgba(12, 10, 20, .9)'
      context.fill()
      context.strokeStyle = doubted.has(name) ? DOUBT_COLOR : boneColor(name)
      context.lineWidth = 2
      context.stroke()
      continue
    }
    context.arc(...point(joint), joint.status === 'estimated' ? 2.4 : 3.4, 0, Math.PI * 2)
    context.fillStyle = doubted.has(name) ? DOUBT_COLOR : held || joint.status === 'inferred' || joint.status === 'missing' ? '#8f859d' : '#e8edff'
    if (style.overlay) {
      context.strokeStyle = 'rgba(12, 10, 20, .8)'
      context.lineWidth = 2
      context.stroke()
    }
    context.fill()
  }
  context.globalAlpha = 1
}

/** Under a video, so that it covers none of it: whose pose is only held. Its place stays while nobody's is. */
export function HeldLine({ people }: { people: { name: string; rig: Rig; frame: number }[] }) {
  if (!people.some(person => person.rig.frames.some(shortHold))) return null
  const names = people.filter(person => shortHold(person.rig.frames[person.frame]))
  return <p className="held-line" role="status">{names.length > 0 && [names.map(person => person.name).join(', '), 'held'].filter(Boolean).join(': ')}</p>
}

export function Skeleton({ rig, frame, style = {}, label = '2D skeleton in sync with the video' }: {
  rig: Rig
  frame: number
  style?: SkeletonStyle
  label?: string
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const size = useRef<CanvasSize | null>(null)
  const pose = useRef({ rig, frame, style })
  const { overlay, hideInferred } = style
  useLayoutEffect(() => {
    const current = { overlay, hideInferred }
    pose.current = { rig, frame, style: current }
    if (canvas.current && size.current) drawSkeleton(canvas.current, size.current, rig, frame, current)
  }, [rig, frame, overlay, hideInferred])
  useLayoutEffect(() => {
    const element = canvas.current
    if (!element) return
    function measure() {
      if (!element) return
      const bounds = element.getBoundingClientRect()
      const dpi = Math.min(window.devicePixelRatio || 1, 2)
      size.current = { width: bounds.width, height: bounds.height, dpi }
      const width = Math.round(bounds.width * dpi)
      const height = Math.round(bounds.height * dpi)
      if (element.width !== width || element.height !== height) {
        element.width = width
        element.height = height
      }
      drawSkeleton(element, size.current, pose.current.rig, pose.current.frame, pose.current.style)
    }
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return <canvas ref={canvas} className={overlay ? 'skeleton-overlay' : undefined} aria-label={label} />
}

export function Film({
  url, media, player, draft, subject, onPoint, onTime, onPlaying, muted, loadingTitle, loadingDetail, overlay, filter,
}: {
  url: string | undefined
  media: Media | undefined
  player: RefObject<HTMLVideoElement | null>
  draft: Anchor | null
  subject: boolean
  onPoint: (point: Point, byKey?: boolean) => void
  onTime: (time: number) => void
  onPlaying: (value: boolean) => void
  muted: boolean
  loadingTitle?: string
  loadingDetail?: string
  overlay?: ReactNode
  filter?: string
}) {
  const markers = useRef<HTMLCanvasElement>(null)
  // The crosshair of keyboard marking; shown while the marking layer has the focus.
  const [cursor, setCursor] = useState<Point | null>(null)
  const [bufferingUrl, setBufferingUrl] = useState<string | null>(null)
  const isBuffering = !!url && bufferingUrl === url
  useLayoutEffect(() => {
    const canvas = markers.current
    if (!canvas || !draft || !media) return
    function draw(target: HTMLCanvasElement, anchor: Anchor, dimensions: Media) {
      const context = target.getContext('2d')
      if (!context) return
      const { width, height } = target.getBoundingClientRect()
      const dpi = Math.min(window.devicePixelRatio || 1, 2)
      target.width = Math.round(width * dpi)
      target.height = Math.round(height * dpi)
      context.scale(dpi, dpi)
      const t = fit(width, height, dimensions.width, dimensions.height)
      anchor.points.forEach((point, i) => {
        if (!point) return
        const x = point[0] * t.scale + t.x
        const y = point[1] * t.scale + t.y
        context.beginPath()
        context.arc(x, y, 9, 0, Math.PI * 2)
        context.fillStyle = '#d0bfff'
        context.fill()
        context.strokeStyle = '#201b32'
        context.stroke()
        context.fillStyle = '#171123'
        context.font = '700 10px system-ui'
        context.textAlign = 'center'
        context.textBaseline = 'middle'
        context.fillText(String(i + 1), x, y + .5)
      })
      if (cursor) {
        const x = cursor[0] * t.scale + t.x
        const y = cursor[1] * t.scale + t.y
        // Dark under light, to be seen on any picture.
        for (const [color, line] of [['#171123', 4], ['#fff', 1.5]] as const) {
          context.strokeStyle = color
          context.lineWidth = line
          context.beginPath()
          context.moveTo(x - 14, y)
          context.lineTo(x + 14, y)
          context.moveTo(x, y - 14)
          context.lineTo(x, y + 14)
          context.stroke()
        }
      }
    }
    draw(canvas, draft, media)
    const observer = new ResizeObserver(() => draw(canvas, draft, media))
    observer.observe(canvas)
    return () => observer.disconnect()
  }, [draft, media, cursor])

  const mark: MouseEventHandler<HTMLButtonElement> = event => {
    if (!media || event.detail === 0) return
    const box = event.currentTarget.getBoundingClientRect()
    const t = fit(box.width, box.height, media.width, media.height)
    const x = (event.clientX - box.left - t.x) / t.scale
    const y = (event.clientY - box.top - t.y) / t.scale
    if (x >= 0 && y >= 0 && x < media.width && y < media.height) {
      const point: Point = [Math.min(Math.round(x), media.width - 1), Math.min(Math.round(y), media.height - 1)]
      if (cursor) setCursor(point)
      onPoint(point)
    }
  }

  const aim = () => draft?.points.find(point => point) ?? [Math.round(media!.width / 2), Math.round(media!.height / 2)] as Point
  const steer = (event: KeyboardEvent) => {
    if (!media || !cursor) return
    const step = event.shiftKey ? 1 : Math.max(1, Math.round(media.width / 100))
    const move = ({ ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] } as Record<string, Point>)[event.key]
    if (!move && event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    if (!move) onPoint(cursor, true)
    else setCursor([Math.max(0, Math.min(media.width - 1, cursor[0] + move[0])), Math.max(0, Math.min(media.height - 1, cursor[1] + move[1]))])
  }

  if (!url) {
    return loadingTitle
      ? <LoadingState variant="video" title={loadingTitle} detail={loadingDetail} indeterminate />
      : <div className="viewer-empty">The video appears here</div>
  }
  return <>
    <video
      key={url} ref={player} src={url} muted={muted} preload="auto" playsInline
      className={filter ? `video-filter-${filter}` : undefined}
      aria-label="Original video"
      onWaiting={() => setBufferingUrl(url)}
      onCanPlay={() => setBufferingUrl(null)}
      onLoadedData={() => setBufferingUrl(null)}
      onError={() => setBufferingUrl(null)}
      onPlay={() => { setBufferingUrl(null); onPlaying(true) }} onPause={() => onPlaying(false)}
      onEnded={() => onPlaying(false)} onSeeked={e => onTime(shownTime(e.currentTarget))}
      onTimeUpdate={e => { if (!e.currentTarget.requestVideoFrameCallback) onTime(shownTime(e.currentTarget)) }}
      onLoadedMetadata={e => { setBufferingUrl(null); noteStart(e.currentTarget); onTime(shownTime(e.currentTarget)) }}
    />
    {overlay}
    {isBuffering && (
      <div className="viewer-buffering" role="status" aria-live="polite">
        <span className="spinner" aria-hidden="true" />
        <span>Loading frames...</span>
      </div>
    )}
    {draft && <button type="button" className="mark-layer" aria-label={subject ? 'Choose the person on the video' : 'Click the joint position on the video'} onClick={mark}
      aria-describedby="mark-keys" onFocus={() => { if (media) setCursor(aim()) }} onBlur={() => setCursor(null)} onKeyDown={steer}>
      <canvas ref={markers} />
    </button>}
    {draft && cursor && <span className="visually-hidden" role="status">Crosshair at {cursor[0]}, {cursor[1]}</span>}
  </>
}

/** Largest drift (seconds) tolerated while playing before the puppet movie is re-seeked. */
const PUPPET_DRIFT = .12

/** A movie of the character Moho rendered from these bones, kept in step with the source video. */
export function PuppetFilm({ src, time, playing, fps }: { src: string; time: number; playing: boolean; fps: number }) {
  const film = useRef<HTMLVideoElement>(null)
  useEffect(() => {
    const element = film.current
    if (!element) return
    if (playing) void element.play().catch(() => undefined)
    else element.pause()
  }, [playing])
  useEffect(() => {
    const element = film.current
    if (!element) return
    if (playing) {
      if (Math.abs(element.currentTime - time) > PUPPET_DRIFT) element.currentTime = time
    } else if (Math.abs(element.currentTime - timeOf(frameAt(time, fps), fps)) > .25 / fps) {
      seekFrame(element, frameAt(time, fps), fps)
    }
  }, [time, playing, fps])
  return <video ref={film} className="puppet-film" src={src} muted playsInline preload="auto" aria-label="Moho character following the skeleton" />
}
