import { Suspense, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { CSSProperties } from 'react'
import { shortHold, formatTime, headCircle, headStem, hiddenSpans, loadBuilds, loadRig, loadScene, presenceNote, sceneNotes } from './data'
import { guessedLine, guessedRing, jointRadius, rails, ringRails } from './look'
import { frameAt, noteStart, seekFrame, shownTime, usePresentedFrames } from '@/lib/frame-time'
import { HeldLine } from './stage'
import { ExportMenu } from './export-menu'
import { useExport } from './use-export'
import { loadCast } from './people-api'
import { listAddress } from '@/lib/address'
import { Extra, HeadSize } from './quality-lazy'
import type { Rig, Scene } from './data'
import { useNoCamera } from '@/lib/camera-slot'
import type { Placement, UseCameraSlot } from '@/lib/camera-slot'

/** One colour per person: P1, P2, ... keep theirs on the video, the rig panel and the legend. */
const PERSON_COLORS = ['#ffcf5a', '#5ad1ff', '#ff6fae', '#8cff7a', '#ff9a4d', '#b58cff', '#4dffd2', '#ff5a5a']

type Member = Scene['members'][number] & { rig: Rig; color: string }
type Size = { width: number; height: number; dpi: number }

function fit(width: number, height: number, nativeWidth: number, nativeHeight: number) {
  const scale = Math.min(width / nativeWidth, height / nativeHeight)
  return { scale, x: (width - nativeWidth * scale) / 2, y: (height - nativeHeight * scale) / 2 }
}

type Follow = (size: Size) => Placement

/** The still background of the stabilised view, and the picture frame moving on it. */
function drawWorld(context: CanvasRenderingContext2D, world: Placement) {
  context.fillStyle = 'rgba(255, 207, 90, .7)'
  for (const [x, y] of world.marks) context.fillRect(x - 1.5, y - 1.5, 3, 3)
  context.strokeStyle = '#7dc8bf'
  context.lineWidth = 1.5
  context.beginPath()
  for (const corner of world.outline) context.lineTo(...corner)
  context.closePath()
  context.stroke()
}

/** The outlines of a line: dark, and light round the dark side. */
const RIM = '#0a0a0e', PALE_RIM = '#f5f5f5'

/** As in the films, the left side is a light shade of the person's colour, the right side a dark one. */
function shade(colour: string, end: string) {
  const [toward, share] = end.startsWith('left_') ? [255, .45] : end.startsWith('right_') ? [0, .55] : [0, 0]
  if (!share) return colour
  const channel = (at: number) => parseInt(colour.slice(at, at + 2), 16)
  return `rgb(${[1, 3, 5].map(at => Math.round(channel(at) + (toward - channel(at)) * share)).join(', ')})`
}

/** All members' skeletons on one canvas, each in its colour with its ID at the head. */
function drawPeople(canvas: HTMLCanvasElement, size: Size, people: Member[], time: number, overlay: boolean, follow?: Follow) {
  const context = canvas.getContext('2d')
  if (!context) return
  context.setTransform(size.dpi, 0, 0, size.dpi, 0, 0)
  context.clearRect(0, 0, size.width, size.height)
  const world = follow?.(size)
  if (world) drawWorld(context, world)
  for (const person of people) {
    const { rig } = person
    const pose = rig.frames[frameAt(time, rig.fps, rig.frames.length)]
    if (!pose || pose.heldByOther) continue
    const held = pose.available === false
    // On the video only measured or briefly held poses are drawn; the rig panel shows long gaps faintly.
    const guessed = new Set(pose.drawAsGuess ?? [])
    if (held && overlay && !pose.drawn) continue
    // A held pose is a guess all over; after a long gap it is faint as well.
    const alpha = held && !shortHold(pose) ? .35 : 1
    const isGuess = (name: string) => held || guessed.has(name)
    const transform = fit(size.width, size.height, rig.width, rig.height)
    const at = (joint: { x: number; y: number }): [number, number] => world
      ? world.place(joint.x, joint.y, rig.width, rig.height)
      : [transform.x + joint.x * transform.scale, transform.y + joint.y * transform.scale]
    const shown = (name: string) => pose.joints[name]
    context.globalAlpha = alpha
    context.lineCap = 'round'
    // With a head point the neck leads to the head circle, not to the nose.
    const circle = headCircle(pose)
    // Dashes mean a guess and nothing else. All outlines first, so that none cuts a line at a joint.
    for (const fill of [false, true]) {
      for (const [start, end] of rig.bones) {
        const a = shown(start)
        const b = circle && end === 'nose' ? headStem(circle) : shown(end)
        if (!a || !b) continue
        const guess = isGuess(end) ? guessedLine(at(a), at(b), 4) : null
        const rim = end.startsWith('right_') ? PALE_RIM : RIM
        const made = guess?.hollow ? rails(guess.from, guess.to, 4) : null
        context.strokeStyle = fill ? shade(person.color, end) : rim
        context.lineWidth = (made?.width ?? 4) + (fill ? 0 : 3)
        context.setLineDash(guess?.pattern ?? [])
        for (const [from, to] of made?.lines ?? [[guess?.from ?? at(a), guess?.to ?? at(b)]]) {
          context.beginPath()
          context.moveTo(...from)
          context.lineTo(...to)
          context.stroke()
        }
      }
    }
    context.setLineDash([])
    let top: [number, number] | undefined
    if (circle && shown('neck')) {
      const [x, y] = at(circle)
      const [edge, level] = at({ x: circle.x + circle.radius, y: circle.y })
      const radius = Math.hypot(edge - x, level - y)
      // The label is drawn 12 px above its anchor: this leaves a small gap over the circle.
      top = [x, y - radius + 8]
      const guess = isGuess('nose') ? guessedRing(radius, 4) : null
      context.setLineDash(guess?.pattern ?? [])
      const made = guess?.hollow ? ringRails(radius, 4) : null
      for (const around of made?.radii ?? [radius]) {
        context.beginPath()
        context.arc(x, y, around, 0, Math.PI * 2)
        const fill = made?.width ?? (guess ? 4 : 2)
        for (const [width, ink] of [[fill + 3, RIM], [fill, person.color]] as const) {
          context.strokeStyle = ink
          context.lineWidth = width
          context.stroke()
        }
      }
      context.setLineDash([])
      context.beginPath()
      context.arc(x, y, guess ? jointRadius(4) : 2, 0, Math.PI * 2)
      context.fillStyle = guess ? RIM : person.color
      context.fill()
      if (guess) {
        context.strokeStyle = person.color
        context.lineWidth = 2
        context.stroke()
      }
    }
    const head = shown('nose') ?? shown('neck')
    if (head) {
      const [x, y] = top ?? at(head)
      context.font = '600 12px system-ui, sans-serif'
      const width = context.measureText(person.id).width + 10
      context.fillStyle = person.color
      context.beginPath()
      context.roundRect(x - width / 2, y - 30, width, 18, 5)
      context.fill()
      context.fillStyle = '#16141f'
      context.fillText(person.id, x - width / 2 + 5, y - 17)
    }
    context.globalAlpha = 1
  }
}

export function PeopleCanvas({ people, time, overlay, label, follow }: {
  people: Member[]; time: number; overlay: boolean; label: string; follow?: Follow
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const size = useRef<Size | null>(null)
  const latest = useRef({ people, time, overlay, follow })
  useLayoutEffect(() => {
    latest.current = { people, time, overlay, follow }
    if (canvas.current && size.current) drawPeople(canvas.current, size.current, people, time, overlay, follow)
  }, [people, time, overlay, follow])
  useLayoutEffect(() => {
    const element = canvas.current
    if (!element) return
    function measure() {
      if (!element) return
      const bounds = element.getBoundingClientRect()
      const dpi = Math.min(window.devicePixelRatio || 1, 2)
      size.current = { width: bounds.width, height: bounds.height, dpi }
      element.width = Math.round(bounds.width * dpi)
      element.height = Math.round(bounds.height * dpi)
      const current = latest.current
      drawPeople(element, size.current, current.people, current.time, current.overlay, current.follow)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return <canvas ref={canvas} className={overlay ? 'skeleton-overlay' : undefined} aria-label={label} />
}

/** Why this person has no figure over the video on a frame; nothing when they have one. */
function absence(frame: Rig['frames'][number] | undefined) {
  if (frame?.heldByOther) return 'The body here belongs to another person in the scene, so it is not drawn.'
  if (frame?.available !== false || frame.drawn) return undefined
  return frame.keptAbsent && !frame.unavailableReason ? 'Recorded as not in the picture in this range.' : presenceNote(frame)
}

/** How many "who is who" questions are open, and who the server has not managed to add. */
function useOpen(id: string) {
  const [open, setOpen] = useState(0)
  const [absent, setAbsent] = useState<string[]>([])
  useEffect(() => {
    const abort = new AbortController()
    let timer: number | undefined
    loadBuilds(undefined, abort.signal).then(builds => setAbsent(builds.find(build => build.scene === id)?.people
      .filter(person => person.state !== 'done').map(person => person.name) ?? []), () => undefined)
    // The first reading of a video is scanned in the background: ask until it is ready.
    const ask = () => loadCast(id, abort.signal).then(cast => {
      if (abort.signal.aborted) return
      setOpen(cast.questions.length)
      if (cast.status === 'running') timer = window.setTimeout(ask, 3000)
    }, () => undefined)
    void ask()
    return () => { abort.abort(); window.clearTimeout(timer) }
  }, [id])
  return { open, absent }
}

/** A control, a group of buttons or a sideways scroller keeps its own arrow keys. */
function usesArrows(target: Element) {
  if (target.closest('input, select, textarea, video, [role="slider"], [role="group"]')) return true
  for (let element: Element | null = target; element && element !== document.body; element = element.parentElement) {
    if (element.scrollWidth > element.clientWidth && /auto|scroll/.test(getComputedStyle(element).overflowX)) return true
  }
  return false
}

export function SceneView({ id, useCamera = useNoCamera }: { id: string; useCamera?: UseCameraSlot }) {
  const video = useRef<HTMLVideoElement>(null)
  const [scene, setScene] = useState<Scene | null>(null)
  const [people, setPeople] = useState<Member[]>([])
  const [hidden, setHidden] = useState<Set<string>>(new Set())
  const [error, setError] = useState<string | null>(null)
  const [time, setTime] = useState(0)
  const [picture, setPicture] = useState(0)
  const moveTo = (value: number) => { setTime(value); setPicture(value) }
  const [playing, setPlaying] = useState(false)
  const [onVideo, setOnVideo] = useState(true)
  const [followCamera, setFollowCamera] = useState(false)
  // The member whose head size is being set.
  const [sizing, setSizing] = useState<string | null>(null)
  const [headSlot, setHeadSlot] = useState<HTMLDivElement | null>(null)
  const { open, absent } = useOpen(id)

  useEffect(() => {
    const abort = new AbortController()
    loadScene(id, abort.signal)
      .then(async (loaded) => {
        setScene(loaded)
        const people = await Promise.all(loaded.members.map(async (member, k): Promise<Member> => ({
          ...member,
          rig: await loadRig(member.rigUrl, abort.signal),
          color: PERSON_COLORS[k % PERSON_COLORS.length] ?? '#ffffff',
        })))
        setPeople(people)
      })
      .catch((reason: unknown) => {
        if (!abort.signal.aborted) setError(reason instanceof Error ? reason.message : 'Could not open the scene.')
      })
    return () => abort.abort()
  }, [id])

  useEffect(() => { if (scene) document.title = `${scene.name} · clip2rig` }, [scene])

  usePresentedFrames(video, scene, (value, seeking) => {
    setPicture(value)
    if (!seeking) setTime(value)
  })

  // All members are rigged on one video: any rig counts its frames.
  const fps = people[0]?.rig.fps ?? 1
  const count = people[0]?.rig.frames.length ?? 1
  const frame = frameAt(time, fps, count)
  const visible = people.filter(person => !hidden.has(person.id))
  // Why a skeleton is missing: the viewer must not lose one without a word.
  const gaps = people.flatMap(person => hiddenSpans(person.rig).map(span => {
    return { ...span, person: person.id, at: span.start / person.rig.fps, now: frame >= span.start && frame < span.end }
  }))
  const missing = visible.flatMap(person => {
    const why = absence(person.rig.frames[frame])
    return why ? [{ person: person.id, why }] : []
  })
  const toggle = (personId: string) => setHidden(current => {
    const next = new Set(current)
    if (next.has(personId)) next.delete(personId)
    else next.add(personId)
    return next
  })
  const seek = (value: number) => {
    if (video.current) setTime(seekFrame(video.current, frameAt(value, fps, count), fps))
  }
  const camera = useCamera({ jobIds: scene?.members.map(member => member.job) ?? [], name: scene?.name ?? 'canh', time, picture, seek })
  // Arrows step one frame, unless a control already uses them.
  const step = useRef<(event: KeyboardEvent) => void>(() => undefined)
  useLayoutEffect(() => {
    step.current = event => {
      const by = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0
      if (!by || !people.length || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey
          || usesArrows(event.target as Element)) return
      event.preventDefault()
      video.current?.pause()
      seek((frame + by) / fps)
    }
  })
  useEffect(() => {
    const press = (event: KeyboardEvent) => step.current(event)
    window.addEventListener('keydown', press)
    return () => window.removeEventListener('keydown', press)
  }, [])
  const follow = followCamera ? camera.follow : null
  const sized = people.find(person => person.id === sizing)
  const shown = frameAt(picture, fps, count)
  const reload = (member: Member) => void loadRig(member.rigUrl, new AbortController().signal).then(rig =>
    setPeople(current => current.map(person => person.id === member.id ? { ...person, rig } : person)),
  (reason: unknown) => setError(reason instanceof Error ? reason.message : 'Could not reload the skeletons.'))
  const base = scene ? `/api/scenes/${encodeURIComponent(scene.id)}` : undefined
  const choice = useExport(base, camera.stamp)
  const exportScopes = scene && base ? [
    { key: 'all', label: `Whole scene (${scene.members.length} ${scene.members.length === 1 ? 'person' : 'people'})`, base, name: scene.name },
    ...scene.members.map(member => ({
      key: member.id, label: member.label === member.id ? member.id : `${member.id} ${member.label}`, base, name: member.label, member: member.id,
    })),
  ] : []

  return (
    <main id="main">
      <section className="command is-product" aria-label="Multi-person scene">
        <div>
          <a className="back" href={listAddress()}>All films</a>
          <h1>{scene?.name ?? 'Multi-person scene'}</h1>
          <p>Each person has an ID and a colour. Their right arm and leg are drawn darker. Dashed lines and hollow joints are guessed or held bones; bones too short for dashes are drawn hollow.</p>
          {scene && <p className="scene-people">Edit one person at a time: {scene.members.map(member =>
            <a key={member.id} href={`/?video=${member.job}`}>{member.id}{member.label !== member.id && ` ${member.label}`}</a>)}</p>}
        </div>
        <div className="command-actions">
          {scene && <a className="button secondary" href={`/?scene=${scene.id}&people=1`}>People in the scene{open > 0 && `  · ${open} ${open === 1 ? 'question' : 'questions'} left`}</a>}
        </div>
      </section>
      {error && <p role="alert" className="products-empty">{error}</p>}
      {scene && sceneNotes(scene).map(note => <p key={note} role="status" className="products-empty">{note}</p>)}
      {absent.length > 0 && <p role="status" className="products-empty">Still missing from the scene: {absent.join(', ')}. Open "People in the scene" to see or run again.</p>}
      <section className="stage" aria-label="Scene viewer">
        <div className="scene-legend" role="group" aria-label="People in this scene">
          {people.map(person => (
            <button key={person.id} type="button" className="scene-person" aria-pressed={!hidden.has(person.id)}
              style={{ '--person': person.color } as CSSProperties} onClick={() => toggle(person.id)}>
              <span className="scene-id">{person.id}</span>{person.label !== person.id && person.label}
            </button>
          ))}
          <div className="overlay-tools" role="group" aria-label="Skeleton display">
            <button type="button" className="toggle" aria-pressed={onVideo} onClick={() => setOnVideo(value => !value)}>Skeleton on video</button>
            <button type="button" className="toggle" aria-pressed={!!sizing} disabled={!people.length}
              onClick={() => { video.current?.pause(); setSizing(current => current ? null : people[0]?.id ?? null) }}>Fix head size</button>
            {camera.tools}
          </div>
        </div>
        {people.map(person => person.headSizeNote && sizing !== person.id &&
          <p key={person.id} className="head-note" role="status">{person.id}: {person.headSizeNote}</p>)}
        <div className="monitors">
          <div className="panel">
            <div className="panel-header"><h2>Original video</h2></div>
            <div className="viewer film">
              {scene?.videoUrl && <video ref={video} className="scene-video" src={scene.videoUrl} playsInline preload="auto"
                onLoadedMetadata={e => { noteStart(e.currentTarget); moveTo(shownTime(e.currentTarget)) }} onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)} onSeeked={e => moveTo(shownTime(e.currentTarget))} />}
              {onVideo && <PeopleCanvas people={visible} time={picture} overlay label="Skeletons over the video" />}
              {camera.videoOverlay}
              {sized && <Suspense><HeadSize key={sized.job} playing={playing} jobId={sized.job} rig={sized.rig} frame={Math.min(shown, sized.rig.frames.length - 1)}
                slot={headSlot} onSaved={() => { reload(sized); setPeople(current => current.map(person => person.id === sized.id ? { ...person, headSizeNote: undefined } : person)) }} onClose={() => setSizing(null)} onSeek={target => seek(target / fps)} /></Suspense>}
              {missing.length > 0 && <div className="viewer-note" role="status">
                {missing.map(({ person, why }) => <p key={person}>{person}: {why}</p>)}
              </div>}
            </div>
            <HeldLine people={visible.map(person => ({ name: person.label === person.id ? person.id : `${person.id} ${person.label}`, rig: person.rig, frame: frameAt(picture, person.rig.fps, person.rig.frames.length) }))} />
            {sized && <>
              <div className="head-bar" role="group" aria-label="Set head size for">
                {people.map(person => <button key={person.id} type="button" className="toggle" aria-pressed={sizing === person.id}
                  onClick={() => setSizing(person.id)}>{person.id}{person.label !== person.id && ` ${person.label}`}</button>)}
              </div>
              <div ref={setHeadSlot} />
            </>}
          </div>
          <div className="panel">
            <div className="panel-header"><h2>2D skeletons</h2>
              {camera.follow && <div className="modes view-switch" role="group" aria-label="Skeleton view">
                <button type="button" aria-pressed={!followCamera} onClick={() => setFollowCamera(false)}>Follow the frame</button>
                <button type="button" aria-pressed={followCamera} onClick={() => setFollowCamera(true)}>Follow camera</button>
              </div>}
              <span>{visible.length}/{people.length} {people.length === 1 ? 'person' : 'people'}</span></div>
            <div className="viewer bone-view">
              <PeopleCanvas people={visible} time={time} overlay={false} follow={follow?.place ?? undefined} label="Skeletons of the scene" />
              {follow?.note && <div className="viewer-note" role="status">{follow.note}</div>}
            </div>
          </div>
        </div>
        <div className="transport" aria-label="Playback controls">
          <button className="play" type="button" disabled={!scene} aria-label={playing ? 'Pause' : 'Play video'}
            onClick={() => { const player = video.current; if (player) void (player.paused ? player.play() : player.pause()) }}>
            <span className={playing ? 'pause-icon' : 'play-icon'} aria-hidden="true" />
          </button>
          <div className="clock">{formatTime(frame / fps)} <span>Frame {frame + 1} / {count}</span></div>
          <div className="seek">
            <input type="range" aria-label="Playback position" min={0} max={count - 1} value={frame} aria-valuetext={`Frame ${frame + 1}`}
              style={{ '--playhead': `${frame / count * 100}%` } as CSSProperties}
              onChange={e => seek(e.currentTarget.valueAsNumber / fps)} />
          </div>
          <span />
        </div>
        {camera.timeline}
        {gaps.length > 0 && <ul className="scene-gaps" aria-label="Ranges with hidden skeleton">
          {gaps.map(gap => <li key={`${gap.person}-${gap.start}`}>
            <button type="button" className="button quiet" aria-current={gap.now || undefined} onClick={() => seek(gap.at)}>
              {gap.person} · frames {gap.start + 1}–{gap.end}
            </button>
            <span>{gap.reason}</span>
          </li>)}
        </ul>}
      </section>
      <section className="scene-export" aria-label="Export motion">
        <h2>Export motion</h2>
        <ExportMenu choice={choice} scopes={exportScopes} ready={!!scene}
          seek={value => { seek(value); video.current?.scrollIntoView({ block: 'center' }) }}
          note="Foreshortened bones, medium filter." />
      </section>
      {base && <Suspense><Extra base={base} stamp={camera.stamp} /></Suspense>}
      {camera.section}
    </main>
  )
}
