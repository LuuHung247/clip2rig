import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { ChangeEvent, CSSProperties } from 'react'
import type { BoneMode } from './data'
import { boneLabels, boneModes, countedAt, defaultSmooth, waitingLine, workingLine, detectionLabels, detectionSpans, formatTime, jointNames, loadJob, loadRig, motionUrl, presenceNote, processJob, smoothLevels, uncertainSpans, upload, videoFilters } from './data'
import type { Anchor, Job, Mode, Point, Rig, SmoothLevel, VideoFilter } from './data'
import { changeAnchor, noAnchors, openList, refreshed, removedMarks, restored, settled, unsavedMarks } from './anchor-list'
import { FilmRate } from './film-rate'
import { Away, retryDelay } from '@/lib/away'
import { listAddress, openedAs } from '@/lib/address'
import { frameAt, seekFrame, usePresentedFrames } from '@/lib/frame-time'
import { ExportMenu } from './export-menu'
import { ChangedAnchors, ModeAnchors, RigNotices, StoppedRequests } from './notices'
import { PipelineView } from './pipeline'
import { useExport } from './use-export'
import { CleanVideo, Extra, HeadSize, ProductList } from './quality-lazy'
import { useNoCamera } from '@/lib/camera-slot'
import type { UseCameraSlot } from '@/lib/camera-slot'
import { Film, LoadingState, HeldLine, Skeleton, PuppetFilm } from './stage'
import { playOpening } from './opening'

type LoadingPhase = 'idle' | 'upload' | 'starting'

const mohoSuffix: Record<BoneMode, string> = { foreshortened: '-foreshortened-bones', fixed: '-fixed-bones', measured: '-bones' }

function Failed({ error, retry }: { error?: Error; retry: () => void }) {
  return <div className="products-empty" role="alert">{error?.message}
    {error instanceof Away ? ' Retrying.' : <> <button type="button" className="button secondary" onClick={retry}>Try again</button></>}
  </div>
}

/** opened: the video of the address; without one, the list of products. */
export function Studio({ useCamera = useNoCamera, opened }: { useCamera?: UseCameraSlot; opened?: string }) {
  const root = useRef<HTMLDivElement>(null)
  const video = useRef<HTMLVideoElement>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const action = useRef<AbortController | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [openError, setOpenError] = useState<Error | null>(null)
  const [motion, setMotion] = useState<{ url: string; rig: Rig } | null>(null)
  const [mode, setMode] = useState<Mode>('creature')
  const [bones, setBones] = useState<BoneMode>('foreshortened')
  const [smooth, setSmooth] = useState<SmoothLevel>(defaultSmooth)
  const [overlay, setOverlay] = useState(true)
  const [hideInferred, setHideInferred] = useState(false)
  const [sizingHead, setSizingHead] = useState(false)
  const [headSlot, setHeadSlot] = useState<HTMLDivElement | null>(null)
  const [filterOn, setFilterOn] = useState(false)
  const [withVector, setWithVector] = useState(true)
  const [videoCamera, setVideoCamera] = useState(true)
  const [videoFilter, setVideoFilter] = useState<VideoFilter>('dim')
  const [now, setNow] = useState(() => Date.now() / 1000)
  const [anchors, setAnchors] = useState<Anchor[]>([])
  const [subjectList, setSubjectList] = useState(noAnchors)
  const subjectAnchors = subjectList.list
  const [draft, setDraft] = useState<Anchor | null>(null)
  // The points of the open draft before each change, so that undo restores instead of removing.
  const [past, setPast] = useState<(Point | null)[][]>([])
  // The hidden joint the next click places: asked for when it is hidden on every mark.
  const [wanted, setWanted] = useState<number | null>(null)
  // time: where the player is asked to be. picture: the frame it shows, which the video overlays follow.
  const [time, setTime] = useState(0)
  const [picture, setPicture] = useState(0)
  const moveTo = useCallback((value: number) => { setTime(value); setPicture(value) }, [])
  const [ranAnchors, setRanAnchors] = useState<Anchor[]>([])
  // Frames of the other person's marks taken off here and not yet run.
  const [dropped, setDropped] = useState<number[]>([])
  const [uploadError, setUploadError] = useState('')
  const [rigError, setRigError] = useState<{ url: string; error?: Error }>({ url: '' })
  const [retry, setRetry] = useState(0)
  // Following a run stopped on an error that waiting does not mend.
  const [stuck, setStuck] = useState(false)
  const [follow, setFollow] = useState(0)
  const tries = useRef(0)
  // What the run under way was given: stored only if it completes.
  const running = useRef<Anchor[]>([])
  /** The run completed, so what it was given is now kept by the server. */
  const stored = useCallback((ran: Anchor[]) => {
    setRanAnchors(ran)
    setDropped([])
  }, [])
  const restoreOthers = useRef<HTMLButtonElement>(null)
  const addButton = useRef<HTMLButtonElement>(null)
  const saveButton = useRef<HTMLButtonElement>(null)
  const placedByKey = useRef(false)
  const hadDraft = useRef(false)
  const [playing, setPlaying] = useState(false)
  const [rigView, setRigView] = useState<'bones' | 'puppet'>('bones')
  const [muted, setMuted] = useState(false)
  const [busy, setBusy] = useState(false)
  const [loadingPhase, setLoadingPhase] = useState<LoadingPhase>('idle')
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [mediaError, setMediaError] = useState('')
  const status = job?.status
  const jobId = job?.id
  const rigUrl = status === 'complete' && job ? motionUrl(job.rigUrl, bones, smooth) : undefined
  const rigFailed = !!rigUrl && rigError.url === rigUrl
  // While the server is away the last skeleton of this video stays.
  const rig = motion && (motion.url === rigUrl || rigFailed && motion.url.startsWith(`${job!.rigUrl}?`)) ? motion.rig : undefined
  const media = job?.media
  const url = media ? job?.videoUrl : undefined
  const locked = busy || status === 'preparing' || status === 'running'
  const usable = !!media && (status === 'ready' || status === 'complete')
  const canExport = status === 'complete' && !!rig
  const skeletonStyle = { hideInferred }
  const exportName = (name: string | undefined) => `${(name || 'video').replace(/\.[^.]+$/, '')}${mohoSuffix[bones]}.moho`
  const subject = mode === 'subject'
  const currentAnchors = subject ? subjectAnchors : anchors
  const markSize = subject ? 1 : jointNames.length
  const showMarks = usable && (subject || mode === 'creature')
  const frame = media ? frameAt(time, media.fps, media.frameCount) : 0
  const shown = media ? frameAt(picture, media.fps, media.frameCount) : 0
  const unsaved = subject ? unsavedMarks(subjectList) : anchors.filter(mark => !ranAnchors.includes(mark))
  const removed = subject ? removedMarks(subjectList) : []
  const others = job?.opponentAnchors?.filter(mark => !dropped.includes(mark.frame)) ?? []
  // Kept by either list: leaving the page or the video loses them. A run not yet complete has stored nothing.
  const pending = { ...subjectList, sent: false }
  const changes = unsavedMarks(pending).length + removedMarks(pending).length
    + anchors.filter(mark => !ranAnchors.includes(mark)).length + dropped.length
  // Points placed or moved and not yet saved are lost the same way.
  const touched = !!draft && past.length > 0 && JSON.stringify(past[0]) !== JSON.stringify(draft.points)
  const atRisk = changes > 0 || touched
  const note = rig ? presenceNote(rig.frames[Math.min(frame, rig.frames.length - 1)]) : undefined
  const gaps = useMemo(() => rig ? detectionSpans(rig) : [], [rig])
  const doubts = useMemo(() => rig ? uncertainSpans(rig) : [], [rig])
  const doubt = doubts.find(span => frame >= span.start && frame < span.end)
  const doubtNote = doubt ? `Skeleton unsure here: ${doubt.bones.map(bone => boneLabels[bone] ?? bone).join(', ')}.` : undefined

  useEffect(() => () => action.current?.abort(), [])

  useEffect(() => {
    if (!opened || jobId) return
    const abort = new AbortController()
    loadJob(opened, abort.signal).then(found => {
      if (abort.signal.aborted) return
      setOpenError(null)
      setSubjectList(openList(found))
      setMode(found.status === 'running' && found.mode ? found.mode
        : found.method?.startsWith('LocoTrack') ? 'creature' : found.method?.startsWith('RTMPose') ? 'subject' : 'human')
      setJob(found)
    }).catch((err: unknown) => { if (!abort.signal.aborted) setOpenError(err as Error) })
    return () => abort.abort()
  }, [opened, jobId, retry])

  const title = job?.name
  useEffect(() => { document.title = title ? `${title} · clip2rig` : 'clip2rig' }, [title])

  // A server that is away is asked again until it answers.
  // Each new failure starts the wait again, so a slow answer is not cut short.
  useEffect(() => {
    if (!(openError instanceof Away) && !(rigError.error instanceof Away)) {
      tries.current = 0
      return
    }
    const timer = window.setTimeout(() => { tries.current++; setRetry(value => value + 1) }, retryDelay(tries.current))
    return () => window.clearTimeout(timer)
  }, [openError, rigError])

  useEffect(() => {
    if (!atRisk) return
    const warn = (event: Event) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [atRisk])

  // A removed mark takes its button with it: the focus stays in the list.
  useEffect(() => {
    if (dropped.length && document.activeElement === document.body) restoreOthers.current?.focus()
  }, [dropped.length])

  // Focus follows the marking: onto the video while a draft is open, back to the button after.
  useEffect(() => {
    const active = document.activeElement
    const lost = !active || active === document.body || (active as HTMLButtonElement).disabled
    if (draft) {
      // The video and the controls under it come into view together, from a chip far below too.
      if (!hadDraft.current) root.current?.querySelector('.mark-layer')?.closest('.panel')?.scrollIntoView?.({ block: 'nearest' })
      if (placedByKey.current && draft.points.length === markSize) saveButton.current?.focus()
      else if (lost) {
        root.current?.querySelector<HTMLElement>('.mark-layer')?.focus({ preventScroll: true })
      }
    } else if (hadDraft.current && lost) addButton.current?.focus()
    placedByKey.current = false
    hadDraft.current = !!draft
  }, [draft, markSize])

  useEffect(() => {
    if (!jobId || (status !== 'preparing' && status !== 'running')) return
    const abort = new AbortController()
    let timer: number
    let away = 0
    async function poll() {
      try {
        const next = await loadJob(jobId!, abort.signal)
        if (!abort.signal.aborted) {
          away = 0
          setStuck(false)
          setError('')
          setJob(next)
          if (next.status === 'complete') stored(running.current)
          // the run added its own anchors: the list and its version are of one reading
          if (status === 'running' || status === 'preparing') setSubjectList(state => settled(state, next))
          if (next.status === 'running' || next.status === 'preparing') timer = window.setTimeout(poll, 500)
        }
      } catch (err) {
        if (!abort.signal.aborted) {
          setError(err instanceof Error ? err.message : 'Could not read the progress.')
          if (err instanceof Away) timer = window.setTimeout(poll, retryDelay(away++))
          else setStuck(true)
        }
      }
    }
    timer = window.setTimeout(poll, 350)
    return () => { abort.abort(); window.clearTimeout(timer) }
  }, [jobId, status, follow, stored])

  const live = status === 'preparing' || status === 'running'
  useEffect(() => {
    if (!live) return
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 500)
    return () => window.clearInterval(timer)
  }, [live])

  useEffect(() => {
    if (!rigUrl) return
    const abort = new AbortController()
    loadRig(rigUrl, abort.signal).then(value => {
      if (abort.signal.aborted) return
      setMotion({ url: rigUrl, rig: value })
      setRigError({ url: '' })
    }).catch((err: unknown) => {
      if (!abort.signal.aborted) setRigError({ url: rigUrl, error: err as Error })
    })
    return () => abort.abort()
    // a changed anchor list can change the figure under the same address
  }, [rigUrl, job?.anchorsVersion, retry])

  usePresentedFrames(video, url, (value, seeking) => {
    setPicture(value)
    if (!seeking) setTime(value)
  })

  useEffect(() => playOpening(root.current), [])

  function reset(phase: LoadingPhase) {
    action.current?.abort()
    const next = new AbortController()
    action.current = next
    video.current?.pause()
    setPlaying(false)
    setMediaError('')
    setMotion(null)
    setJob(null)
    setAnchors([])
    setDropped([])
    setSubjectList(noAnchors)
    setDraft(null)
    moveTo(0)
    setError('')
    setStuck(false)
    setUploadError('')
    setBusy(true)
    setLoadingPhase(phase)
    return next
  }

  const discard = () => !atRisk || window.confirm('Marks not run yet will be lost if you open another video. Open anyway?')

  async function selectVideo(file: File) {
    if (!discard()) return
    const request = reset('upload')
    try {
      const next = await upload(file, request.signal)
      if (request.signal.aborted) return
      setJob(next)
      openedAs(`?video=${next.id}`)
      setSubjectList(state => settled(state, next))
      setMode('human')
    } catch (err) {
      if (!request.signal.aborted) setUploadError(err instanceof Error ? err.message : 'Could not upload the video.')
    } finally {
      if (!request.signal.aborted) {
        setBusy(false)
        setLoadingPhase('idle')
      }
    }
  }

  async function startProcessing() {
    if (!usable || !job || locked || draft) return
    // the server refuses a joint that no mark shows: say which, and open a mark to place it
    const unseen = mode === 'creature' && anchors.length
      ? jointNames.findIndex((_, joint) => anchors.every(mark => !mark.points[joint])) : -1
    if (unseen >= 0) {
      video.current?.pause()
      if (media) seek(anchors[0]!.frame / media.fps)
      openDraft(anchors[0]!)
      setWanted(unseen)
      setError(`Joint "${jointNames[unseen]}" is hidden in every mark. Click where it is on the video, save the mark and run again.`)
      return
    }
    setError('')
    setBusy(true)
    setLoadingPhase('starting')
    const request = new AbortController()
    action.current?.abort()
    action.current = request
    try {
      const next = await processJob(job.id, mode, currentAnchors, subjectList.version, request.signal,
        subject && dropped.length ? others : undefined, countedAt(job.media))
      if (request.signal.aborted) return
      setSubjectList(state => settled({ ...state, sent: true }, next))
      running.current = currentAnchors
      if (next.status === 'complete') stored(currentAnchors)
      setJob(next)
      setMotion(null)
    } catch (err) {
      if (request.signal.aborted) return
      setError(err instanceof Error ? err.message : 'Could not start the processor.')
      // a refused list may be an old one: read the stored one and put the user's points back on it
      const now = await loadJob(job.id, request.signal).catch(() => undefined)
      if (!now || request.signal.aborted || now.anchorsVersion === subjectList.version) return
      setSubjectList(state => refreshed(state, now))
      setMotion(null)
      setJob(now)
      setError('The marks changed somewhere else, so nothing was run. Your edits are kept; check them, then press Run tracking.')
    } finally {
      if (!request.signal.aborted) {
        setBusy(false)
        setLoadingPhase('idle')
      }
    }
  }

  function chooseFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0]
    if (file) void selectVideo(file)
    event.currentTarget.value = ''
  }

  // A video can be dropped anywhere: outside a drop zone the browser would open the file and leave the page.
  const open = useRef(selectVideo)
  useEffect(() => { open.current = selectVideo })
  useEffect(() => {
    const files = (event: DragEvent) => event.dataTransfer?.types.includes('Files')
    const over = (event: DragEvent) => {
      if (!files(event)) return
      event.preventDefault()
      setDragging(true)
    }
    const leave = (event: DragEvent) => { if (!event.relatedTarget) setDragging(false) }
    const drop = (event: DragEvent) => {
      if (!files(event)) return
      event.preventDefault()
      setDragging(false)
      const file = event.dataTransfer!.files[0]
      if (file) void open.current(file)
    }
    window.addEventListener('dragover', over)
    window.addEventListener('dragleave', leave)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragover', over)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('drop', drop)
    }
  }, [])

  // A file the server could not read is said beside the button, wherever the page is scrolled.
  const unread = !media && status === 'error' ? job?.error : undefined
  const refusal = uploadError || unread
  const refusalText = useRef<HTMLParagraphElement>(null)
  useEffect(() => { if (refusal) refusalText.current?.scrollIntoView?.({ block: 'nearest' }) }, [refusal])

  const seek = useCallback((target: number) => {
    const player = video.current
    if (!player || !media) return
    setTime(seekFrame(player, frameAt(target, media.fps, media.frameCount), media.fps))
  }, [media])
  const camera = useCamera({ jobIds: media && job && status !== 'preparing' ? [job.id] : [], name: job?.name ?? 'video', time, picture, seek })

  const choice = useExport(status === 'complete' ? `/api/videos/${jobId}` : undefined, camera.stamp)
  const exportScopes = job ? [{ key: job.id, label: job.name, base: `/api/videos/${job.id}`, name: job.name.replace(/\.[^.]+$/, '') }] : []

  function togglePlay() {
    const player = video.current
    if (!player || draft) return
    if (player.paused) {
      if (player.ended) seek(0)
      void player.play().catch(() => setMediaError('The browser cannot play this clip yet.'))
    } else player.pause()
  }

  function switchMode(value: Mode) {
    setMode(value)
    setDraft(null)
    setError('')
  }

  function addMark() {
    if (!media || locked) return
    video.current?.pause()
    seek(frame / media.fps)
    openDraft({ frame, points: [] })
  }

  /** Adds the next joint; once all are there, moves the nearest one. */
  function placePoint(point: Point | null, byKey = false) {
    placedByKey.current = byKey
    if (!draft) return
    const points = [...draft.points]
    if (point && wanted !== null && points[wanted] === null) points[wanted] = point
    else if (points.length < markSize) points.push(point)
    else if (point) {
      const far = (other: Point | null) => other ? Math.hypot(other[0] - point[0], other[1] - point[1]) : Infinity
      const distances = points.map(far)
      points[distances.indexOf(Math.min(...distances))] = point
    }
    setPast([...past, draft.points])
    setDraft({ ...draft, points })
  }

  function openDraft(mark: Anchor) {
    setPast([])
    setWanted(null)
    setDraft(mark)
  }

  function undoPoint() {
    if (!draft || !past.length) return
    setDraft({ ...draft, points: past.at(-1)! })
    setPast(past.slice(0, -1))
  }

  function saveMark() {
    if (!draft || draft.points.length !== markSize) return
    // A moved point is a new one of the user's: the old box and confirmer go. Saving an automatic or confirmed
    // anchor as it is says it is the right person: the server is told, it cannot tell from the list alone.
    const stored = currentAnchors.find(mark => mark.frame === draft.frame)
    const saved: Anchor = stored && String(stored.points) !== String(draft.points) ? { frame: draft.frame, points: draft.points }
      : subject && (stored?.auto || stored?.confirmed) ? { ...draft, auto: undefined, match: undefined, confirmed: 'user' }
        : draft
    if (subject) setSubjectList(state => changeAnchor(state, saved.frame, saved))
    else setAnchors(current => [...current.filter(mark => mark.frame !== saved.frame), saved].sort((a, b) => a.frame - b.frame))
    setDraft(null)
  }

  const currentError = error || mediaError || (unread ? '' : job?.error)
  const isPreparing = status === 'preparing' || loadingPhase === 'upload'
  const isTracking = status === 'running' || loadingPhase === 'starting'
  const isFetchingRig = status === 'complete' && !rig && !currentError && !rigFailed
  const progress = status === 'running' ? Math.round((job?.progress || 0) * 100) : 0
  // The server's word on a run: in the line, or at work. Nothing else on the page says it.
  const place = status === 'running' ? job?.queuePlace : undefined
  const sourceName = job?.name || (loadingPhase === 'upload' ? 'Uploading video...' : openError ? 'Could not open the video' : 'Opening video...')
  const filmLoadingTitle = loadingPhase === 'upload' ? 'Uploading video' : status === 'preparing' ? 'Preparing video' : undefined
  const filmLoadingDetail = loadingPhase === 'upload' ? 'Sending the file to the local processor...' : status === 'preparing' ? 'Normalising frames and audio...' : undefined

  // An upload that failed leaves the list on screen, with the reason beside the button.
  const listing = !opened && !job && loadingPhase !== 'upload'

  return <div className="studio" ref={root} onKeyDown={event => { if (event.key === 'Escape') setDraft(null) }}>
    <a className="skip-link" href="#main">Skip to main content</a>
    <header className="masthead">
      <div className="masthead-inner">
        <a className="brand" href={listAddress()}><span className="logomark" aria-hidden="true"><i /><i /><i /></span>clip2rig</a>
        <span className={`system-state${locked ? ' is-busy' : ''}`}><span />{place ? 'Waiting for a turn' : isTracking ? 'Building skeleton' : isPreparing ? 'Preparing' : 'Runs locally'}</span>
      </div>
    </header>
    <main id="main">
      <section className={`command is-${listing ? 'list' : 'product'}`} data-scene="command" aria-label="Choose video" data-dragging={dragging}>
        <div>
          {listing ? <h1>Films</h1> : <>
            <a className="back" href={listAddress()}>All films</a>
            <h1>{sourceName}</h1>
          </>}
        </div>
        <div className="command-actions">
          <button className={`button ${listing ? 'primary' : 'quiet'}`} type="button" onClick={() => fileInput.current?.click()}>
            {loadingPhase === 'upload' && <span className="spinner is-dark" aria-hidden="true" />}
            {loadingPhase === 'upload' ? 'Uploading...' : 'Add video'}
          </button>
          <input ref={fileInput} className="visually-hidden" type="file" accept="video/*,.mkv,.avi,.mov" onChange={chooseFile} aria-label="Choose a video from this computer" />
          {usable && job && <a className="button secondary" href={`/?people=${job.id}`}>Several people in the video</a>}
          {refusal && <p ref={refusalText} className="error" role="alert">{refusal}</p>}
        </div>
      </section>
      {openError && <Failed error={openError} retry={() => setRetry(value => value + 1)} />}
      {listing && <Suspense><ProductList /></Suspense>}
      {!listing && !openError && <><section className="stage" data-scene="stage" data-vfx="monitor" aria-label="Synced viewer">
        <div className="stage-header">
          {media && <div className="video-meta"><span>{media.width} × {media.height}</span><span>{Number(media.fps.toFixed(2))} FPS</span><span>{media.audio ? 'Has audio' : 'No audio'}</span></div>}
        </div>
        {job && <FilmRate job={job} marked={atRisk || !!draft} onJob={setJob} onError={setError} onSeek={seek} />}
        <div className="monitors">
          <div className="panel">
            <div className="panel-header"><h2>Original video</h2></div>
            <div className="viewer film">
              <Film url={url} media={media} player={video} draft={draft} subject={subject} onPoint={placePoint} onTime={moveTo} onPlaying={setPlaying} muted={muted} loadingTitle={filmLoadingTitle} loadingDetail={filmLoadingDetail}
                filter={filterOn ? videoFilter : undefined}
                overlay={!draft && <>
                  {rig && overlay && <Skeleton rig={rig} frame={Math.min(shown, rig.frames.length - 1)} style={{ ...skeletonStyle, overlay: true }} label="Skeleton over the original video" />}
                  {camera.videoOverlay}
                  {sizingHead && rig && job && <Suspense><HeadSize key={jobId} playing={playing} jobId={job.id} rig={rig} frame={Math.min(shown, rig.frames.length - 1)} slot={headSlot}
                    onSaved={() => { setRetry(value => value + 1); setJob(current => current && { ...current, headSizeNote: undefined }) }}
                    onClose={() => setSizingHead(false)} onSeek={target => seek(target / rig.fps)} /></Suspense>}
                </>} />
            </div>
            {rig && overlay && !draft && <HeldLine people={[{ name: '', rig, frame: Math.min(shown, rig.frames.length - 1) }]} />}
            {sizingHead && <div ref={setHeadSlot} />}
            {!sizingHead && job?.headSizeNote && <p className="head-note" role="status">{job.headSizeNote}</p>}
            {job?.pointsNote && <p className="head-note" role="status">{job.pointsNote}</p>}
            {showMarks && <div className="mark-bar">
              {draft ? <>
            <p><strong>Frame {draft.frame + 1}</strong> · {subject
              ? (draft.points.length ? 'Person chosen; click elsewhere to move' : "Click the person's body on the video")
              : wanted !== null && draft.points[wanted] === null ? `Click the ${jointNames[wanted]!.toLowerCase()} on the video`
                  : jointNames[draft.points.length] ? `Click the ${jointNames[draft.points.length]?.toLowerCase()} on the video` : 'All joints marked'}
              <small id="mark-keys">Keyboard: arrows move the crosshair (Shift: one pixel), Enter places, Esc exits.</small></p>
            <div className="inline-actions">
              <button className="button quiet" type="button" onClick={() => setDraft(null)}>Cancel</button>
              {subject && currentAnchors.some(mark => mark.frame === draft.frame) && (
                <button className="button quiet" type="button" onClick={() => {
                  setSubjectList(state => changeAnchor(state, draft.frame))
                  setDraft(null)
                }}>Delete mark</button>
              )}
              <button className="button quiet" type="button" disabled={!past.length} onClick={undoPoint}>Undo</button>
              {!subject && <button className="button quiet" type="button" disabled={draft.points.length === markSize} onClick={() => placePoint(null)}>Joint hidden</button>}
              <button ref={saveButton} className="button secondary" type="button" disabled={draft.points.length !== markSize} onClick={saveMark}>Save mark</button>
            </div>
              </> : <button ref={addButton} className="button secondary" type="button" disabled={locked} onClick={addMark}>Mark frame {frame + 1}</button>}
            </div>}
          </div>
          <div className="panel">
            <div className="panel-header"><h2>2D skeleton</h2>
              {rig && job?.puppetUrl ? <div className="modes view-switch" role="group" aria-label="Skeleton view">
                <button type="button" aria-pressed={rigView === 'bones'} onClick={() => setRigView('bones')}>Bones</button>
                <button type="button" aria-pressed={rigView === 'puppet'} onClick={() => setRigView('puppet')}>Moho character</button>
              </div> : <span>{rig ? `${rig.bones.length + 1} bones` : place ? 'Waiting' : isTracking ? `${progress}%` : isPreparing ? 'Processing' : 'Output'}</span>}
            </div>
            <div className="viewer bone-view">
              {rig ? <>
                {rigView === 'puppet' && job?.puppetUrl
                  ? <PuppetFilm src={job.puppetUrl} time={time} playing={playing} fps={rig.fps} />
                  : <Skeleton rig={rig} frame={Math.min(frame, rig.frames.length - 1)} style={skeletonStyle} />}
                {(note ?? doubtNote) && <div className="viewer-note" role="status">{note ?? doubtNote}</div>}
                <div className="sync-sweep" data-moment="result" key={rigUrl} aria-hidden="true" />
              </> : place ? (
                <LoadingState variant="rig" waiting title="Waiting for a turn" detail={waitingLine(place, job!.queueBehind)} />
              ) : isTracking ? (
                <LoadingState
                  variant="rig"
                  title="Building motion"
                  detail={status === 'running' ? workingLine(job!) : 'Sending request...'}
                  progress={progress}
                />
              ) : isPreparing ? (
                <LoadingState
                  variant="rig"
                  title={loadingPhase === 'upload' ? 'Receiving video' : 'Preparing video'}
                  detail="Normalising frames and audio..."
                  indeterminate
                />
              ) : isFetchingRig ? (
                <LoadingState
                  variant="rig"
                  title="Loading 2D skeleton"
                  detail="Loading motion data..."
                  indeterminate
                />
              ) : (
                <div className="viewer-empty">The skeleton appears after processing</div>
              )}
            </div>
          </div>
        </div>
        <div className="overlay-tools" role="group" aria-label="Skeleton filters on the video">
          <button type="button" className="toggle" aria-pressed={overlay} disabled={!rig} onClick={() => setOverlay(value => !value)}>Skeleton on video</button>
          <div className="modes" role="group" aria-label="Jitter filter level">
            <span className="modes-label">Jitter filter</span>
            {smoothLevels.map(level => (
              <button type="button" key={level.value} aria-pressed={smooth === level.value} disabled={status !== 'complete'} onClick={() => setSmooth(level.value)}>{level.label}</button>
            ))}
          </div>
          <button type="button" className="toggle" aria-pressed={sizingHead} disabled={!rig || !!draft}
            onClick={() => { video.current?.pause(); setSizingHead(value => !value) }}>Fix head size</button>
          <button type="button" className="toggle" aria-pressed={hideInferred} disabled={!rig} onClick={() => setHideInferred(value => !value)}>Measured joints only</button>
          {camera.tools}
          <div className="modes" role="group" aria-label="Original video filter">
            <button type="button" className="modes-switch" aria-pressed={filterOn} disabled={!media} onClick={() => setFilterOn(value => !value)}>Video filter</button>
            {videoFilters.map(item => (
              <button type="button" key={item.value} aria-pressed={filterOn && videoFilter === item.value} disabled={!media}
                onClick={() => { setVideoFilter(item.value); setFilterOn(true) }}>{item.label}</button>
            ))}
          </div>
          {rig && bones !== 'measured' && <span className="overlay-note">{bones === 'fixed' ? 'Fixed bones scale with the camera in the preview. In the exported file only the neck-to-head bone keeps its measured length' : 'In the preview, bones get shorter when a limb points at the camera'}.</span>}
        </div>
        <div className="transport" aria-label="Playback controls">
          <button className="play" onClick={togglePlay} disabled={!media || !!draft} type="button" aria-label={playing ? 'Pause' : 'Play video'}><span className={playing ? 'pause-icon' : 'play-icon'} aria-hidden="true" /></button>
          <div className="clock">{formatTime(media ? frame / media.fps : 0)} <span>/ {formatTime(media?.duration || 0)}</span></div>
          <div className="seek">
            <input type="range" disabled={!media || !!draft} aria-label="Playback position" min={0} max={media ? media.frameCount - 1 : 1}
              value={frame} aria-valuetext={`Frame ${frame + 1}`}
              style={{ '--playhead': `${media ? frame / media.frameCount * 100 : 0}%` } as CSSProperties}
              onChange={e => { if (media) seek(e.currentTarget.valueAsNumber / media.fps) }} />
            {rig && doubts.length > 0 && <div className="seek-marks" aria-hidden="true">
              {doubts.map(span => <span key={span.start} style={{
                left: `${span.start / rig.frames.length * 100}%`,
                width: `${(span.end - span.start) / rig.frames.length * 100}%`,
              }} />)}
            </div>}
          </div>
          <button className="button sound" type="button" aria-pressed={muted} disabled={!media?.audio} onClick={() => setMuted(value => !value)}>
            {muted ? 'Unmute' : 'Mute'}
          </button>
        </div>
        {camera.timeline}
        {rig && gaps.length > 0 && <details className="detection-gaps" key={jobId}>
          <summary>Ranges with missing data ({gaps.length})</summary>
          <div className="detection-timeline" aria-hidden="true">
            {gaps.map(gap => <span key={gap.start} data-reason={gap.reason} style={{
              left: `${gap.start / rig.frames.length * 100}%`,
              width: `${(gap.end - gap.start) / rig.frames.length * 100}%`,
            }} />)}
          </div>
          <ul className="detection-gap-list">
            {gaps.map(gap => <li key={gap.start}>
              <button type="button" className="anchor-chip" data-reason={gap.reason}
                disabled={!!draft} aria-current={frame >= gap.start && frame < gap.end ? 'time' : undefined}
                onClick={() => { video.current?.pause(); seek(gap.start / rig.fps) }}>
                <span>{formatTime(gap.start / rig.fps)} to {formatTime(gap.end / rig.fps)}</span>
                <span>{detectionLabels[gap.reason]}</span>
              </button>
            </li>)}
          </ul>
        </details>}
        {rig && doubts.length > 0 && <details className="detection-gaps uncertain-gaps" key={`doubt-${jobId}`}>
          <summary>Ranges with unsure skeleton ({doubts.length})</summary>
          <ul className="detection-gap-list">
            {doubts.map(span => <li key={span.start}>
              <button type="button" className="anchor-chip" data-reason="uncertain"
                disabled={!!draft} aria-current={frame >= span.start && frame < span.end ? 'time' : undefined}
                onClick={() => { video.current?.pause(); seek(span.start / rig.fps) }}>
                <span>{formatTime(span.start / rig.fps)} to {formatTime(span.end / rig.fps)}</span>
                <span>{span.bones.map(bone => boneLabels[bone] ?? bone).join(', ')}</span>
              </button>
            </li>)}
          </ul>
        </details>}
      </section>
      {camera.section}
      <section className="tracking" data-scene="tracking" aria-label="Tracking setup">
        <div className="tracking-main">
          <div>
            <h2>Build motion</h2>
            <p>{status === 'complete' ? `${media?.frameCount || 0} frames · ${job?.method || 'Finished'}` : 'Choose how to track joints in this video.'}</p>
            <RigNotices job={job} rig={rig} />
            {rig?.quality && rig.quality.visibleFrames < rig.frames.length && (
              <p>Skeleton shown in {rig.quality.visibleFrames}/{rig.frames.length} frames. A faded skeleton means the pose is held where data is missing.</p>
            )}
          </div>
          <div className="tracking-actions">
            <div className="modes" role="group" aria-label="Tracking mode">
              <button type="button" aria-pressed={mode === 'human'} onClick={() => switchMode('human')} disabled={locked}>Human</button>
              <button type="button" aria-pressed={subject} onClick={() => switchMode('subject')} disabled={locked}>Lock person</button>
              <button type="button" aria-pressed={mode === 'creature'} onClick={() => switchMode('creature')} disabled={locked}>Character</button>
            </div>
            <div className="modes" role="group" aria-label="Bone length">
              {boneModes.map(item => <button type="button" key={item.value} aria-pressed={bones === item.value} onClick={() => setBones(item.value)}>{item.label}</button>)}
            </div>
            <ModeAnchors subject={subject} stored={subjectList.base.length} listed={subjectAnchors}
              removed={job?.removedAnchors ?? []} restore={missing => setSubjectList(state => restored(state, missing))} />
            <button className="button secondary" type="button" onClick={() => void startProcessing()} disabled={!usable || locked || !!draft || (showMarks && !currentAnchors.length) || (subject && !!subjectList.both.length)}>
              {isTracking && !place && <span className="spinner" aria-hidden="true" />}
              {place ? 'Waiting...' : isTracking ? 'Processing...' : 'Run tracking'}
            </button>
          </div>
        </div>
        <ExportMenu choice={choice} scopes={exportScopes} options={{ smooth, bones }} ready={canExport} seek={seek}
          legacy={job ? {
            url: motionUrl(job.mohoUrl, bones, smooth, withVector, videoCamera),
            filename: exportName(job.name),
            tools: <>
              <button type="button" className="toggle-chip" aria-pressed={withVector} onClick={() => setWithVector(value => !value)}
                title="Add a stick-figure Vector layer bound to each bone">Include vector art</button>
              {bones !== 'measured' && <button type="button" className="toggle-chip" aria-pressed={videoCamera} onClick={() => setVideoCamera(value => !value)}
                title="On: the video's near and far become camera zoom keyframes, so the character sits where it is in the video frame. Off: one character size, still camera.">Camera follows video</button>}
            </>,
          } : { url: '', filename: '', tools: null }} />
        {/* A camera of a video nobody is rigged in is checked by itself. */}
        {!canExport && job && camera.follow && <Suspense><Extra base={`/api/videos/${job.id}`} query="scope=camera" /></Suspense>}
        {showMarks && !draft && <div className="anchor-tools">
          <p>{changes > 0 && <strong className="unsaved-note">Unsaved mark changes: {changes}. Press Run tracking to save. </strong>}{subject
            ? "Pick one point on the person's body in each shot you want tracked."
            : anchors.length ? `${anchors.length} ${anchors.length === 1 ? 'mark' : 'marks'} · add marks where the pose changes or is hidden` : 'Pause on a frame showing the whole body, then mark 7 joints.'}</p>
          <div className="inline-actions">
            {currentAnchors.map(anchor => <button className={`anchor-chip${anchor.auto ? ' is-auto' : ''}${unsaved.includes(anchor) ? ' is-unsaved' : ''}`} type="button" key={anchor.frame}
              title={anchor.auto ? `Mark placed automatically in an unmarked shot (match ${anchor.match ?? '?'}). Click to see it; delete it if wrong.` : undefined} onClick={() => {
              video.current?.pause()
              if (media) seek(anchor.frame / media.fps)
              openDraft(anchor)
            }}>{anchor.auto ? `Auto ${anchor.frame + 1}` : anchor.frame + 1}</button>)}
            {removed.map(anchor => <button className="anchor-chip is-removed" type="button" key={anchor.frame}
              onClick={() => setSubjectList(state => changeAnchor(state, anchor.frame, anchor))}>Restore mark {anchor.frame + 1}</button>)}
            {subject && others.map(mark => <span className="chip-pair" key={`other-${mark.frame}`}>
              <button className="anchor-chip is-other" type="button" title="Mark of the other person. Click to see that frame." onClick={() => {
                video.current?.pause()
                if (media) seek(mark.frame / media.fps)
                video.current?.scrollIntoView?.({ block: 'nearest' })
              }}>Other {mark.frame + 1}</button>
              <button className="anchor-chip is-other" type="button" aria-label={`Delete the other person's mark at frame ${mark.frame + 1}`}
                onClick={() => setDropped(frames => [...frames, mark.frame])}>×</button>
            </span>)}
            {subject && dropped.length > 0 && <button ref={restoreOthers} className="anchor-chip is-removed" type="button" onClick={() => setDropped([])}>Restore the other person's marks</button>}
          </div>
        </div>}
        {subject && others.length > 0 && !currentAnchors.length && <p role="status">There are marks of the other person: mark your person or delete those marks before running.</p>}
        {job?.sceneWarning && <p className="error" role="alert">{job.sceneWarning}</p>}
        {subject && <ChangedAnchors both={subjectList.both}
          choose={(item, theirs) => setSubjectList(state => changeAnchor(state, item.frame,
            theirs ? item.theirs : state.list.find(mark => mark.frame === item.frame)))} />}
        {currentError && <p className="error" role="alert">{currentError}</p>}
        {stuck && <button type="button" className="button secondary" onClick={() => { setStuck(false); setFollow(value => value + 1) }}>Try again</button>}
        {rigFailed && <Failed error={rigError.error} retry={() => setRetry(value => value + 1)} />}
      </section>
      {media && jobId && status !== 'preparing' && <Suspense><CleanVideo key={jobId} id={jobId}
        seek={value => { video.current?.pause(); seek(value); video.current?.scrollIntoView({ block: 'center' }) }} /></Suspense>}
      {job?.stopped && <StoppedRequests stopped={job.stopped} changed={() => void loadJob(job.id, new AbortController().signal).then(next => {
        setJob(next)
        setSubjectList(state => settled(state, next))
      }).catch((err: unknown) => setError(err instanceof Error ? err.message : 'Could not read the video.'))} />}
      {job?.stages && job.stages.length > 0 && <PipelineView stages={job.stages} now={now} />}
      </>}
      {!listing && <footer><span>{media ? `Frame ${frame + 1} / ${media.frameCount}` : 'Waiting for video'}</span><span>2D skeleton and camera</span></footer>}
    </main>
  </div>
}
