import { reach } from '@/lib/away'

export type Mode = 'human' | 'creature' | 'subject'
export type Point = [number, number]
export type Anchor = { frame: number; points: Array<Point | null>; box?: number[]; auto?: boolean; match?: number; confirmed?: 'user' | 'agent' }
export type Media = { width: number; height: number; fps: number; frameCount: number; duration: number; audio: boolean
  /** The video looks like a film stored at a higher rate; a person decides. In the
   * parts looked at, `moving` stretches seem to hold movement at the full rate, the first ones `at` seconds. */
  filmRate?: { fps: number; repeated: number; moving: number; at: number[] }
  /** Set once the video is stored at the film's rate. */
  cadence?: { originalFps: number; fps: number }
  /** How often the rate was changed. */
  rateGeneration?: number }
export type StageStatus = 'pending' | 'running' | 'done' | 'error' | 'skipped'
export type Stage = {
  key: string
  label: string
  status: StageStatus
  progress: number
  detail?: string | null
  startedAt?: number | null
  endedAt?: number | null
  /** Frames done and frames in all, of a pass over the video. */
  count?: [number, number] | null
  /** Seconds that pass still needs, once it has gone on a while. */
  left?: number | null
}
export type Job = {
  id: string
  name: string
  status: 'uploading' | 'preparing' | 'ready' | 'running' | 'complete' | 'error'
  progress: number
  media?: Media
  /** Its place among the runs that wait, 1 next. */
  queuePlace?: number
  /** What the line is at while this one waits. */
  queueBehind?: string
  /** What the run under way was asked as. */
  mode?: Mode
  /** Requests that could not be finished, kept until they are run again or thrown away. */
  stopped?: Stopped[]
  /** What a run under way waits for, such as a full graphics card. */
  note?: string
  error?: string | null
  method?: string
  subjectAnchors?: Anchor[]
  /** Which reading of the anchors this is; sent back with a run so that an old list is refused. */
  /** Why head size marks are gone, until new ones are set. */
  headSizeNote?: string
  /** Joint points a person set that a new run dropped, in words. */
  pointsNote?: string
  anchorsVersion?: string
  /** Set while the rig still shows someone who was given to another character. */
  /** The frame rate can still be changed: nothing that counts frames was made. */
  rateOpen?: boolean
  outOfDate?: { reason: string; frames: number[] }
  puppetHidden?: boolean
  /** A movie of an earlier rig was put away and none of this one exists. */
  puppetSetAside?: boolean
  /** The other fighter's marks; a run keeps them unless it sends a new list. */
  opponentAnchors?: Anchor[]
  /** The subject anchors a run in another mode removed. */
  removedAnchors?: Anchor[]
  /** Shots a cast answer said the subject is not in. */
  notHere?: [number, number][]
  agentNotHere?: [number, number][]
  stages?: Stage[]
  /** A broken scene file may concern this video: its export and next run may miss the scene. */
  sceneWarning?: string
  videoUrl: string
  rigUrl: string
  mohoUrl: string
  /** Movie of a character rigged on these bones in Moho, when one was rendered. */
  puppetUrl?: string
}
export type Joint = { x: number; y: number; status: string }
type RigFrame = {
  joints: Record<string, Joint>
  available?: boolean
  /** Why a frame holds nobody, where the server knows. */
  unavailableReason?: string
  scale?: number
  subjectPresence?: 'tracked' | 'recovered' | 'lost_track' | 'out_of_view' | 'unconfirmed'
  /** Bones (named by their end joint) the hardening step doubts on this frame. */
  uncertain?: string[]
  /** Middle of the head from the neck, and the head's radius, in video pixels. */
  headOffset?: [number, number]
  /** "inferred": the head was filled from the person's usual one; "missing": it is outside the picture. */
  headState?: string
  headRadius?: number
  /** Bones (named by their end joint) to draw as a guess: not read from the video. */
  /** Without a pose of its own: whether the held one is drawn (the server's answer). */
  drawn?: boolean
  /** The body here is another member's: never drawn. */
  heldByOther?: boolean
  /** A frame of a longer absence: not shown before a rebuild and stays so. */
  keptAbsent?: boolean
  drawAsGuess?: string[]
}
export type Rig = {
  fps: number
  width: number
  height: number
  bones: Array<[string, string]>
  frames: RigFrame[]
  quality?: { visibleFrames: number; trackedFrames: number }
  cuts?: number[]
}

const presenceCache = new WeakMap<Rig, Uint8Array>()

/** Whether a shot has a usable pose to reference when drawing a held pose. */
export function shotPresence(rig: Rig): Uint8Array {
  const cached = presenceCache.get(rig)
  if (cached) return cached
  const count = rig.frames.length
  const edges = [0, ...(rig.cuts ?? []).filter(cut => cut > 0 && cut < count), count]
  const presence = new Uint8Array(count)
  for (let shot = 0; shot + 1 < edges.length; shot++) {
    const start = edges[shot]!
    const end = edges[shot + 1]!
    let seen = false
    for (let index = start; index < end && !seen; index++) seen = rig.frames[index]?.available !== false
    if (seen) presence.fill(1, start, end)
  }
  presenceCache.set(rig, presence)
  return presence
}

/** Whether most of a shot lies in the stretches: a later run may cut a frame or two elsewhere. */
export function mostlyIn([start, end]: [number, number], stretches: [number, number][] = []) {
  const shared = stretches.reduce((sum, [from, to]) => sum + Math.max(0, Math.min(end, to) - Math.max(start, from)), 0)
  return shared * 2 > end - start
}

/** Shots of half a second or more in which the subject was never followed; end not included.
 * notHere: shots a person said the subject is not in. */
export function unfoundShots(rig: Rig, notHere: [number, number][] = []): [number, number][] {
  if (!rig.frames.some(frame => frame.subjectPresence)) return []
  const count = rig.frames.length
  const edges = [0, ...(rig.cuts ?? []).filter(cut => cut > 0 && cut < count), count]
  return edges.slice(1).flatMap((end, shot): [number, number][] => {
    const start = edges[shot]!
    const followed = rig.frames.slice(start, end)
      .some(frame => frame.subjectPresence === 'tracked' || frame.subjectPresence === 'recovered')
    return followed || mostlyIn([start, end], notHere) || end - start < rig.fps * .5 ? [] : [[start, end]]
  })
}

/** Stretches a rig hides on purpose, with what the pipeline says about them; end not included. */
export function hiddenSpans(rig: Rig) {
  const found: { start: number; end: number; reason: string }[] = []
  rig.frames.forEach(({ unavailableReason: reason }, index) => {
    if (!reason) return
    const last = found.at(-1)
    if (last?.end === index && last.reason === reason) last.end++
    else found.push({ start: index, end: index + 1, reason })
  })
  return found
}

export function presenceNote(frame: RigFrame | undefined): string | undefined {
  if (frame?.subjectPresence === 'out_of_view') return 'The person seems to have left the frame.'
  if (frame?.available !== false) return undefined
  // Hidden on purpose: the pipeline says why.
  if (frame.unavailableReason) return frame.unavailableReason
  if (frame.subjectPresence === 'lost_track') return 'A second pass found signs of the person. This range is still not tracked.'
  if (frame.subjectPresence === 'tracked' || frame.subjectPresence === 'recovered') {
    return 'The person is tracked, but too few joints were read reliably.'
  }
  return 'Not known whether the person is still in the frame.'
}

export const detectionLabels = {
  lost: 'Track lost',
  pose: 'Missing joints',
  absent: 'Out of frame',
  unknown: 'Unknown',
}
type DetectionSpan = { start: number; end: number; reason: keyof typeof detectionLabels }

export function detectionSpans(rig: Rig): DetectionSpan[] {
  const cuts = new Set(rig.cuts)
  const spans: DetectionSpan[] = []
  for (const [index, frame] of rig.frames.entries()) {
    if (frame.available !== false && frame.subjectPresence !== 'out_of_view') continue
    const presence = frame.subjectPresence
    const reason = presence === 'out_of_view' ? 'absent' : presence === 'lost_track' ? 'lost'
      : presence === 'tracked' || presence === 'recovered' ? 'pose' : 'unknown'
    const last = spans.at(-1)
    if (last && last.end === index && last.reason === reason && !cuts.has(index)) last.end++
    else spans.push({ start: index, end: index + 1, reason })
  }
  return spans
}
/** A frame is uncertain when at least this many bones are (motion_harden.UNCERTAIN_FRAME_BONES). */
export const UNCERTAIN_FRAME_BONES = 3
// Uncertain stretches closer than this are shown as one; shorter ones are
// left out (the hardening already bridges a few doubtful frames). On Gone this
// turns 339 flickering marks into 70 stretches worth a look.
const UNCERTAIN_JOIN_SECONDS = .25
const UNCERTAIN_MIN_SECONDS = .2
type UncertainSpan = { start: number; end: number; bones: string[] }

/** Stretches of visible frames whose skeleton the hardening step doubts, with
 * the bones doubted most often in each. Only the fixed rig carries these. */
export function uncertainSpans(rig: Rig): UncertainSpan[] {
  const spans: Array<UncertainSpan & { counts: Map<string, number> }> = []
  const cuts = new Set(rig.cuts)
  const join = Math.max(1, Math.round(rig.fps * UNCERTAIN_JOIN_SECONDS))
  const shortest = Math.max(1, Math.round(rig.fps * UNCERTAIN_MIN_SECONDS))
  for (const [index, frame] of rig.frames.entries()) {
    const doubted = frame.uncertain ?? []
    if (frame.available === false || doubted.length < UNCERTAIN_FRAME_BONES) continue
    const last = spans.at(-1)
    const joins = last && index - last.end < join
      && ![...cuts].some(cut => cut > last.start && cut <= index)
    const span = joins ? last : { start: index, end: index + 1, bones: [], counts: new Map<string, number>() }
    if (!joins) spans.push(span)
    span.end = index + 1
    for (const bone of doubted) span.counts.set(bone, (span.counts.get(bone) ?? 0) + 1)
  }
  return spans.filter(span => span.end - span.start >= shortest).map(({ start, end, counts }) => ({
    start, end, bones: [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([bone]) => bone),
  }))
}

export const boneLabels: Record<string, string> = {
  neck: 'torso', nose: 'head', left_shoulder: 'left shoulder', right_shoulder: 'right shoulder',
  left_elbow: 'left upper arm', right_elbow: 'right upper arm', left_front_paw: 'left forearm', right_front_paw: 'right forearm',
  left_hip: 'left hip', right_hip: 'right hip', left_knee: 'left thigh', right_knee: 'right thigh',
  left_hind_paw: 'left shin', right_hind_paw: 'right shin',
}

export type SmoothLevel = 0 | 1 | 2 | 3
export const smoothLevels: Array<{ value: SmoothLevel; label: string }> = [
  { value: 0, label: 'Off' }, { value: 1, label: 'Light' }, { value: 2, label: 'Medium' }, { value: 3, label: 'Strong' },
]
export const defaultSmooth: SmoothLevel = 2

/** How long bones are drawn: shorter when a limb points at the camera, one length, or as measured. */
export type BoneMode = 'foreshortened' | 'fixed' | 'measured'
export const boneModes: Array<{ value: BoneMode; label: string }> = [
  { value: 'foreshortened', label: 'Foreshortened' }, { value: 'fixed', label: 'Fixed' }, { value: 'measured', label: '2D stretch' },
]
/** Same query for the preview rig and the .moho download, so both carry one filter. */
export function motionUrl(base: string, bones: BoneMode, smooth: SmoothLevel, vector = true, videoCamera = true): string {
  const query = new URLSearchParams({ smooth: String(smooth) })
  if (bones === 'foreshortened') query.set('bones', bones)
  else query.set('fixed', bones === 'fixed' ? '1' : '0')
  // Bones of one true length put the subject's distance into Moho camera zoom keys unless
  // the character should stay at one size on a still stage.
  if (bones !== 'measured' && !videoCamera) query.set('framing', 'stage')
  // The .moho carries a vector stick figure bound to the bones unless asked not to.
  if (!vector) query.set('vector', '0')
  return `${base}?${query.toString()}`
}

export const jointNames = ['Nose / head', 'Neck', 'Hips', 'Right hand', 'Left hand', 'Right foot', 'Left foot']

function object(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

export async function request(url: string, options?: RequestInit): Promise<unknown> {
  const away = 'Cannot reach the video processor.'
  const response = await reach(url, options, away)
  const data: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(object(data) && typeof data.error === 'string' ? data.error
    : response.status === 404 ? 'Not found. It may have been cleaned up.' : away)
  return data
}

function asJob(value: unknown): Job {
  const states = ['uploading', 'preparing', 'ready', 'running', 'complete', 'error']
  if (!object(value) || typeof value.id !== 'string' || typeof value.name !== 'string'
      || typeof value.status !== 'string' || !states.includes(value.status)
      || typeof value.progress !== 'number' || typeof value.videoUrl !== 'string'
      || typeof value.rigUrl !== 'string' || typeof value.mohoUrl !== 'string') {
    throw new Error('The server returned invalid video information.')
  }
  if (value.media && (!object(value.media) || typeof value.media.audio !== 'boolean'
      || !['width', 'height', 'fps', 'frameCount', 'duration'].every((key) => {
        const field = (value.media as Record<string, unknown>)[key]
        return typeof field === 'number' && Number.isFinite(field) && field > 0
      }))) {
    throw new Error('Invalid video properties.')
  }
  if (value.stages !== undefined && !(Array.isArray(value.stages) && value.stages.every(isStage))) {
    throw new Error('Invalid pipeline progress.')
  }
  return value as Job
}

const stageStates = ['pending', 'running', 'done', 'error', 'skipped']

function isStage(value: unknown): value is Stage {
  return object(value) && typeof value.key === 'string' && typeof value.label === 'string'
    && typeof value.status === 'string' && stageStates.includes(value.status)
    && typeof value.progress === 'number' && Number.isFinite(value.progress)
}

export const minutes = (seconds: number) => seconds < 60 ? 'under 1 minute' : `about ${Math.round(seconds / 60)} min`

export const waitingLine = (place: number, behind?: string | null) =>
  `Place ${place} in the queue${behind ? `, now running: ${behind}` : ''}`

/** What a run that is being made is at, as the server counts it. */
export function workingLine({ note, stages }: Job): string {
  if (note) return note
  const step = stages?.find(stage => stage.status === 'running')
  if (!step) return 'Starting...'
  const at = [step.label, step.count?.join('/')].filter(Boolean).join(' ')
  return step.left != null ? `${at} · this step: ${minutes(step.left)} left` : at
}

/** Seconds as "45 s" or "3 min 05 s". */
export function formatDuration(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds))
  if (whole < 60) return `${whole} s`
  return `${Math.floor(whole / 60)} min ${String(whole % 60).padStart(2, '0')} s`
}

/** outdated: newer marks were run since, so it can only be thrown away. name: of an upload. */
export type Stopped = { id: string; kind: string; reason: string; outdated?: boolean; name?: string }

export type VideoFilter = 'dim' | 'mono' | 'contrast'
export const videoFilters: Array<{ value: VideoFilter; label: string }> = [
  { value: 'dim', label: 'Darken' }, { value: 'mono', label: 'Black and white' }, { value: 'contrast', label: 'Contrast' },
]

export async function upload(file: File, signal?: AbortSignal) {
  return asJob(await request('/api/videos', {
    method: 'POST',
    body: file,
    headers: { 'Content-Type': file.type || 'application/octet-stream', 'X-Video-Name': encodeURIComponent(file.name) },
    signal,
  }))
}

export async function loadJob(id: string, signal: AbortSignal) {
  return asJob(await request('/api/videos/' + id, { signal, cache: 'no-store' }))
}

/** The rate to say with marks, on a video whose rate can have changed since the page read it. */
export const countedAt = (media?: Media) => media?.filmRate || media?.cadence || media?.rateGeneration ? media.fps : undefined

export async function processJob(id: string, mode: Mode, anchors: Anchor[], anchorsVersion?: string, signal?: AbortSignal, opponentAnchors?: Anchor[], fps?: number) {
  return asJob(await request('/api/videos/' + id + '/track', {
    method: 'POST',
    body: JSON.stringify({ mode, by: 'user', anchors, anchorsVersion, opponentAnchors, fps }),
    headers: { 'Content-Type': 'application/json' },
    signal,
  }))
}

export async function takeFilmRate(id: string, rate: 'film' | 'file') {
  return asJob(await request('/api/videos/' + id + '/film-rate', {
    method: 'POST', body: JSON.stringify({ rate }), headers: { 'Content-Type': 'application/json' },
  }))
}

export async function cancelFilmRate(id: string) {
  await request('/api/videos/' + id + '/film-rate', { method: 'DELETE' })
}

export async function loadRig(url: string, signal: AbortSignal) {
  const value = await request(url, { signal, cache: 'no-store' })
  if (!object(value) || typeof value.fps !== 'number' || value.fps <= 0
      || typeof value.width !== 'number' || typeof value.height !== 'number'
      || !Array.isArray(value.bones) || !Array.isArray(value.frames) || value.frames.length === 0) {
    throw new Error('Invalid motion data.')
  }
  return value as Rig
}

export function formatTime(t: number): string {
  const centiseconds = Math.max(0, Math.floor(t * 100))
  const mins = Math.floor(centiseconds / 6000)
  const secs = Math.floor(centiseconds / 100) % 60
  return [mins, secs].map(n => String(n).padStart(2, '0')).join(':') + '.' + String(centiseconds % 100).padStart(2, '0')
}

/** Several subject jobs of one video shown together, one ID (P1, P2, ...) per person. */
export type Scene = {
  id: string
  name: string
  videoUrl: string
  members: { id: string; job: string; label: string; rigUrl: string; mohoUrl: string; headSizeNote?: string }[]
  /** Pointing at who is where: questions for a person, shots whose answers nobody looked at yet. */
  questions?: unknown[]
  toCheck?: number[]
  /** A person's pointed answers that nothing was tracked from yet. */
  waitingAnswers?: { label: string }[]
  /** What was made before a shot change was added or taken back. */
  stale?: { label: string }[]
  staleCamera?: { frames: number[] }
}

/** What still waits after pointing, in one plain sentence each; nothing when nothing does. */
export function sceneNotes(scene: Scene): string[] {
  const notes: string[] = []
  if (scene.questions?.length) notes.push(`Open "who is where" questions by shot, waiting for a person: ${scene.questions.length}.`)
  if (scene.waitingAnswers?.length) notes.push(`The answers for ${scene.waitingAnswers.map(item => item.label).join(', ')} are not tracked yet: run rigctl.py point-answer ${scene.id} --run --person.`)
  if (scene.toCheck?.length) notes.push(`Shots with agent answers not reviewed yet, so not tracked: ${scene.toCheck.length}.`)
  if (scene.stale?.length) notes.push(`The skeletons of ${scene.stale.map(item => item.label).join(', ')} were made before the cuts were corrected: track again.`)
  if (scene.staleCamera) notes.push('The camera was solved before the cuts were corrected: solve it again.')
  return notes
}
function asScene(value: unknown): Scene {
  if (!object(value) || typeof value.id !== 'string' || typeof value.name !== 'string'
      || typeof value.videoUrl !== 'string' || !Array.isArray(value.members)
      || !value.members.every(m => object(m) && typeof m.id === 'string' && typeof m.label === 'string'
        && typeof m.rigUrl === 'string' && typeof m.job === 'string')) {
    throw new Error('The server returned an invalid scene.')
  }
  return value as Scene
}

export async function loadScene(id: string, signal?: AbortSignal): Promise<Scene> {
  return asScene(await request('/api/scenes/' + encodeURIComponent(id), { signal, cache: 'no-store' }))
}

/** A scene the server is making, or one that still misses somebody. */
export type Build = { id: string; video: string; scene: string | null; name: string; finished: boolean; pending: boolean
  people: { job: string; name: string; frame: number; point: Point; chooseAgain?: boolean; state: 'waiting' | 'running' | 'done' | 'failed'; progress: number; error: string | null
    place?: number | null; behind?: string | null; note?: string | null
    /** The step under way, how far its pass over the frames is and the seconds it still needs. */
    stage?: string | null; count?: string | null; left?: number | null }[] }

/** video: all of that video's, finished ones too; without it, the unfinished ones. */
export async function loadBuilds(video?: string, signal?: AbortSignal): Promise<Build[]> {
  const data = await request('/api/scene-builds' + (video ? `?video=${encodeURIComponent(video)}` : ''), { signal, cache: 'no-store' })
  if (!object(data) || !Array.isArray(data.builds)) throw new Error('Could not read the scene build.')
  return data.builds as Build[]
}

/** A pose held over a short gap: drawn as a guess, as the film draws it. */
export const shortHold = (pose: RigFrame | undefined) => pose?.available === false && !!pose.drawn && !pose.heldByOther

/** Where to draw the head circle, in video pixels; null on rigs without a head point. */
export function headCircle(pose: { joints: Record<string, Joint>; headOffset?: [number, number]; headRadius?: number; headState?: string }) {
  const neck = pose.joints.neck
  if (!neck || !pose.headOffset || !pose.headRadius) return null
  return { x: neck.x + pose.headOffset[0], y: neck.y + pose.headOffset[1], radius: pose.headRadius, status: neck.status === 'tracked' && pose.headState ? pose.headState : neck.status, neck }
}

/** The neck line's far end: the head circle's edge. Null when the neck is inside the circle. */
export function headStem({ neck, ...circle }: NonNullable<ReturnType<typeof headCircle>>): Joint | null {
  const x = neck.x - circle.x
  const y = neck.y - circle.y
  const distance = Math.hypot(x, y)
  if (distance <= circle.radius) return null
  const reach = circle.radius / distance
  return { x: circle.x + x * reach, y: circle.y + y * reach, status: neck.status }
}
