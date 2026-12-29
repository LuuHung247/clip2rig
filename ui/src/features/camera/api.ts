/** The camera API of docs/camera/SPEC.md, validated before the page trusts it. */
import { reach } from '@/lib/away'
import { confidences, kinds, worldMethods } from './types'
import type { CameraDoc, CameraStatus, ExportFormat } from './types'

const BAD_DATA = 'The server returned an invalid camera.'

const object = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const numbers = (value: unknown, length: number) => Array.isArray(value) && value.length === length && value.every(finite)

const isPlanar = (value: unknown) => value === null
  || (object(value) && ['x', 'y', 'scale', 'roll'].every(key => finite(value[key])) && value.scale !== 0)

const isFrame = (value: unknown) => object(value) && finite(value.frame) && numbers(value.position, 3)
  && numbers(value.rotation, 4) && finite(value.fovY) && isPlanar(value.planar)

const isTransition = (value: unknown) => value === undefined
  || (object(value) && finite(value.in) && finite(value.out) && value.in >= 0 && value.out >= 0)

const isWorld = (value: unknown) => value === undefined
  || (object(value) && finite(value.group) && finite(value.scale) && value.scale > 0
    && numbers(value.rotation, 4) && numbers(value.position, 3)
    && worldMethods.some(method => method === value.method) && confidences.some(level => level === value.confidence))

function isShot(value: unknown) {
  return object(value) && finite(value.index) && finite(value.start) && finite(value.end)
    && kinds.some(kind => kind === value.kind) && confidences.some(level => level === value.confidence)
    && Array.isArray(value.warnings) && value.warnings.every(item => typeof item === 'string')
    && Array.isArray(value.points) && value.points.every(point => numbers(point, 3))
    && Array.isArray(value.frames) && value.frames.every(isFrame)
    && isTransition(value.transition) && isWorld(value.world)
}

function asDoc(value: unknown): CameraDoc {
  if (!object(value) || value.version !== 1
      || !['width', 'height', 'fps', 'frameCount'].every(key => finite(value[key]) && (value[key] as number) > 0)
      || !Array.isArray(value.shots) || !value.shots.length || !value.shots.every(isShot)) {
    throw new Error(BAD_DATA)
  }
  return value as CameraDoc
}

async function request(url: string, init?: RequestInit): Promise<unknown> {
  const response = await reach(url, init, 'Cannot reach the camera solver.')
  const data: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(object(data) && typeof data.error === 'string' ? data.error : 'Cannot reach the camera solver.')
  }
  return data
}

const base = (job: string) => `/api/videos/${encodeURIComponent(job)}/camera`

export async function loadCamera(job: string, signal: AbortSignal): Promise<CameraStatus> {
  const data = await request(base(job), { signal, cache: 'no-store' })
  const states = ['none', 'running', 'complete', 'error']
  if (!object(data) || typeof data.status !== 'string' || !states.includes(data.status)) throw new Error(BAD_DATA)
  return {
    status: data.status as CameraStatus['status'],
    progress: finite(data.progress) ? data.progress : 0,
    detail: typeof data.detail === 'string' ? data.detail : null,
    error: typeof data.error === 'string' ? data.error : null,
    // A failed or running re-solve still carries the last good camera.
    camera: data.camera || data.status === 'complete' ? asDoc(data.camera) : null,
    resolveShots: Array.isArray(data.resolveShots) ? data.resolveShots as number[] : [],
    ...(finite(data.queuePlace) && { queuePlace: data.queuePlace,
      queueBehind: typeof data.queueBehind === 'string' ? data.queueBehind : undefined }),
  }
}

export async function startCamera(job: string, signal: AbortSignal): Promise<void> {
  await request(base(job), {
    method: 'POST', body: JSON.stringify({ mode: 'auto' }), headers: { 'Content-Type': 'application/json' }, signal,
  })
}

export async function cancelCamera(job: string): Promise<void> {
  await request(base(job), { method: 'DELETE' })
}

export async function loadFormats(job: string, signal: AbortSignal): Promise<ExportFormat[]> {
  const data = await request(`${base(job)}/formats`, { signal })
  if (!Array.isArray(data) || !data.length || !data.every(item => object(item)
      && ['key', 'label', 'extension', 'description'].every(key => typeof item[key] === 'string'))) {
    throw new Error('Could not read the list of formats.')
  }
  return data as ExportFormat[]
}

export type ApplyOptions = { shot: number; at: number; frames: number | null; strength: number; mirror: boolean }

/** Send the owner's .moho and get a copy back with this shot's camera move in it. */
export async function applyCamera(job: string, file: File, options: ApplyOptions): Promise<Blob> {
  const form = new FormData()
  form.set('file', file)
  form.set('shot', String(options.shot))
  form.set('at', String(options.at))
  if (options.frames !== null) form.set('frames', String(options.frames))
  form.set('strength', String(options.strength))
  form.set('mirror', options.mirror ? '1' : '0')
  const response = await fetch(`${base(job)}/apply`, { method: 'POST', body: form })
  if (response.ok) return response.blob()
  const data: unknown = await response.json().catch(() => null)
  throw new Error(object(data) && typeof data.error === 'string' ? data.error : 'Could not apply the camera.')
}

export function exportUrl(job: string, format: string, shot: number | null): string {
  const query = new URLSearchParams({ format })
  if (shot !== null) query.set('shot', String(shot))
  return `${base(job)}/export?${query.toString()}`
}
