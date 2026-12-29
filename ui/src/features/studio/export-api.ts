/** The motion export API: the format list and the download URL. */
import { reach } from '@/lib/away'
import type { BoneMode } from './data'
export type ExportFormat = { key: string; label: string; extension: string; description: string; carries: string[]; loses?: string }
/** A shot with no solved camera: the exported camera holds still there. */
export type StillShot = { shot: number; kind: string; start: number; end: number }
export type Formats = { formats: ExportFormat[]; hasCamera: boolean; stillShots: StillShot[] }

const object = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null

const isFormat = (value: unknown) => object(value)
  && ['key', 'label', 'extension', 'description'].every(key => typeof value[key] === 'string')
  && Array.isArray(value.carries)

async function failure(response: Response, fallback: string): Promise<Error> {
  const data: unknown = await response.json().catch(() => null)
  return new Error(object(data) && typeof data.error === 'string' ? data.error : fallback)
}

/** base is /api/videos/<job> or /api/scenes/<scene>. */
export async function loadFormats(base: string, signal: AbortSignal): Promise<Formats> {
  const response = await reach(`${base}/motion/formats`, { signal, cache: 'no-store' }, 'Cannot reach the server.')
  if (!response.ok) throw await failure(response, 'Could not read the list of formats.')
  const data: unknown = await response.json().catch(() => null)
  if (!object(data) || !Array.isArray(data.formats) || !data.formats.length || !data.formats.every(isFormat)
      || !Array.isArray(data.stillShots)) {
    throw new Error('Could not read the list of formats.')
  }
  return data as Formats
}

/** Options left out take the server's defaults: foreshortened bones , medium smoothing, camera if solved. */
export type ExportOptions = { smooth?: number; bones?: BoneMode; camera?: boolean; member?: string }

export function exportUrl(base: string, format: string, { smooth, bones, camera, member }: ExportOptions = {}): string {
  const query = new URLSearchParams({ format })
  if (member) query.set('member', member)
  if (camera !== undefined) query.set('camera', camera ? '1' : '0')
  if (smooth !== undefined) query.set('smooth', String(smooth))
  if (bones === 'fixed') query.set('bones', bones)
  else if (bones) query.set('fixed', bones === 'measured' ? '0' : '1')
  return `${base}/motion/export?${query.toString()}`
}
