/** The list of products as the server tells it: one per clip, words included (clip2rig/outputs). */
import { reach } from '@/lib/away'
import type { Stopped } from './data'

export type Pictures = { columns: number; tile: [number, number]; frames: number[]; posterUrl: string; sheetUrl: string }
/** redraw: of this result, drawn before the program changed. old: of an earlier result. */
export type Film = { state: 'current' | 'redraw' | 'old'; url: string }
export type Product = {
  kind: 'scene' | 'video'; id: string; name: string; createdAt: number
  /** url: the viewer. page: every file and finding as plain HTML. api: names and the bin. base: its exports. */
  url: string; page: string; api: string; base: string
  seconds: number | null; people: { id: string; label: string; url: string }[]; camera: boolean; tracked: boolean
  state: { code: 'running' | 'failed' | 'ready' | 'done'; text: string; progress: number }
  /** The server words it (clip2rig/outputs/words.py). mark: short, for the row; text: with the older result. */
  quality: { verdict: string; state: 'checked' | 'waiting' | 'checking' | 'outdated' | 'failed' | 'unchecked' | 'reading'
    mark: string; text: string; unchecked: string | null } | null
  updating: boolean; pictures: Pictures | null
  film: Film | null
  /** The older ones of the same clip. */
  versions: { id: string; name: string }[]
  filmJob: { state: string; waiting: boolean }
}
/** stopped: uploads that could not be prepared and are no product yet. */
export type ProductIndex = { products: Product[]; broken: string[]; removed: number; stopped?: Stopped[]; notice?: string | null }

const AWAY = 'Cannot reach the server.'

async function ask(url: string, method = 'GET', body?: object, signal?: AbortSignal): Promise<Record<string, unknown>> {
  const response = await reach(url, { method, signal, cache: 'no-store',
    ...(body && { body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } }) }, AWAY)
  const data = await response.json().catch(() => null) as Record<string, unknown> | null
  if (!response.ok) throw new Error(typeof data?.error === 'string' ? data.error : 'The server could not do this.')
  return data ?? {}
}

/** bin: what was removed. */
export async function loadIndex(bin: boolean, signal: AbortSignal): Promise<ProductIndex> {
  const data = await ask(`/api/outputs?view=${bin ? 'removed' : 'list'}`, 'GET', undefined, signal)
  if (!Array.isArray(data.products)) throw new Error('Could not read the film list.')
  return { broken: [], removed: data.products.length, ...data } as unknown as ProductIndex
}

export const rename = (item: Product, name: string) => ask(item.api, 'PATCH', { name })
/** With the older versions of the clip: the list shows them as this one product. */
export const remove = (item: Product) => ask(item.api, 'DELETE', { by: 'user', clip: true })
export const restore = (item: Product) => ask(`${item.api}/restore`, 'POST', { by: 'user', clip: true })

export type Show = 'all' | 'working' | 'look' | 'pass' | 'bin'
export type View = { show: Show; sort: 'new' | 'name'; text: string }

export const tests: Record<Exclude<Show, 'bin'>, (item: Product) => boolean> = {
  all: () => true,
  // Work on it or waiting its turn: the result, its check or its film.
  working: item => item.state.code === 'running' || item.quality?.state === 'waiting' || item.quality?.state === 'checking'
    || item.filmJob.state === 'running',
  // Results somebody should look at: a file that could not be read is none.
  look: item => item.state.code === 'failed' && item.seconds !== null
    || item.state.code === 'done' && ['LOOK', 'FAIL'].includes(item.quality?.verdict ?? ''),
  pass: item => item.state.code === 'done' && item.quality?.verdict === 'PASS',
}

const plain = (text: string) => text.normalize('NFD').replace(/\p{M}/gu, '').replace(/đ/gi, 'd').toLowerCase()

/** What the view shows of the list. Names are found with or without their accents. */
export function chosen(products: Product[], { show, sort, text }: View): Product[] {
  const found = products.filter(item => (show === 'bin' || tests[show](item)) && plain(item.name).includes(plain(text.trim())))
  return sort === 'name' ? found.sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true })) : found
}

/** The view is in the address, so that a link or "back" opens the same list. */
export function readView(search: string): View {
  const query = new URLSearchParams(search)
  const show = query.get('show') ?? 'all'
  return { show: show === 'bin' || Object.hasOwn(tests, show) ? show as Show : 'all',
    sort: query.get('sort') === 'name' ? 'name' : 'new', text: query.get('q') ?? '' }
}

export function addressOf({ show, sort, text }: View): string {
  const query = new URLSearchParams()
  if (show !== 'all') query.set('show', show)
  if (sort !== 'new') query.set('sort', sort)
  if (text) query.set('q', text)
  return query.size ? `/?${query.toString()}` : '/'
}
