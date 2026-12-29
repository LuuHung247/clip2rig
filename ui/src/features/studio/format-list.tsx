/** The files of a product to choose from, one line each: the same list in the product list, for a video and for a scene. */
import { DownloadLink } from '@/components/ui/download-link'
import { exportUrl } from './export-api'
import type { ExportFormat, ExportOptions } from './export-api'
import type { Film } from './products-api'
import type { ExportChoice } from './use-export'
import { useJob } from './use-job'
import type { Job } from './use-job'

const MAIN = 'blender'
/** The one format that a video without its camera has at an address of its own. */
const LEGACY = 'moho'
/** The order of the list and what each file is for. A format not named here comes last, in the server's words. */
const USES: Record<string, string> = {
  blender: 'Blender, run it in the Scripting tab',
  gltf: 'Blender, Unity, Unreal',
  bvh: 'Maya, MotionBuilder: bone motion only',
  aftereffects: 'After Effects, open with File > Scripts',
  spine: 'Spine 4.2, skeletal animation for games',
  moho: 'Moho animation software',
  csv: 'Excel, Google Sheets: table of numbers',
  json: 'To write your own importer for another tool',
}
const ORDER = Object.keys(USES)
const rank = (key: string) => (ORDER.indexOf(key) + 1 || ORDER.length + 1)

export type FileScope = { base: string; name: string; member?: string }
const FILM = 'Skeleton and camera over the video, opens in a browser'
/** Of earlier data, or drawn before the code of the exports or of the film changed. */
const EARLIER_FILM = 'Film from an earlier run, may differ from the download'
type Props = {
  choice: ExportChoice
  scope: FileScope
  options?: ExportOptions
  /** What to answer a format that can hold a solved camera; left out, the server decides. */
  camera?: boolean
  /** The .moho without a camera has options of its own, so its own address. */
  legacy?: { url: string; filename: string }
  /** A film of an earlier drawing, offered until there is a new one. */
  film?: Film | null
}

type FilmState = { ready: boolean; motionSha256: string; job: Job }

/** The preview film: a link when it is drawn, and a button that draws it when there is none of this result. */
function FilmItem({ base, film }: { base: string; film?: Film | null }) {
  const { data: state, start, failed } = useJob<FilmState>(`${base}/motion/film`)
  const drawing = state?.job.state === 'running' && !state.job.waiting
  const made: Film | null | undefined = state?.ready ? { url: `${base}/motion/film/video?v=${state.motionSha256}`, state: 'current' } : film
  return <li>
    {made && <a className="menu-item" href={made.url}><b>Preview film</b><small>{made.state === 'current' ? FILM : EARLIER_FILM}</small></a>}
    {drawing ? <p role="status">{state.job.queued ? `Preview film: ${state.job.detail}`
      : `Rendering preview film ${Math.round(state.job.progress * 100)} %`}</p>
      : state && !state.ready && <button type="button" className="menu-item" onClick={start}>
        <b>{made ? 'Render preview film again' : 'Render preview film'}</b><small>Takes a few minutes; you can keep using the page</small></button>}
    {(failed || !drawing && state?.job.error) && <p className="error" role="alert">{failed || state?.job.error}</p>}
  </li>
}

export function FormatList({ choice, scope, options, camera, legacy, film }: Props) {
  const { base, name, member } = scope
  const known = choice.base === base
  const solved = known && choice.hasCamera
  const { error, last } = choice
  if (!known && !error) return <p role="status"><span className="spinner" aria-hidden="true" /> Reading formats...</p>

  const holds = (format: ExportFormat, what: string) => format.carries.includes(what)
  const shown = choice.formats.filter(format => solved || holds(format, 'characters'))
    .sort((a, b) => rank(a.key) - rank(b.key))
  function file(format: ExportFormat) {
    const withCamera = solved && holds(format, 'camera')
    if (legacy && format.key === LEGACY && !(withCamera && camera)) return { href: legacy.url, filename: legacy.filename }
    return { href: exportUrl(base, format.key, { ...options, member, camera: withCamera && holds(format, 'characters') ? camera : undefined }),
      filename: `${name}.${format.extension.replace(/^\./, '')}` }
  }
  return <>
    {error && <div className="export-failed"><p role="alert">{error}</p>
      <button type="button" className="button secondary" onClick={choice.retry}>Reload formats</button></div>}
    <ul className="format-list">
      {/* Without the list the .moho can still be had. */}
      {!shown.length && legacy && <li><DownloadLink look="menu-item" href={legacy.url} filename={legacy.filename} label="Moho (.moho)" /></li>}
      {shown.map(format => <li key={format.key}>
        <DownloadLink look="menu-item" {...file(format)} label={format.label} onStart={() => choice.choose(format.key)}
          about={<>
            {format.key === MAIN && <em>Main</em>}{format.key === last && <em>Last used</em>}
            <small>{USES[format.key] ?? format.description}</small>
          </>} />
        {format.loses && <details><summary aria-label={`Notes on ${format.label}`}>Notes</summary><p>{format.loses}</p></details>}
      </li>)}
      {!member && <FilmItem base={base} film={film} />}
    </ul>
  </>
}
