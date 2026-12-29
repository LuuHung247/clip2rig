/** Loaded on demand: the quality verdict beside the export buttons, the
 * comparison film of a scene, and the scene list of the home page. */
import { gsap } from 'gsap/gsap-core'
import { useEffect, useId, useRef, useState } from 'react'
import { seekFrame, shownTime } from '@/lib/frame-time'
import styles from './quality.css?inline'
import { useJob } from './use-job'
import type { Job } from './use-job'

/** by: who decided. undo: a person's answer that can be taken back, named by
 * "answer". earlier: an answer for what the finding used to say. */
type Row = { id: string; person: string; start: number; end: number; decision: string | null; reason: string | null
  by?: string | null; undo?: boolean; answer?: string; check?: string
  /** An agent could not tell from the pictures: a person's to judge. */
  unsure?: { reason: string }
  earlier?: { decision: string; by: string; answer?: string } }
type Finding = Row & { ranges?: Row[]; about?: string; name: string; meaning: string; fault?: string; note?: string | null
  picture: string | null; severity?: string; decidable?: boolean
  /** A note about the check itself, not about a place in the video. */
  whole?: boolean }
type Scope = 'all' | 'characters' | 'camera'
/** unchecked: the verdict with what it did not look at, in one line. */
type Judged = { verdict: string; reason?: string | null; unchecked?: string | null }
/** The server's wording of where the check stands (clip2rig/outputs/words.py). */
type Status = { state: 'checked' | 'waiting' | 'checking' | 'outdated' | 'failed' | 'unchecked'; text: string }
type Check = Judged & { status?: Status; chosenText?: string; fps?: number; motionSha256?: string; job: Job; findings?: Finding[]; scope?: Scope; cameraSolved?: boolean
  scopes?: Partial<Record<Scope, Judged>>
  blockers?: { name: string; rule: string; fault?: string; detail: string; status?: string; waits?: boolean }[]
  hidden?: { person: string; start: number; end: number; reason: string }[] }
type Film = { ready: boolean; motionSha256: string; job: Job }

const WORDS: Record<string, string> = { PASS: 'Passed', LOOK: 'Needs a look', FAIL: 'Not passed', UNCHECKED: 'Not checked' }
const ANSWERS: Record<string, string> = { confirmed: 'It is a fault', dismissed: 'Not a fault' }
/** The other people in the picture are a question, not a fault. */
const answersTo = (check?: string) => check === 'extra_people' ? { confirmed: 'Needs a skeleton', dismissed: 'Not needed' } : ANSWERS
const WHO: Record<string, string> = { person: 'you', agent: 'agent' }
/** The server keeps a reason with every answer; a click gives none. */
const NO_REASON = 'Answered on the web, no reason given.'
/** The player of the page this panel is on: the studio's or the scene's. */
const PLAYER = 'video.scene-video, video[aria-label="Original video"]'
const SCOPE_NAMES: Record<Scope, string> = { characters: 'Rig only', all: 'Rig + camera', camera: 'Camera only' }

function Badge({ verdict, reason, unchecked }: Judged) {
  const word = unchecked ?? WORDS[verdict]
  return <b className="verdict" data-verdict={verdict}>{reason ? 'Not checked: camera not solved' : word}</b>
}

type Send = (row: Row, decision: string, what: string) => void
type Show = (start: number, end: number) => void

/** The two answers of one row. No answer covers several rows: each is looked at. */
function Answers({ row, what, about, send }: { row: Row; what: string; about: string; send: Send }) {
  const group = useRef<HTMLSpanElement>(null)
  return <span className="answers" role="group" aria-label={`Answer: ${what}`} ref={group}>
    {Object.entries(answersTo(row.check)).map(([decision, words]) => <button key={decision} type="button" aria-describedby={about}
      aria-pressed={row.decision === decision}
      // An agent's answer pressed again becomes the person's own.
      onClick={() => { if (row.decision !== decision || row.by !== 'person') send(row, decision, what) }}>
      {words}</button>)}
    {row.decision && <span className="who">{WHO[row.by ?? ''] ?? 'already'} answered</span>}
    {row.undo && <button type="button" className="undo" aria-describedby={about} onClick={() => {
      group.current?.querySelector('button')?.focus()      // this button leaves with its answer
      send(row, 'undo', what)
    }}>Undo</button>}
    {row.earlier && <>
      <span className="who">This fault changed since {WHO[row.earlier.by]} answered "{answersTo(row.check)[row.earlier.decision as 'confirmed']}". Answer again.</span>
      {row.earlier.answer && <button type="button" className="undo" aria-describedby={about} onClick={() => {
        group.current?.querySelector('button')?.focus()
        send({ ...row, answer: row.earlier!.answer }, 'undo', what)
      }}>Undo the old answer</button>}
    </>}
  </span>
}

/** A reason somebody wrote; the one a click stores says nothing. */
const told = (reason: string | null) => reason === NO_REASON ? null : reason
const doubted = (row: Row) => row.unsure && `The agent is not sure: ${row.unsure.reason}`

/** "?" is nobody in particular: left out. */
const named = (person: string) => person !== '?' && ` · ${person}`
/** The same in words said aloud. */
const whom = (person: string) => person !== '?' ? `${person}, ` : ''

/** The places of a grouped finding, each with its own answer. */
function Places({ item, show, send }: { item: Finding; show: Show; send: Send }) {
  const id = useId()
  const ranges = item.ranges!
  return <details>
    <summary>{ranges.length} {ranges.length === 1 ? 'range' : 'ranges'}, {ranges.filter(range => !range.decision).length} not reviewed</summary>
    <ul>{ranges.map(range => <li key={range.id} data-answer={range.decision ?? undefined}>
      <button type="button" id={`${id}-${range.id}`} onClick={() => show(range.start, range.end)}>
        frames {range.start + 1}–{range.end + 1}{named(range.person)}</button>
      {item.severity !== 'high' || item.decidable
        ? <Answers row={range} about={`${id}-${range.id}`} send={send}
            what={`${item.name}, ${whom(range.person)}frames ${range.start + 1} to ${range.end + 1}`} /> : null}
      <small>{range.decision ? told(range.reason) : doubted(range) ?? 'Not reviewed'}</small>
    </li>)}</ul>
  </details>
}

/** Plays frames start to end again and again in the page's player, until the
 * viewer goes elsewhere. A very short range gets a second to be seen in. */
function useLoop(fps: number) {
  const [loop, setLoop] = useState<{ first: number; end: number } | null>(null)
  useEffect(() => {
    const video = document.querySelector<HTMLVideoElement>(PLAYER)
    if (!loop || !video) return
    let frame = 0
    const from = loop.first / fps, to = loop.end / fps
    const again = () => { seekFrame(video, loop.first, fps); void video.play()?.catch(() => undefined) }
    const tick = () => {
      if (!video.paused && shownTime(video) >= to) seekFrame(video, loop.first, fps)
      frame = requestAnimationFrame(tick)
    }
    const moved = () => {
      if (shownTime(video) < from - .1 || shownTime(video) > to + .1) setLoop(null)
    }
    video.addEventListener('seeking', moved)
    video.addEventListener('ended', again)
    frame = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(frame)
      video.removeEventListener('seeking', moved)
      video.removeEventListener('ended', again)
    }
  }, [loop, fps])
  function start(first: number, last: number) {
    const video = document.querySelector<HTMLVideoElement>(PLAYER)
    if (!video) return
    setLoop({ first, end: Math.max(last + 1, first + Math.ceil(fps)) })
    video.scrollIntoView?.({ block: 'center' })
    // Somebody who asked for less motion starts playback themselves.
    if (!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) void video.play()?.catch(() => undefined)
  }
  return { looping: !!loop, start, stop: () => { setLoop(null); document.querySelector<HTMLVideoElement>(PLAYER)?.pause() } }
}

/** A short flash on the verdict line when an answer has changed it. */
function useFlash(line: string, answered: number) {
  const target = useRef<HTMLParagraphElement>(null)
  useEffect(() => {
    const style = target.current?.style
    if (!style || !answered || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
    const now = { opacity: .25 }
    const tween = gsap.fromTo(now, { opacity: .25 }, { opacity: 1, duration: .5, ease: 'power2.out',
      onUpdate: () => { style.opacity = String(now.opacity) } })
    return () => { tween.kill(); style.opacity = '' }
  }, [line, answered])
  return target
}

/** The verdict of each thing one can ask for; the one of the download is marked. */
function Verdicts({ data }: { data: Check }) {
  const { scopes, scope = 'all', cameraSolved = true, status } = data
  // No result of the data as it is: what is being done about it, and the old one as out of date.
  if (data.verdict === 'UNCHECKED' && status && ['waiting', 'checking', 'outdated'].includes(status.state)) {
    return <b className="verdict" data-verdict="UNCHECKED">{status.text}</b>
  }
  if (!scopes) return <Badge {...data} />
  // Without a camera, "camera only" says the same as "rig + camera".
  const names = (Object.keys(SCOPE_NAMES) as Scope[]).filter(name => scopes[name]
    && (name !== 'camera' || cameraSolved || !scopes.all))
  return <span className="scopes">{names.map(name => <span key={name} aria-current={name === scope || undefined}>
    {SCOPE_NAMES[name]}: <Badge {...scopes[name]!} />
  </span>)}</span>
}

function Progress({ job, start, failed, label, doing }:
  { job: Job; start: () => void; failed: string; label: string; doing: string }) {
  const running = job.state === 'running'
  return <>
    {running && <p role="status">{doing}: {job.detail}{job.queued ? '' : ` · ${Math.round(job.progress * 100)}%`}</p>}
    {job.error && !running && <p className="export-warn">{job.error}</p>}
    {failed && <p className="export-warn" role="alert">{failed}</p>}
    {/* One that only waits for an idle machine can be started now. */}
    {(!running || job.waiting) && <button type="button" className="button secondary" onClick={start}>{label}</button>}
  </>
}

/** A person's confirmation counts until a person answers again, also when the fact has changed since. */
function confirmed({ decision, earlier }: { decision?: string | null; earlier?: Row['earlier'] }) {
  return decision === 'confirmed' || !decision && earlier?.decision === 'confirmed' && earlier.by === 'person'
}

export function Quality({ base, query, seek }: { base: string; query: string; seek?: (seconds: number) => void }) {
  const { data, start, reload, failed } = useJob<Check>(`${base}/motion/quality?${query}`)
  const id = useId()
  const fps = data?.fps ?? 1
  const loop = useLoop(fps)
  const busy = useRef(false)
  const [answered, setAnswered] = useState(0)
  const [said, setSaid] = useState<{ base: string; text: string; row?: Row; error?: boolean } | null>(null)
  const line = useFlash(`${data?.verdict} ${data?.unchecked}`, answered)
  if (!data) return null
  const { verdict } = data
  const gaps = data.hidden ?? []
  const show: Show = (first, last) => {
    if (!seek || !data.fps) return  // no player, or no rate: the panel only lists
    seek(first / fps)
    loop.start(first, last)
  }

  // One answer at a time; whatever the server says, the list is read again.
  const send: Send = (row, decision, what) => {
    if (busy.current) return
    busy.current = true
    void fetch(`${base}/motion/quality/review?${query}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ by: 'person', motionSha256: data.motionSha256,
        decisions: [{ id: row.id, decision, ...(decision === 'undo' ? { answer: row.answer } : { reason: NO_REASON }) }] }),
    }).then(async response => {
      if (!response.ok) {
        const why = (await response.json() as { error?: string }).error ?? 'Could not save.'
        setSaid({ base, text: `${why} The list has been reloaded.`, error: true })
      } else if (decision === 'undo') setSaid({ base, text: `Undone: ${what}.` })
      else {
        // What takes this answer back, kept here because its row may leave the list.
        const { answered } = await response.json() as { answered?: Record<string, string> }
        const answer = answered?.[row.id.replace(/^kept:/, '')]
        setSaid({ base, text: `Saved "${answersTo(row.check)[decision as 'confirmed']}": ${what}.`, row: answer ? { ...row, answer } : undefined })
      }
    }).catch(() => setSaid({ base, text: 'Could not send the answer. Check the server.', error: true }))
      .finally(() => { busy.current = false; setAnswered(count => count + 1); reload() })
  }

  const last = said?.base === base ? said : null
  return <div className="quality">
    {/* In the chunk itself: a stylesheet file would add its name to the first download. */}
    <style>{styles}</style>
    <p ref={line}><Verdicts data={data} /></p>
    {data.chosenText && verdict !== 'UNCHECKED' && <p>{data.chosenText}.</p>}
    {verdict !== 'PASS' && <p>The file will be labelled.</p>}
    <Progress job={data.job} start={start} failed={failed} label="Check" doing="Checking" />
    {/* Stays in the page so that a screen reader hears what is put in it. */}
    <div aria-live="polite">{last && !last.error && <p className="answered">{last.text}
      {/* A row can leave the list with its answer, so it is taken back from here too. */}
      {last.row && <button type="button" onClick={() => send(last.row!, 'undo', last.text)}>Undo this answer</button>}
    </p>}</div>
    {last?.error && <p className="export-warn" role="alert">{last.text}</p>}
    {loop.looping && <p><button type="button" className="button secondary" onClick={loop.stop}>Stop looping</button></p>}
    {gaps.length > 0 && <ul aria-label="Ranges with hidden skeleton">
      {gaps.map(gap => <li key={`${gap.person}-${gap.start}`}>
        <button type="button" onClick={() => show(gap.start, gap.end)}>{gap.person} · frames {gap.start + 1}–{gap.end + 1}</button>
        <small>{gap.reason}</small>
      </li>)}
    </ul>}
    <ul>
      {data.blockers?.map(item => <li key={item.name}>{item.status === 'NOT_CHECKED' ? 'Not checked' : 'Not passed'}: {item.fault ?? item.name} {item.detail}{item.waits && ' (the agent is not sure, waiting for you to look)'}</li>)}
      {(data.findings ?? []).map(item => <li key={item.id} data-answer={item.decision ?? undefined}>
        <button type="button" id={`${id}-${item.id}`} onClick={() => show(item.start, item.end)}>
          {[item, ...item.ranges ?? []].some(confirmed) && 'Real fault: '}{item.name}
          {/* A grouped note ends with the list shown below: "about" is it without. */}
          {item.note && ` (${item.about ?? item.note})`}{named(item.person)} · {item.whole ? 'whole clip' : `frames ${item.start + 1}–${item.end + 1}`}
        </button>
        {item.picture && <a href={`${base}/motion/quality/${item.picture}?${query}`} target="_blank" rel="noreferrer">picture</a>}
        <small>{told(item.reason) ?? item.fault ?? item.meaning}</small>
        {item.unsure && <small>{doubted(item)}</small>}
        {gaps.filter(gap => !item.whole && gap.person === item.person && gap.start <= item.end && item.start <= gap.end)
          .map(gap => <small key={gap.start}>In a hidden range: {gap.reason}</small>)}
        {item.ranges ? <Places item={item} show={show} send={send} />
          : item.severity === 'high' && !item.decidable ? <small>Serious fault: the data has to be fixed; it cannot be dismissed.</small>
            : <Answers row={item} about={`${id}-${item.id}`} send={send}
                what={`${item.name}, ${whom(item.person)}${item.whole ? 'whole clip' : `frames ${item.start + 1} to ${item.end + 1}`}`} />}
      </li>)}
    </ul>
  </div>
}

export function ComparisonFilm({ base, stamp = '' }: { base: string; stamp?: string }) {
  // The stamp changes with the camera: the film of the old data is then asked about again.
  const { data, start, failed } = useJob<Film>(`${base}/motion/film?v=${stamp}`)
  // The address of the film the server no longer has: the page is older than the data.
  const [gone, setGone] = useState('')
  if (!data) return null
  const film = `${base}/motion/film/video?v=${data.motionSha256}`
  return <section className="scene-export">
    <h2>Comparison film</h2>
    {gone === film && <p className="export-warn" role="alert">Cannot play the film. There may be newer data; reload the page to see it.</p>}
    {data.ready
      ? <video controls preload="metadata" src={film} onError={() => setGone(film)} />
      : <Progress job={data.job} start={start} failed={failed} label="Render comparison film" doing="Rendering film" />}
  </section>
}

type Props = Parameters<typeof Quality>[0] | Parameters<typeof ComparisonFilm>[0]

/** One lazy entry for the two parts keeps the first download small. */
export default function Extra(props: Props) {
  return 'query' in props ? <Quality {...props} /> : <ComparisonFilm {...props} />
}
