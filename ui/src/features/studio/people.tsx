/** The people of a scene: choose them on the video, wait for their skeletons,
 * then say who is who where the app cannot tell. Loaded on demand. */
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { gsap } from 'gsap/gsap-core'
import { Away } from '@/lib/away'
import { listAddress } from '@/lib/address'
import { loadBuilds, loadJob, loadScene, minutes, countedAt } from './data'
import type { Build, Job, Point, Scene } from './data'
import { answerCast, cancelBuild, leaveOut, loadCast, runAgain, saveMembers, startBuild } from './people-api'
import type { Cast, Question } from './people-api'
import { PlacePerson } from './place-person'

const MOST = 8
const WAIT_MS = 1500
const words = (reason: unknown) => reason instanceof Error ? reason.message : 'That did not work. Try again.'
const span = ({ start, end }: { start: number; end: number }) => `frames ${start + 1} to ${end}`

/** The card rises into place; only opacity and translate, no CSS plugin. */
function useRise(key: string | undefined) {
  const element = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const style = element.current?.style
    if (!style || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const now = { opacity: .2, y: 10 }
    const paint = () => { style.opacity = String(now.opacity); style.translate = `0px ${now.y}px` }
    paint()
    const tween = gsap.to(now, { opacity: 1, y: 0, duration: .3, ease: 'power2.out', onUpdate: paint })
    return () => { tween.kill(); style.opacity = style.translate = '' }
  }, [key])
  return element
}

/** Read again every while; a server that is away is waited for, another failure stops. */
function useRead<T>(read: ((signal: AbortSignal) => Promise<T>) | undefined, again: (value: T) => boolean, round: unknown) {
  const [result, setResult] = useState<{ value?: T; error?: string }>({})
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    if (!read) return
    const abort = new AbortController()
    let timer: number | undefined
    const ask = () => read(abort.signal).then(value => {
      if (abort.signal.aborted) return
      setResult({ value })
      if (again(value)) timer = window.setTimeout(ask, WAIT_MS)
    }).catch((reason: unknown) => {
      if (abort.signal.aborted) return
      setResult(last => ({ value: last.value, error: words(reason) }))
      if (reason instanceof Away) timer = window.setTimeout(ask, 3000)
    })
    void ask()
    return () => { abort.abort(); window.clearTimeout(timer) }
    // `again` only reads its argument
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [read, round, retry])
  return { ...result, retry: () => setRetry(value => value + 1), clear: () => setResult({}) }
}

function Problem({ error, retry }: { error?: string; retry?: () => void }) {
  if (!error) return null
  return <p className="error" role="alert">{error} {retry && <button type="button" className="button secondary" onClick={retry}>Try again</button>}</p>
}

/** One "who is who" question at a time. */
function Who({ scene, onChange }: { scene: string; onChange: () => void }) {
  const [round, setRound] = useState(0)
  const read = useCallback((signal: AbortSignal) => loadCast(scene, signal), [scene])
  const { value: cast, error, retry, clear } = useRead<Cast>(read, value => value.status === 'running', round)
  const [manual, setManual] = useState<{ job: Job; frames: [number, number]; label: string } | null>(null)
  const [refused, setRefused] = useState('')
  const [busy, setBusy] = useState(false)
  const question = cast?.status === 'ready' ? cast.questions[0] : undefined
  const card = useRise(question?.id)
  const answered = useRef(false)
  // After an answer the next question takes the focus, which its buttons had taken with them.
  useEffect(() => {
    if (!question?.id || !answered.current || document.activeElement !== document.body) return
    card.current?.querySelector('button')?.focus({ preventScroll: true })
  }, [question?.id, card])
  const idle = !busy && !manual && cast?.status === 'ready'

  async function act(work: () => Promise<unknown>) {
    answered.current = true
    setBusy(true)
    setRefused('')
    try {
      await work()
    } catch (reason) {
      setRefused(words(reason))
    }
    // the question on screen is answered: none is shown until the list is read again
    clear()
    setBusy(false)
    setRound(value => value + 1)
    onChange()
  }
  const show = async (job: string, frames: [number, number], label: string) => {
    setManual({ job: await loadJob(job, new AbortController().signal), frames, label })
  }

  const pick = (asked: Question, n: number) => act(() => answerCast(scene, asked.id, n))
  const absent = (asked: Question) => act(() => answerCast(scene, asked.id, 'not_here'))
  const none = (asked: Question) => act(async () => {
    const found = (await answerCast(scene, asked.id, 'other')).manual
    if (found) await show(found.job, found.frames, asked.label)
  })
  const place = (frame: number, point: Point) => act(async () => {
    const { job, frames } = manual!
    await answerCast(scene, job.id, 'at', { frame, point, start: frames[0], end: frames[1] + 1 })
    setManual(null)
  })
  // The server keeps the answers, so this works from any page, after a reload too.
  const last = cast?.last
  const back = () => act(() => answerCast(scene, 'last', 'undo_last'))

  // A run that failed leaves the question open: say why.
  const ran = last && last.kind !== 'not_here' ? last.job : undefined
  const ready = cast?.status === 'ready'
  useEffect(() => {
    if (!ran || !ready) return
    const abort = new AbortController()
    void loadJob(ran, abort.signal).then(job => { if (job.error) setRefused(current => current || job.error!) }, () => undefined)
    return () => abort.abort()
  }, [ran, ready])

  const press = useRef<(event: KeyboardEvent) => void>(() => undefined)
  useLayoutEffect(() => {
    press.current = event => {
      if (!idle || event.ctrlKey || event.metaKey || event.altKey || (event.target as Element).matches('input')) return
      const key = event.key.toLowerCase()
      if (key === 'z' && last) void back()
      else if (!question) return
      else if (key === '0') void none(question)
      else if (key === 'x') void absent(question)
      else if (question.candidates[Number(key) - 1]) void pick(question, question.candidates[Number(key) - 1]!.n)
    }
  })
  useEffect(() => {
    const listen = (event: KeyboardEvent) => press.current(event)
    window.addEventListener('keydown', listen)
    return () => window.removeEventListener('keydown', listen)
  }, [])

  return <section className="people-box" aria-label="Who is who">
    <h2>Who is who{cast?.status === 'ready' && cast.questions.length > 0 && <small>  · {cast.questions.length} {cast.questions.length === 1 ? 'question' : 'questions'} left</small>}</h2>
    <Problem error={error ?? (cast?.status === 'error' ? cast.error : undefined)} retry={retry} />
    <Problem error={refused} />
    {cast?.status === 'running' && <p role="status">{cast.waiting ? cast.waiting : cast.detail === 'tracking' ? 'Rebuilding the skeleton from your answers...' : 'Looking for people in the video...'}</p>}
    {manual ? <>
      <p><b>{manual.label}</b>: drag to a frame where they are clearly visible, then click them.</p>
      <PlacePerson key={`${manual.job.id}-${manual.frames[0]}`} job={manual.job} range={manual.frames} verb="Point at this person" onPick={(frame, point) => void place(frame, point)} />
      <button type="button" className="button quiet" onClick={() => setManual(null)}>Back to the question</button>
    </> : question && <div ref={card}>
      <p>Who is <b>{question.label}</b>? <span className="muted">{span(question)}</span></p>
      {question.note && <p className="muted">{question.note}</p>}
      {question.unsure && <p className="muted">The agent is not sure: {question.unsure.reason}</p>}
      <div className="candidates">
        {question.candidates.map((candidate, k) => <button type="button" key={candidate.n} disabled={busy} onClick={() => void pick(question, candidate.n)}>
          <img src={candidate.picture} alt={`Person number ${k + 1}`} />
          <span>This person ({k + 1})</span>
          {candidate.heldBy && <small>now {candidate.heldBy}</small>}
        </button>)}
      </div>
      <div className="inline-actions">
        <button type="button" className="button secondary" disabled={busy} onClick={() => void none(question)}>None of these (0)</button>
        <button type="button" className="button secondary" disabled={busy} onClick={() => void absent(question)}>Not in this scene (X)</button>
      </div>
    </div>}
    {!manual && cast?.status === 'ready' && !question && <p role="status">No questions left. <a href={`/?scene=${scene}`}>Open scene</a></p>}
    {last && <button type="button" className="button quiet" disabled={!idle} onClick={() => void back()}>Undo {last.label}, {span(last)} (Z)</button>}
    {!manual && cast?.status === 'ready' && <ul>
      {cast.notFound?.flatMap(item => item.shots.map(([start, end]) => <li key={`${item.job}-${start}`}>
        Nobody to ask about for {item.label}, {span({ start, end })}.
        <button type="button" className="button quiet" disabled={busy} onClick={() => void act(() => show(item.job, [start, end - 1], item.label))}>Point them out</button>
      </li>))}
      {cast.stillMissing?.flatMap(item => item.gone.map(([start, end]) => <li key={`still-${item.job}-${start}`}>
        {item.label}: chosen, still no skeleton yet, {span({ start, end })}.
        <button type="button" className="button quiet" disabled={busy} onClick={() => void act(() => show(item.job, [start, end - 1], item.label))}>Point them out</button>
      </li>))}
      {cast.notHere?.map(item => <li key={item.id}>
        {item.label} is not there, {span(item)}.
        <button type="button" className="button quiet" disabled={busy} onClick={() => void act(() => answerCast(scene, item.id, 'undo'))}>Undo this answer</button>
      </li>)}
    </ul>}
  </section>
}

type Person = Build['people'][number]

/** One person being made: the state of their run in a line. */
type Acts = { onRetry: () => void; onRemove: () => void; onChooseAgain: () => void }

function Progress({ person, onRetry, onRemove, onChooseAgain }: { person: Person } & Acts) {
  const percent = Math.round(person.progress * 100)
  const waiting = person.place
    ? `Waiting · place ${person.place} in the queue${person.behind ? `, now running: ${person.behind}` : ''}` : 'Waiting'
  const step = person.stage ? [person.stage, person.count].filter(Boolean).join(' ') : `Building ${percent}%`
  const running = person.left != null ? `${step} · this step: ${minutes(person.left)} left` : step
  const state = person.note ?? { waiting, running, done: 'Done', failed: 'Failed' }[person.state]
  return <li>
    <b>{person.name}</b> <span role="status">{state}</span>
    <progress max={100} value={percent} aria-label={`Progress of ${person.name}`} />
    {person.state === 'failed' && <>
      <span className="error">{person.error}</span>
      {person.chooseAgain ? <button type="button" className="button secondary" onClick={onChooseAgain}>Remove and choose again</button>
        : <button type="button" className="button secondary" onClick={onRetry}>Run this person again</button>}
    </>}
    {person.state !== 'done' && !person.chooseAgain && <button type="button" className="button quiet" onClick={onRemove}>Remove</button>}
  </li>
}

// fps: the frame rate the click counted in, on a video whose rate can change.
type Chosen = { name: string; frame: number; point: Point; fps?: number }
type Read = { scene?: Scene; job: Job; build?: Build }
// Also between the last run and the scene: everybody is read, but not yet in it.
const moving = (build?: Build) => !!build && !build.finished && build.pending

function keptPeople(key: string): Chosen[] {
  try {
    const found: unknown = JSON.parse(localStorage.getItem(key) ?? '[]')
    return Array.isArray(found) ? found.filter((one): one is Chosen => typeof one?.name === 'string'
      && Number.isInteger(one.frame) && Array.isArray(one.point) && one.point.length === 2).slice(0, MOST) : []
  } catch {
    return []
  }
}

/** jobId: the video to choose people on. sceneId: a scene already made. */
export default function People({ jobId, sceneId }: { jobId?: string; sceneId?: string }) {
  const [round, setRound] = useState(0)
  // Kept in this browser until the build is asked for: a reload must not lose the clicks.
  const kept = `clip2rig.people.${sceneId ?? jobId}`
  const [clicked, setPeople] = useState<Chosen[]>(() => keptPeople(kept))
  useEffect(() => {
    if (clicked.length) localStorage.setItem(kept, JSON.stringify(clicked))
    else localStorage.removeItem(kept)
  }, [kept, clicked])
  const [adding, setAdding] = useState(false)
  const chooser = useRef<HTMLElement>(null)
  const [picked, setPicked] = useState<{ frame: number; point: Point } | null>(null)
  const [name, setName] = useState('')
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)

  // The server makes the scene; this page only shows how far it is, so any page can.
  const read = useCallback(async (signal: AbortSignal): Promise<Read> => {
    const builds = await loadBuilds(sceneId ? undefined : jobId, signal)
    const build = sceneId ? builds.find(item => item.scene === sceneId) : builds.at(-1)
    const id = sceneId ?? build?.scene ?? undefined
    const found = id ? await loadScene(id, signal) : undefined
    return { scene: found, build, job: await loadJob(found?.members[0]?.job ?? jobId!, signal) }
  }, [sceneId, jobId])
  const source = useRead<Read>(read, value => value.job.status === 'preparing' || moving(value.build), round)
  const loaded = source.value
  const build = loaded?.build && !loaded.build.finished ? loaded.build : undefined
  const members = loaded?.scene?.members ?? []
  const made = loaded?.scene?.id
  // A frame number counted at another rate means another moment: such a click is not used.
  const people = clicked.filter(one => !one.fps || !loaded?.job.media || one.fps === loaded.job.media.fps)

  useEffect(() => {
    // from here on a reload opens the scene, not the video
    if (made && made !== sceneId) window.history.replaceState(null, '', `/?scene=${made}&people=1`)
  }, [made, sceneId])

  async function act(work: () => Promise<unknown>) {
    setError('')
    setSending(true)
    try {
      await work()
    } catch (reason) {
      setError(words(reason))
    }
    setSending(false)
    setRound(value => value + 1)
  }

  /** The form goes away: the focus goes back to where the next person is placed. */
  function closeForm() {
    setPicked(null)
    chooser.current?.querySelector<HTMLButtonElement>('.place .button')?.focus()
  }

  function add() {
    if (!picked || !name.trim()) return
    setPeople(list => [...list, { name: name.trim(), ...picked, fps: countedAt(loaded?.job.media) }])
    closeForm()
    setName('')
  }

  const start = () => act(async () => {
    await startBuild(jobId ?? loaded!.job.id, made, people.map(({ name, frame, point }) => ({ name, frame, point })),
      countedAt(loaded?.job.media))
    setPeople([])
    setAdding(false)
  })
  const remove = (member: Scene['members'][number]) => {
    if (!window.confirm(`Remove ${member.label} from the scene?`)) return
    void act(() => saveMembers(made!, members.filter(other => other.id !== member.id).map(({ job, label }) => ({ job, label }))))
  }
  const cancel = () => {
    if (!window.confirm('Cancel building this scene?')) return
    void act(async () => {
      await cancelBuild(build!.id)
      // Who was chosen and where stays: asking again takes up those already read.
      setPeople(build!.people.filter(person => !members.some(member => member.job === person.job))
        .map(({ name, frame, point }) => ({ name, frame, point })))
      setAdding(!!made)
    })
  }

  const ready = loaded?.job.media && loaded.job.status !== 'preparing'
  const choosing = !build && (!made || adding)
  const missing = build?.people.filter(person => person.state !== 'done' || !made) ?? []
  return <main id="main" className="people">
    <section className="command" aria-label="People in the scene">
      <div>
        <h1>People in the scene</h1>
        <p>{loaded?.scene?.name ?? loaded?.job.name}</p>
      </div>
      <div className="command-actions">
        {made && <a className="button secondary" href={`/?scene=${made}`}>Open scene</a>}
        <a className="button quiet" href={listAddress()}>All films</a>
      </div>
    </section>
    <Problem error={source.error} retry={source.retry} />
    <Problem error={error} />
    {!loaded && !source.error && <p role="status">Reading...</p>}
    {loaded && !ready && <p role="status">{loaded.job.error ?? 'Preparing the video...'}</p>}

    {members.length > 0 && <section className="people-box" aria-label="People already added">
      <ul>{members.map(member => <li key={member.id}>
        <b>{member.label}</b>
        <button type="button" className="button quiet" disabled={members.length < 2 || sending} onClick={() => remove(member)}>Remove from scene</button>
      </li>)}</ul>
      {!choosing && !build && members.length < MOST && <button type="button" className="button secondary" onClick={() => setAdding(true)}>Add person</button>}
    </section>}

    {build && <section className="people-box" aria-label="Building">
      <h2>{!moving(build) ? 'Still missing from the scene'
        : build.people.every(person => person.state === 'waiting' && person.place) ? 'Waiting for a turn' : 'Building skeletons'}</h2>
      {moving(build) && <p className="muted">You can close the page: the server keeps building and creates the scene.</p>}
      <ul>{missing.map(person => <Progress key={person.job} person={person}
        onRetry={() => void act(() => runAgain(build.id, person.job))} onRemove={() => void act(() => leaveOut(build.id, person.job))}
        onChooseAgain={() => void act(async () => {
          await leaveOut(build.id, person.job)
          setAdding(true)      // the chooser is open as soon as nothing is being built
        })} />)}</ul>
      <button type="button" className="button quiet" disabled={sending} onClick={cancel}>Cancel build</button>
    </section>}

    {choosing && ready && <section ref={chooser} className="people-box" aria-label="Choose people">
      <h2>Choose each person</h2>
      <p className="muted">Drag to the first frame where a person is clearly visible, then place them.</p>
      {members.length + people.length < MOST && <PlacePerson job={loaded.job} verb="Place person" chosen={people} onPick={(frame, point) => setPicked({ frame, point })} />}
      {picked && <form className="inline-actions" onSubmit={event => { event.preventDefault(); add() }}>
        <label>Name <input autoFocus maxLength={40} value={name} onChange={event => setName(event.target.value)} /></label>
        <button type="submit" className="button primary" disabled={!name.trim()}>Add</button>
        <button type="button" className="button quiet" onClick={closeForm}>Cancel</button>
      </form>}
      <ul>{people.map((person, k) => <li key={`${person.frame}-${k}`}>
        <b>{person.name}</b> frame {person.frame + 1}
        <button type="button" className="button quiet" onClick={() => setPeople(list => list.filter(other => other !== person))}>Remove</button>
      </li>)}</ul>
      <button type="button" className="button primary" disabled={!people.length || !!picked || sending}
        onClick={() => void start()}>Start building {people.length || ''} {people.length === 1 ? 'person' : 'people'}</button>
    </section>}

    {made && !moving(build) && <Who key={members.map(member => member.job).join()} scene={made} onChange={() => setError('')} />}
  </main>
}
