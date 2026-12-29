import { cancelFilmRate, takeFilmRate } from './data'
import type { Job } from './data'

/** People chosen for a scene and kept in this browser count frames too. */
const chosen = (id: string) => (localStorage.getItem(`clip2rig.people.${id}`) ?? '[]') !== '[]'

const number = (value: number) => Number(value.toFixed(1)).toLocaleString('en')

type Props = {
  job: Job
  /** Marks placed on the page and not yet run. */
  marked: boolean
  onJob: (job: Job) => void
  onError: (message: string) => void
  onSeek: (seconds: number) => void
}

/** The choice of frame rate: offered right after the upload, until something counts frames. */
export function FilmRate({ job, marked, onJob, onError, onSeek }: Props) {
  const media = job.media
  if (!media) return null
  const failed = (err: unknown) => onError(err instanceof Error ? err.message : 'Could not change the frame rate.')

  if (job.status === 'preparing') {
    return <p className="film-rate" role="status">Changing the frame rate...{' '}
      <button className="button quiet" type="button" onClick={() => void cancelFilmRate(job.id).catch(failed)}>Cancel</button>
    </p>
  }
  if (!job.rateOpen || marked || chosen(job.id)) return null

  const take = (rate: 'film' | 'file') => {
    if (chosen(job.id)) return onError('People are already chosen on this video, so the frame rate stays as it is.')
    void takeFilmRate(job.id, rate).then(onJob).catch(failed)
  }

  if (media.cadence) {
    return <p className="film-rate" role="note">Using {number(media.fps)} fps (original file {number(media.cadence.originalFps)}).{' '}
      <button className="button quiet" type="button" onClick={() => take('file')}>Keep the original rate</button>
    </p>
  }
  const found = media.filmRate
  if (!found) return null
  const fps = Math.round(found.fps)
  return <div className="film-rate" role="note">
    <p>This looks like a {fps} fps film. Convert to {fps} fps?{' '}
      <button className="button secondary" type="button" onClick={() => take('film')}>Convert to {fps}</button>
    </p>
    <p>{Math.round(found.repeated * 100)}% of the frames are repeats. At {fps} fps processing is about {number(media.fps / found.fps)} times faster,
      but small, fast effects made at {number(media.fps)} fps may be lost.
      {found.moving > 0 && <> In the parts sampled, ranges that seem to move at {number(media.fps)} fps: {found.moving}. See{' '}
        {found.at.map(second => <button className="button quiet" type="button" key={second} onClick={() => onSeek(second)}>second {number(second)}</button>)}</>}
    </p>
  </div>
}
