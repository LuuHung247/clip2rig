/** The camera of one video: read it, start a solve, follow it until it ends. */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Away, retryDelay } from '@/lib/away'
import { loadCamera, startCamera } from './api'
import type { CameraStatus } from './types'

const POLL_MS = 1000
/** A scene shares one video: any member's camera is the scene's, a running solve first. */
const PRIORITY = { running: 3, complete: 2, error: 1, none: 0 }

export type CameraState =
  | { phase: 'loading' }
  | { phase: 'unreachable'; error: string }
  | (CameraStatus & { phase: 'ready'; job: string; lost: boolean })

async function find(jobs: string[], signal: AbortSignal) {
  const read = await Promise.allSettled(jobs.map(async job => ({ job, ...await loadCamera(job, signal) })))
  const found = read.flatMap(result => result.status === 'fulfilled' ? [result.value] : [])
  if (!found.length) throw (read[0] as PromiseRejectedResult).reason
  return found.reduce((best, next) => PRIORITY[next.status] > PRIORITY[best.status] ? next : best)
}

// A TypeError here comes from reading the answer: its words are not for the animator.
const message = (reason: unknown) => reason instanceof Error && !(reason instanceof TypeError)
  ? reason.message : 'Could not read the camera.'

export function useCamera(jobIds: string[]) {
  const key = jobIds.join(',')
  const [attempt, setAttempt] = useState(0)
  const [result, setResult] = useState<{ key: string; state: CameraState }>({ key: '', state: { phase: 'loading' } })
  const action = useRef<AbortController | null>(null)
  const tries = useRef(0)
  const state: CameraState = result.key === key ? result.state : { phase: 'loading' }

  useEffect(() => {
    if (!key) return
    const abort = new AbortController()
    let timer: number | undefined
    const set = (next: CameraState) => { if (!abort.signal.aborted) setResult({ key, state: next }) }
    async function poll(current: Extract<CameraState, { phase: 'ready' }>) {
      let next = current
      try {
        next = { phase: 'ready', job: current.job, lost: false, ...await loadCamera(current.job, abort.signal) }
      } catch (reason) {
        if (!(reason instanceof Away)) return set({ phase: 'unreachable', error: message(reason) })
        // Not swallowed: the running view says the connection is lost and keeps asking.
        next = { ...current, lost: true }
      }
      set(next)
      if (next.status === 'running' && !abort.signal.aborted) timer = window.setTimeout(() => void poll(next), POLL_MS)
    }
    find(key.split(','), abort.signal).then(found => {
      tries.current = 0
      const first: CameraState = { phase: 'ready', lost: false, ...found }
      set(first)
      if (found.status === 'running' && !abort.signal.aborted) timer = window.setTimeout(() => void poll(first), POLL_MS)
    }).catch((reason: unknown) => {
      set({ phase: 'unreachable', error: message(reason) })
      if (reason instanceof Away && !abort.signal.aborted) {
        timer = window.setTimeout(() => setAttempt(value => value + 1), retryDelay(tries.current++))
      }
    })
    return () => {
      abort.abort()
      window.clearTimeout(timer)
    }
  }, [key, attempt])

  useEffect(() => () => action.current?.abort(), [key])

  const reload = useCallback(() => {
    setResult({ key: '', state: { phase: 'loading' } })
    setAttempt(value => value + 1)
  }, [])

  const start = useCallback(async (job: string) => {
    const abort = new AbortController()
    action.current?.abort()
    action.current = abort
    setResult({ key: '', state: { phase: 'loading' } })
    try {
      await startCamera(job, abort.signal)
      if (!abort.signal.aborted) setAttempt(value => value + 1)
    } catch (reason) {
      // Refused or lost: "Try again" reads the real state instead of asking twice.
      if (!abort.signal.aborted) setResult({ key, state: { phase: 'unreachable', error: message(reason) } })
    }
  }, [key])

  return { state, reload, start }
}
