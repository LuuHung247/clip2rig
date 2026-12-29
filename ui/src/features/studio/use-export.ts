/** The format list of one video or scene, and the format this browser last chose. */
import { useEffect, useRef, useState } from 'react'
import { Away, retryDelay } from '@/lib/away'
import { loadFormats } from './export-api'
import type { Formats } from './export-api'

const STORAGE_KEY = 'clip2rig.export-format'

function remembered(): string {
  try {
    return localStorage.getItem(STORAGE_KEY) ?? ''
  } catch {
    // Storage can be blocked; the choice then lasts for this page only.
    return ''
  }
}

const none: Formats = { formats: [], hasCamera: false, stillShots: [] }

/** stamp: any value that changes when the camera does, so the list is read again. */
export function useExport(base: string | undefined, stamp?: string) {
  const [result, setResult] = useState<Formats & { base?: string; error: string }>({ ...none, error: '' })
  const [last, setLast] = useState(remembered)
  const [attempt, setAttempt] = useState(0)
  const tries = useRef(0)

  useEffect(() => {
    if (!base) return
    const abort = new AbortController()
    let timer: number | undefined
    loadFormats(base, abort.signal)
      .then(found => {
        if (abort.signal.aborted) return
        tries.current = 0
        setResult({ ...found, base, error: '' })
      })
      .catch((reason: unknown) => {
        if (abort.signal.aborted) return
        const error = reason instanceof Error ? reason.message : 'Could not read the list of formats.'
        // The list itself is the same everywhere: keep the last one read.
        setResult(last => ({ ...none, formats: last.formats, base, error }))
        if (reason instanceof Away) timer = window.setTimeout(() => setAttempt(value => value + 1), retryDelay(tries.current++))
      })
    return () => { abort.abort(); window.clearTimeout(timer) }
  }, [base, stamp, attempt])

  function choose(key: string) {
    setLast(key)
    try {
      localStorage.setItem(STORAGE_KEY, key)
    } catch {
      // Blocked storage only loses the memory of the choice.
    }
  }

  return { ...result, last, choose, retry: () => setAttempt(value => value + 1) }
}

export type ExportChoice = ReturnType<typeof useExport>
