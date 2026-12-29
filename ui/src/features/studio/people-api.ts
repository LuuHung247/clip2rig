/** The calls of the screen "people of a scene". */
import { request } from './data'
import type { Build, Point } from './data'

export type Candidate = { n: number; picture: string; heldBy?: string }
export type Shot = { job: string; label: string; start: number; end: number }
export type Question = Shot & { id: string; member: string; candidates: Candidate[]; note?: string; unsure?: { by: string; reason: string } }
export type Cast = {
  status: 'running' | 'ready' | 'error'; detail?: string; waiting?: string; error?: string; questions: Question[]
  notHere?: (Shot & { id: string })[]; notFound?: { job: string; label: string; shots: [number, number][] }[]
  stillMissing?: (Shot & { gone: [number, number][] })[]
  last?: Shot & { kind: 'pick' | 'hand' | 'not_here' }
}
export type Manual = { job: string; frames: [number, number] }
export type Answer = number | 'not_here' | 'other' | 'undo' | 'at' | 'undo_last'

const send = (url: string, method: string, body?: unknown) => request(url, {
  method, body: body === undefined ? undefined : JSON.stringify(body), headers: { 'Content-Type': 'application/json' },
})
const castUrl = (scene: string) => `/api/scenes/${encodeURIComponent(scene)}/cast`

export async function startBuild(video: string, scene: string | undefined, people: { name: string; frame: number; point: Point }[], fps?: number) {
  return (await send('/api/scene-builds', 'POST', { video, scene, people, fps, by: 'user' })) as Build
}

export const runAgain = (build: string, job: string) => send(`/api/scene-builds/${build}/people/${job}`, 'POST', { by: 'user' })
export const leaveOut = (build: string, job: string) => send(`/api/scene-builds/${build}/people/${job}`, 'DELETE', { by: 'user' })
export const cancelBuild = (build: string) => send(`/api/scene-builds/${build}`, 'DELETE', { by: 'user' })

export async function saveMembers(scene: string, members: { job: string; label: string }[]) {
  await send(`/api/scenes/${encodeURIComponent(scene)}`, 'PUT', { members, by: 'user' })
}

export async function loadCast(scene: string, signal?: AbortSignal) {
  const value = await request(castUrl(scene), { signal, cache: 'no-store' }) as Cast
  if (!Array.isArray(value?.questions)) throw new Error('Could not read the "who is who" questions.')
  return value
}

export async function answerCast(scene: string, id: string, answer: Answer, extra?: Record<string, unknown>) {
  return (await send(castUrl(scene), 'POST', { id, answer, by: 'user', ...extra })) as { manual?: Manual }
}
