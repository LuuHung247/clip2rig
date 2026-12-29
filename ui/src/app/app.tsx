import { lazy, Suspense } from 'react'
import { useCameraSlot } from '@/features/camera/slot'
import { Studio } from '@/features/studio/studio'

// Loaded on demand: most visits never open a scene.
const SceneView = lazy(() => import('@/features/studio/scene').then(module => ({ default: module.SceneView })))

const People = lazy(() => import('@/features/studio/people'))

export function App() {
  // ?people=<job> chooses the people of a video, ?scene=<id> opens a scene (with &people=1, its people),
  // ?video=<id> one video; without any, the list of products.
  const query = new URLSearchParams(window.location.search)
  const scene = query.get('scene') ?? undefined
  const people = query.get('people') ?? undefined
  if (people) return <Suspense><People jobId={scene ? undefined : people} sceneId={scene} /></Suspense>
  return scene ? <Suspense><SceneView id={scene} useCamera={useCameraSlot} /></Suspense> : <Studio useCamera={useCameraSlot} opened={query.get('video') ?? undefined} />
}
