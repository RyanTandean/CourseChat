import { useSyncExternalStore } from 'react'

export const VIEWS = ['today', 'plan', 'chat', 'notes'] as const
export type View = (typeof VIEWS)[number]
export type Route =
  | { screen: 'home' | 'new' | 'account' }
  | { screen: 'course'; course: string; view: View }

export function parse(hash: string): Route {
  const [first, second] = hash.replace(/^#\/?/, '').split('/')
  if (first === 'new' || first === 'account') return { screen: first }
  if (first === 'course' && second) {
    const view = hash.split('/')[3] as View
    return { screen: 'course', course: second, view: VIEWS.includes(view) ? view : 'today' }
  }
  return { screen: 'home' }
}

export const link = (course: string, view: View = 'today') => `#/course/${course}/${view}`
export const go = (hash: string) => { window.location.hash = hash }

export function useRoute(): Route {
  const hash = useSyncExternalStore(
    (changed) => {
      window.addEventListener('hashchange', changed)
      return () => window.removeEventListener('hashchange', changed)
    },
    () => window.location.hash,
  )
  return parse(hash)
}
