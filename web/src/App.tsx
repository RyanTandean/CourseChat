import type { Session } from '@supabase/supabase-js'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { api, supabase, type Course } from './api'
import { go, link, useRoute, VIEWS } from './router'
import { Account } from './screens/Account'
import { Chat } from './screens/Chat'
import { NewCourse } from './screens/NewCourse'
import { Notes } from './screens/Notes'
import { Plan } from './screens/Plan'
import { SignIn } from './screens/SignIn'
import { Today } from './screens/Today'
import { Loading, Problem } from './ui'

const LABELS = { today: 'Today', plan: 'Plan', chat: 'Chat', notes: 'Notes' }

export function App() {
  const [session, setSession] = useState<Session | null>()
  const queries = useQueryClient()
  const user = useRef<string | undefined>(undefined)
  useEffect(() => {
    const { data } = supabase.auth.onAuthStateChange((_, next) => {
      // never show one account's data to the next person on this computer
      if (user.current && user.current !== next?.user.id) queries.clear()
      user.current = next?.user.id
      setSession(next)
    })
    return () => data.subscription.unsubscribe()
  }, [queries])

  if (session === undefined) return <Loading />
  return session ? <Main key={session.user.id} email={session.user.email ?? ''} /> : <SignIn />
}

function Main({ email }: { email: string }) {
  const route = useRoute()
  const { data: courses, error, refetch } = useQuery({ queryKey: ['courses'], queryFn: api.courses })
  const course = route.screen === 'course' ? courses?.find((c) => c.id === route.course) : undefined
  const first = courses?.[0]
  useEffect(() => {
    if (route.screen === 'home' && first) go(link(first.id))
  }, [route.screen, first])
  useEffect(() => {
    document.title = course && route.screen === 'course' ? `${LABELS[route.view]}, ${course.name}` : 'CourseChat'
  }, [course, route])

  return (
    <>
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById('main')?.focus() }}>
        Skip to content
      </a>
      <header className="top">
        <a className="brand" href="#/">CourseChat</a>
        {courses && courses.length > 0 && <CoursePicker courses={courses} current={course?.id ?? ''} />}
        <a href="#/account" aria-current={route.screen === 'account' ? 'page' : undefined}>Account</a>
      </header>
      {course && route.screen === 'course' && (
        <nav aria-label="Course">
          {VIEWS.map((view) => (
            <a key={view} href={link(course.id, view)} aria-current={route.view === view ? 'page' : undefined}>
              {LABELS[view]}
            </a>
          ))}
        </nav>
      )}
      <main id="main" tabIndex={-1}>
        <Problem error={error} retry={refetch} />
        {route.screen === 'account' ? <Account email={email} />
          : !courses ? !error && <Loading />
            : route.screen === 'new' || courses.length === 0 ? <NewCourse first={courses.length === 0} />
              : course && route.screen === 'course' ? <Screen key={course.id} course={course} view={route.view} />
                : route.screen === 'course' && <div className="empty stack"><h1>Course not found</h1><p>It may have been deleted. Choose another course above.</p></div>}
      </main>
    </>
  )
}

function Screen({ course, view }: { course: Course; view: (typeof VIEWS)[number] }) {
  // Today stays mounted so that a session survives a look at the notes or plan
  return (
    <>
      <div className="stack" hidden={view !== 'today'}><Today course={course} active={view === 'today'} /></div>
      {view === 'plan' && <div className="stack"><Plan course={course} /></div>}
      {view === 'chat' && <Chat course={course} />}
      {view === 'notes' && <Notes course={course} />}
    </>
  )
}

function CoursePicker({ courses, current }: { courses: Course[]; current: string }) {
  return (
    <label className="picker">
      <span className="visually-hidden">Course</span>
      <select value={current} onChange={(e) => go(e.target.value === 'new' ? '#/new' : link(e.target.value))}>
        {!current && <option value="">Choose a course</option>}
        {courses.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        <option value="new">Add a course…</option>
      </select>
    </label>
  )
}
