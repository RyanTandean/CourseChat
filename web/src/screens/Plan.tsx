import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { api, type Course, type Coverage, type Flag, type Plan as PlanData } from '../api'
import { link } from '../router'
import { Text } from '../Text'
import { Heading, Loading, Meter, Problem } from '../ui'
import { Coach, SavedPlan } from './Coach'
import { pages } from './Today'

type Item = PlanData['sections'][number]

export const upTo = (sections: Item[], last: Item) =>
  sections.filter((s) => s.source === last.source && s.start_page <= last.start_page && s.coverage === 'not_yet')

export function Plan({ course }: { course: Course }) {
  const queries = useQueryClient()
  const { data: plan, error, refetch } = useQuery({ queryKey: ['plan', course.id], queryFn: () => api.plan(course.id) })
  const change = useMutation({
    mutationFn: (work: () => Promise<unknown>) => work(),
    onSettled: () => Promise.all([
      queries.invalidateQueries({ queryKey: ['plan', course.id] }),
      queries.invalidateQueries({ queryKey: ['today', course.id] }),
    ]),
  })
  if (error) return <Problem error={error} retry={refetch} />
  if (!plan) return <Loading />

  const set = (section: number, value: Parameters<typeof api.changeSection>[2]) =>
    change.mutate(() => api.changeSection(course.id, section, value))
  return (
    <>
      <Heading>Plan</Heading>
      <label className="exam">Exam date
        <input type="date" key={plan.exam_date} defaultValue={plan.exam_date ?? ''} onBlur={(e) => {
          const date = e.target.value || null
          if (date !== plan.exam_date && e.target.validity.valid) change.mutate(() => api.changeCourse(course.id, { exam_date: date }))
        }} />
      </label>
      <Problem error={change.error} />
      {!plan.sections.length ? (
        <p className="notice">Your sections show up here once you <a href={link(course.id, 'notes')}>add notes</a>.</p>
      ) : (
        <>
          <p className="lead">{plan.status}</p>
          {plan.pace && <p>{plan.pace}</p>}
          <div className="meters">
            <Meter label="Covered" value={plan.covered} total={plan.total} />
            <Meter label="Solid" value={plan.solid} total={plan.total} />
          </div>
          <Coach course={course} plan={plan} />
          <SavedPlan course={course} plan={plan} />
          <h2>Sections</h2>
          <p className="hint">You set what’s covered. The level comes only from your answers.</p>
          <ol className="sections" aria-busy={change.isPending}>
            {plan.sections.map((s) => (
              <SectionItem
                key={s.id} section={s} set={(value) => set(s.id, value)}
                coverUpTo={upTo(plan.sections, s).length > 1
                  ? () => change.mutate(() => Promise.all(
                      upTo(plan.sections, s).map((x) => api.changeSection(course.id, x.id, { coverage: 'covered' })),
                    ))
                  : undefined}
              />
            ))}
          </ol>
        </>
      )}
    </>
  )
}

function SectionItem({ section, set, coverUpTo }: {
  section: Item; set: (value: { title?: string; coverage?: Coverage; flag?: Flag }) => void; coverUpTo?: () => void
}) {
  const [renaming, setRenaming] = useState(false)
  return (
    <li className={section.coverage}>
      <div className="name">
        {renaming ? (
          <form onSubmit={(e) => {
            e.preventDefault()
            const title = String(new FormData(e.currentTarget).get('title')).trim()
            if (title && title !== section.title) set({ title })
            setRenaming(false)
          }}>
            <input name="title" aria-label="Section name" defaultValue={section.title} maxLength={100} required autoFocus />
            <button>Save</button>
          </form>
        ) : (
          <h3><Text inline>{section.title}</Text></h3>
        )}
        <p className="hint">{pages(section)}</p>
        <div className="actions">
          {!renaming && <button type="button" className="quiet" onClick={() => setRenaming(true)}>Rename<span className="visually-hidden"> {section.title}</span></button>}
          {coverUpTo && <button type="button" className="quiet" onClick={coverUpTo}>Mark covered up to here</button>}
        </div>
      </div>
      <p className={`level ${section.level.replace(' ', '-')}`}><span className="visually-hidden">Level: </span>{section.level}</p>
      <label><span className="visually-hidden">Coverage of {section.title}</span>
        <select value={section.coverage} onChange={(e) => set({ coverage: e.target.value as Coverage })}>
          <option value="not_yet">Not covered yet</option>
          <option value="covered">Covered</option>
          <option value="excluded">Not on the exam</option>
        </select>
      </label>
      <label><span className="visually-hidden">Mark {section.title} as</span>
        <select value={section.flag} onChange={(e) => set({ flag: e.target.value as Flag })}>
          <option value="">No mark</option>
          <option value="important">Important</option>
          <option value="confusing">Confusing</option>
        </select>
      </label>
    </li>
  )
}
