import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { api, type Course, type Row } from '../api'
import { link } from '../router'
import { Text } from '../Text'
import { Heading, Loading, Problem } from '../ui'
import { Steps, titlesOf, today as localToday } from './Coach'
import { Practice } from './Practice'

type Making = Record<number, { busy: boolean; message: string; dropped?: string[] }>

export const pages = (s: { source: string; start_page: number; end_page: number }) =>
  `${s.source}, ${s.start_page === s.end_page ? `page ${s.start_page}` : `pages ${s.start_page}–${s.end_page}`}`
export const count = (n: number, thing: string) => `${n} ${thing}${n === 1 ? '' : 's'}`

export function Today({ course, active }: { course: Course; active: boolean }) {
  const [session, setSession] = useState<number[] | null>(null)
  const [making, setMaking] = useState<Making>({})
  const queries = useQueryClient()
  const today = useQuery({ queryKey: ['today', course.id], queryFn: () => api.today(course.id), enabled: active })
  const plan = useQuery({ queryKey: ['plan', course.id], queryFn: () => api.plan(course.id), enabled: active })

  const make = async (section: number) => {
    const update = (state: Making[number]) => setMaking((all) => ({ ...all, [section]: state }))
    update({ busy: true, message: 'Writing questions and checking each one…' })
    try {
      const { job_id } = await api.addQuiz(course.id, section)
      let job = await api.job(course.id, job_id)
      while (job.status === 'queued' || job.status === 'running') {
        await new Promise((resolve) => setTimeout(resolve, 1500))
        job = await api.job(course.id, job_id)
      }
      if (job.status === 'failed') throw new Error(job.error ?? 'Something went wrong. Try again.')
      const added = job.result?.added ?? 0
      update({
        busy: false, dropped: job.result?.dropped,
        message: added ? `Added ${count(added, 'question')}.` : 'No questions passed the checks this time.',
      })
      await queries.invalidateQueries({ queryKey: ['today', course.id] })
    } catch (e) {
      update({ busy: false, message: (e as Error).message })
    }
  }

  if (session) {
    return (
      <Practice course={course} ids={session} onEnd={() => {
        setSession(null)
        void queries.invalidateQueries({ queryKey: ['today', course.id] })
        void queries.invalidateQueries({ queryKey: ['plan', course.id] })
      }} />
    )
  }
  if (today.error || plan.error) {
    return <Problem error={today.error ?? plan.error} retry={() => { void today.refetch(); void plan.refetch() }} />
  }
  if (!today.data || !plan.data) return <Loading />
  const { study_now, not_now, minutes } = today.data
  if (!plan.data.sections.length) {
    return (
      <div className="empty stack">
        <Heading>Add your notes to begin</Heading>
        <p>Once a PDF has been read, its sections show up here.</p>
        <a className="button primary" href={link(course.id, 'notes')}>Add notes</a>
      </div>
    )
  }
  const planned = plan.data.study_plan?.days.find((d) => d.day === localToday())
  const row = (r: Row) => (
    <SectionRow key={r.section.id} row={r} making={making[r.section.id]} practise={setSession} make={make} />
  )
  return (
    <>
      <Heading>Today</Heading>
      <p className="lead">{plan.data.status}</p>
      {today.data.session.length > 0 ? (
        <button type="button" className="primary large" onClick={() => setSession(today.data.session)}>
          Start {count(today.data.session.length, 'question')}, about {minutes} min
        </button>
      ) : study_now.length === 0 && (
        plan.data.covered ? <p className="notice good">You’re done for today.</p>
          : <p className="notice">Mark the sections you’ve covered in <a href={link(course.id, 'plan')}>Plan</a>, and they’ll show up here.</p>
      )}
      {planned && (
        <section className="planned" aria-label="Planned for today">
          <h2>Planned for today</h2>
          <Steps day={planned} titles={titlesOf(plan.data)} />
        </section>
      )}
      {study_now.length > 0 && <><h2>Study next</h2><ul className="rows">{study_now.map(row)}</ul></>}
      {not_now.length > 0 && (
        <details>
          <summary>Not recommended now ({not_now.length})</summary>
          <ul className="rows">{not_now.map(row)}</ul>
        </details>
      )}
    </>
  )
}

function SectionRow({ row, making, practise, make }: {
  row: Row; making?: Making[number]; practise: (ids: number[]) => void; make: (section: number) => void
}) {
  const { section, question_ids: ids } = row
  return (
    <li className={`kind-${row.kind}`}>
      <div>
        <h3><Text inline>{section.title}</Text></h3>
        <p>{row.reason}</p>
        <p className="hint">{pages(section)}</p>
      </div>
      <div className="actions">
        {ids.length > 0 && (
          <button type="button" onClick={() => practise(ids)}>
            Practise {count(ids.length, 'question')}<span className="visually-hidden"> on {section.title}</span>
          </button>
        )}
        {section.coverage !== 'excluded' && (
          <button type="button" disabled={making?.busy} onClick={() => make(section.id)}>
            Make questions<span className="visually-hidden"> on {section.title}</span>
          </button>
        )}
      </div>
      <div className="making" role="status">
        {making && <p>{making.message}</p>}
        {!!making?.dropped?.length && (
          <details>
            <summary>{count(making.dropped.length, 'question')} dropped for failing a check</summary>
            <ul>{making.dropped.map((reason) => <li key={reason}><Text inline>{reason}</Text></li>)}</ul>
          </details>
        )}
      </div>
    </li>
  )
}
