import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api, type Coach as CoachData, type Course, type Coverage, type Plan, type PlanDay, type Proposal } from '../api'
import { Text } from '../Text'
import { ConfirmButton, Heading, Loading, Problem } from '../ui'

const TASKS = { read: 'Read', practise: 'Practise', review: 'Review' }
const COVERAGE: Record<Coverage, string> = { not_yet: 'not covered yet', covered: 'covered', excluded: 'not on the exam' }
type Titles = Map<number, string>

export const today = () => new Date().toLocaleDateString('en-CA') // YYYY-MM-DD, in local time
const dateText = (day: string) =>
  new Date(`${day}T00:00`).toLocaleDateString(undefined, { weekday: 'long', month: 'long', day: 'numeric' })
export const titlesOf = (plan: Plan): Titles => new Map(plan.sections.map((s) => [s.id, s.title]))

/** Ask for a study plan, then accept, change or discard what the coach proposes. */
export function Coach({ course, plan }: { course: Course; plan: Plan }) {
  const queries = useQueryClient()
  const key = ['coach', course.id]
  const { data, error, refetch } = useQuery({
    queryKey: key, queryFn: () => api.coach(course.id),
    refetchInterval: (q) => (q.state.data?.status === 'working' ? 3000 : false),
  })
  const [outcome, setOutcome] = useState<string[]>([])
  const act = useMutation({
    mutationFn: (work: () => Promise<CoachData>) => work(),
    onMutate: () => setOutcome([]),
    onSuccess: (next) => {
      queries.setQueryData(key, next)
      if (next.outcome) {
        setOutcome(next.outcome)
        void queries.invalidateQueries({ queryKey: ['plan', course.id] })
        void queries.invalidateQueries({ queryKey: ['today', course.id] })
      }
    },
    onError: () => void refetch(),
  })
  const [request, setRequest] = useState('')

  if (error) return <Problem error={error} retry={refetch} />
  if (!data) return <Loading />
  const working = act.isPending || data.status === 'working'
  return (
    <section className="coach" aria-label="Study coach">
      <Problem error={act.error ?? (data.error && !working ? new Error(data.error) : null)} />
      <div role="status">
        {working && <Loading label="Working on it. This can take a minute" />}
        {outcome.length > 0 && <ul className="notice good">{outcome.map((o) => <li key={o}>{o}</li>)}</ul>}
      </div>
      {data.proposal ? (
        <Review
          key={JSON.stringify(data.proposal)} proposal={data.proposal} titles={titlesOf(plan)} busy={working}
          decide={(d) => act.mutate(() => api.decide(course.id, d))}
          discard={async () => { await api.discardProposal(course.id); await refetch() }}
        />
      ) : (
        <form onSubmit={(e) => {
          e.preventDefault()
          if (request.trim()) act.mutate(() => api.askCoach(course.id, request.trim()))
        }}>
          <label>What are you preparing for?
            <textarea rows={2} maxLength={2000} value={request} onChange={(e) => setRequest(e.target.value)}
              placeholder="I have a midterm on Friday and an hour a day" />
          </label>
          <p className="hint">You’ll get a study plan to look over. Nothing changes until you accept it.</p>
          <div className="actions"><button className="primary" disabled={working || !request.trim()}>Suggest a plan</button></div>
        </form>
      )}
    </section>
  )
}

function Review({ proposal, titles, busy, decide, discard }: {
  proposal: Proposal; titles: Titles; busy: boolean
  decide: (d: { accepted: string[] } | { change: string }) => void; discard: () => Promise<unknown>
}) {
  const title = (id: number) => titles.get(id) ?? 'A deleted section'
  const items: { id: string; label: ReactNode; reason?: string }[] = [
    ...(proposal.exam_date ? [{ id: 'exam_date', label: <>Set the exam date to {dateText(proposal.exam_date)}</> }] : []),
    ...proposal.coverage.map((c) => ({
      id: `coverage:${c.section_id}`, reason: c.reason,
      label: <>Mark <Text inline>{title(c.section_id)}</Text> as {COVERAGE[c.coverage]}</>,
    })),
    ...proposal.questions.map((q) => ({
      id: `questions:${q.section_id}`, reason: q.reason,
      label: <>Write practice questions on <Text inline>{title(q.section_id)}</Text></>,
    })),
    ...(proposal.days.length ? [{ id: 'days', label: <>Save this study plan</> }] : []),
  ]
  const [refused, setRefused] = useState<Set<string>>(new Set())
  const [change, setChange] = useState('')
  const top = useRef<HTMLDivElement>(null)
  useEffect(() => { top.current?.scrollIntoView?.({ block: 'nearest' }) }, [])
  const accepted = items.map((i) => i.id).filter((i) => !refused.has(i))
  const toggle = (id: string) => setRefused((old) => {
    const next = new Set(old)
    if (!next.delete(id)) next.add(id)
    return next
  })
  return (
    <div className="proposal" ref={top}>
      <Heading level={2}>Suggested plan</Heading>
      <Text>{proposal.summary}</Text>
      <Days days={proposal.days} titles={titles} />
      <form onSubmit={(e) => { e.preventDefault(); decide({ accepted }) }}>
        <fieldset>
          <legend>Choose what to accept</legend>
          {items.map((i) => (
            <label key={i.id} className="choice">
              <input type="checkbox" checked={!refused.has(i.id)} onChange={() => toggle(i.id)} />
              <span>{i.label}{i.reason && <span className="hint">{i.reason}</span>}</span>
            </label>
          ))}
        </fieldset>
        <div className="actions">
          <button className="primary" disabled={busy || !accepted.length}>Accept selected</button>
          <ConfirmButton label="Discard" title="Discard this plan?" detail="Nothing in it has been saved." action={discard} />
        </div>
      </form>
      <form onSubmit={(e) => { e.preventDefault(); if (change.trim()) decide({ change: change.trim() }) }}>
        <label>Want something different?
          <textarea rows={2} maxLength={2000} value={change} onChange={(e) => setChange(e.target.value)}
            placeholder="Make the days shorter, I work on Wednesday" />
        </label>
        <div className="actions"><button disabled={busy || !change.trim()}>Ask for changes</button></div>
      </form>
    </div>
  )
}

export function Days({ days, titles }: { days: PlanDay[]; titles: Titles }) {
  return (
    <ol className="days">
      {days.map((d) => (
        <li key={d.day} aria-current={d.day === today() ? 'date' : undefined}>
          <h3>{dateText(d.day)}{d.day === today() && ', today'}</h3>
          <Steps day={d} titles={titles} />
        </li>
      ))}
    </ol>
  )
}

export const Steps = ({ day, titles }: { day: PlanDay; titles: Titles }) => (
  <ul>
    {day.steps.map((s, i) => (
      <li key={i}>{TASKS[s.task]} <Text inline>{titles.get(s.section_id) ?? 'a deleted section'}</Text>, {s.minutes} min</li>
    ))}
  </ul>
)

export function SavedPlan({ course, plan }: { course: Course; plan: Plan }) {
  const queries = useQueryClient()
  if (!plan.study_plan) return null
  const ahead = plan.study_plan.days.filter((d) => d.day >= today())
  return (
    <section className="saved-plan" aria-label="Your study plan">
      <h2>Your study plan</h2>
      {ahead.length ? <Days days={ahead} titles={titlesOf(plan)} />
        : <p>This plan has finished. Ask for a new one above.</p>}
      <ConfirmButton
        className="quiet" label="Delete plan" title="Delete your study plan?"
        detail="Your progress, questions and exam date stay as they are."
        action={async () => {
          await api.deleteStudyPlan(course.id)
          await queries.invalidateQueries({ queryKey: ['plan', course.id] })
        }}
      />
    </section>
  )
}
