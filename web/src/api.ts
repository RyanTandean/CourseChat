import { createClient } from '@supabase/supabase-js'

export const supabase = createClient(
  import.meta.env.VITE_SUPABASE_URL ?? 'http://127.0.0.1:8001',
  import.meta.env.VITE_SUPABASE_KEY ?? 'sample',
  { auth: { flowType: 'pkce' } }, // keeps tokens out of the address, which the router uses
)
const API = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

export type Coverage = 'not_yet' | 'covered' | 'excluded'
export type Flag = '' | 'important' | 'confusing'
export interface Course { id: string; name: string }
export interface Document {
  id: string; filename: string; pages: number; status: 'queued' | 'ready' | 'failed'; error: string | null
}
export interface Section {
  id: number; source: string; title: string; start_page: number; end_page: number; coverage: Coverage; flag: Flag
}
export interface Row { section: Section; kind: string; reason: string; question_ids: number[] }
export interface Today { session: number[]; minutes: number; study_now: Row[]; not_now: Row[] }
export interface Plan {
  exam_date: string | null; total: number; covered: number; solid: number; status: string; pace: string
  sections: (Section & { level: string })[]
  study_plan: { request: string; summary: string; days: PlanDay[] } | null
}
/** `day` is YYYY-MM-DD. */
export interface PlanDay { day: string; steps: { section_id: number; task: 'read' | 'practise' | 'review'; minutes: number }[] }
export interface Proposal {
  summary: string; exam_date: string | null; days: PlanDay[]
  coverage: { section_id: number; coverage: Coverage; reason: string }[]
  questions: { section_id: number; reason: string }[]
}
export interface Coach {
  status: 'idle' | 'working' | 'waiting' | 'failed'; error: string | null; request: string | null
  proposal: Proposal | null; outcome?: string[]
}
export interface Question {
  id: number; section_id: number; kind: 'multiple_choice' | 'short_answer'; question: string; options: string[]
}
export interface Result {
  id: number; score: number; feedback: string; answer: string; explanation: string
  source: string; page: number; quote: string
}
export type MarkKind = 'important' | 'confusing' | 'excluded'
export interface Mark {
  id: number; source: string; page: number; quote: string; position: number; kind: MarkKind; comment: string
}
/** A word, then its left, top, right and bottom edges as fractions of the page. */
export type Word = [string, number, number, number, number]
export interface Source { source: string; page: number; section: string; excerpt: string }
export interface Message { role: 'user' | 'assistant'; content: string; sources: Source[] }
export interface Job {
  id: string; status: 'queued' | 'running' | 'done' | 'failed'; error: string | null
  result: { added?: number; dropped?: string[]; cancelled?: boolean } | null
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

async function send(method: string, path: string, body?: unknown): Promise<Response> {
  const { data } = await supabase.auth.getSession()
  const headers: Record<string, string> = { Authorization: `Bearer ${data.session?.access_token ?? ''}` }
  if (body !== undefined && !(body instanceof FormData)) headers['Content-Type'] = 'application/json'
  let response: Response
  try {
    response = await fetch(API + path, {
      method, headers, body: body === undefined || body instanceof FormData ? body : JSON.stringify(body),
    })
  } catch {
    throw new ApiError('Could not reach the server. Check your connection and try again.', 0)
  }
  if (response.ok) return response
  if (response.status === 401) await supabase.auth.signOut({ scope: 'local' }) // back to the sign-in screen
  const detail = await response.json().then((b) => b.detail, () => null)
  throw new ApiError(
    typeof detail === 'string' ? detail
      : response.status === 422 ? 'Something you entered is not valid. Check it and try again.'
        : 'Something went wrong. Try again.',
    response.status,
  )
}

const json = async <T>(method: string, path: string, body?: unknown): Promise<T> =>
  (await send(method, path, body)).json()
const done = async (method: string, path: string, body?: unknown): Promise<void> => {
  await send(method, path, body)
}

export const api = {
  courses: () => json<Course[]>('GET', '/courses'),
  addCourse: (name: string) => json<Course>('POST', '/courses', { name }),
  changeCourse: (id: string, change: { name?: string; exam_date?: string | null }) =>
    done('PATCH', `/courses/${id}`, change),
  deleteCourse: (id: string) => done('DELETE', `/courses/${id}`),

  documents: (id: string) => json<Document[]>('GET', `/courses/${id}/documents`),
  upload: (id: string, file: File, readImages: boolean) => {
    const form = new FormData()
    form.append('file', file)
    form.append('read_images', String(readImages))
    return json<{ job_id: string }>('POST', `/courses/${id}/documents`, form)
  },
  deleteDocument: (id: string, document: string) => done('DELETE', `/courses/${id}/documents/${document}`),
  page: async (id: string, document: string, page: number, quote: string) =>
    (await send('GET', `/courses/${id}/documents/${document}/pages/${page}?${new URLSearchParams({ quote })}`)).blob(),

  words: (id: string, document: string, page: number) =>
    json<{ ratio: number; words: Word[] }>('GET', `/courses/${id}/documents/${document}/pages/${page}/words`),

  marks: (id: string) => json<Mark[]>('GET', `/courses/${id}/marks`),
  addMark: (id: string, document: string, mark: Omit<Mark, 'id' | 'source'>) =>
    done('POST', `/courses/${id}/documents/${document}/marks`, mark),
  changeMark: (id: string, mark: number, change: Pick<Mark, 'kind' | 'comment'>) =>
    done('PATCH', `/courses/${id}/marks/${mark}`, change),
  deleteMark: (id: string, mark: number) => done('DELETE', `/courses/${id}/marks/${mark}`),

  today: (id: string) => json<Today>('GET', `/courses/${id}/today`),
  plan: (id: string) => json<Plan>('GET', `/courses/${id}/plan`),
  changeSection: (id: string, section: number, change: Partial<Pick<Section, 'title' | 'coverage' | 'flag'>>) =>
    done('PATCH', `/courses/${id}/sections/${section}`, change),
  addQuiz: (id: string, section: number) =>
    json<{ job_id: string }>('POST', `/courses/${id}/sections/${section}/quiz`),
  job: (id: string, job: string) => json<Job>('GET', `/courses/${id}/jobs/${job}`),

  question: (id: string, question: number) => json<Question>('GET', `/courses/${id}/questions/${question}`),
  removeQuestion: (id: string, question: number) => done('DELETE', `/courses/${id}/questions/${question}`),
  answer: (id: string, question: number, response: string) =>
    json<Result>('POST', `/courses/${id}/questions/${question}/attempts`, { response }),
  overrule: (id: string, attempt: number) => done('POST', `/courses/${id}/attempts/${attempt}/overrule`),

  coach: (id: string) => json<Coach>('GET', `/courses/${id}/coach`),
  askCoach: (id: string, message: string) => json<Coach>('POST', `/courses/${id}/coach`, { message }),
  decide: (id: string, decision: { accepted: string[] } | { change: string }) =>
    json<Coach>('POST', `/courses/${id}/coach/decision`, decision),
  discardProposal: (id: string) => done('DELETE', `/courses/${id}/coach`),
  deleteStudyPlan: (id: string) => done('DELETE', `/courses/${id}/study-plan`),

  chat: (id: string) => json<Message[]>('GET', `/courses/${id}/chat`),
  ask: (id: string, message: string) => json<Message>('POST', `/courses/${id}/chat`, { message }),
  clearChat: (id: string) => done('DELETE', `/courses/${id}/chat`),

  exportData: async () => (await send('GET', '/me/export')).blob(),
  deleteAccount: () => done('DELETE', '/me'),
}
