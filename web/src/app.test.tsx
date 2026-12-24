import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api, supabase, type Plan as PlanData, type Word } from './api'
import { boxes, locate, selectedWords } from './marks'
import { parse } from './router'
import { Chat } from './screens/Chat'
import { Coach } from './screens/Coach'
import { upTo } from './screens/Plan'
import { Practice } from './screens/Practice'
import { Text, toMath } from './Text'

const course = { id: 'c1', name: 'MATH239' }
type Reply = { status?: number; body?: unknown }
let replies: Record<string, Reply | Reply[]>
let requests: { method: string; path: string; body: string | null }[]

beforeEach(() => {
  replies = {}
  requests = []
  vi.spyOn(supabase.auth, 'getSession').mockResolvedValue({ data: { session: { access_token: 'token' } } } as never)
  vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
    const path = new URL(url).pathname
    requests.push({ method: init.method!, path, body: init.body as string | null })
    const found = replies[`${init.method} ${path}`]
    const reply = Array.isArray(found) ? found.shift() : found
    if (!reply) throw new TypeError('offline')
    const status = reply.status ?? 200
    return new Response(status === 204 ? null : JSON.stringify(reply.body), { status })
  })
})
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

const show = (ui: ReactNode) => render(
  <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>{ui}</QueryClientProvider>,
)

describe('text', () => {
  it('turns the model’s maths into maths and leaves dollar signs alone', () => {
    expect(toMath(String.raw`if \(x\) then \[y\]`)).toBe('if $$x$$ then \n$$\ny\n$$\n')
    const { container } = show(<Text>{String.raw`It costs $5 or $6, and \(\frac{1}{2}\).`}</Text>)
    expect(container.textContent).toContain('$5 or $6')
    expect(container.querySelectorAll('.katex')).toHaveLength(1)
  })

  it('never loads pictures or runs HTML from notes or the model', () => {
    const { container } = show(<Text>{'![x](https://evil.example/?data) <script>1</script> <img src=x> [go](javascript:alert(1))'}</Text>)
    expect(container.querySelector('img, script')).toBeNull()
    expect(container.querySelector('a')?.getAttribute('href') ?? '').not.toContain('javascript')
  })
})

describe('addresses', () => {
  it.each([
    ['', { screen: 'home' }], ['#/new', { screen: 'new' }],
    ['#/course/abc/plan', { screen: 'course', course: 'abc', view: 'plan' }],
    ['#/course/abc/nonsense', { screen: 'course', course: 'abc', view: 'today' }],
  ])('%s', (hash, route) => expect(parse(hash)).toEqual(route))
})

describe('requests', () => {
  it('sends the sign-in token and reports the server’s own message', async () => {
    replies['GET /courses'] = { status: 429, body: { detail: 'Limit reached.' } }
    await expect(api.courses()).rejects.toThrow('Limit reached.')
  })
  it('explains being offline', () => expect(api.courses()).rejects.toThrow('Could not reach the server'))
  it('does not show raw validation errors', async () => {
    replies['GET /courses'] = { status: 422, body: { detail: [{ loc: ['body'] }] } }
    await expect(api.courses()).rejects.toThrow('not valid')
  })
  it('signs out when the server no longer accepts the token', async () => {
    const signOut = vi.spyOn(supabase.auth, 'signOut').mockResolvedValue({ error: null })
    replies['GET /courses'] = { status: 401, body: { detail: 'Sign in to continue.' } }
    await expect(api.courses()).rejects.toThrow()
    expect(signOut).toHaveBeenCalledOnce()
  })
})

describe('practice', () => {
  const question = (id: number) => ({ id, section_id: 1, kind: 'multiple_choice', question: `Question ${id}?`, options: ['one', 'two', 'three', 'four'] })
  const result = { id: 9, score: 0, feedback: '', answer: 'two', explanation: 'Because.', source: 'a.pdf', page: 3, quote: 'the quote' }
  beforeEach(() => {
    replies['GET /courses/c1/questions/1'] = { body: question(1) }
    replies['GET /courses/c1/questions/2'] = { body: question(2) }
    replies['GET /courses/c1/documents'] = { body: [] }
  })

  it('goes from a wrong answer, through disagreeing, to the final score', async () => {
    const user = userEvent.setup()
    const end = vi.fn()
    replies['POST /courses/c1/questions/1/attempts'] = { body: result }
    replies['POST /courses/c1/attempts/9/overrule'] = { status: 204 }
    replies['POST /courses/c1/questions/2/attempts'] = { body: { ...result, id: 10 } }
    show(<Practice course={course} ids={[1, 2]} onEnd={end} />)

    await user.click(await screen.findByRole('radio', { name: /one/ }))
    await user.click(screen.getByRole('button', { name: 'Check answer' }))
    expect(document.activeElement).toBe(await screen.findByRole('heading', { name: 'Not quite' }))
    expect(screen.getByText('two')).toBeTruthy()
    await user.click(screen.getByRole('button', { name: /I disagree/ }))
    await screen.findByRole('heading', { name: 'Correct' })
    await user.click(screen.getByRole('button', { name: 'Next question' }))

    await user.click(await screen.findByRole('radio', { name: /one/ }))
    await user.click(screen.getByRole('button', { name: 'Check answer' }))
    await user.click(await screen.findByRole('button', { name: 'Finish' }))
    expect(screen.getByText('1 of 2 correct')).toBeTruthy()
    await user.click(screen.getByRole('button', { name: 'Back to Today' }))
    expect(end).toHaveBeenCalledOnce()
  })

  it('leaves removed questions out of the score', async () => {
    const user = userEvent.setup()
    replies['POST /courses/c1/questions/1/attempts'] = { body: result }
    replies['DELETE /courses/c1/questions/1'] = { status: 204 }
    show(<Practice course={course} ids={[1]} onEnd={() => {}} />)
    await user.click(await screen.findByRole('radio', { name: /one/ }))
    await user.click(screen.getByRole('button', { name: 'Check answer' }))
    await user.click(await screen.findByRole('button', { name: /Bad question/ }))
    expect(await screen.findByText('0 of 0 correct')).toBeTruthy()
  })

  it('keeps the answer when checking fails', async () => {
    const user = userEvent.setup()
    replies['POST /courses/c1/questions/1/attempts'] = { status: 502, body: { detail: 'Busy. Your answer was not saved.' } }
    show(<Practice course={course} ids={[1]} onEnd={() => {}} />)
    await user.click(await screen.findByRole('radio', { name: /one/ }))
    await user.click(screen.getByRole('button', { name: 'Check answer' }))
    expect((await screen.findByRole('alert')).textContent).toContain('not saved')
    expect((screen.getByRole('radio', { name: /one/ }) as HTMLInputElement).checked).toBe(true)
  })
})

describe('coach', () => {
  const plan = { sections: [{ id: 7, title: 'Sums' }, { id: 8, title: 'Bijections' }] } as PlanData
  const proposal = {
    summary: 'Start with sums.', exam_date: '2027-01-08', questions: [],
    coverage: [{ section_id: 8, coverage: 'excluded', reason: 'You said it is not tested.' }],
    days: [{ day: '2027-01-04', steps: [{ section_id: 7, task: 'read', minutes: 30 }] }],
  }

  it('accepts only what is left ticked', async () => {
    const user = userEvent.setup()
    replies['GET /courses/c1/coach'] = { body: { status: 'waiting', error: null, request: 'x', proposal } }
    replies['POST /courses/c1/coach/decision'] = { body: { status: 'idle', error: null, request: null, proposal: null, outcome: ['Study plan saved.'] } }
    const decide = vi.spyOn(api, 'decide')
    show(<Coach course={course} plan={plan} />)
    expect(await screen.findByText(/January 4/)).toBeTruthy()
    await user.click(screen.getByRole('checkbox', { name: /Bijections as not on the exam/ }))
    await user.click(screen.getByRole('button', { name: 'Accept selected' }))
    expect(await screen.findByText('Study plan saved.')).toBeTruthy()
    expect(decide).toHaveBeenCalledWith('c1', { accepted: ['exam_date', 'days'] })
    expect(screen.queryByText('Suggested plan')).toBeNull()
  })

  it('keeps the request when it fails', async () => {
    const user = userEvent.setup()
    replies['GET /courses/c1/coach'] = { body: { status: 'idle', error: null, request: null, proposal: null } }
    replies['POST /courses/c1/coach'] = { body: { status: 'failed', error: 'The coach could not reach the model.', request: null, proposal: null } }
    show(<Coach course={course} plan={plan} />)
    const box = await screen.findByRole<HTMLTextAreaElement>('textbox', { name: /preparing for/ })
    await user.type(box, 'Midterm Friday')
    await user.click(screen.getByRole('button', { name: 'Suggest a plan' }))
    expect((await screen.findByRole('alert')).textContent).toContain('could not reach')
    expect(box.value).toBe('Midterm Friday')
  })
})

describe('chat', () => {
  it('gives the question back if it could not be answered', async () => {
    const user = userEvent.setup()
    replies['GET /courses/c1/chat'] = { body: [] }
    replies['GET /courses/c1/documents'] = { body: [] }
    replies['POST /courses/c1/chat'] = { status: 502, body: { detail: 'Could not get an answer.' } }
    show(<Chat course={course} />)
    const box = await screen.findByRole<HTMLTextAreaElement>('textbox', { name: 'Your question' })
    await user.type(box, 'What is a series?{Enter}')
    await screen.findByRole('alert')
    await waitFor(() => expect(box.value).toBe('What is a series?'))
    expect(requests.filter((r) => r.method === 'POST')).toHaveLength(1)
  })
})

describe('marks', () => {
  const words = 'a set is a set and a set'.split(' ').map((w, i): Word => [w, (i % 4) / 4, i < 4 ? 0.1 : 0.2, (i % 4) / 4 + 0.2, i < 4 ? 0.15 : 0.25])

  it('finds repeated words where they were marked', () => {
    expect(locate(words, 'a set', 0)).toEqual([0, 1])
    expect(locate(words, 'a set', 4)).toEqual([3, 4])
    expect(locate(words, 'a set', 99)).toEqual([6, 7])
  })
  it('reports words that are gone, instead of guessing', () => {
    expect(locate(words, 'a group', 0)).toBeNull()
    expect(locate([], 'a set', 0)).toBeNull()
  })
  it('draws one box per line', () => {
    const [first, second, ...rest] = boxes(words, [2, 5])
    expect(rest).toEqual([])
    expect([first!.left, first!.width]).toEqual([0.5, expect.closeTo(0.45)])
    expect([second!.left, second!.width]).toEqual([0, expect.closeTo(0.45)])
  })
  it('selects whole words, but not ones only touched at the edge', () => {
    document.body.innerHTML = '<div id="l"><span data-word="0">one </span><span data-word="1">two </span><span data-word="2">three </span></div>'
    const layer = document.getElementById('l')!
    const text = (i: number) => layer.children[i]!.firstChild!
    const select = (a: Node, from: number, b: Node, to: number) => window.getSelection()!.setBaseAndExtent(a, from, b, to)
    select(text(0), 1, text(1), 2)
    expect(selectedWords(layer)).toEqual([0, 1])
    select(text(0), 3, text(2), 0)
    expect(selectedWords(layer)).toEqual([1, 1])
    window.getSelection()!.removeAllRanges()
    expect(selectedWords(layer)).toBeNull()
  })
})

it('marks earlier uncovered sections of the same file only', () => {
  const section = (id: number, coverage: string, source = 'a') => ({ id, coverage, source, start_page: id }) as never
  const all = [section(1, 'covered'), section(2, 'excluded'), section(3, 'not_yet'), section(4, 'not_yet'), section(5, 'not_yet'), section(1, 'not_yet', 'b')]
  expect(upTo(all, all[3]!).map((s) => s.id)).toEqual([3, 4])
})
