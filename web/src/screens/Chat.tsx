import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { api, type Course, type Message, type Source } from '../api'
import { PageView } from '../PageView'
import { Text } from '../Text'
import { ConfirmButton, Heading, Loading, Problem } from '../ui'

const SUGGESTIONS = ['Summarize the key concepts', 'Explain an important definition', 'Walk me through an example']

export function Chat({ course }: { course: Course }) {
  const queries = useQueryClient()
  const [draft, setDraft] = useState('')
  const [open, setOpen] = useState<Source | null>(null)
  const end = useRef<HTMLDivElement>(null)
  const key = ['chat', course.id]
  const { data: messages, error, refetch } = useQuery({ queryKey: key, queryFn: () => api.chat(course.id) })
  const documents = useQuery({ queryKey: ['documents', course.id], queryFn: () => api.documents(course.id) })
  const ask = useMutation({
    mutationFn: (question: string) => api.ask(course.id, question),
    onSuccess: (reply, question) => {
      queries.setQueryData<Message[]>(key, (old = []) => [...old, { role: 'user', content: question, sources: [] }, reply])
    },
    onError: (_, question) => setDraft((now) => now || question), // keep what was typed
  })
  const send = (question: string) => {
    if (!question.trim() || ask.isPending) return
    setDraft('')
    ask.mutate(question.trim())
  }
  useEffect(() => { end.current?.scrollIntoView?.({ block: 'end' }) }, [messages?.length, ask.isPending])

  if (error) return <Problem error={error} retry={refetch} />
  if (!messages) return <Loading />
  const document = open && documents.data?.find((d) => d.filename === open.source)
  return (
    <div className={document ? 'beside' : 'chat-only'}>
      <div className="chat">
        <header>
          <Heading>Chat</Heading>
          {messages.length > 0 && (
            <ConfirmButton label="Clear chat" title="Clear this chat?" detail="The whole conversation will be deleted. You can’t undo this."
              className="quiet" action={async () => { await api.clearChat(course.id); setOpen(null); queries.setQueryData(key, []) }} />
          )}
        </header>
        {!messages.length && !ask.isPending && (
          <div className="start">
            <p>Ask about your notes. Answers show the pages they came from.</p>
            <div className="actions">{SUGGESTIONS.map((s) => <button type="button" key={s} onClick={() => send(s)}>{s}</button>)}</div>
          </div>
        )}
        <div className="messages" role="log" aria-label="Conversation">
          {messages.map((m, i) => (
            <article key={i} className={m.role}>
              <h2 className="visually-hidden">{m.role === 'user' ? 'You' : 'CourseChat'}</h2>
              {m.role === 'user' ? <p>{m.content}</p> : <Text>{m.content}</Text>}
              {m.sources.length > 0 && (
                <div className="sources"><span>From your notes:</span>
                  {m.sources.map((s) => (
                    <button type="button" key={`${s.source} ${s.page}`} aria-pressed={open === s} onClick={() => setOpen(open === s ? null : s)}>
                      {s.source}, page {s.page}
                    </button>
                  ))}
                </div>
              )}
            </article>
          ))}
          {ask.isPending && <><article className="user"><p>{ask.variables}</p></article><Loading label="Looking through your notes" /></>}
        </div>
        <Problem error={ask.error} />
        <form className="composer" onSubmit={(e) => { e.preventDefault(); send(draft) }}>
          <label><span className="visually-hidden">Your question</span>
            <textarea rows={2} maxLength={2000} placeholder={`Ask about ${course.name}`} value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(draft) }
              }} />
          </label>
          <button className="primary" disabled={ask.isPending || !draft.trim()}>Ask</button>
        </form>
        <div ref={end} />
      </div>
      {open && document && <PageView key={`${open.source} ${open.page}`} course={course.id} document={document} page={open.page} quote={open.excerpt} onClose={() => setOpen(null)} />}
    </div>
  )
}
