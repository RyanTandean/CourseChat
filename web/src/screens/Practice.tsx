import { useMutation, useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { api, type Course, type Result } from '../api'
import { PageView } from '../PageView'
import { Text } from '../Text'
import { Heading, Loading, Problem } from '../ui'

export function Practice({ course, ids, onEnd }: { course: Course; ids: number[]; onEnd: () => void }) {
  const [position, setPosition] = useState(0)
  const [scores, setScores] = useState<Record<number, number>>({})
  const id = ids[position]

  if (id === undefined) {
    const all = Object.values(scores)
    return (
      <div className="empty stack">
        <Heading>Session finished</Heading>
        <p className="lead">{all.filter((s) => s === 1).length} of {all.length} correct</p>
        <button type="button" className="primary" onClick={onEnd}>Back to Today</button>
      </div>
    )
  }
  return (
    <>
      <div className="session">
        <progress aria-label="Session progress" value={position} max={ids.length} />
        <span>{position + 1} of {ids.length}</span>
        <button type="button" className="quiet" onClick={onEnd}>End session</button>
      </div>
      <Item
        key={id} course={course} id={id} last={position === ids.length - 1}
        onScore={(score) => setScores((all) => {
          const { [id]: _, ...rest } = all
          return score === null ? rest : { ...rest, [id]: score }
        })}
        onNext={() => setPosition(position + 1)}
      />
    </>
  )
}

function Item({ course, id, last, onScore, onNext }: {
  course: Course; id: number; last: boolean; onScore: (score: number | null) => void; onNext: () => void
}) {
  const [response, setResponse] = useState('')
  const [result, setResult] = useState<Result | null>(null)
  const { data: question, error, refetch } = useQuery({
    queryKey: ['question', course.id, id], queryFn: () => api.question(course.id, id),
  })
  const documents = useQuery({ queryKey: ['documents', course.id], queryFn: () => api.documents(course.id) })
  const submit = useMutation({
    mutationFn: () => api.answer(course.id, id, response),
    onSuccess: (r) => { setResult(r); onScore(r.score) },
  })
  const overrule = useMutation({
    mutationFn: () => api.overrule(course.id, result!.id),
    onSuccess: () => { setResult({ ...result!, score: 1, feedback: 'You overruled the grade.' }); onScore(1) },
  })
  const remove = useMutation({
    mutationFn: () => api.removeQuestion(course.id, id),
    onSuccess: () => { onScore(null); onNext() },
  })

  if (error) return <Problem error={error} retry={refetch} />
  if (!question) return <Loading />
  const document = result && documents.data?.find((d) => d.filename === result.source)

  return (
    <div className={result ? 'beside' : 'question'}>
      <div>
        <Heading focus={!result}><Text inline>{question.question}</Text></Heading>
        {!result ? (
          <form onSubmit={(e) => { e.preventDefault(); submit.mutate() }}>
            {question.options.length ? (
              <fieldset disabled={submit.isPending}>
                <legend className="visually-hidden">Your answer</legend>
                {question.options.map((option, i) => (
                  <label key={option} className="option">
                    <input type="radio" name="answer" required checked={response === option} onChange={() => setResponse(option)} />
                    <span className="letter">{'ABCD'[i]}</span>
                    <Text inline>{option}</Text>
                  </label>
                ))}
              </fieldset>
            ) : (
              <label>Your answer, in a sentence or two
                <textarea required rows={4} maxLength={2000} value={response} onChange={(e) => setResponse(e.target.value)} />
              </label>
            )}
            <Problem error={submit.error} />
            <button className="primary" disabled={submit.isPending}>{submit.isPending ? 'Checking…' : 'Check answer'}</button>
          </form>
        ) : (
          <div className="result">
            <Verdict score={result.score} />
            {result.feedback && <Text>{result.feedback}</Text>}
            <dl>
              <dt>Your answer</dt><dd><Text inline>{response}</Text></dd>
              {(result.score < 1 || !question.options.length) && <><dt>Expected answer</dt><dd><Text inline>{result.answer}</Text></dd></>}
              <dt>Why</dt><dd><Text>{result.explanation}</Text></dd>
              <dt>From your notes, page {result.page}</dt><dd><blockquote><Text>{result.quote}</Text></blockquote></dd>
            </dl>
            <Problem error={overrule.error ?? remove.error} />
            <div className="actions">
              <button type="button" className="primary" onClick={onNext}>{last ? 'Finish' : 'Next question'}</button>
              {result.score < 1 && (
                <button type="button" disabled={overrule.isPending} onClick={() => overrule.mutate()}>I disagree, mark it correct</button>
              )}
              <button type="button" className="quiet" disabled={remove.isPending} onClick={() => remove.mutate()}>
                Bad question, remove it
              </button>
            </div>
          </div>
        )}
      </div>
      {result && document && <PageView course={course.id} document={document} page={result.page} quote={result.quote} />}
    </div>
  )
}

function Verdict({ score }: { score: number }) {
  const [style, words] = score === 1 ? ['good', 'Correct'] : score > 0 ? ['part', 'Partly correct'] : ['bad', 'Not quite']
  return <div className={`verdict ${style}`}><Heading key={words} level={2}>{words}</Heading></div>
}
