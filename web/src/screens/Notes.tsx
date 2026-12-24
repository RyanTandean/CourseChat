import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { api, type Course, type Document } from '../api'
import { MarkText, PageView } from '../PageView'
import { go } from '../router'
import { ConfirmButton, Heading, Loading, Problem } from '../ui'
import { count } from './Today'

export function Notes({ course }: { course: Course }) {
  const queries = useQueryClient()
  const [open, setOpen] = useState<{ document: Document; page: number; key: number } | null>(null)
  const { data: documents, error, refetch } = useQuery({
    queryKey: ['documents', course.id], queryFn: () => api.documents(course.id),
    refetchInterval: (q) => (q.state.data?.some((d) => d.status === 'queued') ? 2000 : false),
  })
  const marks = useQuery({ queryKey: ['marks', course.id], queryFn: () => api.marks(course.id) })
  const waiting = documents?.filter((d) => d.status === 'queued').length ?? 0
  useEffect(() => { // a file has just been read, so there are new sections
    void queries.invalidateQueries({ queryKey: ['plan', course.id] })
    void queries.invalidateQueries({ queryKey: ['today', course.id] })
  }, [waiting, queries, course.id])

  if (error) return <Problem error={error} retry={refetch} />
  if (!documents) return <Loading />
  return (
    <div className={open ? 'beside' : ''}>
      <div className="stack">
        <Heading>Notes</Heading>
        <Upload course={course} />
        {documents.length > 0 && <h2>Files</h2>}
        <ul className="rows" aria-live="polite">
          {documents.map((d) => (
            <li key={d.id}>
              <div>
                <h3>{d.filename}</h3>
                <p>{d.status === 'queued' ? 'Being read. You can leave this page.' : d.status === 'failed' ? d.error : count(d.pages, 'page')}</p>
              </div>
              <div className="actions">
                <button type="button" aria-pressed={open?.document.id === d.id}
                  onClick={() => setOpen(open?.document.id === d.id ? null : { document: d, page: 1, key: Date.now() })}>
                  View<span className="visually-hidden"> {d.filename}</span>
                </button>
                <ConfirmButton label="Delete file" title={`Delete ${d.filename}?`} className="quiet"
                  detail="Its sections, questions, marks and your answers will be deleted too. You can’t undo this."
                  action={async () => {
                    await api.deleteDocument(course.id, d.id)
                    if (open?.document.id === d.id) setOpen(null)
                    await Promise.all(['documents', 'plan', 'today', 'marks'].map((k) => queries.invalidateQueries({ queryKey: [k, course.id] })))
                  }} />
              </div>
            </li>
          ))}
        </ul>
        {documents.length > 0 && <h2>Your marks</h2>}
        <Problem error={marks.error} retry={marks.refetch} />
        {documents.length > 0 && marks.data?.length === 0 && (
          <p className="hint">View a file and select some words to mark them as important, confusing or not on the exam.</p>
        )}
        {!!marks.data?.length && (
          <>
            <p className="hint">These shape what you practise. Chat also sees the marks on pages it uses.</p>
            <ul className="rows marks">
              {marks.data.map((m) => {
                const document = documents.find((d) => d.filename === m.source)
                return (
                  <li key={m.id}>
                    <div><MarkText mark={m} /></div>
                    {document && (
                      <button type="button" onClick={() => setOpen({ document, page: m.page, key: Date.now() })}>
                        <span className="visually-hidden">Open {m.source}, </span>Page {m.page}
                      </button>
                    )}
                  </li>
                )
              })}
            </ul>
          </>
        )}
        <h2>Course settings</h2>
        <Rename course={course} />
        <ConfirmButton label="Delete course" title={`Delete ${course.name}?`} className="danger"
          detail="Its notes, questions, answers and chat will be deleted. You can’t undo this."
          action={async () => { await api.deleteCourse(course.id); go('#/'); await queries.invalidateQueries({ queryKey: ['courses'] }) }} />
      </div>
      {open && <PageView key={open.key} course={course.id} document={open.document} page={open.page} onClose={() => setOpen(null)} />}
    </div>
  )
}

function Upload({ course }: { course: Course }) {
  const queries = useQueryClient()
  const input = useRef<HTMLInputElement>(null)
  const [images, setImages] = useState(false)
  const [problems, setProblems] = useState<string[]>([])
  const upload = useMutation({
    mutationFn: async (files: File[]) => {
      const failed: string[] = []
      for (const file of files) { // one at a time, so one bad file does not stop the rest
        try {
          await api.upload(course.id, file, images)
        } catch (e) {
          failed.push(`${file.name}: ${(e as Error).message}`)
        }
      }
      return failed
    },
    onSuccess: (failed) => {
      setProblems(failed)
      if (input.current) input.current.value = ''
      return queries.invalidateQueries({ queryKey: ['documents', course.id] })
    },
  })
  return (
    <form className="upload" onSubmit={(e) => {
      e.preventDefault()
      setProblems([])
      upload.mutate([...(input.current?.files ?? [])])
    }}>
      <label>Add PDFs
        <input ref={input} type="file" accept="application/pdf,.pdf" multiple required />
      </label>
      <label className="check">
        <input type="checkbox" checked={images} onChange={(e) => setImages(e.target.checked)} />
        Read equations and diagrams in images (slower)
      </label>
      <p className="hint">Only upload notes you wrote or have permission to use. Your files are private to your account.</p>
      {problems.map((p) => <p key={p} className="notice bad" role="alert">{p}</p>)}
      <button className="primary" disabled={upload.isPending}>{upload.isPending ? 'Uploading…' : 'Upload'}</button>
    </form>
  )
}

function Rename({ course }: { course: Course }) {
  const queries = useQueryClient()
  const [name, setName] = useState(course.name)
  const rename = useMutation({
    mutationFn: () => api.changeCourse(course.id, { name }),
    onSuccess: () => queries.invalidateQueries({ queryKey: ['courses'] }),
  })
  return (
    <form onSubmit={(e) => { e.preventDefault(); rename.mutate() }}>
      <label>Course name
        <input required maxLength={100} value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <Problem error={rename.error} />
      <button disabled={rename.isPending || !name.trim() || name.trim() === course.name}>Rename</button>
    </form>
  )
}
