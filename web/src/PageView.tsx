import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { api, type Document, type Mark, type MarkKind, type Word } from './api'
import { boxes, KINDS, locate, quoteOf, selectedWords, type Box, type Span } from './marks'
import { Loading, Problem } from './ui'

type Editing =
  | { mark: Mark }
  | { span: Span; quote: string } // some new words
  | { span: null; quote: '' } // the whole page

/** A page of the notes, with the quoted words highlighted. Words can be selected and marked. */
export function PageView({ course, document, page, quote = '', onClose }: {
  course: string; document: Document; page: number; quote?: string; onClose?: () => void
}) {
  const [shown, setShown] = useState(page)
  const [editing, setEditing] = useState<Editing | null>(null)
  const layer = useRef<HTMLDivElement>(null)
  const view = useRef<HTMLElement>(null)
  const opened = !!onClose // by a button, rather than along with an answer
  useEffect(() => {
    if (!opened) return
    view.current?.focus({ preventScroll: true })
    // on a phone the page is below everything else, so go to it
    view.current?.scrollIntoView?.({ block: narrow() ? 'start' : 'nearest' })
  }, [opened])
  const arrived = useRef(false)
  const loaded = () => { // the viewer has just grown to its full height
    if (opened && !arrived.current && !narrow()) view.current?.scrollIntoView?.({ block: 'nearest' })
    arrived.current = true
  }
  useEffect(() => setShown(page), [page, document.id])
  useEffect(() => setEditing(null), [shown, document.id])

  const { data, error, refetch } = useQuery({
    queryKey: ['page', course, document.id, shown, shown === page ? quote : ''],
    queryFn: () => api.page(course, document.id, shown, shown === page ? quote : ''),
    staleTime: Infinity,
  })
  const text = useQuery({
    queryKey: ['words', course, document.id, shown],
    queryFn: () => api.words(course, document.id, shown),
    staleTime: Infinity,
  })
  const marks = useQuery({ queryKey: ['marks', course], queryFn: () => api.marks(course) })
  const [url, setUrl] = useState('')
  useEffect(() => {
    if (!data) return setUrl('')
    const made = URL.createObjectURL(data)
    setUrl(made)
    return () => URL.revokeObjectURL(made)
  }, [data])

  const words = text.data?.words
  const here = useMemo(
    () => (marks.data ?? [])
      .filter((m) => m.source === document.filename && m.page === shown)
      .map((mark) => ({ mark, span: words && mark.quote ? locate(words, mark.quote, mark.position) : null })),
    [marks.data, words, document.filename, shown],
  )

  useEffect(() => {
    if (!words) return
    let timer = 0
    const changed = () => {
      window.clearTimeout(timer)
      timer = window.setTimeout(() => { // wait until the selection settles
        const span = layer.current && selectedWords(layer.current)
        if (span) setEditing({ span, quote: quoteOf(words, span) })
      }, 250)
    }
    window.document.addEventListener('selectionchange', changed)
    return () => { window.clearTimeout(timer); window.document.removeEventListener('selectionchange', changed) }
  }, [words])

  const finish = () => {
    window.getSelection()?.removeAllRanges()
    setEditing(null)
  }
  const openAt = (word: number) => {
    if (!window.getSelection()?.isCollapsed) return
    const hit = here.find(({ span }) => span && span[0] <= word && word <= span[1])
    if (hit) setEditing({ mark: hit.mark })
  }

  return (
    <section ref={view} tabIndex={-1} className="page-view" aria-label={`${document.filename}, page ${shown}`}>
      <header>
        <p>{document.filename}<br /><span aria-live="polite">Page {shown} of {document.pages}</span></p>
        <div className="actions">
          <button type="button" disabled={shown <= 1} onClick={() => setShown(shown - 1)}>Previous page</button>
          <button type="button" disabled={shown >= document.pages} onClick={() => setShown(shown + 1)}>Next page</button>
          {onClose && <button type="button" onClick={onClose}>Close</button>}
        </div>
      </header>
      <Problem error={error} retry={refetch} />
      {url ? (
        <div className="sheet">
          <img src={url} onLoad={loaded} alt={words?.length ? '' : `Page ${shown} of ${document.filename}`} />
          {words && (
            <>
              {here.map(({ mark, span }) => span && <Areas key={mark.id} areas={boxes(words, span)} kind={mark.kind} />)}
              {editing && 'span' in editing && editing.span && <Areas areas={boxes(words, editing.span)} kind="selected" />}
              <TextLayer ref={layer} settled={!!editing} words={words} ratio={text.data!.ratio} onWord={openAt} />
            </>
          )}
        </div>
      ) : !error && <Loading label="Loading the page" />}

      {editing && (
        <MarkForm
          key={'mark' in editing ? editing.mark.id : 'new'} // a comment survives adjusting the selection
          course={course} document={document} page={shown} editing={editing} onDone={finish}
        />
      )}
      <div className="page-marks">
        <div className="actions">
          <h3>Marks on this page</h3>
          <button type="button" onClick={() => setEditing({ span: null, quote: '' })}>Mark the whole page</button>
        </div>
        <Problem error={marks.error ?? text.error} retry={() => { void marks.refetch(); void text.refetch() }} />
        {words && !words.length
          ? <p className="hint">This page has no text to select, but you can mark the whole page.</p>
          : !here.length && <p className="hint">Select words on the page to mark them. Your marks shape what you practise.</p>}
        {here.length > 0 && (
          <ul>
            {here.map(({ mark, span }) => (
              <li key={mark.id}>
                <MarkText mark={mark} />
                {words && mark.quote && !span && (
                  <p className="hint">These words are no longer on this page, so they can’t be highlighted.</p>
                )}
                <button type="button" className="quiet" onClick={() => setEditing({ mark })}>
                  Edit<span className="visually-hidden"> this mark: {mark.quote || 'whole page'}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  )
}

export function MarkText({ mark }: { mark: Mark }) {
  return (
    <>
      <p className={`tag ${mark.kind}`}>{KINDS[mark.kind]}</p>
      {mark.quote ? <blockquote>{mark.quote}</blockquote> : <p>The whole page</p>}
      {mark.comment && <p className="comment"><span className="visually-hidden">Your comment: </span>{mark.comment}</p>}
    </>
  )
}

const narrow = () => !!window.matchMedia?.('(max-width: 52rem)').matches
const percent = (n: number) => `${n * 100}%`
const place = (b: Box): CSSProperties =>
  ({ left: percent(b.left), top: percent(b.top), width: percent(b.width), height: percent(b.height) })

const Areas = ({ areas, kind }: { areas: Box[]; kind: MarkKind | 'selected' }) => (
  <div aria-hidden="true">{areas.map((b, i) => <span key={i} className={`area ${kind}`} style={place(b)} />)}</div>
)

/** Invisible words over the picture, so that they can be selected, searched and read aloud. */
function TextLayer({ ref, settled, words, ratio, onWord }: {
  ref: React.Ref<HTMLDivElement>; settled: boolean; words: Word[]; ratio: number; onWord: (word: number) => void
}) {
  return (
    <div ref={ref} className={settled ? 'words settled' : 'words'} onClick={(e) => {
      const word = (e.target as HTMLElement).dataset.word
      if (word !== undefined) onWord(Number(word))
    }}>
      {words.map(([word, x0, y0, x1, y1], i) => (
        <span key={i} data-word={i} style={{
          ...place({ left: x0, top: y0, width: x1 - x0, height: y1 - y0 }),
          fontSize: `${(y1 - y0) * ratio * 78}cqw`,
        }}>{`${word} `}</span>
      ))}
    </div>
  )
}

function MarkForm({ course, document, page, editing, onDone }: {
  course: string; document: Document; page: number; editing: Editing; onDone: () => void
}) {
  const queries = useQueryClient()
  const old = 'mark' in editing ? editing.mark : null
  const quote = old ? old.quote : (editing as { quote: string }).quote
  const wholePage = !quote
  const [kind, setKind] = useState<MarkKind>(old?.kind ?? 'important')
  const [comment, setComment] = useState(old?.comment ?? '')
  const form = useRef<HTMLFormElement>(null)
  useEffect(() => {
    form.current?.scrollIntoView?.({ block: 'nearest' })
    // keep the words in sight above the form
    const area = form.current?.parentElement?.querySelector<HTMLElement>('.area.selected')
    if (area) {
      area.style.scrollMarginBottom = `${form.current!.offsetHeight + 16}px`
      area.scrollIntoView?.({ block: 'nearest' })
    }
    // selecting words must not move focus, or a phone would drop the selection
    if (old || wholePage) form.current?.querySelector<HTMLInputElement>('input:checked')?.focus()
  }, [old, wholePage, quote])

  const save = useMutation({
    mutationFn: async (remove: boolean) => {
      if (old) return remove ? api.deleteMark(course, old.id) : api.changeMark(course, old.id, { kind, comment })
      const span = 'span' in editing ? editing.span : null
      await api.addMark(course, document.id, { page, quote, position: span?.[0] ?? 0, kind, comment })
    },
    onSuccess: async () => {
      void queries.invalidateQueries({ queryKey: ['today', course] })
      await queries.invalidateQueries({ queryKey: ['marks', course] })
      onDone()
    },
  })
  return (
    <form
      ref={form} className="mark-form" aria-label={old ? 'Edit mark' : 'Add a mark'}
      onSubmit={(e) => { e.preventDefault(); save.mutate(false) }}
      onKeyDown={(e) => { if (e.key === 'Escape') onDone() }}
    >
      <p className="selected-quote" role="status">{quote ? <>“{quote}”</> : 'The whole page'}</p>
      <fieldset>
        <legend className="visually-hidden">Mark as</legend>
        {(Object.keys(KINDS) as MarkKind[]).map((k) => (
          <label key={k}><input type="radio" name="kind" checked={kind === k} onChange={() => setKind(k)} />{KINDS[k]}</label>
        ))}
      </fieldset>
      <label>Comment (optional)
        <textarea rows={2} maxLength={1000} value={comment} onChange={(e) => setComment(e.target.value)} />
      </label>
      <Problem error={save.error} />
      <div className="actions">
        <button className="primary" disabled={save.isPending}>{old ? 'Save changes' : 'Save mark'}</button>
        <button type="button" onClick={onDone}>Cancel</button>
        {old && <button type="button" className="quiet" disabled={save.isPending} onClick={() => save.mutate(true)}>Delete mark</button>}
      </div>
    </form>
  )
}
