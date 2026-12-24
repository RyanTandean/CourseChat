import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { api, type Document } from './api'
import { Loading, Problem } from './ui'

/** A page of the notes, with the quoted words highlighted. */
export function PageView({ course, document, page, quote = '', onClose }: {
  course: string; document: Document; page: number; quote?: string; onClose?: () => void
}) {
  const [shown, setShown] = useState(page)
  useEffect(() => setShown(page), [page, document.id])
  const { data, error, refetch } = useQuery({
    queryKey: ['page', course, document.id, shown, shown === page ? quote : ''],
    queryFn: () => api.page(course, document.id, shown, shown === page ? quote : ''),
    staleTime: Infinity,
  })
  const [url, setUrl] = useState('')
  useEffect(() => {
    if (!data) return setUrl('')
    const made = URL.createObjectURL(data)
    setUrl(made)
    return () => URL.revokeObjectURL(made)
  }, [data])

  return (
    <section className="page-view" aria-label={`${document.filename}, page ${shown}`}>
      <header>
        <p>{document.filename}<br /><span aria-live="polite">Page {shown} of {document.pages}</span></p>
        <div className="actions">
          <button type="button" disabled={shown <= 1} onClick={() => setShown(shown - 1)}>Previous page</button>
          <button type="button" disabled={shown >= document.pages} onClick={() => setShown(shown + 1)}>Next page</button>
          {onClose && <button type="button" onClick={onClose}>Close</button>}
        </div>
      </header>
      <Problem error={error} retry={refetch} />
      {url ? <img src={url} alt={`Page ${shown} of ${document.filename}`} /> : !error && <Loading label="Loading the page" />}
    </section>
  )
}
