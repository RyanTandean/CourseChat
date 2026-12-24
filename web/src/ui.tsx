import { useEffect, useRef, useState, type ReactNode } from 'react'

export function Problem({ error, retry }: { error: Error | null; retry?: () => void }) {
  if (!error) return null
  return (
    <div className="notice bad" role="alert">
      <p>{error.message}</p>
      {retry && <button type="button" onClick={retry}>Try again</button>}
    </div>
  )
}

export const Loading = ({ label = 'Loading' }: { label?: string }) => (
  <p className="loading" role="status">{label}…</p>
)

/** Moves focus to a new screen's heading, so keyboard and screen reader users land there. */
export function Heading({ children, level = 1, focus = true }: { children: ReactNode; level?: 1 | 2; focus?: boolean }) {
  const ref = useRef<HTMLHeadingElement>(null)
  useEffect(() => { if (focus) ref.current?.focus() }, [focus])
  const Tag = level === 1 ? 'h1' : 'h2'
  return <Tag ref={ref} tabIndex={-1}>{children}</Tag>
}

export function Meter({ label, value, total }: { label: string; value: number; total: number }) {
  return (
    <div className="meter">
      <span>{label}</span><span>{value} of {total}</span>
      <progress aria-label={label} value={value} max={Math.max(total, 1)} />
    </div>
  )
}

/** A button that asks before doing something that cannot be undone. */
export function ConfirmButton({ label, title, detail, action, className }: {
  label: string; title: string; detail: string; action: () => Promise<unknown>; className?: string
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Error | null>(null)
  const confirm = async () => {
    setBusy(true)
    setError(null)
    try {
      await action()
      dialog.current?.close()
    } catch (e) {
      setError(e as Error)
    } finally {
      setBusy(false)
    }
  }
  return (
    <>
      <button type="button" className={className} onClick={() => dialog.current?.showModal()}>{label}</button>
      <dialog ref={dialog} aria-label={title} onClose={() => setError(null)}>
        <h2>{title}</h2>
        <p>{detail}</p>
        <Problem error={error} />
        <div className="actions">
          <button type="button" autoFocus onClick={() => dialog.current?.close()}>Cancel</button>
          <button type="button" className="danger" disabled={busy} onClick={confirm}>{busy ? 'Deleting…' : label}</button>
        </div>
      </dialog>
    </>
  )
}
