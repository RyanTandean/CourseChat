import { useState, type FormEvent } from 'react'
import { supabase } from '../api'
import { Problem } from '../ui'

const SAMPLE = import.meta.env.VITE_SAMPLE_EMAIL ?? ''

export function SignIn() {
  const [mode, setMode] = useState<'in' | 'up' | 'link'>('in')
  const [email, setEmail] = useState(SAMPLE)
  const [password, setPassword] = useState(SAMPLE && 'sample')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<Error | null>(null)
  const [sent, setSent] = useState('')

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    const back = { emailRedirectTo: window.location.origin + window.location.pathname }
    const { data, error } = mode === 'in' ? await supabase.auth.signInWithPassword({ email, password })
      : mode === 'up' ? await supabase.auth.signUp({ email, password, options: back })
        : await supabase.auth.signInWithOtp({ email, options: { ...back, shouldCreateUser: false } })
    setBusy(false)
    if (error) {
      setError(new Error(error.code === 'invalid_credentials' ? 'That email and password don’t match an account.' : error.message))
    } else if (!data.session) {
      setSent(mode === 'up' ? 'Check your email to confirm your account, then sign in.' : 'Check your email for a link to sign in.')
    }
  }
  const change = (next: typeof mode) => () => { setMode(next); setError(null); setSent('') }

  return (
    <main className="sign-in">
      <div className="pitch">
        <p className="brand">CourseChat</p>
        <h1>Practise from your own notes, a little each day.</h1>
        <p>Upload your notes and set an exam date. You get questions on what you’re weakest at, and each one shows the page it came from.</p>
      </div>
      <form onSubmit={submit}>
        <h2>{mode === 'in' ? 'Sign in' : mode === 'up' ? 'Create an account' : 'Sign in by email'}</h2>
        {SAMPLE && <p className="hint">Sample mode, with invented notes. Any password works.</p>}
        <label>Email
          <input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        {mode !== 'link' && (
          <label>Password
            <input type="password" autoComplete={mode === 'in' ? 'current-password' : 'new-password'} required
              minLength={mode === 'up' ? 8 : undefined} value={password} onChange={(e) => setPassword(e.target.value)} />
            {mode === 'up' && <span className="hint">At least 8 characters</span>}
          </label>
        )}
        <Problem error={error} />
        {sent && <p className="notice good" role="status">{sent}</p>}
        <button className="primary" disabled={busy}>
          {busy ? 'One moment…' : mode === 'in' ? 'Sign in' : mode === 'up' ? 'Create account' : 'Email me a link'}
        </button>
        <div className="switch">
          {mode !== 'in' && <button type="button" className="quiet" onClick={change('in')}>Sign in with a password</button>}
          {mode !== 'up' && <button type="button" className="quiet" onClick={change('up')}>Create an account</button>}
          {mode !== 'link' && <button type="button" className="quiet" onClick={change('link')}>Forgot your password?</button>}
        </div>
      </form>
    </main>
  )
}
