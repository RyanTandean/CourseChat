import { useMutation } from '@tanstack/react-query'
import { api, supabase } from '../api'
import { go } from '../router'
import { ConfirmButton, Heading, Problem } from '../ui'

export function Account({ email }: { email: string }) {
  const download = useMutation({
    mutationFn: async () => {
      const url = URL.createObjectURL(await api.exportData())
      const link = Object.assign(document.createElement('a'), { href: url, download: 'coursechat-data.json' })
      link.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    },
  })
  return (
    <div className="narrow stack">
      <Heading>Account</Heading>
      <p>Signed in as {email}</p>
      <button type="button" onClick={() => { go('#/'); void supabase.auth.signOut({ scope: 'local' }) }}>Sign out</button>
      <h2>Your data</h2>
      <p>Download your courses, questions, answers and chat as one file. Your PDFs aren’t included.</p>
      <Problem error={download.error} />
      <button type="button" disabled={download.isPending} onClick={() => download.mutate()}>Download my data</button>
      <h2>Delete account</h2>
      <p>This deletes your sign-in and everything you’ve added, including your PDFs.</p>
      <ConfirmButton
        label="Delete account" title="Delete your account?" className="danger"
        detail="Your courses, notes, questions and answers will be deleted. You can’t undo this."
        action={async () => { await api.deleteAccount(); go('#/'); await supabase.auth.signOut({ scope: 'local' }) }}
      />
    </div>
  )
}
