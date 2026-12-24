import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { api } from '../api'
import { go, link } from '../router'
import { Heading, Problem } from '../ui'

export function NewCourse({ first }: { first: boolean }) {
  const [name, setName] = useState('')
  const queries = useQueryClient()
  const add = useMutation({
    mutationFn: () => api.addCourse(name),
    onSuccess: async (course) => {
      await queries.invalidateQueries({ queryKey: ['courses'] })
      go(link(course.id, 'notes'))
    },
  })
  return (
    <div className="narrow stack">
      <Heading>{first ? 'Add your first course' : 'Add a course'}</Heading>
      <form onSubmit={(e) => { e.preventDefault(); add.mutate() }}>
        <label>Course name
          <input required maxLength={100} placeholder="e.g. MATH 239" value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <Problem error={add.error} />
        <button className="primary" disabled={add.isPending}>Add course</button>
      </form>
      <p className="hint">You’ll add your notes next.</p>
    </div>
  )
}
