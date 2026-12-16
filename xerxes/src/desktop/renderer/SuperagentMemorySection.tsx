// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState } from 'react'
import { memoryTextProblem } from '../../client/superagentRedaction.js'
import { superagentMemory } from './profileClient.js'
import type { Snapshot } from './store.js'

type Notes = Awaited<ReturnType<typeof superagentMemory>>
type Draft = { note: Notes[number]; action: 'correct' | 'delete'; text: string }

export function SuperagentMemorySection({ snap }: { snap: Snapshot }) {
  const [notes, setNotes] = useState<Notes>()
  const [draft, setDraft] = useState<Draft>()
  const [query, setQuery] = useState('')
  const [limit, setLimit] = useState(5)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const generation = useRef(0)
  async function load(change?: Draft) {
    const id = ++generation.current
    setBusy(true)
    setError('')
    try {
      const result = await superagentMemory(snap, change ? {
        action: change.action, key: change.note.key, original: change.note.text,
        ...(change.action === 'correct' ? { text: change.text.trim() } : {}),
      } : { action: 'list' })
      if (id !== generation.current) return
      setNotes(result)
      setDraft(undefined)
    } catch (e) {
      if (id === generation.current) {
        setError(e instanceof Error ? e.message : 'Couldn’t load XERXES memories.')
        if (!change) setNotes(undefined)
      }
    } finally { if (id === generation.current) setBusy(false) }
  }
  // The parent is keyed to the authenticated session. Discard late completions.
  useEffect(() => { void load(); return () => { ++generation.current } }, [])

  const matches = notes?.filter(n => [n.text, n.quote].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  const problem = draft?.action === 'correct' ? memoryTextProblem(draft.text) : undefined
  return <section className="profile-section" aria-label="XERXES memory">
    <div className="profile-heading">
      <h3>What XERXES remembers</h3>
      <button className="btn" type="button" disabled={busy || !!draft} onClick={() => void load()}>Refresh memories</button>
    </div>
    <p className="profile-meta">XERXES saves notes from your private conversations, including voice. Corrections update the note. Deleting a note hides the source sentence from future recall. Your chat history and shared agent files stay unchanged.</p>
    {error && <p className="profile-warning" role="alert">{error}</p>}
    {busy && <p className="profile-meta" role="status">{draft ? 'Saving…' : 'Loading memories…'}</p>}
    {notes && !draft && <>
      {notes.length > 0 && <div className="profile-fields">
        <label><input type="search" aria-label="Search XERXES memories" placeholder="Search memories" value={query} onChange={e => { setQuery(e.target.value); setLimit(5) }} /></label>
        <span className="profile-meta">{notes.length} of 500 saved</span>
      </div>}
      {!matches?.length ? <p className="profile-meta">{notes.length ? 'No matching memories.' : 'No saved memories yet.'}</p> :
        <div className="profile-list">{matches.slice(0, limit).map(note => <div className="profile-entry" key={note.key}>
          <div className="profile-note">
            {note.reading && <span className="profile-meta">XERXES’s reading</span>}
            <bdi className="profile-text">{note.text}</bdi>
            {note.quote && <span className="profile-meta">Your words · <q><bdi>{note.quote}</bdi></q></span>}
            <span className="profile-meta">{note.kind} · {new Date(note.updatedAt).toLocaleDateString()}</span>
          </div>
          <div className="profile-actions">
            <button type="button" className="btn" disabled={busy} onClick={() => setDraft({ note, action: 'correct', text: note.text })}>Correct</button>
            <button type="button" className="btn" disabled={busy} onClick={() => setDraft({ note, action: 'delete', text: note.text })}>Delete</button>
          </div>
        </div>)}</div>}
      {matches && matches.length > limit && <div className="profile-actions"><button type="button" className="btn" onClick={() => setLimit(limit + 10)}>Show more</button></div>}
    </>}
    {draft && <div className="profile-entry">
      {draft.action === 'correct' ? <label>Correct this memory
        <textarea value={draft.text} disabled={busy} onChange={e => setDraft({ ...draft, text: e.target.value })} />
      </label> : <><h4>Delete this memory?</h4><bdi className="profile-text">{draft.note.text}</bdi></>}
      {problem && <p className="profile-warning" role="alert">{problem}</p>}
      <div className="profile-actions">
        <button type="button" className="btn" disabled={busy} onClick={() => { setDraft(undefined); setError('') }}>Cancel</button>
        <button type="button" className="btn btn--solid" disabled={busy || !!problem || (draft.action === 'correct' && draft.text.trim() === draft.note.text)}
          onClick={() => void load(draft)}>{draft.action === 'correct' ? 'Save correction' : 'Confirm delete'}</button>
      </div>
    </div>}
  </section>
}
