// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useLayoutEffect, useRef, useState, type ReactElement } from 'react'
import { PROFILE_CATEGORIES, PROFILE_SOURCE_LABELS as sources, PROFILE_TEXT_LIMIT, type ProfileDraft, type ProfileMutation, type ProfileNote, type ProfileSnapshot, type ProfileSuggestion } from '../../client/personalization.js'
import { profileConflict, profileTextProblem, sameProfileText } from '../../client/personalizationRecall.js'
import { SettingsSection, SettingsSwitchRow } from './panelPrimitives.js'
import { getProfile, profileAvailable, profileKey, profileSettingsMode, scanProfileSources, updateProfile } from './profileClient.js'
import { guardProfileNavigation } from './profileNavigation.js'
import { PersonalizationImport, ProfileCategoryChoices, ProfileScopeChoices, profileCategoryLabels as categories } from './PersonalizationImport.js'
import { SUPERAGENT_IN_APP } from '../superagentSwitch.js'
import { SuperagentMemorySection } from './SuperagentMemorySection.js'
import { store, type Snapshot } from './store.js'

const asDraft = ({ text, category, scope }: ProfileDraft): ProfileDraft => ({ text, category, scope })
const emptyDraft: ProfileDraft = { text: '', category: 'preference', scope: 'project' }

type View = { kind: 'overview' | 'export' | 'import' } | { kind: 'forget'; original: ProfileNote } |
  { kind: 'edit'; original?: ProfileNote } | { kind: 'review'; original: ProfileSuggestion }

export function exportProfile(profile: ProfileSnapshot): string {
  // Deliberately omit pending suggestions, chat state, paths and any future wire-only fields.
  const notes = profile.notes.map(({ id, text, category, scope, source, createdAt, updatedAt }) => ({ id, text, category, scope, source, createdAt, updatedAt }))
  return JSON.stringify({ format: 'xerxes-profile-v1', notes }, null, 2)
}

function downloadProfile(profile: ProfileSnapshot): void {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([exportProfile(profile)], { type: 'application/json' }))
  link.download = 'xerxes-profile.json'
  try { link.click() } finally { setTimeout(() => URL.revokeObjectURL(link.href), 5000) }
}

function Note({ note, label }: { note: ProfileNote; label?: string }): ReactElement {
  const date = new Date(note.updatedAt)
  return <div className="profile-note">
    <p className="profile-meta">{label && <>{label} · </>}{categories[note.category]} · {note.scope === 'global' ? 'Global' : 'This project'} · {sources[note.source]} · <time title={date.toLocaleString()}>{date.toLocaleDateString()}</time></p>
    <p className="profile-text" dir="auto">{note.text}</p>
  </div>
}

interface Actions {
  profile: ProfileSnapshot
  busy: boolean
  open: (view: View) => void
  update: (mutation: ProfileMutation) => Promise<boolean>
}

function Suggestion({ item, profile, busy, open, update }: Actions & { item: ProfileSuggestion }): ReactElement {
  const existing = profile.notes.find(n => n.id === item.replacesId) ?? profileConflict(item, profile.notes)
  const duplicate = profile.notes.some(n => n.scope === item.scope && sameProfileText(n.text, item.text))
  return <article className="profile-entry">
    {existing && <Note note={existing} label="Saved" />}
    <Note note={item} label={duplicate ? 'Already saved' : existing ? 'Suggested change' : 'Suggested'} />
    <div className="profile-actions">
      {!duplicate && <button type="button" className="btn" disabled={busy}
        onClick={() => void update({ action: 'accept', id: item.id, note: asDraft(item), ...(existing ? { replaceId: existing.id } : {}) })}>{existing ? 'Replace' : 'Accept'}</button>}
      <button type="button" className="btn" disabled={busy} onClick={() => open({ kind: 'review', original: item })}>Edit</button>
      <button type="button" className="btn" disabled={busy} onClick={() => void update({ action: 'dismiss', id: item.id })}>Dismiss</button>
    </div>
  </article>
}

export function ProfileOverview(props: Actions & { cwd: string }): ReactElement {
  const { profile, busy, open, update, cwd } = props
  const [filter, setFilter] = useState('')
  const [shown, setShown] = useState(200)
  const { enabled, learning, notes, suggestions } = profile
  const used = !cwd || !enabled || profile.chatOff ? [] : profile.used.flatMap(({ id, reason }) => {
    const note = notes.find(n => n.id === id)
    return note ? [{ note, reason }] : []
  })
  const visible = notes.filter(n => `${n.text} ${categories[n.category]} ${sources[n.source]} ${n.scope}`.toLowerCase().includes(filter.trim().toLowerCase()))
  return <>
    <SettingsSection title="Personal memory" description="Choose how saved notes and suggestions work in private Xerxes chats across projects">
      <div className="rowlist settings-group">
        <SettingsSwitchRow title="Recall saved notes" description="Send relevant saved notes to the model with your message" checked={enabled} busy={busy}
          onChange={next => void update({ action: 'configure', enabled: next, learning })} />
        <SettingsSwitchRow title="Suggest new notes" description="Look for preferences on this Mac and suggest notes for your approval" checked={learning} busy={busy}
          onChange={next => void update({ action: 'configure', enabled, learning: next })} />
      </div>
      <p className="profile-meta">Turning off recall keeps your saved notes without sending them. Xerxes keeps learning from your work either way, and you can still ask it to remember a workflow.</p>
      {cwd && profile.chatOff && <div className="profile-actions">
        <p className="profile-meta" role="status">Personal memory is off for this chat. Neither setting applies here.</p>
        <button type="button" className="btn" disabled={busy} onClick={() => void update({ action: 'chat', off: false })}>Use in this chat</button>
      </div>}
    </SettingsSection>
    <SettingsSection id="profile-saved" title={`Saved notes · ${notes.length}`}
      description={<>Global notes apply across projects. {cwd ? <>Project notes apply only in <bdi>{cwd}</bdi>.</> : 'Open a private Xerxes chat in a project to see or add project notes.'}</>}>
      <div className="profile-section">
        <div className="profile-actions">
          <button type="button" className="btn btn--solid" disabled={busy} onClick={() => open({ kind: 'edit' })}>Add note</button>
          <button type="button" className="btn" disabled={busy} onClick={() => open({ kind: 'import' })}>Import notes</button>
          <button type="button" className="btn" disabled={busy || !notes.length} onClick={() => open({ kind: 'export' })}>Export JSON</button>
        </div>
        {notes.length > 0 && <input className="profile-filter" type="search" aria-label="Filter saved notes" placeholder="Filter by text, category, scope or source" value={filter} onChange={event => setFilter(event.target.value)} />}
        {!visible.length ? <p className="profile-meta">{notes.length ? 'No matching notes' : 'Add a note or import preferences from Claude Code, Codex, USER.md or ChatGPT.'}</p> :
          <div className="profile-list">{PROFILE_CATEGORIES.flatMap(category => visible.filter(note => note.category === category)).slice(0, shown).map(note => <article className="profile-entry profile-entry--row" key={note.id}>
            <Note note={note} />
            <div className="profile-actions profile-entry__actions">
              <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => open({ kind: 'edit', original: note })}>Edit</button>
              <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => open({ kind: 'forget', original: note })}>Forget</button>
            </div>
          </article>)}</div>}
        {visible.length > shown && <div className="profile-actions"><button type="button" className="btn" onClick={() => setShown(shown + 200)}>Show more · {visible.length - shown} left</button></div>}
      </div>
    </SettingsSection>
    {suggestions.length > 0 && <SettingsSection id="profile-review" title={`Review suggestions · ${suggestions.length}`}
      description="Check suggestions for accuracy and private details before accepting them">
      <div className="profile-section"><div className="profile-list">{suggestions.map(item => <Suggestion key={item.id} {...props} item={item} />)}</div></div>
    </SettingsSection>}
    <SettingsSection id="profile-used" title="Used recently in this chat">
      <p className="profile-meta">{!cwd ? 'Open a private Xerxes chat to see which notes went to the model.' :
        profile.chatOff ? 'Personal memory is off for this chat.' : !enabled ? 'Recall is off.' :
        used.length ? 'Xerxes sent these notes to the model with your message.' : 'No saved notes were used recently.'}</p>
      {used.length > 0 && <div className="profile-section"><div className="profile-list">{used.map(({ note, reason }) => <article className="profile-entry" key={note.id}>
        <Note note={note} />
        <p className="profile-meta">{reason}</p>
      </article>)}</div></div>}
    </SettingsSection>
  </>
}

export function draftIsCurrent(profile: ProfileSnapshot, item: ProfileSuggestion, suggestion: boolean): boolean {
  const latest: ProfileSuggestion | undefined = (suggestion ? profile.suggestions : profile.notes).find(n => n.id === item.id)
  return Boolean(latest && latest.updatedAt === item.updatedAt && latest.text === item.text && latest.category === item.category &&
    latest.scope === item.scope && latest.replacesId === item.replacesId)
}

function Editor({ view, profile, busy, update, close, dirty, cwd }: Omit<Actions, 'open'> & {
  view: Extract<View, { kind: 'edit' | 'review' }>; close: () => void; dirty: (value: boolean) => void; cwd: string
}): ReactElement {
  const [draft, setDraft] = useState<ProfileDraft>(() => view.original ? asDraft(view.original) : cwd ? emptyDraft : { ...emptyDraft, scope: 'global' })
  const change = (patch: Partial<ProfileDraft>) => { setDraft({ ...draft, ...patch }); dirty(true) }
  const reviewing = view.kind === 'review'
  const stale = view.original && !draftIsCurrent(profile, view.original, reviewing)
  const others = profile.notes.filter(n => n.id !== view.original?.id)
  const conflict = profileConflict(draft, others)
  const duplicate = others.some(n => n.scope === draft.scope && sameProfileText(n.text, draft.text))
  const problem = stale ? 'The original changed or was removed. Copy your draft before returning to saved notes.' :
    duplicate ? 'This note is already saved in that scope.' : draft.text.trim() && profileTextProblem(draft.text) ||
    (!reviewing && conflict ? 'Edit the existing note instead of adding a conflicting preference.' : '')
  const submit = async () => {
    if (busy || problem || !draft.text.trim()) return
    const note = { ...draft, text: draft.text.trim() }
    const saved = await update(view.kind === 'review'
      ? { action: 'accept', id: view.original.id, note, ...(conflict ? { replaceId: conflict.id } : {}) }
      : { action: 'save', note, ...(view.original ? { id: view.original.id } : {}) })
    if (saved) close()
  }
  return <SettingsSection title={reviewing ? 'Review suggestion' : view.original ? 'Edit note' : 'Add note'}><div className="profile-section">
    {view.original && !stale && <Note note={view.original} label="Original" />}
    <label>Note<textarea autoFocus disabled={busy} maxLength={PROFILE_TEXT_LIMIT} rows={4} value={draft.text} spellCheck={false}
      {...(view.original ? {} : { 'aria-describedby': 'profile-note-example' })} onChange={e => change({ text: e.target.value })} /></label>
    {!view.original && <p className="profile-meta" id="profile-note-example">Example: I prefer short examples in TypeScript</p>}
    <p className="profile-meta">{draft.text.length.toLocaleString('en-US')} / {PROFILE_TEXT_LIMIT.toLocaleString('en-US')} · Don’t include passwords, credentials or sensitive information</p>
    <div className="profile-fields">
      <ProfileCategoryChoices value={draft.category} disabled={busy} change={category => change({ category })} />
      {cwd && <ProfileScopeChoices value={draft.scope} disabled={busy} change={scope => change({ scope })} />}
    </div>
    <p className="profile-meta">{draft.scope === 'global' ? 'Global · Available to chats across all projects' : <>Only in <bdi>{cwd}</bdi></>}</p>
    {conflict && <Note note={conflict} label="Saved" />}
    {problem && <p className="profile-warning" role="status">{problem}</p>}
    <div className="profile-actions">
      <button type="button" className="btn btn--solid" disabled={busy || Boolean(problem) || !draft.text.trim()} onClick={() => void submit()}>{reviewing ? conflict ? 'Replace' : 'Accept' : 'Save note'}</button>
      <button type="button" className="btn" disabled={busy} onClick={close}>Cancel</button>
    </div>
  </div></SettingsSection>
}

function BoundProfile({ snap }: { snap: Snapshot }): ReactElement {
  const [profile, setProfile] = useState<ProfileSnapshot>()
  const [view, setView] = useState<View>({ kind: 'overview' })
  const [busy, setBusy] = useState(false)
  const [unverified, setUnverified] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [blocked, setBlocked] = useState(false)
  const panel = useRef<HTMLDivElement>(null), alert = useRef<HTMLDivElement>(null)
  const dirty = useRef(false), writing = useRef(false), generation = useRef(0)
  const active = useRef(false)
  const current = () => {
    const live = store.getSnapshot()
    return active.current && live.settingsOpen && live.settingsTab === 'personalization' && profileKey(live) === profileKey(snap)
  }
  const markDirty = (value: boolean) => { dirty.current = value; setBlocked(false) }
  const open = (next: View) => {
    markDirty(false); setView(next); setError(''); setNotice('')
    panel.current?.closest('.modal__main')?.scrollTo({ top: 0 })
  }
  const close = () => open({ kind: 'overview' })
  const load = async (download = false) => {
    if (!current() || writing.current) return
    const id = ++generation.current
    setBusy(true); setError(''); setNotice('')
    try {
      const latest = await getProfile(snap)
      if (!current() || generation.current !== id) return
      setProfile(latest); setUnverified(false)
      if (view.kind === 'export' && latest.revision !== profile?.revision) {
        close(); setError('Your profile changed. Review the saved notes before exporting.'); return
      }
      if (download) {
        downloadProfile(latest)
        setNotice('Download requested. Keep the exported file private.')
      }
    } catch (reason) {
      if (current() && generation.current === id) {
        setUnverified(true)
        setError(download ? 'Could not export. Check your connection and try again.' : String((reason as Error).message))
      }
    } finally { if (current() && generation.current === id) setBusy(false) }
  }
  const update = async (mutation: ProfileMutation): Promise<boolean> => {
    if (!profile || busy || unverified || writing.current || !current()) return false
    const id = ++generation.current
    writing.current = true
    setBusy(true); setError(''); setNotice('')
    try {
      const latest = await updateProfile(snap, profile.revision, mutation)
      if (!current() || generation.current !== id) return false
      setProfile(latest)
      return true
    } catch (reason) {
      if (current() && generation.current === id) setError((reason as Error).message)
      return false
    } finally {
      if (current() && generation.current === id) { writing.current = false; setBusy(false); setBlocked(false) }
    }
  }
  useLayoutEffect(() => {
    active.current = true
    const unguard = guardProfileNavigation(() => {
      if (!dirty.current && !writing.current) return true
      setBlocked(true); alert.current?.focus()
      return false
    })
    return () => { active.current = false; generation.current++; unguard() }
  }, [])
  useEffect(() => { void load() }, [])
  useEffect(() => {
    const refresh = () => {
      if (!current() || writing.current) return
      if (document.hidden) { generation.current++; setUnverified(true); setBusy(false) }
      else void load()
    }
    window.addEventListener('focus', refresh)
    document.addEventListener('visibilitychange', refresh)
    return () => { window.removeEventListener('focus', refresh); document.removeEventListener('visibilitychange', refresh) }
  }, [profile, view])
  useLayoutEffect(() => {
    if (error || blocked) alert.current?.focus()
  }, [error, blocked])
  useLayoutEffect(() => {
    if (view.kind !== 'edit' && view.kind !== 'review') panel.current?.querySelector<HTMLElement>('[data-profile-title]')?.focus({ preventScroll: true })
  }, [view])

  const options = { busy, open, update }
  const cwd = profileAvailable(snap) ? snap.cwd : ''
  return <div ref={panel} className="profile-panel">
    <div className="profile-heading">
      <h2 className="modal__title" tabIndex={-1} data-profile-title>Personalization</h2>
      <button type="button" className="btn" disabled={busy} onClick={() => void load()}>Refresh</button>
    </div>
    <div ref={alert} tabIndex={-1} className="profile-feedback" role="alert">
      {error && <p className="profile-warning">{error}</p>}
      {blocked && <p>{writing.current ? 'Wait for saving to finish' : 'Save your changes or choose Cancel to discard this draft before leaving'}</p>}
    </div>
    {(busy || notice) && <p className="profile-meta" role="status">{busy ? writing.current ? 'Saving…' : 'Loading personal memory…' : notice}</p>}
    {unverified && view.kind !== 'overview' && <div className="profile-actions">
      <p className="profile-meta">Refresh to resume or discard this draft</p>
      <button type="button" className="btn" disabled={busy} onClick={close}>Discard draft</button>
    </div>}
    <div className="profile-content" hidden={unverified}>
    {profile && view.kind === 'overview' && <>
      <ProfileOverview profile={profile} cwd={cwd} {...options} />
      {SUPERAGENT_IN_APP && <SuperagentMemorySection snap={snap} />}
    </>}
    {profile && view.kind === 'import' && <PersonalizationImport profile={profile} busy={busy} project={!!cwd} update={update}
      scan={() => scanProfileSources(snap)} onDirty={markDirty} onClose={count => {
        close()
        if (count) setNotice(`Imported ${count} ${count === 1 ? 'note' : 'notes'}.${profile.enabled ? '' : ' Turn on “Recall saved notes” to use them in chats.'}`)
      }} />}
    {profile && (view.kind === 'edit' || view.kind === 'review') && <Editor view={view} profile={profile} cwd={cwd} busy={busy} update={update} dirty={markDirty} close={close} />}
    {profile && view.kind === 'forget' && <SettingsSection title="Forget this note?"><div className="profile-section">
      {draftIsCurrent(profile, view.original, false) && <Note note={view.original} />}
      <p>Remove it from future recall. This can’t erase prior requests, transcripts, exports or the original source.</p>
      {!draftIsCurrent(profile, view.original, false) && <p role="status">This note changed. Return to saved notes and check the new version.</p>}
      <div className="profile-actions">
        <button type="button" className="btn" disabled={busy} onClick={close}>Cancel</button>
        <button type="button" className="btn" disabled={busy || !draftIsCurrent(profile, view.original, false)}
          onClick={async () => { if (await update({ action: 'forget', id: view.original.id })) close() }}>Confirm forget</button>
      </div>
    </div></SettingsSection>}
    {profile && view.kind === 'export' && <SettingsSection title="Export saved notes?"><div className="profile-section">
      <p>Download an unencrypted JSON file with {profile.notes.length} saved notes from {cwd && 'this project and '}your global profile, including sources and dates. Suggestions and chat history are excluded.</p>
      <div className="profile-actions">
        <button type="button" className="btn btn--solid" disabled={busy || !profile.notes.length} onClick={() => void load(true)}>Download JSON</button>
        <button type="button" className="btn" disabled={busy} onClick={close}>Back to notes</button>
      </div>
    </div></SettingsSection>}
    </div>
  </div>
}

export function PersonalizationPanel({ snap }: { snap: Snapshot }): ReactElement {
  if (!profileSettingsMode(snap)) return <>
    <h2 className="modal__title">Personalization</h2>
    <p className="modal__sub" role="status">{snap.storageScope ? 'Open Settings in a local Xerxes window on this Mac to manage your notes.' : 'Waiting for the local Xerxes window to finish connecting…'}</p>
  </>
  return <BoundProfile key={profileKey(snap)} snap={snap} />
}
