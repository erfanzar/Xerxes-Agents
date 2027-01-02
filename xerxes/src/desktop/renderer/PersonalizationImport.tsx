// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import { PROFILE_BYTES_LIMIT, PROFILE_CATEGORIES, PROFILE_PASTE_LIMIT, PROFILE_SOURCE_LABELS, PROFILE_TEXT_LIMIT, type LocalProfilePreview, type ProfileCategory, type ProfileDraft, type ProfileMutation, type ProfileScope, type ProfileSnapshot } from '../../client/personalization.js'
import { PROFILE_PROMPT, type ProfileRejection } from '../../client/profileParse.js'
import { profileIndex } from '../../client/personalizationRecall.js'
import { CopyButton } from './CopyButton.js'
import { SettingsChoices, SettingsSection, SettingsSwitchRow } from './panelPrimitives.js'
import { previewImport, previewLocalSources, reviewSelection, selectImportable, tooLong, type ImportCandidate, type ImportPreview } from './profileImport.js'
import { readImportFiles, type ImportInput } from './profileImportFiles.js'
import { MAX_PARTS, ProfileImportError } from './profileImportZip.js'

interface Props {
  profile: ProfileSnapshot
  busy: boolean
  update: (mutation: ProfileMutation) => Promise<boolean>
  project: boolean
  scan: () => Promise<LocalProfilePreview[]>
  onClose: (imported?: number, recallOn?: boolean) => void
  onDirty: (dirty: boolean) => void
}

type Stage = { step: 'source' } | { step: 'reading' } | { step: 'threads'; input: ImportInput } | { step: 'review'; preview: ImportPreview; revision: number }
type Request = { kind: 'paste' | 'scan' } | { kind: 'files'; files: File[] } | { kind: 'threads'; input: ImportInput; selected: Set<number> }
const heading = { source: 'Import personal notes', reading: 'Reading locally…', threads: 'Choose ChatGPT conversations', review: 'Review notes' }

export const profileCategoryLabels: Record<ProfileCategory, string> = {
  background: 'Background', communication: 'Communication', workflow: 'Workflow', preference: 'Preferences', experience: 'Experience',
}
const categoryOptions = PROFILE_CATEGORIES.map(value => ({ value, label: profileCategoryLabels[value] }))
const scopeOptions = [{ value: 'project', label: 'This project' }, { value: 'global', label: 'Global · all projects' }] as const

export function ProfileScopeChoices({ value, change, disabled, label = 'Scope' }: { value: ProfileScope; change: (v: ProfileScope) => void; disabled: boolean; label?: string }) {
  return <div className="profile-choice"><span>{label}</span>
    <SettingsChoices label={label} value={value} disabled={disabled} options={scopeOptions} onChange={change} />
  </div>
}

export function ProfileCategoryChoices({ value, change, disabled }: { value: ProfileCategory; change: (v: ProfileCategory) => void; disabled: boolean }) {
  return <div className="profile-choice"><span>Category</span>
    <SettingsChoices label="Category" value={value} disabled={disabled} options={categoryOptions} onChange={change} />
  </div>
}

const PAGE = 50

/** Shown only while memory is off. Turning it off was a choice, so saving a note must not undo it silently. */
export function UseNotesSwitch({ checked, busy, change }: { checked: boolean; busy: boolean; change: (on: boolean) => void }) {
  return <div className="rowlist settings-group">
    <SettingsSwitchRow title="Use my notes in chats" description="Turns personal memory on, which sends your saved notes to the model you choose in private Xerxes chats" checked={checked} busy={busy} onChange={change} />
  </div>
}

function Pager({ page, total, go }: { page: number; total: number; go: (page: number) => void }) {
  if (total <= PAGE) return null
  const end = Math.min(total, (page + 1) * PAGE)
  return <div className="profile-actions">
    <button type="button" className="btn" disabled={!page} onClick={() => go(page - 1)}>Previous</button>
    <span aria-live="polite">{page * PAGE + 1}–{end} of {total}</span>
    <button type="button" className="btn" disabled={end === total} onClick={() => go(page + 1)}>Next</button>
  </div>
}

/** Nothing is left out silently: every unread line is listed with its reason. Private text is never repeated. */
export function Rejected({ rows }: { rows: readonly ProfileRejection[] }) {
  const [page, setPage] = useState(0)
  if (!rows.length) return null
  return <details className="profile-rejected" open={rows.length <= 5}>
    <summary>Not imported · {rows.length}</summary>
    <Pager page={page} total={rows.length} go={setPage} />
    <div className="profile-import-list" key={page}>
      {rows.slice(page * PAGE, (page + 1) * PAGE).map((row, i) => <div className="profile-entry profile-source" key={i}>
        <p>{row.line !== undefined && `Line ${row.line}${row.sentence === undefined ? '' : `, sentence ${row.sentence}`} · `}{row.reason}</p>
        <p className="profile-text" dir="auto">{row.text ?? 'Text hidden because it may be private.'}</p>
      </div>)}
    </div>
  </details>
}

function Threads({ input, review }: { input: ImportInput; review: (selected: Set<number>) => void }) {
  const [selected, setSelected] = useState(new Set<number>())
  const [page, setPage] = useState(0)
  const start = page * 50, end = Math.min(input.threads.length, start + 50)
  return <>
    <p>Only text from your messages in selected chats is scanned for preferences and facts. Skipped {input.skipped} other, empty or long messages.</p>
    <div className="profile-actions">
      <button type="button" className="btn" disabled={!page} onClick={() => setPage(page - 1)}>Previous</button>
      <span aria-live="polite">{start + 1}–{end} of {input.threads.length}</span>
      <button type="button" className="btn" disabled={end === input.threads.length} onClick={() => setPage(page + 1)}>Next</button>
      <button type="button" className="btn" onClick={() => setSelected(new Set(input.threads.keys()))}>Select all chats</button>
      <button type="button" className="btn" onClick={() => setSelected(new Set())}>Clear all</button>
    </div>
    <div className="profile-import-list" key={page}>
      {input.threads.slice(start, end).map((thread, index) => {
        const id = index + start
        return <label className="profile-import-check" key={id}>
          <input type="checkbox" checked={selected.has(id)} onChange={event => {
            const next = new Set(selected)
            if (event.currentTarget.checked) next.add(id)
            else next.delete(id)
            setSelected(next)
          }} />
          <span>{id + 1}. <bdi>{thread.title || 'Untitled chat'}</bdi> · {thread.turns.length} user messages</span>
        </label>
      })}
    </div>
    <div className="profile-actions">
      <button className="btn btn--solid" type="button" disabled={!selected.size} onClick={() => review(selected)}>Review selected chats</button>
      <span role="status">{selected.size} selected</span>
    </div>
  </>
}

function LocalResults({ sources }: { sources: NonNullable<ImportPreview['sources']> }) {
  return <div className="profile-list" role="status">
    {sources.map(row => {
      const { source, path, count, duplicates, sensitive, unsafe, large, binary, unreadable, limited } = row
      const warnings = [
        duplicates && `${duplicates} duplicate ${duplicates === 1 ? 'note' : 'notes'}`,
        sensitive && 'possible credentials or private details',
        unsafe && 'links or unsafe files and folders',
        large && `files over ${source === 'legacy' ? '32 KiB' : '64,000 bytes'}`,
        binary && `${binary} binary or non-UTF-8 ${binary === 1 ? 'file' : 'files'}`,
        unreadable && 'unreadable files or folders',
      ].filter(Boolean)
      return <div className="profile-entry profile-source" key={source}>
        <div className="profile-heading">
          <span>{PROFILE_SOURCE_LABELS[source]}</span>
          <span>{count ? `${count} ${count === 1 ? 'note' : 'notes'}` : row.files ? 'No new notes to review' : warnings.length || limited ? 'Couldn’t read notes' : 'Nothing found'}</span>
        </div>
        <p><bdi>{path}</bdi></p>
        {warnings.length > 0 && <p>Skipped {warnings.join(' · ')}</p>}
        {limited && <p>Search limit reached. Paste any missing notes separately.</p>}
      </div>
    })}
  </div>
}

export function ImportReview({ preview, profile, busy, save, project }: {
  preview: ImportPreview; profile: ProfileSnapshot; busy: boolean; save: (mutation: ProfileMutation) => void; project: boolean
}) {
  const [candidates, setCandidates] = useState(preview.candidates)
  const [page, setPage] = useState(0)
  const [use, setUse] = useState(true)
  const enable = use && !profile.enabled ? { enable: true as const } : {}
  const saved = useMemo(() => profileIndex(profile.notes), [profile.notes])
  const { checks, entries } = useMemo(() => reviewSelection(candidates, profile.notes, saved), [candidates, profile.notes, saved])
  const all = useMemo(() => selectImportable(candidates, profile.notes), [candidates, profile.notes])
  const count = candidates.filter(c => c.selected).length, ready = all.filter(c => c.selected).length, left = candidates.length - ready
  const start = page * PAGE
  function patch(index: number, change: Partial<ImportCandidate>) {
    setCandidates(rows => rows.map((row, i) => i === index ? { ...row, ...change } : row))
  }
  return <>
    {preview.sources ? <LocalResults sources={preview.sources} /> :
      <p role="status">{candidates.length} {candidates.length === 1 ? 'note' : 'notes'} to review{preview.skipped > 0 && ` · Skipped ${preview.skipped} chat messages without a preference or fact`}</p>}
    <Rejected rows={preview.rejected} />
    {!candidates.length ? <p>No notes found. Try one fact per line, such as “I prefer concise answers.”</p> : <>
      <p>Import everything at once, or check only the notes you want to keep. Leave out private details. {project ? 'Project notes apply only here. Global notes apply across projects.' : 'These notes will apply across projects.'}</p>
      {!profile.enabled && <UseNotesSwitch checked={use} busy={busy} change={setUse} />}
      <div className="profile-actions">
        <button className="btn btn--solid" type="button" disabled={busy || !ready} onClick={() => save({ action: 'import', entries: reviewSelection(all, profile.notes, saved).entries, ...enable })}>Import all {ready} {ready === 1 ? 'note' : 'notes'}</button>
        <button className="btn" type="button" disabled={busy || !ready} onClick={() => setCandidates(all)}>Select all</button>
        <button className="btn" type="button" disabled={busy || !count} onClick={() => setCandidates(rows => rows.map(row => ({ ...row, selected: false, replacement: null })))}>Clear all</button>
        <span role="status">{count} selected</span>
      </div>
      {left > 0 && <p>“Import all” and “Select all” leave out {left} {left === 1 ? 'note that is' : 'notes that are'} already saved or {left === 1 ? 'needs' : 'need'} your choice: {candidates.flatMap((_, i) => all[i]!.selected ? [] : i + 1).slice(0, 20).join(', ')}{left > 20 && '…'}</p>}
      <Pager page={page} total={candidates.length} go={setPage} />
      <div className="profile-import-list" key={page}>
        {candidates.slice(start, start + PAGE).map((candidate, offset) => {
          const i = start + offset
          const { note, selected, replacement } = candidate
          const { error, conflict } = checks[i]!
          const edit = (values: Partial<ProfileDraft>) => patch(i, { note: { ...note, ...values }, replacement: null })
          return <div key={i} className="profile-import-card" role="group" aria-label={`Note ${i + 1}`}>
            <label className="profile-import-check">
              <input type="checkbox" disabled={busy} checked={selected} onChange={event => patch(i, { selected: event.currentTarget.checked, replacement: null })} />
              Include note {i + 1} · {PROFILE_SOURCE_LABELS[candidate.source]}
            </label>
            {candidate.file && <p className="profile-origin"><bdi>{candidate.file}</bdi></p>}
            <textarea rows={Math.min(12, Math.max(2, Math.ceil(note.text.length / 80)))} aria-label={`Note ${i + 1}`} value={note.text} maxLength={PROFILE_TEXT_LIMIT} disabled={busy} spellCheck={false} autoComplete="off" onChange={event => edit({ text: event.currentTarget.value })} />
            <div className="profile-fields">
              <ProfileCategoryChoices value={note.category} change={category => edit({ category })} disabled={busy} />
              {project && <ProfileScopeChoices value={note.scope} change={scope => edit({ scope })} disabled={busy} />}
            </div>
            {conflict && <label className="profile-import-check">
              <input type="checkbox" checked={replacement === conflict.id} disabled={busy || !selected} onChange={event => patch(i, { replacement: event.currentTarget.checked ? conflict.id : null })} />
              <span>Replace saved note: <bdi>{conflict.text}</bdi></span>
            </label>}
            {error && <span className="profile-import-warning" role="status">{error}</span>}
          </div>
        })}
      </div>
      <div className="profile-actions">
        <button className="btn btn--solid" type="button" disabled={busy || !entries.length} onClick={() => save({ action: 'import', entries, ...enable })}>Import {count} {count === 1 ? 'note' : 'notes'}</button>
        {count > 0 && !entries.length && <span role="alert">Resolve the checked notes marked below before importing: {candidates.flatMap((c, i) => c.selected && checks[i]!.error ? i + 1 : []).slice(0, 20).join(', ')}</span>}
      </div>
    </>}
  </>
}

export function PersonalizationImport({ profile, busy, update, scan, project, onClose, onDirty }: Props) {
  const [stage, setStage] = useState<Stage>({ step: 'source' })
  const [paste, setPaste] = useState('')
  const [scope, setScope] = useState<ProfileScope>(project ? 'project' : 'global')
  // What another AI knows is about the person, so it starts out available in every project.
  const [pasteScope, setPasteScope] = useState<ProfileScope>('global')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const active = useRef<AbortController | null>(null)
  const title = useRef<HTMLHeadingElement>(null)
  const sending = useRef(false)
  useLayoutEffect(() => () => active.current?.abort(), [])
  useLayoutEffect(() => title.current?.focus(), [stage.step])

  function reset(close: boolean, imported?: number, recallOn?: boolean) {
    active.current?.abort()
    setStage({ step: 'source' })
    setPaste('')
    setError('')
    onDirty(false)
    if (close) onClose(imported, recallOn)
  }
  async function load(request: Request) {
    const { kind } = request
    active.current?.abort()
    const controller = new AbortController()
    active.current = controller
    const { signal } = controller
    onDirty(true)
    setStage({ step: 'reading' })
    setError('')
    setPaste('')
    try {
      if (kind === 'scan') {
        const preview = await previewLocalSources(scan, scope, signal)
        if (!signal.aborted) setStage({ step: 'review', preview, revision: profile.revision })
        return
      }
      let input: ImportInput
      if (kind === 'files') input = await readImportFiles(request.files, signal)
      else if (kind === 'threads') input = request.input
      else input = { threads: [], drafts: [], skipped: 0, summary: paste }
      signal.throwIfAborted()
      if (!project && input.drafts.some(d => d.scope === 'project')) {
        throw new ProfileImportError('This export includes project notes. Open a private Xerxes chat in the destination project before importing it.')
      }
      if (kind === 'files' && input.threads.length) {
        setStage({ step: 'threads', input })
        return
      }
      const source = kind === 'threads' ? 'chatgpt' : kind === 'paste' ? 'paste' : 'import'
      const preview = await previewImport(input, kind === 'threads' ? request.selected : new Set(), kind === 'paste' ? pasteScope : scope, source, signal)
      if (!signal.aborted) setStage({ step: 'review', preview, revision: profile.revision })
    } catch (reason) {
      if (signal.aborted) return
      // Native errors (notably JSON.parse) can contain raw transcript fragments.
      reset(false)
      setError(reason instanceof ProfileImportError ? reason.message : kind === 'scan' ? 'Couldn’t check this Mac. Refresh your notes and try again.' : 'Could not read the file. Check its format and UTF-8 encoding.')
    }
  }
  async function save(mutation: ProfileMutation) {
    if (mutation.action !== 'import' || sending.current || busy || stage.step !== 'review' || stage.revision !== profile.revision) return
    if (new Blob([JSON.stringify(mutation)]).size > PROFILE_BYTES_LIMIT) {
      setError('This import is over the 12 MB safety limit. Uncheck some notes and import them separately.')
      return
    }
    setError('')
    sending.current = true
    setSaving(true)
    try {
      if (await update(mutation) && !active.current?.signal.aborted) reset(true, mutation.entries.length, profile.enabled || mutation.enable === true)
    } finally {
      sending.current = false
      setSaving(false)
    }
  }

  return <section className="profile-import" aria-label="Import personal notes">
    <h3 tabIndex={-1} ref={title}>{heading[stage.step]}</h3>
    {stage.step === 'source' && <>
      <p>Nothing is saved until you choose notes and click Import. No sign-in or upload. Your original files stay unchanged.</p>
      <SettingsSection title="Bring from ChatGPT or another AI" description="Copy the prompt into an AI that knows you, then paste its whole answer here">
        <div className="profile-list"><div className="profile-entry">
          <p>If the answer stops early, reply “continue” there and paste every part here, one after another.</p>
          <div className="profile-actions"><CopyButton text={PROFILE_PROMPT} label="Copy prompt" className="btn" /></div>
          <details><summary>Show prompt</summary><pre className="profile-prompt" tabIndex={0}>{PROFILE_PROMPT}</pre></details>
          <label>Paste the answer<textarea rows={6} value={paste} autoComplete="off" spellCheck={false} aria-describedby="profile-paste-example" onChange={event => {
            const text = event.currentTarget.value
            // Keep what is already in the box. Never clear or cut a paste.
            if (text.length > PROFILE_PASTE_LIMIT) { setError(tooLong); return }
            setPaste(text)
            setError('')
            onDirty(!!text)
          }} /></label>
          <p id="profile-paste-example">Example: I prefer concise answers</p>
          {project && <ProfileScopeChoices label="Use these notes in" value={pasteScope} change={setPasteScope} disabled={busy} />}
          <div className="profile-actions">
            <button type="button" className="btn btn--solid" disabled={busy || !paste.trim()} onClick={() => void load({ kind: 'paste' })}>Preview notes</button>
            {paste && <span role="status">{paste.length.toLocaleString('en-US')} characters</span>}
          </div>
        </div></div>
      </SettingsSection>
      <SettingsSection title="Other sources" description="Find notes on this Mac or choose files to review">
        {project ? <ProfileScopeChoices value={scope} change={setScope} disabled={busy} /> : <p>New notes will be global. Open a private Xerxes chat to import into one project.</p>}
        <div className="profile-list">
          <div className="profile-entry">
            <h4>Find notes on this Mac</h4>
            <p>Look for preferences in USER.md, Claude Code memories across projects and Codex summaries. Xerxes treats notes as background information. They never give it permission to act.</p>
            <div className="profile-actions">
              <button type="button" className="btn" disabled={busy || !!paste} onClick={() => void load({ kind: 'scan' })}>Search this Mac</button>
            </div>
          </div>
          <div className="profile-entry">
            <label>Choose .txt, .md, .json or .zip<input type="file" accept=".txt,.md,.json,.zip" multiple disabled={busy || !!paste} onChange={event => {
              const files = event.currentTarget.files
              if (!files?.length) return
              if (files.length > MAX_PARTS) setError('Choose up to 64 files.')
              else void load({ kind: 'files', files: Array.from(files) })
              event.currentTarget.value = ''
            }} /></label>
            <p>For a ChatGPT export, choose one ZIP up to 512 MiB or up to 64 JSON files totaling 64 MiB. Xerxes exports keep their original scopes.</p>
          </div>
        </div>
      </SettingsSection>
    </>}
    {stage.step === 'threads' && <Threads input={stage.input} review={selected => void load({ kind: 'threads', input: stage.input, selected })} />}
    {stage.step === 'review' && (profile.revision === stage.revision
      ? <ImportReview preview={stage.preview} project={project} profile={profile} busy={busy || saving} save={mutation => void save(mutation)} />
      : <p role="alert">Profile changed. Start over to check against the latest notes.</p>)}
    {error && <p role="alert" className="profile-import-warning">{error}</p>}
    <div className="profile-actions">
      {stage.step !== 'source' && stage.step !== 'reading' && <button className="btn" type="button" disabled={busy || saving} onClick={() => reset(false)}>Start over</button>}
      <button className="btn" type="button" disabled={saving} onClick={() => reset(true)}>Cancel</button>
    </div>
  </section>
}
