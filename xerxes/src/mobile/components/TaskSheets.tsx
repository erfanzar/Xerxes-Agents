// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'

import type { ConfigField, TaskOptionsState } from '../../client/hubStore.js'
import type { EffortOption, ModeOption, WorkspaceView } from '../../client/hubTypes.js'
import { configNote } from '../../client/taskView.js'
import { Sheet } from './Sheet.js'

function Status({ field, label }: { field: ConfigField; label: string }): ReactElement {
  const note = configNote(field)
  return (
    <>
      <p>{label}: <strong>{field.effective ?? 'not reported'}</strong></p>
      {field.requested !== undefined && field.requested !== field.effective ? <p>Requested: <strong>{field.requested}</strong></p> : null}
      {note === undefined ? null : <p role={field.phase === 'rejected' || field.phase === 'unknown' ? 'alert' : 'status'} className={field.phase === 'rejected' || field.phase === 'unknown' ? 'field-error' : 'notice'}>{note}</p>}
    </>
  )
}

export function ModelSheet({
  workspace,
  options,
  field,
  canChange,
  onChoose,
  onRefresh,
  onClose,
}: {
  workspace: WorkspaceView | undefined
  options?: TaskOptionsState | undefined
  field: ConfigField
  canChange: boolean
  onChoose: (profile: string | undefined, model: string) => void
  onRefresh?: (() => void) | undefined
  onClose: () => void
}): ReactElement {
  const [manual, setManual] = useState('')
  const published = options?.options?.models ?? []
  const choices = published.length > 0 ? published : (workspace?.models ?? [])
  const acp = options?.options?.acp
  const busy = field.phase === 'requested'
  const loading = options?.phase === 'loading' && choices.length === 0
  return (
    <Sheet title="Model" onClose={onClose} tall>
      <Status field={field} label="Current model" />
      {acp !== undefined ? (
        <p className="block-meta">Runtime: {acp.name}{acp.connected ? '' : ' (disconnected)'}</p>
      ) : null}
      {!canChange ? <p className="notice">Changing the model needs a live connection to this workspace.</p> : null}
      {options?.phase === 'error' && choices.length === 0 ? (
        <div role="alert" className="notice is-error">
          <p>Could not load model list: {options.error ?? 'unknown error'}</p>
          {onRefresh !== undefined ? <button type="button" className="btn" onClick={onRefresh}>Try again</button> : null}
        </div>
      ) : null}
      {loading ? <p role="status" aria-busy="true">Loading models…</p> : null}
      {choices.length > 0 ? (
        <ul className="choices">
          {choices.map(choice => (
            <li key={`${choice.profile}/${choice.model}`}>
              <button
                type="button"
                className="btn btn-segment"
                aria-pressed={field.effective === choice.model}
                disabled={!canChange || busy}
                onClick={() => onChoose(acp !== undefined ? undefined : choice.profile, choice.model)}
              >
                {choice.label}
              </button>
            </li>
          ))}
        </ul>
      ) : !loading ? (
        <p className="notice">This workspace did not publish a list of models. You can type a model name it already knows.</p>
      ) : null}
      <form className="model-form" onSubmit={event => { event.preventDefault(); if (manual.trim() !== '') onChoose(undefined, manual.trim()) }}>
        <label className="field">
          <span>Model name</span>
          <input type="text" value={manual} placeholder="Enter model ID…" onChange={event => setManual(event.target.value)} disabled={!canChange || busy} autoComplete="off" autoCapitalize="off" autoCorrect="off" spellCheck={false} />
        </label>
        <button type="submit" className="btn btn-primary" disabled={!canChange || busy || manual.trim() === ''}>Request this model</button>
      </form>
      <p className="notice">The change applies to this task only. It is shown as the current model once the task reports it.</p>
    </Sheet>
  )
}

export function EffortSheet({
  workspace,
  options,
  field,
  canChange,
  onChoose,
  onRefresh,
  onClose,
}: {
  workspace: WorkspaceView | undefined
  options?: TaskOptionsState | undefined
  field: ConfigField
  canChange: boolean
  onChoose: (effort: string) => void
  onRefresh?: (() => void) | undefined
  onClose: () => void
}): ReactElement {
  const fromTask: readonly EffortOption[] = options?.options?.efforts ?? []
  const efforts: readonly EffortOption[] = fromTask.length > 0
    ? fromTask
    : (workspace?.efforts ?? []).map(effort => ({ effort, label: effort }))
  const note = options?.options?.effortNote
  const busy = field.phase === 'requested'
  const loading = options?.phase === 'loading' && efforts.length === 0
  return (
    <Sheet title="Reasoning effort" onClose={onClose} tall>
      <Status field={field} label="Current effort" />
      {!canChange ? <p className="notice">Changing reasoning effort needs a live connection to this workspace.</p> : null}
      {options?.phase === 'error' && efforts.length === 0 ? (
        <div role="alert" className="notice is-error">
          <p>Could not load effort levels: {options.error ?? 'unknown error'}</p>
          {onRefresh !== undefined ? <button type="button" className="btn" onClick={onRefresh}>Try again</button> : null}
        </div>
      ) : null}
      {loading ? <p role="status" aria-busy="true">Loading reasoning levels…</p> : null}
      {efforts.length > 0 ? (
        <ul className="choices">
          {efforts.map(item => {
            const selected = field.effective?.toLowerCase() === item.effort.toLowerCase()
              || (item.label !== undefined && field.effective?.toLowerCase() === item.label.toLowerCase())
            return (
              <li key={item.effort}>
                <button
                  type="button"
                  className="btn btn-segment choice-btn"
                  aria-pressed={selected}
                  disabled={!canChange || busy}
                  onClick={() => onChoose(item.effort)}
                >
                  <span>{item.label ?? item.effort}</span>
                  {item.description !== undefined ? <span className="choice-desc">{item.description}</span> : null}
                </button>
              </li>
            )
          })}
        </ul>
      ) : !loading ? (
        <p className="notice">{note ?? 'This model does not expose selectable reasoning levels.'}</p>
      ) : null}
      {efforts.length > 0 && note !== undefined ? <p className="notice">{note}</p> : null}
    </Sheet>
  )
}

const DEFAULT_MODES: readonly ModeOption[] = [
  { id: 'code', label: 'Code', description: 'Run tools and edit files' },
  { id: 'plan', label: 'Plan', description: 'Inspect and plan before editing' },
]

export function ModeSheet({
  options,
  field,
  canChange,
  onChoose,
  onClose,
}: {
  options?: TaskOptionsState | undefined
  field: ConfigField
  canChange: boolean
  onChoose: (mode: string) => void
  onClose: () => void
}): ReactElement {
  const published = options?.options?.modes ?? []
  const modes = published.length > 0 ? published : DEFAULT_MODES
  const busy = field.phase === 'requested'
  return (
    <Sheet title="Mode" onClose={onClose} tall>
      <Status field={field} label="Current mode" />
      {!canChange ? <p className="notice">Changing mode needs a live connection to this workspace.</p> : null}
      <ul className="choices">
        {modes.map(mode => {
          const selected = field.effective?.toLowerCase() === mode.id.toLowerCase()
            || field.effective?.toLowerCase() === mode.label.toLowerCase()
          return (
            <li key={mode.id}>
              <button
                type="button"
                className="btn btn-segment choice-btn"
                aria-pressed={selected}
                disabled={!canChange || busy}
                onClick={() => onChoose(mode.id)}
              >
                <span>{mode.label}</span>
                {mode.description !== undefined ? <span className="choice-desc">{mode.description}</span> : null}
              </button>
            </li>
          )
        })}
      </ul>
      <p className="notice">Applies to this task immediately.</p>
    </Sheet>
  )
}

export function GoalSheet({
  field,
  canChange,
  onSave,
  onClose,
}: {
  field: ConfigField & { readonly revision?: number }
  canChange: boolean
  onSave: (objective: string) => void
  onClose: () => void
}): ReactElement {
  const [draft, setDraft] = useState(field.effective ?? '')
  const busy = field.phase === 'requested'
  const hasGoal = field.effective !== undefined && field.effective.trim() !== ''
  return (
    <Sheet title="Goal" onClose={onClose} tall>
      <Status field={field} label="Current goal" />
      {!canChange ? <p className="notice">Changing the goal needs a live connection to this workspace.</p> : null}
      {hasGoal ? (
        <div className="goal-actions">
          <button type="button" className="btn" disabled={!canChange || busy} onClick={() => onSave('pause')}>Pause</button>
          <button type="button" className="btn" disabled={!canChange || busy} onClick={() => onSave('resume')}>Resume</button>
          <button type="button" className="btn btn-danger" disabled={!canChange || busy} onClick={() => onSave('clear')}>Clear</button>
        </div>
      ) : null}
      <form className="model-form" onSubmit={event => { event.preventDefault(); if (draft.trim() !== '') onSave(draft.trim()) }}>
        <label className="field">
          <span>Goal</span>
          <textarea rows={5} value={draft} placeholder="Describe the goal and success criteria…" onChange={event => setDraft(event.target.value)} disabled={!canChange || busy} />
        </label>
        <button type="submit" className="btn btn-primary" disabled={!canChange || busy || draft.trim() === ''}>Save goal</button>
      </form>
    </Sheet>
  )
}

export function ManageTaskSheet({
  title,
  running,
  canChange,
  onRename,
  onDelete,
  onClose,
}: {
  readonly title: string
  readonly running: boolean
  readonly canChange: boolean
  readonly onRename: (title: string) => Promise<{ readonly ok: boolean; readonly message?: string }>
  readonly onDelete: () => Promise<{ readonly ok: boolean; readonly message?: string }>
  readonly onClose: () => void
}): ReactElement {
  const [draft, setDraft] = useState(title)
  const [busy, setBusy] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [feedback, setFeedback] = useState<{ readonly error: boolean; readonly text: string } | undefined>(undefined)

  const handleRename = async (): Promise<void> => {
    const clean = draft.trim()
    if (!clean || busy || !canChange) return
    setBusy(true)
    setFeedback(undefined)
    try {
      const res = await onRename(clean)
      if (res.ok) setFeedback({ error: false, text: 'Task renamed.' })
      else setFeedback({ error: true, text: res.message ?? 'Could not rename task.' })
    } finally {
      setBusy(false)
    }
  }

  const handleDelete = async (): Promise<void> => {
    if (busy || !canChange || running) return
    setBusy(true)
    setFeedback(undefined)
    try {
      const res = await onDelete()
      if (!res.ok) setFeedback({ error: true, text: res.message ?? 'Could not delete task.' })
    } finally {
      setBusy(false)
    }
  }

  return (
    <Sheet title="Task settings" onClose={onClose} tall>
      {feedback !== undefined ? (
        <p role={feedback.error ? 'alert' : 'status'} className={feedback.error ? 'field-error' : 'notice'}>{feedback.text}</p>
      ) : null}
      <form className="model-form" onSubmit={event => { event.preventDefault(); void handleRename() }}>
        <label className="field">
          <span>Task title</span>
          <input
            type="text"
            value={draft}
            placeholder="Task name…"
            onChange={event => setDraft(event.target.value)}
            disabled={!canChange || busy}
            maxLength={200}
          />
        </label>
        <button type="submit" className="btn btn-primary" disabled={!canChange || busy || draft.trim() === '' || draft.trim() === title.trim()}>
          Save title
        </button>
      </form>
      <div className="danger-zone">
        <p className="block-meta">
          {running
            ? 'Stop the active turn before deleting this task.'
            : 'Deleting permanently removes this task transcript from the workspace.'}
        </p>
        {!confirmDelete ? (
          <button
            type="button"
            className="btn btn-danger"
            disabled={!canChange || busy || running}
            onClick={() => setConfirmDelete(true)}
          >
            Delete task
          </button>
        ) : (
          <div className="goal-actions">
            <button type="button" className="btn btn-danger" disabled={busy} onClick={() => { void handleDelete() }}>
              {busy ? 'Deleting…' : 'Confirm delete'}
            </button>
            <button type="button" className="btn" disabled={busy} onClick={() => setConfirmDelete(false)}>
              Cancel
            </button>
          </div>
        )}
      </div>
    </Sheet>
  )
}
