// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement, type ReactNode } from 'react'

import type { ConfigField, TaskOptionsState } from '../../client/hubStore.js'
import type { EffortOption, ModeOption, WorkspaceView } from '../../client/hubTypes.js'
import { configNote } from '../../client/taskView.js'
import { effortLabel, sentenceCase } from '../viewModel.js'
import { ErrorBanner, Sheet, useAsyncFeedback } from './Sheet.js'

interface ChoiceItem { readonly key: string; readonly label: string; readonly description?: string | undefined; readonly selected: boolean; readonly onPick: () => void }

function FieldSheet({ title, field, currentLabel, canChange, offlineNote, format = value => value, missing = 'not reported', onClose, children }: {
  title: string; missing?: string; format?: (value: string) => string; field: ConfigField; currentLabel: string; canChange: boolean; offlineNote: string; onClose: () => void; children: ReactNode
}): ReactElement {
  const note = configNote(field)
  const err = field.phase === 'rejected' || field.phase === 'unknown'
  return (
    <Sheet title={title} onClose={onClose}>
      <p>{currentLabel}: <strong>{field.effective ? format(field.effective) : missing}</strong></p>
      {field.requested !== undefined && field.requested !== field.effective ? <p>Requested: <strong>{format(field.requested)}</strong></p> : null}
      {note === undefined ? null : <p role={err ? 'alert' : 'status'} className={err ? 'field-error' : 'hint'}>{note}</p>}
      {!canChange ? <p className="hint">{offlineNote}</p> : null}
      {children}
    </Sheet>
  )
}

function ChoiceList({ items, disabled, rich = false }: { items: readonly ChoiceItem[]; disabled: boolean; rich?: boolean }): ReactElement {
  return (
    <ul className="choices">
      {items.map(item => (
        <li key={item.key}>
          <button type="button" className={rich ? 'btn btn-segment choice-btn' : 'btn btn-segment'} aria-pressed={item.selected} disabled={disabled} onClick={item.onPick}>
            {rich ? <><span>{item.label}</span>{item.description !== undefined ? <span className="choice-desc">{item.description}</span> : null}</> : item.label}
          </button>
        </li>
      ))}
    </ul>
  )
}

export function ModelSheet({ workspace, options, field, canChange, onChoose, onRefresh, onClose }: {
  workspace: WorkspaceView | undefined; options?: TaskOptionsState | undefined; field: ConfigField; canChange: boolean
  onChoose: (profile: string | undefined, model: string) => void; onRefresh?: (() => void) | undefined; onClose: () => void
}): ReactElement {
  const [manual, setManual] = useState('')
  const choices = (options?.options?.models?.length ?? 0) > 0 ? options!.options!.models : (workspace?.models ?? [])
  const acp = options?.options?.acp
  const busy = field.phase === 'requested'
  const loading = options?.phase === 'loading' && choices.length === 0
  return (
    <FieldSheet title="Model" field={field} currentLabel="Current model" canChange={canChange} offlineNote="Changing the model needs a live connection to this workspace." onClose={onClose}>
      {acp !== undefined ? <p className="block-meta">Runtime: {acp.name}{acp.connected ? '' : ' (disconnected)'}</p> : null}
      {options?.phase === 'error' && choices.length === 0 ? <ErrorBanner message={`Could not load model list: ${options.error ?? 'unknown error'}`} onRetry={onRefresh} /> : null}
      {loading ? <p role="status" aria-busy="true">Loading models…</p> : null}
      {choices.length > 0 ? (
        <ChoiceList disabled={!canChange || busy} items={choices.map(c => ({ key: `${c.profile}/${c.model}`, label: c.label, selected: field.effective === c.model, onPick: () => onChoose(acp !== undefined ? undefined : c.profile, c.model) }))} />
      ) : !loading ? <p className="hint">This workspace did not publish a list of models. You can type a model name it already knows.</p> : null}
      <form className="model-form" onSubmit={e => { e.preventDefault(); if (manual.trim() !== '') onChoose(undefined, manual.trim()) }}>
        <label className="field"><span>Model name</span><input type="text" value={manual} placeholder="Enter model ID…" onChange={e => setManual(e.target.value)} disabled={!canChange || busy} autoComplete="off" autoCapitalize="off" autoCorrect="off" spellCheck={false} /></label>
        <button type="submit" className="btn btn-primary" disabled={!canChange || busy || manual.trim() === ''}>Request this model</button>
      </form>
      <p className="hint">The change applies to this task only. It is shown as the current model once the task reports it.</p>
    </FieldSheet>
  )
}

export function EffortSheet({ workspace, options, field, canChange, onChoose, onRefresh, onClose }: {
  workspace: WorkspaceView | undefined; options?: TaskOptionsState | undefined; field: ConfigField; canChange: boolean
  onChoose: (effort: string) => void; onRefresh?: (() => void) | undefined; onClose: () => void
}): ReactElement {
  const fromTask: readonly EffortOption[] = options?.options?.efforts ?? []
  const efforts: readonly EffortOption[] = fromTask.length > 0 ? fromTask : (workspace?.efforts ?? []).map(effort => ({ effort, label: effort }))
  const note = options?.options?.effortNote
  const busy = field.phase === 'requested'
  const loading = options?.phase === 'loading' && efforts.length === 0
  const eff = field.effective?.toLowerCase()
  return (
    <FieldSheet title="Reasoning effort" format={effortLabel} field={field} currentLabel="Current effort" canChange={canChange} offlineNote="Changing reasoning effort needs a live connection to this workspace." onClose={onClose}>
      {options?.phase === 'error' && efforts.length === 0 ? <ErrorBanner message={`Could not load effort levels: ${options.error ?? 'unknown error'}`} onRetry={onRefresh} /> : null}
      {loading ? <p role="status" aria-busy="true">Loading reasoning levels…</p> : null}
      {efforts.length > 0 ? (
        <ChoiceList rich disabled={!canChange || busy} items={efforts.map(i => ({ key: i.effort, label: effortLabel(i.label ?? i.effort), description: i.description, selected: eff === i.effort.toLowerCase() || (i.label !== undefined && eff === i.label.toLowerCase()), onPick: () => onChoose(i.effort) }))} />
      ) : !loading ? <p className="hint">{note ?? 'This model has no effort levels to choose from.'}</p> : null}
      {efforts.length > 0 && note !== undefined ? <p className="hint">{sentenceCase(note)}</p> : null}
    </FieldSheet>
  )
}

const DEFAULT_MODES: readonly ModeOption[] = [
  { id: 'code', label: 'Code', description: 'Run tools and edit files' },
  { id: 'plan', label: 'Plan', description: 'Inspect and plan before editing' },
]

export function ModeSheet({ options, field, canChange, onChoose, onClose }: {
  options?: TaskOptionsState | undefined; field: ConfigField; canChange: boolean; onChoose: (mode: string) => void; onClose: () => void
}): ReactElement {
  const modes = (options?.options?.modes?.length ?? 0) > 0 ? options!.options!.modes : DEFAULT_MODES
  const eff = field.effective?.toLowerCase()
  return (
    <FieldSheet title="Mode" format={sentenceCase} field={field} currentLabel="Current mode" canChange={canChange} offlineNote="Changing mode needs a live connection to this workspace." onClose={onClose}>
      <ChoiceList rich disabled={!canChange || field.phase === 'requested'} items={modes.map(m => ({ key: m.id, label: m.label, description: m.description, selected: eff === m.id.toLowerCase() || eff === m.label.toLowerCase(), onPick: () => onChoose(m.id) }))} />
      <p className="hint">Applies to this task immediately.</p>
    </FieldSheet>
  )
}

export function GoalSheet({ field, canChange, onSave, onClose }: {
  field: ConfigField & { readonly revision?: number }; canChange: boolean; onSave: (objective: string) => void; onClose: () => void
}): ReactElement {
  const [draft, setDraft] = useState(field.effective ?? '')
  const [confirmClear, setConfirmClear] = useState(false)
  const busy = field.phase === 'requested'
  return (
    <FieldSheet title="Goal" missing="None" field={field} currentLabel="Current goal" canChange={canChange} offlineNote="Changing the goal needs a live connection to this workspace." onClose={onClose}>
      {field.effective?.trim() && confirmClear ? (
        <div className="goal-actions" role="group" aria-label="Confirm clearing the goal">
          <button type="button" className="btn" onClick={() => setConfirmClear(false)}>Keep goal</button>
          <button type="button" className="btn btn-danger" disabled={!canChange || busy} onClick={() => { setConfirmClear(false); onSave('clear') }}>Clear goal</button>
        </div>
      ) : field.effective?.trim() ? (
        <div className="goal-actions">
          <button type="button" className="btn" disabled={!canChange || busy} onClick={() => onSave('pause')}>Pause</button>
          <button type="button" className="btn" disabled={!canChange || busy} onClick={() => onSave('resume')}>Resume</button>
          <button type="button" className="btn" disabled={!canChange || busy} onClick={() => setConfirmClear(true)}>Clear</button>
        </div>
      ) : null}
      <form className="model-form" onSubmit={e => { e.preventDefault(); if (draft.trim() !== '') onSave(draft.trim()) }}>
        <label className="field"><span>Goal</span><textarea rows={5} value={draft} placeholder="Describe the goal and success criteria…" onChange={e => setDraft(e.target.value)} disabled={!canChange || busy} /></label>
        <button type="submit" className="btn btn-primary" disabled={!canChange || busy || draft.trim() === ''}>Save goal</button>
      </form>
    </FieldSheet>
  )
}

export function ManageTaskSheet({ title, running, canChange, onRename, onDelete, onClose }: {
  readonly title: string; readonly running: boolean; readonly canChange: boolean
  readonly onRename: (title: string) => Promise<{ readonly ok: boolean; readonly message?: string }>
  readonly onDelete: () => Promise<{ readonly ok: boolean; readonly message?: string }>
  readonly onClose: () => void
}): ReactElement {
  const [draft, setDraft] = useState(title)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const { busy, feedback, run } = useAsyncFeedback()
  return (
    <Sheet title="Rename or delete" onClose={onClose}>
      {feedback !== undefined ? <p role={feedback.error ? 'alert' : 'status'} className={feedback.error ? 'field-error' : 'notice'}>{feedback.text}</p> : null}
      <form className="model-form" onSubmit={e => { e.preventDefault(); const c = draft.trim(); if (c && !busy && canChange) void run(() => onRename(c), 'Task renamed.', 'Could not rename task.') }}>
        <label className="field"><span>Task title</span><input type="text" value={draft} placeholder="Task name…" onChange={e => setDraft(e.target.value)} disabled={!canChange || busy} maxLength={200} /></label>
        <button type="submit" className="btn btn-primary" disabled={!canChange || busy || draft.trim() === '' || draft.trim() === title.trim()}>Save title</button>
      </form>
      <div className="danger-zone">
        <p className="block-meta">{running ? 'Stop the active turn before deleting this task.' : 'Deleting permanently removes this task transcript from the workspace.'}</p>
        {!confirmDelete
          ? <button type="button" className="btn" disabled={!canChange || busy || running} onClick={() => setConfirmDelete(true)}>Delete task</button>
          : <div className="goal-actions"><button type="button" className="btn btn-danger" disabled={busy} onClick={() => { if (!busy && canChange && !running) void run(onDelete, undefined, 'Could not delete task.') }}>{busy ? 'Deleting…' : 'Confirm delete'}</button><button type="button" className="btn" disabled={busy} onClick={() => setConfirmDelete(false)}>Cancel</button></div>}
      </div>
    </Sheet>
  )
}
