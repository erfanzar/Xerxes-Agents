// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'

import { inboxCounts, inboxTasks, workspaceAvailable, type InboxStatusFilter } from '../../client/hubStore.js'
import { taskKey, type TaskSummary } from '../../client/hubTypes.js'
import { useHubState, useNow, useServices } from '../context.js'
import { machineNote, placeLabel, workspaceLabel } from '../viewModel.js'
import { Glyph } from './Glyph.js'
import { NewTaskButton } from './NewTask.js'
import { ErrorBanner, Sheet } from './Sheet.js'
import { TaskRow } from './TaskRow.js'

const FILTERS: readonly (readonly [InboxStatusFilter, string])[] = [['all', 'All'], ['needs_you', 'Needs you'], ['working', 'Running'], ['failed', 'Failed']]
/** Finished tasks shown before "Show all". */
const SETTLED_LIMIT = 20
const DAY_MS = 24 * 60 * 60_000
const DAYS = ['Today', 'Yesterday', 'Earlier'] as const

export interface InboxFilterChoice { readonly workspaceId?: string | undefined; readonly status: InboxStatusFilter }
const FILTER_MEMORY = new WeakMap<object, InboxFilterChoice>()
export const rememberedInboxFilter = (owner: object): InboxFilterChoice => FILTER_MEMORY.get(owner) ?? { status: 'all' }
export const rememberInboxFilter = (owner: object, choice: InboxFilterChoice): void => { FILTER_MEMORY.set(owner, choice) }

const isSettled = (t: TaskSummary): boolean => t.pendingCount === 0 && !t.interrupted && (t.status === 'idle' || t.status === 'unknown')
const urgency = (t: TaskSummary): number => (t.pendingCount > 0 || t.status === 'needs_you' ? 0 : t.status === 'failed' || t.interrupted ? 1 : 2)
const updated = (t: TaskSummary): number => { const ms = Date.parse(t.updatedAt); return Number.isNaN(ms) ? 0 : ms }

function dayOf(task: TaskSummary, now: number): (typeof DAYS)[number] {
  const today = new Date(now).setHours(0, 0, 0, 0), ms = updated(task)
  return ms >= today ? 'Today' : ms >= today - DAY_MS ? 'Yesterday' : 'Earlier'
}

function WorkspaceSheet({ current, onPick, onClose }: { readonly current: string | undefined; readonly onPick: (id: string | undefined) => void; readonly onClose: () => void }): ReactElement {
  const state = useHubState()
  const options: readonly (readonly [string | undefined, string, string | undefined])[] = [
    [undefined, 'All workspaces', undefined],
    ...state.workspaceOrder.map(id => [id, placeLabel(state, id), workspaceAvailable(state.workspaces[id]) ? machineNote(state, id) : 'Offline'] as const),
  ]
  return (
    <Sheet title="Workspace" onClose={onClose}>
      {options.map(([id, label, note]) => (
        <button key={id ?? ''} type="button" className="option" aria-pressed={current === id} onClick={() => { onPick(id); onClose() }}>
          <span>{label}{note === undefined ? null : <span className="option-note">{note}</span>}</span><Glyph name="check" size={20} />
        </button>
      ))}
    </Sheet>
  )
}

export function TasksTab(): ReactElement {
  const state = useHubState(), now = useNow()
  const { controller, scroll: owner } = useServices()
  const [choice, setChoice] = useState<InboxFilterChoice>(() => rememberedInboxFilter(owner))
  const [query, setQuery] = useState('')
  const [picking, setPicking] = useState(false)
  const [showAll, setShowAll] = useState(false)
  const choose = (next: InboxFilterChoice): void => { rememberInboxFilter(owner, next); setChoice(next) }
  const { workspaceId, status } = choice, needle = query.trim().toLowerCase()
  const matches = (t: TaskSummary): boolean => needle === '' || [t.title, t.goalSummary, workspaceLabel(state, t.workspaceId)].some(s => s.toLowerCase().includes(needle))
  const found = inboxTasks(state, { status, ...(workspaceId === undefined ? {} : { workspaceId }) }).filter(matches)
  const reachable = found.filter(t => workspaceAvailable(state.workspaces[t.workspaceId])), away = found.filter(t => !reachable.includes(t))
  const active = reachable.filter(t => !isSettled(t)).sort((a, b) => urgency(a) - urgency(b))
  const settled = reachable.filter(isSettled).sort((a, b) => updated(b) - updated(a))
  const shown = showAll || needle !== '' ? settled : settled.slice(0, SETTLED_LIMIT)
  const counts = inboxCounts(state)
  const countOf: Readonly<Partial<Record<InboxStatusFilter, number>>> = { needs_you: counts.needsYou, working: counts.working, failed: counts.failed }
  const rows = (list: readonly TaskSummary[]): ReactElement => <ul className="rows">{list.map(t => <li key={taskKey(t.workspaceId, t.id)}><TaskRow task={t} showWorkspace={workspaceId === undefined} /></li>)}</ul>

  return (
    <section className="page" aria-labelledby="tasks-title">
      <header className="page-head">
        <h1 id="tasks-title" className="page-title">Tasks</h1>
        <NewTaskButton workspaceId={workspaceId} />
      </header>

      {counts.total === 0 ? null : (
        <>
          <div className="find">
            <label className="find-field">
              <Glyph name="search" size={20} />
              <input type="search" aria-label="Search tasks" placeholder="Search tasks" value={query} onChange={e => setQuery(e.target.value)} />
            </label>
          </div>
          <div className="pills" role="group" aria-label="Filter tasks">
            {state.workspaceOrder.length > 1 ? (
              <button type="button" className={`pill pill-place${workspaceId === undefined ? '' : ' is-set'}`} aria-haspopup="dialog" aria-label={workspaceId === undefined ? 'Workspace: all workspaces' : `Workspace: ${workspaceLabel(state, workspaceId)}`} onClick={() => setPicking(true)}>
                <span>{workspaceId === undefined ? 'All workspaces' : placeLabel(state, workspaceId)}</span><Glyph name="down" size={15} />
              </button>
            ) : null}
            {FILTERS.map(([value, label]) => (
              <button key={value} type="button" className="pill" aria-pressed={status === value} onClick={() => choose({ ...choice, status: value })}>
                {label}{(countOf[value] ?? 0) > 0 ? <span className="pill-count">{countOf[value]}</span> : null}
              </button>
            ))}
          </div>
        </>
      )}

      {state.inboxError === undefined ? null : <ErrorBanner message={`Could not load tasks: ${state.inboxError}`} onRetry={() => { void controller.refreshInbox() }} />}
      {!state.inboxLoaded && state.inboxError === undefined && found.length === 0 ? (
        <div role="status" aria-busy="true"><span className="visually-hidden">Loading tasks…</span><div className="skeleton" /><div className="skeleton" /><div className="skeleton" /></div>
      ) : null}
      {state.inboxLoaded && found.length === 0 ? (
        counts.total === 0
          ? <div className="empty-state"><h2>No tasks yet</h2><p>{state.workspaceOrder.length === 0 ? 'Link a machine from the Xerxes desktop app and its tasks show up here.' : 'Start one here or on your desktop.'}</p></div>
          : <div className="empty-state"><h2>No matching tasks</h2><p>Try another word or show all tasks.</p><button type="button" className="btn" onClick={() => { setQuery(''); choose({ status: 'all' }) }}>Show all tasks</button></div>
      ) : null}
      {active.length === 0 ? null : <section className="section section-first" aria-label="Active tasks">{rows(active)}</section>}
      {DAYS.map(day => {
        const list = shown.filter(t => dayOf(t, now) === day)
        return list.length === 0 ? null : <section key={day} className="section" aria-label={day}><h2 className="section-title">{day}</h2>{rows(list)}</section>
      })}
      {shown.length < settled.length ? <button type="button" className="btn btn-quiet more-link" onClick={() => setShowAll(true)}>Show all {settled.length} finished tasks</button> : null}
      {away.length === 0 ? null : <details className="fold rows-fold section" open={reachable.length === 0}><summary>{away.length} on machines that are offline</summary>{rows(away)}</details>}
      {picking ? <WorkspaceSheet current={workspaceId} onPick={id => choose({ ...choice, workspaceId: id })} onClose={() => setPicking(false)} /> : null}
    </section>
  )
}
