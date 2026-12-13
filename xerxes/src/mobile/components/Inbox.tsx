// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useState, type ReactElement } from 'react'

import { plural, relativeTime } from '../../client/format.js'
import { canMutate, inboxCounts, inboxTasks, presenceFor, workspaceAvailable, type InboxStatusFilter } from '../../client/hubStore.js'
import type { TaskSummary } from '../../client/hubTypes.js'
import { useHubState, useNow, useServices } from '../context.js'
import { taskRoute } from '../routes.js'
import { groupTasksByMachine, viewForTask, workspaceLabel } from '../viewModel.js'
import { AppLink } from './AppLink.js'
import { ErrorBanner, Icon, PresenceChips, SelectField, Sheet } from './Sheet.js'
import { StatusBadge } from './StatusBadge.js'

const FILTERS: readonly (readonly [InboxStatusFilter, string])[] = [
  ['all', 'All'], ['needs_you', 'Needs you'], ['working', 'Working'], ['failed', 'Failed'], ['idle', 'Idle'],
]

function workspaceGlyph(label: string): string {
  const parts = label.split(/[\s·/_-]+/).filter(Boolean)
  return parts.length >= 2 ? `${parts[0]![0] ?? ''}${parts[1]![0] ?? ''}`.toUpperCase() : label.trim().slice(0, 2).toUpperCase() || 'W'
}

const isSettledTask = (task: TaskSummary, available: boolean): boolean =>
  available && task.pendingCount === 0 && (task.status === 'idle' || task.status === 'unknown')

function TaskCard({ task }: { task: TaskSummary }): ReactElement {
  const state = useHubState()
  const now = useNow()
  const available = workspaceAvailable(state.workspaces[task.workspaceId])
  const needsYou = available && (task.pendingCount > 0 || task.status === 'needs_you')
  const wsName = workspaceLabel(state, task.workspaceId)
  const body = (
    <>
      <span className="card-top">
        <span className="card-ws-group"><span className="ws-glyph" aria-hidden="true">{workspaceGlyph(wsName)}</span><span className="card-workspace">{wsName}</span></span>
        <span className="card-time-group"><StatusBadge view={viewForTask(state, task)} /><span className="card-dot" aria-hidden="true">·</span><time dateTime={task.updatedAt}>{relativeTime(task.updatedAt, now)}</time></span>
      </span>
      <h3 className="card-title">{task.title}</h3>
      <span className="card-bottom">
        <span className="card-sub">
          {task.goalSummary === '' ? null : <span className="card-goal">{task.goalSummary}</span>}
          {task.agents.active > 0 ? <span className="card-agents">{plural(task.agents.active, 'agent')} active</span> : null}
        </span>
        {available ? <span className="card-chevron" aria-hidden="true">›</span> : null}
      </span>
      <PresenceChips chips={presenceFor(state, task.workspaceId, task.id)} showDevices />
    </>
  )
  return (
    <li className={`card${needsYou ? ' card-attention' : ''}${available ? '' : ' card-unavailable'}`}>
      {available ? <AppLink route={taskRoute(task.workspaceId, task.id)} className="card-link">{body}</AppLink>
        : <div className="card-link" aria-disabled="true">{body}<p className="card-note">Unavailable. This workspace is offline, so its tasks cannot be opened.</p></div>}
    </li>
  )
}

export interface InboxFilterChoice { readonly workspaceId?: string | undefined; readonly status: InboxStatusFilter }
const FILTER_MEMORY = new WeakMap<object, InboxFilterChoice>()
export const rememberedInboxFilter = (owner: object): InboxFilterChoice => FILTER_MEMORY.get(owner) ?? { status: 'all' }
export const rememberInboxFilter = (owner: object, choice: InboxFilterChoice): void => { FILTER_MEMORY.set(owner, choice) }

function NewTaskSheet({ workspaceIds, initialWorkspaceId, onClose }: { readonly workspaceIds: readonly string[]; readonly initialWorkspaceId: string; readonly onClose: () => void }): ReactElement {
  const state = useHubState()
  const { controller, router } = useServices()
  const [selectedWs, setSelectedWs] = useState(initialWorkspaceId)
  const [prompt, setPrompt] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | undefined>(undefined)
  const errorId = useId()
  const submit = async (): Promise<void> => {
    if (busy || !selectedWs || !controller.createTask) return
    setBusy(true); setError(undefined)
    try {
      const result = await controller.createTask(selectedWs, prompt)
      if (!result.ok) { setError(result.message); return }
      onClose(); router.navigate(taskRoute(result.workspaceId, result.sessionId))
    } finally { setBusy(false) }
  }
  return (
    <Sheet title="New task" onClose={onClose}>
      <form className="new-task-form" onSubmit={e => { e.preventDefault(); void submit() }}>
        <SelectField label="Workspace" value={selectedWs} disabled={busy} onChange={setSelectedWs}>
          {workspaceIds.map(id => <option key={id} value={id}>{workspaceLabel(state, id)}</option>)}
        </SelectField>
        <label className="field">
          <span>Opening prompt (optional)</span>
          <textarea rows={3} value={prompt} disabled={busy} aria-invalid={error !== undefined ? true : undefined} aria-describedby={error !== undefined ? errorId : undefined} placeholder="Describe what you want Xerxes to work on…" onChange={e => setPrompt(e.target.value)} />
        </label>
        {error !== undefined ? <p id={errorId} role="alert" className="field-error">{error}</p> : null}
        <div className="approval-actions">
          <button type="submit" className="btn btn-primary" disabled={busy || !selectedWs}>{busy ? 'Starting…' : 'Start task'}</button>
          <button type="button" className="btn" disabled={busy} onClick={onClose}>Cancel</button>
        </div>
      </form>
    </Sheet>
  )
}

export function InboxTab(): ReactElement {
  const state = useHubState()
  const { controller, scroll: owner } = useServices()
  const [choice, setChoice] = useState<InboxFilterChoice>(() => rememberedInboxFilter(owner))
  const [query, setQuery] = useState('')
  const [newTaskOpen, setNewTaskOpen] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const choose = (next: InboxFilterChoice): void => { rememberInboxFilter(owner, next); setChoice(next) }
  const { workspaceId, status } = choice
  const allFiltered = inboxTasks(state, { ...(workspaceId === undefined ? {} : { workspaceId }), status })
  const needle = query.trim().toLowerCase()
  const tasks = needle === '' ? allFiltered : allFiltered.filter(t => t.title.toLowerCase().includes(needle) || t.goalSummary.toLowerCase().includes(needle) || workspaceLabel(state, t.workspaceId).toLowerCase().includes(needle))
  const counts = inboxCounts(state)
  const offline = state.workspaceOrder.map(id => state.workspaces[id]).filter(w => w !== undefined && !workspaceAvailable(w))
  const writableWorkspaces = state.workspaceOrder.filter(id => canMutate(state, id))
  const canStartTask = writableWorkspaces.length > 0 && controller.createTask !== undefined
  const defaultNewWs = (workspaceId !== undefined && writableWorkspaces.includes(workspaceId) ? workspaceId : writableWorkspaces[0]) ?? ''
  const live = state.connection.state === 'live'
  const showSearch = Object.keys(state.tasks).length > 0 || query !== ''
  const countMap: Readonly<Partial<Record<InboxStatusFilter, number>>> = { needs_you: counts.needsYou, working: counts.working, failed: counts.failed }
  const refresh = async (): Promise<void> => { if (!refreshing && live) { setRefreshing(true); try { await controller.refreshInbox() } finally { setRefreshing(false) } } }

  return (
    <section className="inbox-page" aria-labelledby="inbox-title">
      <div className="page-head">
        <div className="page-title-group">
          <h1 id="inbox-title" className="page-title">Inbox</h1>
          <p className="summary inbox-summary">
            {counts.needsYou > 0 ? <strong>{plural(counts.needsYou, 'task')} {counts.needsYou === 1 ? 'needs' : 'need'} you</strong> : 'All caught up'}
            {counts.working > 0 ? ` · ${counts.working} working` : ''}{counts.failed > 0 ? ` · ${counts.failed} failed` : ''}
          </p>
        </div>
        <div className="page-actions">
          <button type="button" className="btn btn-pill-icon" disabled={!live || refreshing} onClick={() => { void refresh() }}>
            <Icon d="M13.5 8a5.5 5.5 0 1 1-1.4-3.7M13.5 2.5v2.8h-2.8" size={14} strokeWidth={1.75} roundJoin />
            <span className="btn-label-wide">{refreshing ? 'Refreshing…' : 'Refresh'}</span>
          </button>
          {canStartTask ? (
            <button type="button" className="btn btn-primary btn-pill-icon" aria-haspopup="dialog" onClick={() => setNewTaskOpen(true)}>
              <Icon d="M8 3.2v9.6M3.2 8h9.6" size={14} strokeWidth={2.1} /><span className="btn-label-wide">New task</span>
            </button>
          ) : null}
        </div>
      </div>

      {offline.length === 0 ? null : <ul className="notes inbox-alerts" aria-label="Unavailable workspaces">{offline.map(w => w === undefined ? null : <li key={w.id}>{w.label} is unavailable ({w.health === 'needs_operator' ? 'needs attention on the hub' : 'offline'}).</li>)}</ul>}

      {showSearch || state.workspaceOrder.length > 1 ? (
        <div className="inbox-controls">
          {showSearch ? (
            <div className="inbox-search">
              <Icon d="M13.5 13.5l-2.9-2.9" size={15} strokeWidth={1.65} roundJoin className="inbox-search-icon"><circle cx="7.2" cy="7.2" r="4.7" /></Icon>
              <input type="search" aria-label="Search tasks" placeholder="Search…" value={query} onChange={e => setQuery(e.target.value)} />
              {query !== '' ? <button type="button" className="btn btn-quiet inbox-search-clear" aria-label="Clear search" onClick={() => setQuery('')}>Clear</button> : null}
            </div>
          ) : null}
          {state.workspaceOrder.length > 1 ? (
            <label className="inbox-ws-picker">
              <span className="visually-hidden">Workspace</span>
              <select value={workspaceId ?? ''} onChange={e => choose({ ...choice, workspaceId: e.target.value === '' ? undefined : e.target.value })}>
                <option value="">All workspaces</option>
                {state.workspaceOrder.map(id => <option key={id} value={id}>{workspaceLabel(state, id)}</option>)}
              </select>
            </label>
          ) : null}
        </div>
      ) : null}

      <div className="filters" role="group" aria-label="Filter tasks">
        <div className="segments">
          {FILTERS.map(([value, label]) => (
            <button key={value} type="button" className="btn btn-segment" aria-pressed={status === value} onClick={() => choose({ ...choice, status: value })}>
              <span>{label}</span>{(countMap[value] ?? 0) > 0 ? <span className="segment-count">{countMap[value]}</span> : null}
            </button>
          ))}
        </div>
      </div>

      {state.inboxError !== undefined ? <ErrorBanner message={`Could not load tasks: ${state.inboxError}`} onRetry={() => { void controller.refreshInbox() }} /> : null}
      {!state.inboxLoaded && state.inboxError === undefined ? <p role="status" aria-busy="true">Loading tasks…</p> : null}
      {state.inboxLoaded && tasks.length === 0 && state.workspaceOrder.length === 0 ? (
        <div className="empty-state"><h2>No workspaces connected</h2><p>The Hub is running, but no machine is linked to it yet, so there are no tasks to show. In the Xerxes desktop app, open Settings → Hub &amp; phone and choose “Link this Mac”. Its projects then appear here on their own.</p></div>
      ) : null}
      {state.inboxLoaded && tasks.length === 0 && state.workspaceOrder.length > 0 ? (
        status === 'all' && workspaceId === undefined && needle === ''
          ? <div className="empty-state"><h2>No tasks yet</h2><p>No open chats on {state.workspaceOrder.length === 1 ? workspaceLabel(state, state.workspaceOrder[0]!) : `${state.workspaceOrder.length} workspaces`}. Start one right here or from the desktop and it appears here.</p></div>
          : <div className="empty-state"><p className="empty">No tasks match these filters.</p><button type="button" className="btn" onClick={() => { setQuery(''); choose({ status: 'all' }) }}>Clear filters</button></div>
      ) : null}
      {groupTasksByMachine(state, tasks).map(group => {
        const fold = status === 'all' && needle === ''
        const active = fold ? group.tasks.filter(t => !isSettledTask(t, workspaceAvailable(state.workspaces[t.workspaceId]))) : group.tasks
        const settled = fold ? group.tasks.filter(t => isSettledTask(t, workspaceAvailable(state.workspaces[t.workspaceId]))) : []
        const split = active.length > 0 && settled.length > 0
        return (
          <section key={group.key} className="machine-group" aria-label={group.label === undefined ? undefined : `Machine ${group.label}`}>
            {group.label === undefined ? null : <h2 className="section-title"><span>{group.label}</span><span className="section-count">{group.tasks.length}</span></h2>}
            <ul className="cards inbox-cards">{(split ? active : group.tasks).map(t => <TaskCard key={`${t.workspaceId}/${t.id}`} task={t} />)}</ul>
            {split ? (
              <details className="inbox-settled">
                <summary className="inbox-settled-head"><span>Settled ({settled.length})</span><span className="inbox-settled-line" aria-hidden="true" /><Icon d="M4.2 6.2L8 10l3.8-3.8" size={13} strokeWidth={1.7} roundJoin className="inbox-settled-chev" /></summary>
                <ul className="cards inbox-cards">{settled.map(t => <TaskCard key={`${t.workspaceId}/${t.id}`} task={t} />)}</ul>
              </details>
            ) : null}
          </section>
        )
      })}
      {newTaskOpen && canStartTask ? <NewTaskSheet workspaceIds={writableWorkspaces} initialWorkspaceId={defaultNewWs} onClose={() => setNewTaskOpen(false)} /> : null}
    </section>
  )
}
