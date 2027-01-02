// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'

import { plural, relativeTime } from '../../client/format.js'
import { workspaceAvailable, type HubState } from '../../client/hubStore.js'
import { taskKey, type TaskSummary } from '../../client/hubTypes.js'
import type { StatusView } from '../../client/orbMapping.js'
import { anomalyLabel } from '../../client/watch.js'
import { useHubState, useNow } from '../context.js'
import { taskRoute } from '../routes.js'
import { placeLabel, viewForTask } from '../viewModel.js'
import { AppLink } from './AppLink.js'
import { Glyph, NeedsTile } from './Glyph.js'
import { requestGlyph, requestSummary } from './RequestCard.js'

/** The Desktop's pulsing 2x2 grid: work is happening now. */
export function WorkingGrid({ size = 20 }: { size?: number }): ReactElement {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} aria-hidden="true">
      <g className="xerxes-dot-grid xerxes-mark-spin" fill="currentColor">
        <circle className="xerxes-dot-grid__dot xerxes-dot-grid__dot--1" cx="7.2" cy="7.2" r="3.5" opacity="0.24" />
        <circle className="xerxes-dot-grid__dot xerxes-dot-grid__dot--2" cx="16.8" cy="7.2" r="3.5" opacity="0.5" />
        <circle className="xerxes-dot-grid__dot xerxes-dot-grid__dot--3" cx="16.8" cy="16.8" r="3.5" opacity="0.82" />
        <circle className="xerxes-dot-grid__dot xerxes-dot-grid__dot--4" cx="7.2" cy="16.8" r="3.5" opacity="1" />
      </g>
    </svg>
  )
}

/** One mark per state. Shape carries the meaning; colour only repeats it for failures. */
export function StatusGlyph({ view }: { view: StatusView }): ReactElement {
  if (view.kind === 'mark') {
    return view.mark === 'failed' ? <span className="mark mark-bad"><Glyph name="cross" /></span>
      : <span className="mark mark-dim"><Glyph name={view.mark === 'offline' ? 'cloud' : 'question'} /></span>
  }
  if (view.tone === 'attention') return <NeedsTile name="bell" />
  return view.tone === 'busy' ? <span className="mark"><WorkingGrid /></span> : <span className="mark mark-dim"><Glyph name="check" /></span>
}

function rowSubtitle(state: HubState, task: TaskSummary, view: StatusView): string {
  const waiting = view.tone === 'attention' ? state.requests[taskKey(task.workspaceId, task.id)]?.items[0] : undefined
  if (waiting !== undefined) return requestSummary(waiting)
  // A task that cannot be opened has to say why.
  return view.kind === 'mark' && view.mark === 'offline' ? view.detail ?? view.label : view.label
}

/** What Watch found wrong with a task that is still running. */
function watchProblem(state: HubState, task: TaskSummary): string | undefined {
  const found = state.watch.rows.find(r => r.active && r.workspaceId === task.workspaceId && r.taskId === task.id)?.stats?.anomalies[0]
  return found === undefined ? undefined : anomalyLabel(found.kind)
}

export function TaskRow({ task, showWorkspace = false }: { task: TaskSummary; showWorkspace?: boolean }): ReactElement {
  const state = useHubState(), now = useNow()
  const view = viewForTask(state, task), available = workspaceAvailable(state.workspaces[task.workspaceId])
  const waiting = available && view.tone === 'attention' ? state.requests[taskKey(task.workspaceId, task.id)]?.items[0] : undefined
  const busy = view.tone === 'busy', problem = busy ? watchProblem(state, task) : undefined
  const body = (
    <>
      {waiting === undefined ? <StatusGlyph view={view} /> : <NeedsTile name={requestGlyph(waiting)} />}
      <span className="row-text">
        <span className="row-title">{task.title}</span>
        <span className="row-sub">
          {problem === undefined ? null : <><span className="is-bad">{problem}</span>{' · '}</>}
          <span className={busy ? 'shine' : view.kind === 'mark' && view.mark === 'failed' ? 'is-bad' : undefined}>{rowSubtitle(state, task, view)}</span>
          {view.outdated === true ? ' · may be outdated' : ''}{showWorkspace ? ` · ${placeLabel(state, task.workspaceId)}` : ''}
        </span>
      </span>
      <span className="row-end">
        {task.agents.active > 0 ? <span className="row-agents"><Glyph name="agents" size={15} /><span aria-hidden="true">{task.agents.active}</span><span className="visually-hidden">{plural(task.agents.active, 'agent')} active</span></span> : null}
        {/* An age beside running work reads as a stall, so only settled or outdated rows show one. */}
        {busy && view.outdated !== true ? null : <time dateTime={task.updatedAt}>{relativeTime(task.updatedAt, now)}</time>}
      </span>
    </>
  )
  return available
    ? <AppLink route={taskRoute(task.workspaceId, task.id)} className="row">{body}</AppLink>
    : <div className="row is-off" aria-disabled="true">{body}</div>
}
