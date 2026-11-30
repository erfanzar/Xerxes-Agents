// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'

import { relativeTime } from '../../client/format.js'
import { inboxTasks, workspaceAvailable } from '../../client/hubStore.js'
import type { TaskSummary } from '../../client/hubTypes.js'
import { useHubState, useNow, useRoute } from '../context.js'
import { taskRoute } from '../routes.js'
import { groupTasksByMachine, workspaceLabel } from '../viewModel.js'
import { AppLink } from './AppLink.js'

function railDotClass(task: TaskSummary, available: boolean): string {
  if (!available) return 'rail-dot rail-dot-off'
  if (task.pendingCount > 0 || task.status === 'needs_you') return 'rail-dot rail-dot-attention'
  if (task.status === 'working') return 'rail-dot rail-dot-working'
  if (task.status === 'failed') return 'rail-dot rail-dot-failed'
  return 'rail-dot'
}

/**
 * Persistent task switcher shown inside the desktop sidebar (`>= 900px`).
 * Hidden on narrow phone viewports via CSS so phones stay focused on the active screen.
 */
export function DesktopRail(): ReactElement {
  const state = useHubState()
  const route = useRoute()
  const now = useNow()
  const tasks = inboxTasks(state, { status: 'all' })
  const groups = groupTasksByMachine(state, tasks)

  return (
    <aside className="app-rail" aria-label="Tasks sidebar">
      <div className="rail-head">
        <span className="rail-heading">Tasks</span>
        {tasks.length > 0 ? <span className="rail-count">{tasks.length}</span> : null}
      </div>
      {!state.inboxLoaded && tasks.length === 0 ? (
        <p className="rail-empty">Loading tasks…</p>
      ) : tasks.length === 0 ? (
        <p className="rail-empty">No open tasks yet.</p>
      ) : (
        <div className="rail-groups">
          {groups.map(group => (
            <div key={group.key} className="rail-group">
              {group.label === undefined ? null : (
                <div className="rail-group-head">
                  <span className="rail-group-title">{group.label}</span>
                  <span className="rail-group-count">{group.tasks.length}</span>
                </div>
              )}
              <ul className="rail-list">
                {group.tasks.map(task => {
                  const available = workspaceAvailable(state.workspaces[task.workspaceId])
                  const current = route.name === 'task' && route.workspaceId === task.workspaceId && route.sessionId === task.id
                  const content = (
                    <>
                      <span className={railDotClass(task, available)} aria-hidden="true" />
                      <span className="rail-item-body">
                        <span className="rail-item-title">{task.title}</span>
                        <span className="rail-item-meta">
                          {workspaceLabel(state, task.workspaceId)} · {relativeTime(task.updatedAt, now)}
                        </span>
                      </span>
                    </>
                  )
                  return (
                    <li key={`${task.workspaceId}/${task.id}`}>
                      {available ? (
                        <AppLink route={taskRoute(task.workspaceId, task.id)} className={current ? 'rail-item is-current' : 'rail-item'} current={current}>
                          {content}
                        </AppLink>
                      ) : (
                        <div className="rail-item is-unavailable" aria-disabled="true">
                          {content}
                        </div>
                      )}
                    </li>
                  )
                })}
              </ul>
            </div>
          ))}
        </div>
      )}
    </aside>
  )
}
