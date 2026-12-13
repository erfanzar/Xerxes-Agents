// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { HubState, SelectedSession } from '../client/hubStore.js'
import { taskKey, type MachineView, type SupervisorChoice, type TaskSummary } from '../client/hubTypes.js'
import { statusView, type StatusView } from '../client/orbMapping.js'
import type { TaskStatus } from '../client/taskTypes.js'

export function viewForTask(state: HubState, task: TaskSummary): StatusView {
  const health = state.workspaces[task.workspaceId]?.health
  return statusView({
    connection: state.connection.state, ...(health === undefined ? {} : { workspaceHealth: health }),
    status: task.status, activity: task.activity, pendingCount: task.pendingCount, stale: task.stale, interrupted: task.interrupted,
  })
}

export const statusOfSelected = (state: HubState, selected: SelectedSession): TaskStatus =>
  selected.tail.pending.length > 0 ? 'needs_you' : (selected.tail.status ?? state.tasks[taskKey(selected.workspaceId, selected.sessionId)]?.status ?? 'unknown')

export function pendingDetailsUnavailable(state: HubState, selected: SelectedSession): boolean {
  const summary = state.tasks[taskKey(selected.workspaceId, selected.sessionId)]
  return selected.pendingChecked === true && selected.tail.pending.length === 0 && (summary?.pendingCount ?? 0) > 0 && summary?.status === 'needs_you'
}

export function viewForSelected(state: HubState, selected: SelectedSession): StatusView {
  const summary = state.tasks[taskKey(selected.workspaceId, selected.sessionId)]
  const health = state.workspaces[selected.workspaceId]?.health
  return statusView({
    connection: state.connection.state, ...(health === undefined ? {} : { workspaceHealth: health }),
    status: statusOfSelected(state, selected), activity: selected.tail.activity, pendingCount: selected.tail.pending.length,
    stale: summary?.stale ?? false, interrupted: summary?.interrupted ?? false,
  })
}

export const workspaceLabel = (state: HubState, workspaceId: string): string => state.workspaces[workspaceId]?.label ?? workspaceId
export const supervisorHeading = (config: SupervisorChoice | undefined): string =>
  config === undefined ? 'XERXES' : `XERXES · ${config.model} · ${config.effort ?? 'default effort'}`
export const machineOf = (state: HubState, workspaceId: string): MachineView | undefined =>
  state.machines.list.find(m => m.workspaceIds.includes(workspaceId))

export interface TaskGroup { readonly key: string; readonly label?: string; readonly tasks: readonly TaskSummary[] }

export function groupTasksByMachine(state: HubState, tasks: readonly TaskSummary[]): readonly TaskGroup[] {
  if (state.machines.list.length <= 1) return [{ key: 'all', tasks }]
  const groups: TaskGroup[] = []
  const claimed = new Set<string>()
  for (const m of state.machines.list) {
    const own = tasks.filter(t => m.workspaceIds.includes(t.workspaceId))
    for (const t of own) claimed.add(`${t.workspaceId}\u001f${t.id}`)
    if (own.length > 0) groups.push({ key: m.id, label: m.label, tasks: own })
  }
  const rest = tasks.filter(t => !claimed.has(`${t.workspaceId}\u001f${t.id}`))
  if (rest.length > 0) groups.push({ key: '\u001fother', label: 'Other workspaces', tasks: rest })
  return groups
}
