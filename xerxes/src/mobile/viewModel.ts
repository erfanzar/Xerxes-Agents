// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { canMutate, type HubState, type SelectedSession } from '../client/hubStore.js'
import { taskKey, type MachineView, type TaskSummary } from '../client/hubTypes.js'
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
export function reconnectOf(controller: object): (() => void) | undefined {
  if ('reconnectNow' in controller && typeof controller.reconnectNow === 'function') { const fn = controller.reconnectNow; return () => { fn.call(controller) } }
  if ('resync' in controller && typeof controller.resync === 'function') { const fn = controller.resync; return () => { void Promise.resolve(fn.call(controller)).catch(() => undefined) } }
  return undefined
}

/** Why this phone cannot answer requests in a workspace right now, or undefined when it can. */
export function decisionsBlocked(state: HubState, workspaceId: string): string | undefined {
  if (canMutate(state, workspaceId)) return undefined
  return state.workspaces[workspaceId]?.readOnly === true
    ? 'This machine runs a Xerxes version that cannot verify decisions from the Hub.'
    : 'Decisions need a live connection to this workspace.'
}

const HEALTH_LABEL: Readonly<Record<string, string>> = { online: 'Online', connecting: 'Connecting', stale: 'Not responding', offline: 'Offline', needs_operator: 'Needs attention' }
export const sentenceCase = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1)
export const effortLabel = (effort: string): string => sentenceCase(effort.replace(/\bxhigh\b/gi, 'extra high'))
export const healthLabel = (health: string): string => HEALTH_LABEL[health] ?? health

export const machineOf = (state: HubState, workspaceId: string): MachineView | undefined =>
  state.machines.list.find(m => m.workspaceIds.includes(workspaceId))

/** The workspace's own name, without the machine name in front of it. */
export function workspaceName(state: HubState, workspaceId: string, label = workspaceLabel(state, workspaceId)): string {
  const prefix = `${machineOf(state, workspaceId)?.label ?? ''} · `
  return label.length > prefix.length && label.startsWith(prefix) ? label.slice(prefix.length) : label
}

/** Where a task runs. The machine is only worth naming when there is more than one. */
export const placeLabel = (state: HubState, workspaceId: string, label = workspaceLabel(state, workspaceId)): string =>
  state.machines.list.length > 1 ? label : workspaceName(state, workspaceId, label)

/** "until 14:00", "until tomorrow, 14:00" or "until 5 Jan, 14:00". */
export function untilText(iso: string, nowMs: number): string {
  const end = new Date(iso), now = new Date(nowMs), time = end.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
  const days = Math.round((new Date(end).setHours(0, 0, 0, 0) - new Date(now).setHours(0, 0, 0, 0)) / 86_400_000)
  if (days === 0) return `until ${time}`
  if (days === 1) return `until tomorrow, ${time}`
  return `until ${end.toLocaleDateString(undefined, { day: 'numeric', month: 'short', ...(end.getFullYear() === now.getFullYear() ? {} : { year: 'numeric' }) })}, ${time}`
}

/** The machine behind a workspace, unless the workspace's label already says it. */
export function machineNote(state: HubState, workspaceId: string): string | undefined {
  const machine = machineOf(state, workspaceId)?.label
  return machine === undefined || workspaceLabel(state, workspaceId).includes(machine) ? undefined : machine
}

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
