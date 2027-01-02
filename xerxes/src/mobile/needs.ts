// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isHubOwner, tasksNeedingYou, waitingRequests, workspaceAvailable, type HubState, type WaitingRequest } from '../client/hubStore.js'
import { taskKey, type TaskSummary } from '../client/hubTypes.js'
import type { NeedItem, NeedsList } from '../client/needs.js'

/** What the home screen and its tab badge count: requests this phone can answer itself, then the rest of the owner's list. */
export interface HomeNeeds {
  readonly ready: readonly WaitingRequest[]; readonly unread: readonly TaskSummary[]
  readonly listed: readonly NeedItem[]; readonly count: number
}

/** True until the Hub has said whether this person is its owner. Only the owner has the list. */
export function ownerUnknown(state: HubState): boolean {
  const answers = [state.autopilot, state.watch]
  return !isHubOwner(state) && !answers.some(a => a.phase === 'ready' && !a.unsupported) && answers.some(a => a.phase === 'loading' || a.phase === 'error')
}

const isAsk = (need: NeedItem): boolean => need.kind === 'question' || need.kind === 'approval'

/** The Hub names projects differently from the runtime that keeps the list, so a task is found by its own ID. */
export function taskOfNeed(state: HubState, need: NeedItem): TaskSummary | undefined {
  if (need.taskId === undefined) return undefined
  const found = Object.values(state.tasks).filter(t => t.id === need.taskId)
  return found.find(t => workspaceAvailable(state.workspaces[t.workspaceId])) ?? found[0]
}

/** The list's entry for a request shown here in full. An entry without a request ID stands for the whole task. */
export const needOfRequest = (needs: readonly NeedItem[], taskId: string, requestId: string): NeedItem | undefined =>
  needs.find(n => isAsk(n) && n.taskId === taskId && (n.requestId === undefined || n.requestId === requestId))

export function homeNeeds(state: HubState, list: NeedsList): HomeNeeds {
  const found = waitingRequests(state), needing = new Set(tasksNeedingYou(state))
  const ready = found.ready.filter(w => needOfRequest(list.hidden, w.task.id, w.item.id) === undefined)
  const unread = found.unread.filter(task => {
    const hidden = list.hidden.filter(n => isAsk(n) && n.taskId === task.id)
    if (hidden.length === 0) return true
    if (hidden.some(n => n.requestId === undefined)) return false
    // A request that the list does not know yet still shows.
    return task.interactionIds.length > 0 ? task.interactionIds.some(id => !hidden.some(n => n.requestId === id)) : task.pendingCount > hidden.length
  })
  const listed = list.items.filter(need => {
    if (!isAsk(need)) return true
    const task = taskOfNeed(state, need)
    if (task === undefined) return true
    // Shown above in full, or answered here a moment ago.
    if (needing.has(task)) return false
    const decisions = state.requests[taskKey(task.workspaceId, task.id)]?.decisions
    return need.requestId === undefined || decisions?.[need.requestId]?.phase !== 'resolved'
  })
  return { ready, unread, listed, count: ready.length + unread.length + listed.length }
}
