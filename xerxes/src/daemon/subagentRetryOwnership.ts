// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SpawnedAgentSnapshot } from '../operators/subagents.js'
import type { SubagentRetryRequest } from './runtime.js'

export interface OwnedSubagentRetryRequest {
  readonly options: { readonly message?: string; readonly sourceAgentId: string }
  readonly task: string
}

const need = (v: string | undefined, msg: string): string => { const t = v?.trim(); if (!t) throw new Error(msg); return t }

export function resolveSubagentRetryRequest(
  request: SubagentRetryRequest,
  readSession: (sessionKey: string) => { readonly id: string } | undefined,
): OwnedSubagentRetryRequest {
  const sessionKey = need(request.sessionKey, 'subagent retry requires an owning session')
  const session = readSession(sessionKey)
  if (!session?.id?.trim()) throw new Error('subagent retry session no longer exists')
  const task = need(request.task, 'subagent retry requires a task id or stable name')
  return { options: { sourceAgentId: session.id, ...(request.message === undefined ? {} : { message: request.message }) }, task }
}

export function resolveOwnedSubagentRetry(
  snapshots: readonly Pick<SpawnedAgentSnapshot, 'id' | 'name' | 'sourceAgentId'>[],
  task: string | undefined,
  sourceAgentId: string | undefined,
): Pick<SpawnedAgentSnapshot, 'id' | 'name' | 'sourceAgentId'> {
  const owner = need(sourceAgentId, 'subagent retry requires an owning session')
  const target = need(task, 'subagent retry requires a task id or stable name')
  const exact = snapshots.filter(s => s.id === target)
  if (exact.length) {
    if (exact.some(s => s.sourceAgentId !== owner)) throw new Error('subagent retry target belongs to another session')
    if (exact.length > 1) throw new Error('subagent retry task id is ambiguous; use a unique task id')
    return exact[0]!
  }
  const byName = snapshots.filter(s => s.sourceAgentId === owner && s.name === target)
  if (byName.length === 1) return byName[0]!
  if (byName.length > 1) throw new Error('subagent retry name is ambiguous; use the task id')
  throw new Error('subagent retry task was not found in the owning session')
}
