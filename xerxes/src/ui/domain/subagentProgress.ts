// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { compactObj } from '../../client/wireSchema.js'
import type { SubagentEventPayload, SubagentSnapshotPayload } from '../gatewayTypes.js'
import { compact } from '../lib/compact.js'
import type { Msg, SubagentProgress, SubagentStatus } from '../types.js'

export type SubagentProgressPatch = (current: SubagentProgress) => Partial<SubagentProgress>

const DIRECT_STATUSES = new Set<string>(['completed', 'error', 'failed', 'interrupted', 'queued', 'running', 'timeout'])

export const subagentProgressId = (payload: SubagentEventPayload): string =>
  payload.subagent_id || `sa:${payload.task_index}:${payload.goal || 'subagent'}`

export function mergeSubagentProgress(base: SubagentProgress, p: SubagentEventPayload, patch: SubagentProgressPatch): SubagentProgress {
  const outputTail = p.output_tail
    ? p.output_tail.map(e => ({ isError: Boolean(e.is_error), preview: String(e.preview ?? ''), tool: String(e.tool ?? 'tool') }))
    : base.outputTail

  return compact<SubagentProgress>({
    ...base,
    agentType: p.agent_type ?? base.agentType, name: p.agent_name ?? base.name, title: p.title ?? base.title,
    apiCalls: p.api_calls ?? base.apiCalls, costUsd: p.cost_usd ?? base.costUsd, creatorId: p.creator_id ?? base.creatorId,
    depth: p.depth ?? base.depth, durationSeconds: p.duration_seconds ?? base.durationSeconds,
    filesRead: p.files_read ?? base.filesRead, filesWritten: p.files_written ?? base.filesWritten,
    goal: p.goal || base.goal, inputTokens: p.input_tokens ?? base.inputTokens, iteration: p.iteration ?? base.iteration,
    model: p.model ?? base.model, providerProfile: p.provider_profile ?? base.providerProfile,
    reasoningEffort: p.reasoning_effort ?? base.reasoningEffort, group: p.group ?? base.group, outputTail,
    outputTokens: p.output_tokens ?? base.outputTokens, parentId: p.parent_id ?? base.parentId,
    cacheReadTokens: p.cache_read_tokens ?? base.cacheReadTokens, cacheCreationTokens: p.cache_creation_tokens ?? base.cacheCreationTokens,
    reasoningTokens: p.reasoning_tokens ?? base.reasoningTokens, rules: p.rules ?? base.rules,
    summary: p.summary ?? base.summary, taskCount: p.task_count ?? base.taskCount,
    toolCount: p.tool_count ?? base.toolCount, toolsets: p.toolsets ?? base.toolsets,
    ...patch(base)
  })
}

const snapshotStatus = (row: SubagentSnapshotPayload): SubagentStatus => {
  const s = (row.status || '').toLowerCase()
  if (DIRECT_STATUSES.has(s)) return s as SubagentStatus
  if (s === 'cancelled' || s === 'canceled') return 'interrupted'
  if (s === 'idle' && row.closed !== true) return 'queued'
  if (s === 'done' || s === 'success') return 'completed'
  return row.closed === true ? 'completed' : 'interrupted'
}

export const subagentProgressFromSnapshot = (row: SubagentSnapshotPayload, index: number): SubagentProgress => {
  const startedAt = Date.parse(row.created_at ?? '')
  return {
    creatorId: row.creator_id ?? row.parent_id ?? null, depth: 0, goal: row.title || row.name || row.agent_id || 'subagent',
    id: row.id, index, notes: [], parentId: row.parent_id ?? null, status: snapshotStatus(row),
    taskCount: 1, thinking: [], toolCount: row.tool_count ?? 0, tools: [],
    ...compactObj({
      agentType: row.agent_id || undefined, apiCalls: row.api_calls, filesRead: row.files_read || undefined,
      filesWritten: row.files_written || undefined, group: row.group?.id ? row.group : undefined,
      inputTokens: row.input_tokens, model: row.model || undefined, name: row.name || undefined,
      outputTokens: row.output_tokens, providerProfile: row.provider_profile || undefined,
      reasoningEffort: row.reasoning_effort || undefined, reasoningTokens: row.reasoning_tokens,
      rules: row.rules || undefined, startedAt: Number.isFinite(startedAt) ? startedAt : undefined,
      summary: row.summary || row.error || undefined, title: row.title || undefined, toolsets: row.toolsets || undefined
    })
  }
}

export function reconcileArchivedSubagent(messages: Msg[], payload: SubagentEventPayload, patch: SubagentProgressPatch): Msg[] {
  const id = subagentProgressId(payload)
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i]
    const idx = msg?.subagents?.findIndex(a => a.id === id) ?? -1
    if (!msg?.subagents || idx < 0) continue
    const current = msg.subagents[idx]
    if (!current) continue
    const subagents = [...msg.subagents]
    subagents[idx] = mergeSubagentProgress(current, payload, patch)
    const next = [...messages]
    next[i] = { ...msg, subagents }
    return next
  }
  return messages
}
