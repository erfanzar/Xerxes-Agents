// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SpawnedAgentSnapshot } from '../operators/subagents.js'
import type { ModelCallBinding } from '../llms/callBudget.js'

export const SUBAGENT_SNAPSHOT_METADATA_KEY = 'xerxes_subagent_snapshots_v1'
export const SUBAGENT_DELIVERY_METADATA_KEY = 'xerxes_subagent_deliveries_v1'

const MAX_ARCHIVED_TEXT_CHARS = 16_000
const MAX_ARCHIVED_FILES = 1_000
const MAX_ARCHIVED_DELIVERIES = 2_000

export interface PersistedSubagentDelivery { readonly generation: string; readonly id: string }

export function replacePersistedSubagentDeliveries(metadata: Record<string, unknown>, deliveries: readonly PersistedSubagentDelivery[]): void {
  metadata[SUBAGENT_DELIVERY_METADATA_KEY] = deliveries.slice(-MAX_ARCHIVED_DELIVERIES).map(d => ({ generation: d.generation, id: d.id }))
}

export function persistedSubagentDeliveryValues(metadata: Readonly<Record<string, unknown>>): readonly PersistedSubagentDelivery[] {
  const value = metadata[SUBAGENT_DELIVERY_METADATA_KEY]
  if (!Array.isArray(value)) return []
  return Object.freeze(value.slice(-MAX_ARCHIVED_DELIVERIES).flatMap(item => {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) return []
    const r = item as Readonly<Record<string, unknown>>
    return typeof r.id === 'string' && r.id.trim() && typeof r.generation === 'string' && r.generation.trim()
      ? [{ id: r.id.trim(), generation: r.generation.trim() }] : []
  }))
}

export function replacePersistedSubagentSnapshots(metadata: Record<string, unknown>, snapshots: readonly SpawnedAgentSnapshot[]): void {
  metadata[SUBAGENT_SNAPSHOT_METADATA_KEY] = snapshots.map(archivedSnapshotWire)
}

export function mergePersistedSubagentSnapshots(
  metadata: Record<string, unknown>,
  snapshots: readonly SpawnedAgentSnapshot[],
  removedIds: ReadonlySet<string> = new Set(),
): void {
  const byId = new Map<string, Record<string, unknown>>()
  for (const value of persistedSubagentSnapshotValues(metadata)) {
    const id = typeof value.id === 'string' ? value.id : ''
    if (id && !removedIds.has(id)) byId.set(id, value)
  }
  for (const s of snapshots) byId.set(s.id, archivedSnapshotWire(s))
  metadata[SUBAGENT_SNAPSHOT_METADATA_KEY] = [...byId.values()]
}

export function persistedSubagentSnapshotValues(metadata: Readonly<Record<string, unknown>>): readonly Readonly<Record<string, unknown>>[] {
  const value = metadata[SUBAGENT_SNAPSHOT_METADATA_KEY]
  return Array.isArray(value) ? value.filter((item): item is Readonly<Record<string, unknown>> => item !== null && typeof item === 'object' && !Array.isArray(item)) : []
}

function archivedSnapshotWire(s: SpawnedAgentSnapshot): Record<string, unknown> {
  const r = s as SpawnedAgentSnapshot & { readonly attempt?: unknown; readonly generation?: unknown }
  const opt = <K extends string, V>(k: K, v: V | undefined) => (v === undefined ? {} : { [k]: v })
  return {
    id: s.id,
    ...(typeof r.attempt === 'number' || typeof r.attempt === 'string' ? { attempt: r.attempt } : {}),
    ...(typeof r.generation === 'number' || typeof r.generation === 'string' ? { generation: r.generation } : {}),
    name: s.name, title: s.title, ...(s.group ? { group: { ...s.group } } : {}),
    agent_id: s.agentId, creator_id: s.creatorAgentId ?? null, parent_id: s.parentAgentId ?? null, model: s.model ?? null,
    ...(s.modelCallBindings === undefined ? {} : { model_call_bindings: s.modelCallBindings.map(archivedBinding) }),
    ...opt('provider_route', s.providerRoute),
    ...(s.providerProfile ? { provider_profile: s.providerProfile } : {}),
    ...(s.reasoningEffort ? { reasoning_effort: s.reasoningEffort } : {}),
    rules: [...(s.rules ?? [])], toolsets: [...(s.toolsets ?? [])],
    ...opt('api_calls', s.apiCalls), ...opt('tool_count', s.toolCalls),
    ...opt('cache_read_tokens', s.cacheReadTokens), ...opt('cache_creation_tokens', s.cacheCreationTokens),
    ...opt('input_tokens', s.inputTokens), ...opt('output_tokens', s.outputTokens), ...opt('reasoning_tokens', s.reasoningTokens),
    files_read: s.filesRead?.slice(0, MAX_ARCHIVED_FILES) ?? [],
    files_written: s.filesWritten?.slice(0, MAX_ARCHIVED_FILES) ?? [],
    summary: boundedText(s.completionSummary, 500) ?? null, status: s.status,
    history_session_id: s.historySessionId ?? null, created_at: s.createdAt, updated_at: s.updatedAt,
    ...opt('workspace', s.workspace), prompt_profile: s.promptProfile, source_agent_id: s.sourceAgentId ?? null,
    last_input: boundedText(s.lastInput, MAX_ARCHIVED_TEXT_CHARS) ?? null,
    last_output: boundedText(s.lastOutput, MAX_ARCHIVED_TEXT_CHARS) ?? null,
    ...((s.lastOutput?.length ?? 0) > MAX_ARCHIVED_TEXT_CHARS ? { last_output_truncated: true } : {}),
    error: boundedText(s.error, 2_000) ?? null, queue_size: s.queueSize, closed: s.closed,
  }
}

const archivedBinding = (b: ModelCallBinding): Record<string, unknown> =>
  b.kind === 'goal' ? { kind: 'goal', session_id: b.sessionId, goal_id: b.goalId } : { kind: 'unrecoverable' }

const boundedText = (v: string | undefined, limit: number): string | undefined =>
  !v ? undefined : v.length <= limit ? v : `${v.slice(0, limit - 1)}…`
