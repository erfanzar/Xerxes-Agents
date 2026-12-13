// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure Superagent entity wire parsers & collection reducers (`types: []` safe). */

import { arr, compactObj, isPlainObject, isoOr, num, str, trimStr } from './wireSchema.js'
import type {
  SuperagentDotEntry, SuperagentInboxEntry, SuperagentJobEntry,
  SuperagentMemoryEntry, SuperagentScheduleEntry, SuperagentWatchEntry,
} from './wireTypes.js'

const EPOCH_ZERO = new Date(0).toISOString()
const isoMaybe = (v: unknown): string | undefined => isoOr(v, '') || undefined

export function parseDotEntry(raw: unknown): SuperagentDotEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id)
  if (!id) return undefined
  return {
    id, name: trimStr(raw.name) ?? id, goal: str(raw.goal) ?? '', status: trimStr(raw.status) ?? 'active',
    wakeCount: num(raw.wake_count ?? raw.wakeCount) ?? 0, memoryCount: num(raw.memory_count ?? raw.memoryCount) ?? 0,
    workspaceIds: arr(raw.workspace_ids ?? raw.workspaceIds).filter((w): w is string => typeof w === 'string' && w.length > 0),
    ...compactObj({
      nextWakeAt: isoMaybe(raw.next_wake_at ?? raw.nextWakeAt), lastWakeAt: isoMaybe(raw.last_wake_at ?? raw.lastWakeAt),
      lastOutcome: trimStr(raw.last_outcome ?? raw.lastOutcome), lastError: trimStr(raw.last_error ?? raw.lastError), model: trimStr(raw.model),
    }),
  }
}

export function parseInboxEntry(raw: unknown): SuperagentInboxEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id)
  if (!id) return undefined
  return {
    id, kind: trimStr(raw.kind) ?? 'briefing', title: trimStr(raw.title) ?? 'Update', body: str(raw.body) ?? '',
    createdAt: isoOr(raw.created_at ?? raw.createdAt, EPOCH_ZERO), archived: raw.archived === true,
    ...compactObj({ dotId: trimStr(raw.dot_id ?? raw.dotId), dotName: trimStr(raw.dot_name ?? raw.dotName), readAt: isoMaybe(raw.read_at ?? raw.readAt) }),
  }
}

export function parseWatchEntry(raw: unknown): SuperagentWatchEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id)
  if (!id) return undefined
  return {
    id, kind: trimStr(raw.kind) ?? 'web', name: trimStr(raw.name) ?? id, target: str(raw.target) ?? '',
    status: trimStr(raw.status) ?? 'active', intervalSeconds: num(raw.interval_seconds ?? raw.intervalSeconds) ?? 900,
    ...compactObj({
      lastCheckedAt: isoMaybe(raw.last_checked_at ?? raw.lastCheckedAt), lastTriggeredAt: isoMaybe(raw.last_triggered_at ?? raw.lastTriggeredAt),
      lastError: trimStr(raw.last_error ?? raw.lastError), preview: trimStr(raw.preview),
    }),
  }
}

export function parseMemoryEntry(raw: unknown): SuperagentMemoryEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id), content = str(raw.content)
  if (!id || !content) return undefined
  return {
    id, kind: trimStr(raw.kind) ?? 'note', content, createdAt: isoOr(raw.created_at ?? raw.createdAt, EPOCH_ZERO),
    ...compactObj({ scope: trimStr(raw.scope), updatedAt: isoMaybe(raw.updated_at ?? raw.updatedAt) }),
  }
}

export function parseScheduleEntry(raw: unknown): SuperagentScheduleEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id)
  if (!id) return undefined
  return {
    id, name: trimStr(raw.name) ?? id, prompt: str(raw.prompt) ?? '', enabled: raw.enabled !== false,
    ...compactObj({
      cron: trimStr(raw.cron ?? raw.cron_expression), intervalSeconds: num(raw.interval_seconds ?? raw.intervalSeconds),
      nextRunAt: isoMaybe(raw.next_run_at ?? raw.nextRunAt), lastRunAt: isoMaybe(raw.last_run_at ?? raw.lastRunAt),
    }),
  }
}

export function parseJobEntry(raw: unknown): SuperagentJobEntry | undefined {
  if (!isPlainObject(raw)) return undefined
  const id = trimStr(raw.id)
  if (!id) return undefined
  return {
    id, title: trimStr(raw.title) ?? trimStr(raw.goal) ?? id, status: trimStr(raw.status) ?? 'open',
    ...compactObj({
      runtime: trimStr(raw.runtime), workspaceId: trimStr(raw.workspace_id ?? raw.workspaceId),
      summary: trimStr(raw.summary), error: trimStr(raw.error),
      updatedAt: isoMaybe(raw.updated_at ?? raw.updatedAt), createdAt: isoMaybe(raw.created_at ?? raw.createdAt),
    }),
  }
}

export function upsertById<T extends { readonly id: string }>(list: readonly T[], item: T, limit = 200): readonly T[] {
  const idx = list.findIndex(r => r.id === item.id)
  if (idx >= 0) { const next = list.slice(); next[idx] = item; return next }
  const appended = [...list, item]
  return appended.length > limit ? appended.slice(appended.length - limit) : appended
}
