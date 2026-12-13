// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom } from 'nanostores'

import { mergeSubagentProgress, subagentProgressId, type SubagentProgressPatch } from '../domain/subagentProgress.js'
import type { SubagentEventPayload } from '../gatewayTypes.js'
import type { SubagentProgress } from '../types.js'

export interface SpawnSnapshot {
  finishedAt: number; id: string; label: string; sessionId: null | string; startedAt: number; subagents: SubagentProgress[]
}
export interface SpawnDiffPair { baseline: SpawnSnapshot; candidate: SpawnSnapshot }

const HISTORY_LIMIT = 10
export const $spawnHistory = atom<SpawnSnapshot[]>([])
export const $spawnDiff = atom<null | SpawnDiffPair>(null)
export const getSpawnHistory = () => $spawnHistory.get()
export const getSpawnDiff = () => $spawnDiff.get()
export const clearSpawnHistory = () => $spawnHistory.set([])
export const clearDiffPair = () => $spawnDiff.set(null)
export const setDiffPair = (pair: SpawnDiffPair) => $spawnDiff.set(pair)

export const spawnHistoryForSession = (history: readonly SpawnSnapshot[], sessionId: null | string): SpawnSnapshot[] => {
  const normalized = sessionId?.trim()
  return normalized ? history.filter(s => s.sessionId === normalized) : []
}

export const reconcileSpawnHistorySubagent = (payload: SubagentEventPayload, patch: SubagentProgressPatch) => {
  const id = subagentProgressId(payload)
  let updated = false
  const snapshots = $spawnHistory.get().map(snapshot => {
    if (updated) return snapshot
    const index = snapshot.subagents.findIndex(agent => agent.id === id)
    const current = snapshot.subagents[index]
    if (index < 0 || !current) return snapshot
    const subagents = [...snapshot.subagents]
    subagents[index] = mergeSubagentProgress(current, payload, patch)
    updated = true
    return { ...snapshot, subagents }
  })
  if (updated) $spawnHistory.set(snapshots)
}

const summarizeLabel = (subagents: readonly SubagentProgress[]): string =>
  subagents.filter(s => s.parentId == null || subagents.every(o => o.id !== s.parentId)).slice(0, 2).map(s => s.goal || 'subagent').join(' · ') ||
  `${subagents.length} agent${subagents.length === 1 ? '' : 's'}`

const makeSnapshot = (id: string, subagents: readonly SubagentProgress[], sessionId: null | string, startedAt?: null | number): SpawnSnapshot => {
  const now = Date.now(), started = startedAt ?? Math.min(...subagents.map(s => s.startedAt ?? now))
  return { finishedAt: now, id, label: summarizeLabel(subagents), sessionId, startedAt: Number.isFinite(started) ? started : now, subagents: subagents.map(i => ({ ...i })) }
}

export const pushSnapshot = (subagents: readonly SubagentProgress[], meta: { sessionId?: null | string; startedAt?: null | number }) => {
  if (!subagents.length) return
  const snap = makeSnapshot(`snap-${Date.now().toString(36)}`, subagents, meta.sessionId ?? null, meta.startedAt)
  $spawnHistory.set([snap, ...$spawnHistory.get()].slice(0, HISTORY_LIMIT))
}

export const restoreSessionSnapshot = (subagents: readonly SubagentProgress[], meta: { sessionId: string; startedAt?: null | number }) => {
  const sessionId = meta.sessionId.trim()
  if (!sessionId || !subagents.length) return
  const restoredId = `restored-${sessionId}`
  const snap = makeSnapshot(restoredId, subagents, sessionId, meta.startedAt)
  $spawnHistory.set([snap, ...$spawnHistory.get().filter(existing => existing.id !== restoredId)].slice(0, HISTORY_LIMIT))
}
