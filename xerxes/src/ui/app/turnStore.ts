// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom, computed } from 'nanostores'
import { useSyncExternalStore } from 'react'

import type { RetryProgress } from '../../client/retryProgress.js'
import type { ActiveTool, ActivityItem, Msg, SubagentProgress, TodoItem } from '../types.js'

import { $uiState } from './uiStore.js'

const buildTurnState = (): TurnState => ({
  activity: [], compacting: false, networkRetrying: false, retryProgress: null, outcome: '',
  providerPromptTokens: 0, providerStarted: false, providerWaiting: false,
  reasoning: '', reasoningActive: false, reasoningStreaming: false, reasoningTokens: 0,
  streamPendingTools: [], streamSegments: [], streaming: '', subagents: [],
  todoCollapsed: false, todos: [], toolLineToId: {}, toolRecords: {}, toolTokens: 0, tools: [], turnTrail: []
})

export const $turnState = atom<TurnState>(buildTurnState())
export const getTurnState = () => $turnState.get()
const subscribeTurn = (cb: () => void) => $turnState.listen(() => cb())
export const useTurnSelector = <T>(selector: (state: TurnState) => T): T =>
  useSyncExternalStore(subscribeTurn, () => selector($turnState.get()), () => selector($turnState.get()))

/** How long a turn outcome receipt (`approved (...)` / `denied`) stays visible before auto-clearing. */
export const OUTCOME_TTL_MS = 3_000

let outcomeTimer: ReturnType<typeof setTimeout> | null = null
let outcomeGeneration = 0

const cancelOutcomeTimer = () => {
  if (outcomeTimer !== null) { clearTimeout(outcomeTimer); outcomeTimer = null }
  outcomeGeneration += 1
}

const syncOutcomeTimer = (previous: TurnState, updated: TurnState, next: Partial<TurnState> | ((state: TurnState) => TurnState)) => {
  if (!updated.outcome) {
    if (previous.outcome || outcomeTimer !== null) cancelOutcomeTimer()
    return
  }
  const explicitRefresh = typeof next !== 'function' && 'outcome' in next && Boolean(next.outcome)
  if (updated.outcome === previous.outcome && !explicitRefresh) return
  cancelOutcomeTimer()
  const generation = outcomeGeneration
  outcomeTimer = setTimeout(() => {
    outcomeTimer = null
    if (generation === outcomeGeneration && getTurnState().outcome) patchTurnState({ outcome: '' })
  }, OUTCOME_TTL_MS)
  outcomeTimer.unref?.()
}

const shallowChanged = (prev: TurnState, patch: Partial<TurnState>): boolean => {
  for (const key of Object.keys(patch) as (keyof TurnState)[]) {
    if (!Object.is(prev[key], patch[key])) return true
  }
  return false
}

export const patchTurnState = (next: Partial<TurnState> | ((state: TurnState) => TurnState)) => {
  const previous = $turnState.get()
  if (typeof next === 'function') {
    const updated = next(previous)
    if (updated === previous || !shallowChanged(previous, updated)) return
    stampTurnDelta(previous, updated)
    $turnState.set(updated)
    syncOutcomeTimer(previous, updated, next)
    return
  }
  if (!shallowChanged(previous, next)) {
    syncOutcomeTimer(previous, previous, next)
    return
  }
  const updated = { ...previous, ...next }
  stampTurnDelta(previous, updated)
  $turnState.set(updated)
  syncOutcomeTimer(previous, updated, next)
}

export const toggleTodoCollapsed = () => patchTurnState(state => ({ ...state, todoCollapsed: !state.todoCollapsed }))

export const resetTurnState = () => {
  cancelOutcomeTimer()
  endTurnPulse()
  $turnState.set(buildTurnState())
}

export interface TurnPulse { epoch: number; lastDeltaAt: number; startedAt: number }

const $turnPulse = atom<TurnPulse>({ epoch: 0, lastDeltaAt: 0, startedAt: 0 })
export const getTurnPulse = () => $turnPulse.get()
export const $turnLive = computed([$uiState, $turnState], (ui, turn) => !ui.disconnected && (ui.busy || turn.tools.length > 0))

export const beginTurnPulse = (now = Date.now()): TurnPulse => {
  const current = $turnPulse.get()
  if (current.startedAt > 0) return current
  const started = { epoch: current.epoch + 1, lastDeltaAt: 0, startedAt: now }
  $turnPulse.set(started)
  return started
}

export const endTurnPulse = () => {
  const current = $turnPulse.get()
  if (current.startedAt === 0 && current.lastDeltaAt === 0) return
  $turnPulse.set({ ...current, lastDeltaAt: 0, startedAt: 0 })
}

$turnLive.listen(live => (live ? beginTurnPulse() : endTurnPulse()))

const stampTurnDelta = (previous: TurnState, updated: TurnState) => {
  if (updated.streaming.length > previous.streaming.length || updated.reasoning.length > previous.reasoning.length) {
    $turnPulse.set({ ...$turnPulse.get(), lastDeltaAt: Date.now() })
  }
}

export interface TurnState {
  activity: ActivityItem[]; compacting: boolean; networkRetrying: boolean; retryProgress: RetryProgress | null; outcome: string
  providerPromptTokens: number; providerStarted: boolean; providerWaiting: boolean
  reasoning: string; reasoningActive: boolean; reasoningStreaming: boolean; reasoningTokens: number
  streamPendingTools: string[]; streamSegments: Msg[]; streaming: string; subagents: SubagentProgress[]
  todoCollapsed: boolean; todos: TodoItem[]; toolLineToId: Record<string, string>
  toolRecords: Record<string, ToolCallRecord>; toolTokens: number; tools: ActiveTool[]; turnTrail: string[]
}

export interface ToolCallRecord {
  args?: string; durationS?: number; error?: string; name: string; reasoning?: string; result?: string
}
