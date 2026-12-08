// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { turnController } from '../app/turnController.js'
import { getTurnState, OUTCOME_TTL_MS, patchTurnState, resetTurnState } from '../app/turnStore.js'
import { resetUiState } from '../app/uiStore.js'

describe('TurnState outcome auto-expiry and transient pruning', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    resetUiState()
    turnController.fullReset()
  })

  afterEach(() => {
    turnController.fullReset()
    resetUiState()
    vi.useRealTimers()
  })

  it('auto-clears outcome after OUTCOME_TTL_MS', () => {
    patchTurnState({ outcome: 'approved (session)' })
    expect(getTurnState().outcome).toBe('approved (session)')

    vi.advanceTimersByTime(OUTCOME_TTL_MS - 1)
    expect(getTurnState().outcome).toBe('approved (session)')

    vi.advanceTimersByTime(1)
    expect(getTurnState().outcome).toBe('')
  })

  it('refreshes the TTL on repeated identical outcome patches and does not refresh on unrelated patches', () => {
    patchTurnState({ outcome: 'approved (session)' })
    vi.advanceTimersByTime(OUTCOME_TTL_MS - 500)
    expect(getTurnState().outcome).toBe('approved (session)')

    // Re-patching the same non-empty outcome resets the full TTL window.
    patchTurnState({ outcome: 'approved (session)' })
    vi.advanceTimersByTime(1_000)
    expect(getTurnState().outcome).toBe('approved (session)')

    // Unrelated patches do not extend the TTL.
    patchTurnState({ toolTokens: 42 })
    vi.advanceTimersByTime(OUTCOME_TTL_MS - 1_000)
    expect(getTurnState().outcome).toBe('')
  })

  it('cancels the pending timer when outcome is cleared explicitly or via resetTurnState', () => {
    patchTurnState({ outcome: 'denied' })
    expect(vi.getTimerCount()).toBe(1)

    patchTurnState({ outcome: '' })
    expect(getTurnState().outcome).toBe('')
    expect(vi.getTimerCount()).toBe(0)

    patchTurnState({ outcome: 'approved (once)' })
    expect(vi.getTimerCount()).toBe(1)

    resetTurnState()
    expect(getTurnState().outcome).toBe('')
    expect(vi.getTimerCount()).toBe(0)
  })

  it('immediately clears outcome via pruneTransient on recordMessageDelta and recordToolStart', () => {
    turnController.startMessage()
    patchTurnState({ outcome: 'approved (session)' })
    expect(getTurnState().outcome).toBe('approved (session)')
    expect(vi.getTimerCount()).toBe(1)

    turnController.recordMessageDelta({ text: 'Working on it.' })
    expect(getTurnState().outcome).toBe('')

    // Setting a fresh outcome near the original TTL window proves the old timer was cancelled.
    vi.advanceTimersByTime(OUTCOME_TTL_MS - 500)
    patchTurnState({ outcome: 'approved (session)' })
    vi.advanceTimersByTime(600)
    expect(getTurnState().outcome).toBe('approved (session)')

    turnController.recordToolStart('tool-1', 'read_file', 'a.ts')
    expect(getTurnState().outcome).toBe('')

    // Direct pruneTransient also cancels the outcome TTL timer cleanly.
    patchTurnState({ outcome: 'denied' })
    const timersBeforePrune = vi.getTimerCount()
    turnController.pruneTransient()
    expect(getTurnState().outcome).toBe('')
    expect(vi.getTimerCount()).toBe(timersBeforePrune - 1)
  })

  it('preserves TurnState referential equality in pruneTransient when nothing changes', () => {
    const before = getTurnState()
    turnController.pruneTransient()
    expect(getTurnState()).toBe(before)
  })
})
