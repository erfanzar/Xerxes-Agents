// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, expect, it } from 'vitest'
import { $uiState, $uiTheme, patchUiState, resetUiState } from '../app/uiStore.js'

afterEach(resetUiState)

it('does not publish no-op state patches or rebuild the mode theme for status-only updates', () => {
  let stateUpdates = 0, themeUpdates = 0
  const offState = $uiState.listen(() => stateUpdates++), offTheme = $uiTheme.listen(() => themeUpdates++)
  const s0 = stateUpdates, t0 = themeUpdates
  try {
    patchUiState({ status: 'ready' }); expect([stateUpdates, themeUpdates]).toEqual([s0, t0])
    patchUiState({ status: 'running…' }); expect([stateUpdates, themeUpdates]).toEqual([s0 + 1, t0])
    patchUiState(s => ({ ...s, info: { model: 'kimi-for-coding', mode: 'plan', skills: {}, tools: {} } }))
    expect(themeUpdates).toBe(t0 + 1)
  } finally { offTheme(); offState() }
})
