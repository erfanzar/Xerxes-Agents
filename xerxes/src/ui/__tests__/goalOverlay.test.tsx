// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it } from 'vitest'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { GoalOverlay } from '../opentui/goalOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressKey, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

afterEach(() => resetUiState())

it('reveals the selected criterion before opening acceptance on a short screen', () => {
  patchUiState({ sid: 'short-screen' })
  return withGateway(<GoalOverlay t={DARK_THEME} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'Tab select'); expectFrame(screen, [], ['Second criterion'])
    await pressKey(screen, 'TAB'); expectFrame(screen, ['> ◇ Second criterion'])
    await pressKey(screen, 'a'); expectFrame(screen, ['ACCEPT CRITERION', 'Second criterion'])
    expect(rpc.mock.calls.some(([m]) => m === 'goal.decision')).toBe(false)
  }, {
    width: 40, height: 24,
    rpc: async m => m === 'schedule.list' ? { ok: true, owner_session_id: 'short-screen', jobs: [] }
      : { ok: true, session_id: 'short-screen', goal: { id: 'goal', revision: 1, phase: 'active', roundsStarted: 0, maxGoalRounds: 4, objective: 'A long objective. '.repeat(120), criteria: [{ id: 'first', description: 'First criterion' }, { id: 'second', description: 'Second criterion' }] } },
  })
})
