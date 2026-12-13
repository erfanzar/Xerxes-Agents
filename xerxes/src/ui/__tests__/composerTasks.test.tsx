// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, expect, test } from 'vitest'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { $uiState } from '../app/uiStore.js'
import { BRAILLE_SPINNER_FRAMES } from '../lib/liveness.js'
import { ComposerTaskSummary } from '../opentui/appLayout.js'
import { expectFrame, frameText, settle, withScreen } from './support/overlayRenderHarness.js'

const reset = () => { resetTurnState(); $uiState.set({ ...$uiState.get(), busy: false, info: null }) }
afterEach(reset)

test.each([42, 100, 160])('task context is absent when empty and stays above input at %i columns', width => {
  reset()
  return withScreen(<box flexDirection="column" height="100%"><box flexGrow={1}><text>Transcript</text></box><ComposerTaskSummary /><text>Prompt input</text></box>, async ({ screen }) => {
    expectFrame(screen, [], ['Tasks', 'Goal'])
    act(() => $uiState.set({ ...$uiState.get(), info: { goal: 'Review the project', goal_phase: 'active' } as never })); await settle(screen)
    let frame = expectFrame(screen, ['Goal'], ['0/0'])
    expect(frame.indexOf('Review the project')).toBeLessThan(frame.indexOf('Prompt input'))
    act(() => patchTurnState({ todos: [{ id: 'one', content: 'Read instructions', status: 'completed' }, { id: 'two', content: 'Inspect dependencies', status: 'in_progress' }, { id: 'three', content: 'Run verification', status: 'pending' }] })); await settle(screen)
    frame = expectFrame(screen, ['Tasks 1/3', '✓ Read instructions', 'Inspect dependencies', '○ Run verification', '○ Inspect dependencies'])
    expect(BRAILLE_SPINNER_FRAMES.some(g => frame.includes(g))).toBe(false)
    act(() => $uiState.set({ ...$uiState.get(), busy: true })); await settle(screen)
    expect(BRAILLE_SPINNER_FRAMES.some(g => frameText(screen).includes(g))).toBe(true)
    act(() => { patchTurnState({ todos: [] }); $uiState.set({ ...$uiState.get(), busy: false, info: null }) }); await settle(screen)
    expectFrame(screen, ['Prompt input'], ['Tasks', 'Goal'])
  }, { width, height: 22 })
})
