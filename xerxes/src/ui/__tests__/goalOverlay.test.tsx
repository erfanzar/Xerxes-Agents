// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { afterEach, expect, it, vi } from 'vitest'
import { GatewayProvider } from '../app/gatewayContext.js'
import type { GatewayServices } from '../app/interfaces.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { GoalOverlay } from '../opentui/goalOverlay.js'
import { DARK_THEME } from '../theme.js'

afterEach(() => resetUiState())

it('reveals the selected criterion before opening acceptance on a short screen', async () => {
  patchUiState({ sid: 'short-screen' })
  const rpc = vi.fn(async (method: string) => method === 'schedule.list'
    ? { ok: true, owner_session_id: 'short-screen', jobs: [] }
    : { ok: true, session_id: 'short-screen', goal: {
      id: 'goal', revision: 1, phase: 'active', roundsStarted: 0, maxGoalRounds: 4,
      objective: 'A long objective. '.repeat(120),
      criteria: [{ id: 'first', description: 'First criterion' }, { id: 'second', description: 'Second criterion' }],
    } })
  const screen = await testRender(<GatewayProvider value={{ rpc } as unknown as GatewayServices}><GoalOverlay t={DARK_THEME} /></GatewayProvider>, { width: 40, height: 24 })
  try {
    await vi.waitFor(async () => { await screen.flush(); expect(screen.captureCharFrame()).toContain('Tab select') })
    expect(screen.captureCharFrame()).not.toContain('Second criterion')
    act(() => screen.mockInput.pressKey('TAB')); await screen.flush()
    expect(screen.captureCharFrame()).toContain('> ◇ Second criterion')
    act(() => screen.mockInput.pressKey('a')); await screen.flush()
    expect(screen.captureCharFrame()).toContain('ACCEPT CRITERION')
    expect(screen.captureCharFrame()).toContain('Second criterion')
    expect(rpc.mock.calls.some(([method]) => method === 'goal.decision')).toBe(false)
  } finally { act(() => screen.renderer.destroy()) }
})
