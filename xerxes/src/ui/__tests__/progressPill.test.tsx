// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Mockup 02: one quiet pill floats at the transcript end while a turn runs.
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { describe, expect, it } from 'vitest'

import { beginTurnPulse, endTurnPulse, patchTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { BRAILLE_SPINNER_FRAMES } from '../lib/liveness.js'
import { LiveProgressPill } from '../opentui/appLayout.js'
import { resetShimmerClockForTests } from '../opentui/shimmerText.js'

const renderPill = async (tick?: number) => {
  const session = await testRender(<LiveProgressPill {...(tick === undefined ? {} : { tick })} />, { height: 6, width: 90 })
  await session.flush()
  return session
}

describe('LiveProgressPill', () => {
  it('renders a quiet braille spinner and Working… during active tool execution', async () => {
    resetShimmerClockForTests()
    patchTurnState({
      streamPendingTools: ['Read File("a.ts") ✓', 'Spawn Agents("2 agents: scout, tester") ✓'],
      toolTokens: 4200,
      tools: [{ id: 't1', name: 'Bash' }]
    })
    const session = await renderPill(0)
    try {
      const out = session.captureCharFrame()
      expect(BRAILLE_SPINNER_FRAMES.some(frame => out.includes(frame))).toBe(true)
      expect(out).not.toContain('◌')
      expect(out).toContain('Working…')
      expect(out).not.toContain('Reading prompt')
      expect(out).not.toContain('esc to interrupt')
      expect(out).not.toContain('3 tools')
    } finally {
      resetTurnState()
      session.renderer.destroy()
    }
  })

  it('uses the same unified Braille spinner (never ◌) for Thinking…, stalled Waiting…, Compacting context…, and Retrying connection…', async () => {
    resetShimmerClockForTests()
    patchUiState({ busy: true })
    endTurnPulse()
    beginTurnPulse(Date.now() - 10_000)
    patchTurnState({ providerWaiting: true })
    const session = await renderPill(3)
    try {
      const thinkingOut = session.captureCharFrame()
      expect(thinkingOut).toContain('Thinking…')
      expect(thinkingOut).not.toContain('Reading prompt')
      expect(BRAILLE_SPINNER_FRAMES.some(frame => thinkingOut.includes(frame))).toBe(true)
      expect(thinkingOut).not.toContain('◌')

      act(() => {
        patchTurnState({ providerWaiting: false })
        endTurnPulse()
        beginTurnPulse(Date.now() - 10_000)
      })
      await session.flush()
      const waitingOut = session.captureCharFrame()
      expect(waitingOut).toContain('Waiting…')
      expect(BRAILLE_SPINNER_FRAMES.some(frame => waitingOut.includes(frame))).toBe(true)
      expect(waitingOut).not.toContain('◌')

      act(() => {
        patchTurnState({ compacting: true })
      })
      await session.flush()
      expect(session.captureCharFrame()).toContain('Compacting context…')

      act(() => {
        patchTurnState({ compacting: false, networkRetrying: true })
      })
      await session.flush()
      expect(session.captureCharFrame()).toContain('Retrying connection…')

      act(() => {
        patchTurnState({ networkRetrying: false, reasoningStreaming: true })
      })
      await session.flush()
      expect(session.captureCharFrame()).toContain('Thinking…')

      act(() => {
        patchTurnState({ reasoningStreaming: false })
        endTurnPulse()
        beginTurnPulse(Date.now())
      })
      await session.flush()
      expect(session.captureCharFrame()).toContain('Generating…')
    } finally {
      resetTurnState()
      resetUiState()
      session.renderer.destroy()
    }
  })

  it('disappears on completion', async () => {
    resetShimmerClockForTests()
    patchTurnState({ tools: [{ id: 't1', name: 'Bash' }] })
    const session = await renderPill(0)
    try {
      expect(BRAILLE_SPINNER_FRAMES.some(frame => session.captureCharFrame().includes(frame))).toBe(true)

      act(() => resetTurnState())
      await session.flush()
      expect(BRAILLE_SPINNER_FRAMES.some(frame => session.captureCharFrame().includes(frame))).toBe(false)
    } finally {
      resetTurnState()
      session.renderer.destroy()
    }
  })

  it('stays hidden while idle', async () => {
    resetShimmerClockForTests()
    resetTurnState()
    const session = await renderPill(0)
    try {
      expect(BRAILLE_SPINNER_FRAMES.some(frame => session.captureCharFrame().includes(frame))).toBe(false)
    } finally {
      session.renderer.destroy()
    }
  })
})
