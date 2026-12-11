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
import { AttachmentsPanel, LiveProgressPill, StreamingAssistant } from '../opentui/appLayout.js'
import { MessageLine } from '../opentui/messageLine.js'
import { resetShimmerClockForTests } from '../opentui/shimmerText.js'
import { getSyntaxStyle } from '../opentui/syntax.js'
import { DARK_THEME } from '../theme.js'
import { addAttachment, clearAttachments } from '../app/attachmentsStore.js'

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

  it('suppresses the duplicate Thinking… pill when StreamingAssistant already renders an active ThinkingBlock', async () => {
    resetShimmerClockForTests()
    patchUiState({ busy: true })
    patchTurnState({
      reasoningStreaming: true,
      streamSegments: [{ role: 'assistant', text: '', thinking: 'Checking the layout before answering.' }]
    })
    const session = await testRender(
      <>
        <StreamingAssistant cols={90} />
        <LiveProgressPill cols={90} tick={0} />
      </>,
      { height: 8, width: 90 }
    )
    await session.flush()
    try {
      const out = session.captureCharFrame()
      const matches = out.match(/Thinking…/g) ?? []
      expect(matches).toHaveLength(1)
      expect(out).toContain('Checking the layout before answering.')

      // If the user hides thinking rows, LiveProgressPill takes back ownership.
      act(() => {
        patchUiState({ sections: { thinking: 'hidden' } })
      })
      await session.flush()
      const hiddenOut = session.captureCharFrame()
      expect(hiddenOut.match(/Thinking…/g) ?? []).toHaveLength(1)
      expect(hiddenOut).not.toContain('Checking the layout before answering.')
    } finally {
      resetTurnState()
      resetUiState()
      session.renderer.destroy()
    }
  })

  it('renders clean AGY-style image summaries above the composer and under user messages', async () => {
    clearAttachments()
    addAttachment({
      data: 'iVBORw0KGgo=',
      mediaType: 'image/png',
      name: 'rex-clipboard-01EF5484-DF58-468F-BCE9-461E65C7E72C.png',
      path: '/tmp/rex-clipboard-01EF5484-DF58-468F-BCE9-461E65C7E72C.png',
      size: 249_856
    })
    const session = await testRender(
      <>
        <MessageLine
          cols={90}
          msg={{
            images: [{ mediaType: 'image/png', name: 'rex-clipboard-01EF5484-DF58-468F-BCE9-461E65C7E72C.png', size: 249_856 }],
            role: 'user',
            text: 'remove these 3 on top'
          }}
          t={DARK_THEME}
        />
        <AttachmentsPanel />
      </>,
      { height: 10, width: 90 }
    )
    await session.flush()
    try {
      const out = session.captureCharFrame()
      expect(out).toContain('remove these 3 on top')
      expect(out).toContain('▸ 1 image (244 KB)')
      expect(out).not.toContain('rex-clipboard-01EF5484')
      expect(out).not.toContain('📎')
    } finally {
      clearAttachments()
      session.renderer.destroy()
    }
  })

  it('uses AGY blue for markdown inline code and heading highlights in dark mode', () => {
    const style = getSyntaxStyle(DARK_THEME)
    const raw = style.getStyle('markup.raw')
    const h1 = style.getStyle('markup.heading.1')
    // #6ea8fe → r ≈ 110/255, g ≈ 168/255, b ≈ 254/255
    expect(raw?.fg?.b ?? 0).toBeGreaterThan((raw?.fg?.r ?? 1) + 0.4)
    expect(h1?.fg?.b ?? 0).toBeGreaterThan((h1?.fg?.r ?? 1) + 0.4)
  })
})
