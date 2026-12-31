// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { addAttachment, clearAttachments } from '../app/attachmentsStore.js'
import { beginTurnPulse, endTurnPulse, patchTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { adaptDaemonEvent } from '../gatewayAdapter.js'
import { BRAILLE_SPINNER_FRAMES } from '../lib/liveness.js'
import { AttachmentsPanel, LiveProgressPill, StreamingAssistant } from '../opentui/appLayout.js'
import { MessageLine } from '../opentui/messageLine.js'
import { resetShimmerClockForTests } from '../opentui/shimmerText.js'
import { getSyntaxStyle } from '../opentui/syntax.js'
import { DARK_THEME } from '../theme.js'
import { makeGatewayEventHarness } from './support/opentuiHarness.js'
import { advanceTimers, expectFrame, frameText, settle, withScreen } from './support/overlayRenderHarness.js'

const hasSpinner = (frame: string) => BRAILLE_SPINNER_FRAMES.some(f => frame.includes(f))
const withPill = (tick: number | undefined, fn: Parameters<typeof withScreen>[1]) =>
  withScreen(<LiveProgressPill {...(tick === undefined ? {} : { tick })} />, fn, { height: 6, width: 90 })

describe('LiveProgressPill', () => {
  afterEach(() => { resetTurnState(); resetUiState(); clearAttachments() })

  it('renders a quiet braille spinner and Working… during active tool execution', () => {
    resetShimmerClockForTests()
    patchTurnState({ streamPendingTools: ['Read File("a.ts") ✓', 'Spawn Agents("2 agents: scout, tester") ✓'], toolTokens: 4200, tools: [{ id: 't1', name: 'Bash' }] })
    return withPill(0, async ({ screen }) => {
      const out = frameText(screen)
      expect(hasSpinner(out)).toBe(true); expectFrame(out, ['Working…'], ['◌', 'Reading prompt', 'esc to interrupt', '3 tools'])
    })
  })

  it('uses the same unified Braille spinner (never ◌) for Thinking…, stalled Waiting…, Compacting context…, and Retrying connection…', () => {
    resetShimmerClockForTests()
    patchUiState({ busy: true }); endTurnPulse(); beginTurnPulse(Date.now() - 10_000); patchTurnState({ providerWaiting: true })
    return withPill(3, async ({ screen }) => {
      const thinkingOut = frameText(screen)
      expectFrame(thinkingOut, ['Thinking…'], ['Reading prompt', '◌']); expect(hasSpinner(thinkingOut)).toBe(true)

      act(() => { patchTurnState({ providerWaiting: false }); endTurnPulse(); beginTurnPulse(Date.now() - 10_000) }); await settle(screen)
      const waitingOut = frameText(screen)
      expectFrame(waitingOut, ['Waiting…'], ['◌']); expect(hasSpinner(waitingOut)).toBe(true)

      act(() => patchTurnState({ compacting: true })); await settle(screen); expectFrame(screen, ['Compacting context…'])
      act(() => patchTurnState({ compacting: false, networkRetrying: true })); await settle(screen); expectFrame(screen, ['Retrying connection…'])
      act(() => patchTurnState({ networkRetrying: false, reasoningStreaming: true })); await settle(screen); expectFrame(screen, ['Thinking…'])
      act(() => { patchTurnState({ reasoningStreaming: false }); endTurnPulse(); beginTurnPulse(Date.now()) }); await settle(screen)
      expectFrame(screen, ['Generating…'])
    })
  })

  it('disappears on completion', () => {
    resetShimmerClockForTests(); patchTurnState({ tools: [{ id: 't1', name: 'Bash' }] })
    return withPill(0, async ({ screen }) => {
      expect(hasSpinner(frameText(screen))).toBe(true)
      act(() => resetTurnState()); await settle(screen)
      expect(hasSpinner(frameText(screen))).toBe(false)
    })
  })

  it('updates the live retry countdown on the existing tick even with motion disabled', async () => {
    resetShimmerClockForTests()
    const { handler } = makeGatewayEventHarness()
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] })
    vi.stubEnv('XERXES_REDUCE_MOTION', '1')
    try {
      for (const e of adaptDaemonEvent('turn_begin', {})) handler(e)
      for (const e of adaptDaemonEvent('status_update', { kind: 'network_retry', cause: 'empty_reply', text: 'private upstream error', attempt: 3, delay: 4_000 })) handler(e)
      await withPill(undefined, async ({ screen }) => {
        expectFrame(screen, ['Empty reply · retry 3 in 4s'], ['private upstream error'])
        await advanceTimers(screen, 2_100)
        expectFrame(screen, ['Empty reply · retry 3 in 2s'])
        await advanceTimers(screen, 2_100)
        expectFrame(screen, ['Empty reply · retry 3'], ['in 2s', 'in 0s'])
      })
    } finally { vi.useRealTimers(); vi.unstubAllEnvs() }
  })

  it('stays hidden while idle', () => {
    resetShimmerClockForTests(); resetTurnState()
    return withPill(0, async ({ screen }) => { expect(hasSpinner(frameText(screen))).toBe(false) })
  })

  it('suppresses the duplicate Thinking… pill when StreamingAssistant already renders an active ThinkingBlock', () => {
    resetShimmerClockForTests()
    patchUiState({ busy: true })
    patchTurnState({ reasoningStreaming: true, streamSegments: [{ role: 'assistant', text: '', thinking: 'Checking the layout before answering.' }] })
    return withScreen(<><StreamingAssistant cols={90} /><LiveProgressPill cols={90} tick={0} /></>, async ({ screen }) => {
      const out = frameText(screen)
      expect(out.match(/Thinking…/g) ?? []).toHaveLength(1); expectFrame(out, ['Checking the layout before answering.'])
      act(() => patchUiState({ sections: { thinking: 'hidden' } })); await settle(screen)
      const hiddenOut = frameText(screen)
      expect(hiddenOut.match(/Thinking…/g) ?? []).toHaveLength(1); expectFrame(hiddenOut, [], ['Checking the layout before answering.'])
    }, { height: 8, width: 90 })
  })

  it('renders clean AGY-style image summaries above the composer and under user messages', () => {
    clearAttachments()
    const name = 'rex-clipboard-01EF5484-DF58-468F-BCE9-461E65C7E72C.png'
    addAttachment({ data: 'iVBORw0KGgo=', mediaType: 'image/png', name, path: `/tmp/${name}`, size: 249_856 })
    return withScreen(
      <><MessageLine cols={90} msg={{ images: [{ mediaType: 'image/png', name, size: 249_856 }], role: 'user', text: 'remove these 3 on top' }} t={DARK_THEME} /><AttachmentsPanel /></>,
      async ({ screen }) => { expectFrame(screen, ['remove these 3 on top', '▸ 1 image (244 KB)'], ['rex-clipboard-01EF5484', '📎']) },
      { height: 10, width: 90 },
    )
  })

  it('uses AGY blue for markdown inline code and heading highlights in dark mode', () => {
    const style = getSyntaxStyle(DARK_THEME), raw = style.getStyle('markup.raw'), h1 = style.getStyle('markup.heading.1')
    expect(raw?.fg?.b ?? 0).toBeGreaterThan((raw?.fg?.r ?? 1) + 0.4); expect(h1?.fg?.b ?? 0).toBeGreaterThan((h1?.fg?.r ?? 1) + 0.4)
  })
})
