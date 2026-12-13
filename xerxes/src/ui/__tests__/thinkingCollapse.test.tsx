// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { getThinkingVisibility, resetThinkingVisibility, thinkingRowExpanded, toggleAllThinking, toggleThinkingRow } from '../app/thinkingVisibilityStore.js'
import { resetUiState } from '../app/uiStore.js'
import { estimatedMsgHeight } from '../lib/virtualHeights.js'
import { MessageLine } from '../opentui/messageLine.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'
import type { Msg } from '../types.js'
import { expectFrame, settle, waitForFrame, withScreen } from './support/overlayRenderHarness.js'

const theme = themeForMode(DEFAULT_THEME, 'code')
const thinkingMsg: Msg = { kind: 'trail', role: 'system', text: '', thinking: 'SECRET_TRACE line one\nSECRET_TRACE line two', thinkingTokens: 420 }

describe('thinking collapse store', () => {
  afterEach(resetThinkingVisibility)

  it('is collapsed by default and flips per row, repeatedly', () => {
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:1')).toBe(false)
    toggleThinkingRow('row:1')
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:1')).toBe(true)
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:2')).toBe(false)
    toggleThinkingRow('row:1')
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:1')).toBe(false)
    toggleThinkingRow('row:1')
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:1')).toBe(true)
  })

  it('flips globally while keeping explicit per-row overrides', () => {
    toggleAllThinking()
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:1')).toBe(true)
    toggleThinkingRow('row:1')
    toggleAllThinking()
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:1')).toBe(false)
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:2')).toBe(false)
    toggleAllThinking()
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:1')).toBe(false)
    expect(thinkingRowExpanded(getThinkingVisibility(), 'row:2')).toBe(true)
  })
})

describe('collapsed thinking rendering', () => {
  afterEach(() => { resetUiState(); resetThinkingVisibility() })

  it('renders a settled thinking block as a one-line collapsed indicator by default', async () => {
    await withScreen(<box flexDirection="column"><MessageLine msg={thinkingMsg} msgKey="settled:1" t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, ['○ Thought', '~420 tok', '(SECRET_TRACE line one)'], ['SECRET_TRACE line two'])
    }, { height: 12, width: 80 })
  })

  it('toggles a settled thinking block expand → collapse → expand', async () => {
    await withScreen(<box flexDirection="column"><MessageLine msg={thinkingMsg} msgKey="settled:2" t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, [], ['SECRET_TRACE line two'])
      act(() => toggleThinkingRow('settled:2')); await settle(screen)
      expectFrame(screen, ['○ Thought', '  SECRET_TRACE line one', '  SECRET_TRACE line two'], ['⎿'])
      act(() => toggleThinkingRow('settled:2')); await settle(screen)
      expectFrame(screen, [], ['SECRET_TRACE line two'])
      act(() => toggleThinkingRow('settled:2')); await settle(screen)
      expectFrame(screen, ['  SECRET_TRACE line two'])
    }, { height: 12, width: 80 })
  })

  it('collapses thinking on a settled assistant message (live flush and resume replay share this path)', async () => {
    const replayed: Msg = { role: 'assistant', text: 'The visible answer.', thinking: 'REPLAYED_TRACE line one\nREPLAYED_TRACE line two' }
    await withScreen(<box flexDirection="column"><MessageLine msg={replayed} msgKey="replay:1" t={theme} /></box>, async ({ screen }) => {
      const collapsed = await waitForFrame(screen, 'The visible answer.', 4000)
      expectFrame(collapsed, ['○ Thought'], ['REPLAYED_TRACE line two'])
      act(() => toggleThinkingRow('replay:1'))
      const expanded = await waitForFrame(screen, 'REPLAYED_TRACE line two', 4000)
      expectFrame(expanded, ['The visible answer.'])
    }, { height: 12, width: 80 })
  })

  it('collapses the live-streaming reasoning segment and expands it via Ctrl+T global state', async () => {
    const liveSegment: Msg = { kind: 'trail', role: 'system', text: '', thinking: 'LIVE_TRACE line one\nLIVE_TRACE line two' }
    await withScreen(<box flexDirection="column"><MessageLine msg={liveSegment} msgKey="live-segment:0" t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, ['○ Thought'], ['LIVE_TRACE line two'])
      act(() => toggleAllThinking()); await settle(screen)
      expectFrame(screen, ['LIVE_TRACE line two'])
      act(() => toggleAllThinking()); await settle(screen)
      expectFrame(screen, [], ['LIVE_TRACE line two'])
    }, { height: 12, width: 80 })
  })

  it('keeps two thinking blocks independent', async () => {
    const other: Msg = { kind: 'trail', role: 'system', text: '', thinking: 'OTHER_TRACE line one\nOTHER_TRACE line two' }
    await withScreen(
      <box flexDirection="column"><MessageLine msg={thinkingMsg} msgKey="pair:a" t={theme} /><MessageLine msg={other} msgKey="pair:b" t={theme} /></box>,
      async ({ screen }) => {
        act(() => toggleThinkingRow('pair:a')); await settle(screen)
        expectFrame(screen, ['  SECRET_TRACE line two'], ['OTHER_TRACE line two'])
      },
      { height: 12, width: 80 },
    )
  })
})

describe('thinking height estimate parity', () => {
  it('reserves one row for a collapsed thinking block and the full trace when expanded', () => {
    const collapsed = estimatedMsgHeight(thinkingMsg, 80, { compact: false, details: true, thinkingExpanded: false })
    const expanded = estimatedMsgHeight(thinkingMsg, 80, { compact: false, details: true, thinkingExpanded: true })
    expect(collapsed).toBe(2)
    expect(expanded).toBeGreaterThan(collapsed)
  })
})
