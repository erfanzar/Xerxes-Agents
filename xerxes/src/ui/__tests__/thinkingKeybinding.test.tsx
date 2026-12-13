// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { InputHandlerContext } from '../app/interfaces.js'
import { resetOverlayState } from '../app/overlayStore.js'
import { getThinkingVisibility, resetThinkingVisibility } from '../app/thinkingVisibilityStore.js'
import { useInputHandlers } from '../app/useInputHandlers.js'
import { resetUiState } from '../app/uiStore.js'
import { HOTKEYS } from '../content/hotkeys.js'
import { pressKey, withScreen } from './support/overlayRenderHarness.js'

const fnBag = (extra: Record<string, unknown> = {}) => new Proxy(extra, { get: (t, k) => (k in t ? t[k as string] : vi.fn()) })
const Harness = ({ ctx }: { ctx: InputHandlerContext }) => { useInputHandlers(ctx); return <text>ready</text> }
const makeCtx = () => ({
  actions: fnBag({ getHistoryItems: () => [], guardBusySessionSwitch: () => false }),
  composer: { actions: fnBag({ openEditor: vi.fn(async () => {}) }), refs: { historyDraftRef: { current: '' }, historyRef: { current: [] }, queueEditRef: { current: null }, queueRef: { current: [] }, submitRef: { current: vi.fn() } }, state: { compIdx: 0, compReplace: 0, completions: [], historyIdx: null, input: '', inputBuf: [], pasteSnips: [], queueEditIdx: null, queuedDisplay: [] } },
  gateway: { gw: {}, rpc: vi.fn() },
  terminal: { hasSelection: false, scrollRef: { current: null }, scrollWithSelection: vi.fn(), selection: fnBag({ copySelection: vi.fn(async () => ''), copySelectionNoClear: vi.fn(async () => ''), version: vi.fn(() => 0) }), stdout: undefined },
  voice: fnBag({ enabled: false, recordKey: { ch: 'b', mod: 'ctrl', raw: 'ctrl+b' }, recording: false }),
  wheelStep: 1,
}) as unknown as InputHandlerContext

describe('Ctrl+T thinking toggle keybinding', () => {
  afterEach(() => { resetOverlayState(); resetThinkingVisibility(); resetUiState() })

  it('Ctrl+T flips the global thinking expansion, repeatedly', () =>
    withScreen(<Harness ctx={makeCtx()} />, async ({ screen }) => {
      expect(getThinkingVisibility().allExpanded).toBe(false)
      for (const expected of [true, false, true]) { await pressKey(screen, 't', { ctrl: true }); expect(getThinkingVisibility().allExpanded).toBe(expected) }
    }, { height: 12, width: 60 }))

  it('documents the chord in the hotkey help', () => {
    const entry = HOTKEYS.find(([chord]) => chord === 'Ctrl+T')
    expect(entry).toBeDefined(); expect(entry![1]).toContain('thinking')
  })
})
