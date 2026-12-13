// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setInputSelection } from '../app/inputSelectionStore.js'
import type { InputHandlerContext } from '../app/interfaces.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { turnController } from '../app/turnController.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { CTRL_C_EXIT_WINDOW_MS, ctrlCConfirmsExit, useInputHandlers } from '../app/useInputHandlers.js'
import { copyableMessages, copyLatestAssistantMessage } from '../lib/copyText.js'
import type { Msg } from '../types.js'
import { pressEscape, pressKey, settle, withScreen } from './support/overlayRenderHarness.js'

vi.mock('../lib/copyText.js', async importOriginal => ({ ...(await importOriginal<typeof import('../lib/copyText.js')>()), copyLatestAssistantMessage: vi.fn(async () => 'copied 9 characters') }))
const mockedCopyLatest = vi.mocked(copyLatestAssistantMessage)
const Harness = ({ ctx }: { ctx: InputHandlerContext }) => { useInputHandlers(ctx); return <text>ready</text> }
const history: Msg[] = [{ role: 'user', text: 'question' }, { role: 'assistant', text: 'use /copy' }]
const stubFns = (keys: string[], fn: ReturnType<typeof vi.fn>) => Object.fromEntries(keys.map(k => [k, fn]))

function makeCtx(overrides: Partial<InputHandlerContext['actions']> = {}, rows?: number) {
  const sys = vi.fn(), noop = vi.fn()
  const ctx = {
    actions: { ...stubFns(['answerClarify', 'appendMessage', 'die', 'dispatchQueuedSubmission', 'dispatchSubmission', 'newSession'], noop), getHistoryItems: () => history, guardBusySessionSwitch: () => false, sys, ...overrides },
    composer: {
      actions: { ...stubFns(['clearIn', 'dequeue', 'dismissCompletions', 'enqueue', 'handleTextPaste', 'pushHistory', 'removeQueue', 'replaceQueue', 'setCompIdx', 'setHistoryIdx', 'setInput', 'setInputBuf', 'setPasteSnips', 'setQueueEdit', 'syncQueue'], noop), openEditor: vi.fn(async () => {}) },
      refs: { historyDraftRef: { current: '' }, historyRef: { current: [] }, queueEditRef: { current: null }, queueRef: { current: [] }, submitRef: { current: noop } },
      state: { compIdx: 0, compReplace: 0, completions: [], historyIdx: null, input: '', inputBuf: [], pasteSnips: [], queueEditIdx: null, queuedDisplay: [] },
    },
    gateway: { gw: {}, rpc: vi.fn() },
    terminal: {
      hasSelection: false, scrollRef: { current: null }, scrollWithSelection: noop,
      selection: { ...stubFns(['captureScrolledRows', 'clearSelection', 'getState', 'shiftAnchor', 'shiftSelection'], noop), copySelection: vi.fn(async () => ''), copySelectionNoClear: vi.fn(async () => ''), version: vi.fn(() => 0) },
      stdout: rows === undefined ? undefined : { rows },
    },
    voice: { enabled: false, recordKey: { ch: 'b', mod: 'ctrl', raw: 'ctrl+b' }, recording: false, ...stubFns(['setProcessing', 'setRecording', 'setVoiceEnabled', 'setVoiceTts'], noop) },
    wheelStep: 1,
  } as unknown as InputHandlerContext
  return { ctx, sys }
}
const withHarness = (ctx: InputHandlerContext, fn: Parameters<typeof withScreen>[1]) => withScreen(<Harness ctx={ctx} />, fn, { height: 12, width: 60 })

it.each([19, 20])('routes arrows, Tab and Escape according to completion visibility at %i rows', async rows => {
  resetOverlayState(); resetUiState()
  const { ctx } = makeCtx({}, rows), rpc = vi.fn(async () => null)
  ctx.composer.state.completions = [{ display: '/help', text: '/help' }]; ctx.composer.state.input = '/h'
  ctx.composer.actions.dismissCompletions = vi.fn(); ctx.composer.actions.setInput = vi.fn(); ctx.composer.actions.setCompIdx = vi.fn()
  ctx.composer.refs.historyRef.current = ['previous prompt']; ctx.gateway.rpc = rpc
  setInputSelection({ start: 2, end: 2, value: '/h', clear: vi.fn(), collapseToEnd: vi.fn() })
  patchUiState({ busy: true, sid: 'test-session' })
  const interrupt = vi.spyOn(turnController, 'interruptTurn').mockImplementation(() => {})
  try {
    await withHarness(ctx, async ({ screen }) => {
      act(() => screen.mockInput.pressArrow('up')); act(() => screen.mockInput.pressArrow('down'))
      act(() => screen.mockInput.pressTab()); await settle(screen); await pressEscape(screen, true)
      if (rows === 19) {
        expect(rpc).toHaveBeenCalledWith('config.set', expect.objectContaining({ key: 'mode' }))
        expect(interrupt).toHaveBeenCalledOnce()
        expect(ctx.composer.actions.setInput).toHaveBeenCalledExactlyOnceWith('previous prompt')
        expect(ctx.composer.actions.setCompIdx).not.toHaveBeenCalled()
        expect(ctx.composer.actions.dismissCompletions).not.toHaveBeenCalled()
      } else {
        expect(ctx.composer.actions.setInput).toHaveBeenCalledWith('/help')
        expect(ctx.composer.actions.setCompIdx).toHaveBeenCalledTimes(2)
        expect(ctx.composer.actions.dismissCompletions).toHaveBeenCalledOnce()
        expect(interrupt).not.toHaveBeenCalled(); expect(rpc).not.toHaveBeenCalled()
      }
    })
  } finally { interrupt.mockRestore(); setInputSelection(null); resetUiState(); resetOverlayState() }
})

describe('Ctrl+O copy keybinding', () => {
  afterEach(() => { resetOverlayState(); resetUiState(); mockedCopyLatest.mockClear() })

  it('Ctrl+O copies the last assistant message and confirms in the transcript', async () => {
    const { ctx, sys } = makeCtx()
    await withHarness(ctx, async ({ screen }) => {
      await pressKey(screen, 'o', { ctrl: true })
      expect(mockedCopyLatest).toHaveBeenCalledWith(history); expect(sys).toHaveBeenCalledWith('copied 9 characters')
    })
  })

  it('Ctrl+O reports when there is no assistant message yet', async () => {
    mockedCopyLatest.mockResolvedValueOnce('nothing to copy — no assistant message yet')
    const { ctx, sys } = makeCtx({ getHistoryItems: () => [{ role: 'user', text: 'hi' }] })
    await withHarness(ctx, async ({ screen }) => {
      await pressKey(screen, 'o', { ctrl: true })
      expect(sys).toHaveBeenCalledWith('nothing to copy — no assistant message yet')
    })
  })

  it('Esc closes an open copy picker overlay and keeps the transcript intact', async () => {
    const { ctx, sys } = makeCtx()
    await withHarness(ctx, async ({ screen }) => {
      act(() => patchOverlayState({ copyPicker: { items: copyableMessages(history) } })); await settle(screen)
      expect(getOverlayState().copyPicker).not.toBeNull()
      await pressEscape(screen, true)
      expect(getOverlayState().copyPicker).toBeNull(); expect(sys).not.toHaveBeenCalled()
    })
  })

  it('Ctrl+C closes an open copy picker overlay', async () => {
    const { ctx } = makeCtx()
    await withHarness(ctx, async ({ screen }) => {
      act(() => patchOverlayState({ copyPicker: { items: copyableMessages(history) } })); await settle(screen)
      act(() => screen.mockInput.pressCtrlC()); await settle(screen)
      expect(getOverlayState().copyPicker).toBeNull()
    })
  })

  it('a single idle Ctrl+C arms exit instead of killing the session', async () => {
    const die = vi.fn(), { ctx, sys } = makeCtx({ die })
    await withHarness(ctx, async ({ screen }) => {
      act(() => screen.mockInput.pressCtrlC()); await settle(screen)
      expect(die).not.toHaveBeenCalled(); expect(sys).toHaveBeenCalledWith('Press Ctrl+C again to exit')
    })
  })

  it('a second idle Ctrl+C inside the window confirms exit', () => {
    expect(ctrlCConfirmsExit(10_000, 10_000)).toBe(true)
    expect(ctrlCConfirmsExit(10_000, 10_000 + CTRL_C_EXIT_WINDOW_MS - 1)).toBe(true)
  })

  it('an idle Ctrl+C after the window lapses arms again instead of exiting', () => {
    expect(ctrlCConfirmsExit(10_000, 10_000 + CTRL_C_EXIT_WINDOW_MS)).toBe(false)
    expect(ctrlCConfirmsExit(10_000, 10_000 + CTRL_C_EXIT_WINDOW_MS + 100)).toBe(false)
  })

  it('an unarmed idle Ctrl+C never exits', () => { expect(ctrlCConfirmsExit(null, 10_000)).toBe(false) })
})
