// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { describe, expect, it, vi } from 'vitest'
import { ReasoningPicker } from '../opentui/reasoningPicker.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, frameText, makeDeferred, pressKey, sendParsedKey, settle, withGateway } from './support/overlayRenderHarness.js'

describe('OpenTUI reasoning picker', () => {
  it('retries an unavailable provider without claiming it has no controls', async () => {
    const rpc = vi.fn().mockRejectedValueOnce(new Error('provider offline')).mockResolvedValue({ levels: [{ effort: 'high' }] })
    await withGateway(<ReasoningPicker t={DEFAULT_THEME} onSelect={vi.fn()} />, async ({ screen }) => {
      expectFrame(screen, ['R retry'], ['nothing to select'])
      await pressKey(screen, 'r'); expect(rpc).toHaveBeenCalledTimes(2); expectFrame(screen, ['high'])
    }, { width: 60, height: 20, rpc })
  })

  it('keeps long local capability recovery instructions keyboard-accessible at 40 columns', async () => {
    const onCancel = vi.fn(), onSelect = vi.fn()
    await withGateway(<ReasoningPicker onCancel={onCancel} onSelect={onSelect} t={DEFAULT_THEME} />, async ({ screen }) => {
      expectFrame(screen, ['PgUp/PgDn scroll details'])
      for (let i = 0; i < 8; i++) { sendParsedKey(screen, 'pagedown', '\u001b[6~'); await settle(screen) }
      expect(frameText(screen).replace(/\s+/g, ' ')).toContain('authorize its local provider.')
      sendParsedKey(screen, 'escape', '\u001b'); expect(onCancel).toHaveBeenCalledTimes(1); expect(onSelect).not.toHaveBeenCalled()
    }, { height: 18, width: 40, rpc: async () => ({ levels: [], note: 'Local reasoning capabilities are unavailable. ' + 'Details about this local provider. '.repeat(18) + 'Reopen this SSH task and authorize its local provider.', shape: 'unknown' }) })
  })

  it('retains the highlighted level below wrapped capability details in a narrow terminal', async () => {
    const onSelect = vi.fn()
    await withGateway(<ReasoningPicker onSelect={onSelect} t={DEFAULT_THEME} />, async ({ screen }) => {
      for (let i = 0; i < 10; i++) sendParsedKey(screen, 'down', '\u001b[B')
      await settle(screen); expectFrame(screen, ['> 11. level-10'])
      sendParsedKey(screen, 'return', '\r'); expect(onSelect).toHaveBeenCalledWith('level-10')
    }, { height: 18, width: 40, rpc: async () => ({ current: 'level-0', levels: Array.from({ length: 12 }, (_, i) => ({ effort: 'level-' + i })), note: 'Capability snapshot from the local bundled model catalog. Changes apply only to this task; local profile defaults stay local.' }) })
  })

  it('keeps the highlighted effort visible after moving beyond the first page', async () => {
    const levels = Array.from({ length: 12 }, (_, i) => ({ description: `description ${i}`, effort: `effort-${i}` }))
    const pending = makeDeferred<unknown>()
    await withGateway(<ReasoningPicker onSelect={() => undefined} t={DEFAULT_THEME} />, async ({ screen }) => {
      pending.resolve({ current: 'effort-0', default: 'effort-0', levels }); await settle(screen)
      for (let i = 0; i < 10; i++) sendParsedKey(screen, 'down', '\u001b[B')
      await settle(screen); expectFrame(screen, ['effort-10', '> 11. effort-10'])
    }, { height: 24, width: 90, rpc: () => pending.promise })
  })
})
