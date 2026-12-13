// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { resetOverlayState } from '../app/overlayStore.js'
import { resetUiState } from '../app/uiStore.js'
import { HOTKEYS } from '../content/hotkeys.js'
import { Composer } from '../opentui/appLayout.js'
import { makeDeferred, makeLayoutFixtures, pressKey, pressKeys, type RenderScreen, settle, typeText, withScreen } from './support/overlayRenderHarness.js'

const renderComposer = (over: Record<string, unknown>, fn: (screen: RenderScreen) => Promise<void>) =>
  withScreen(<Composer composer={{ ...makeLayoutFixtures(100).props.composer, handleTextPaste: vi.fn(), submit: vi.fn(), updateInput: vi.fn(), ...over } as never} />, ({ screen }) => fn(screen), { height: 12, width: 80 })

describe('Ctrl+V smart paste', () => {
  afterEach(() => { resetOverlayState(); resetUiState() })

  it('routes Ctrl+V to handleTextPaste with hotkey: true and applies the draft', async () => {
    const handleTextPaste = vi.fn(async () => ({ cursor: 5, value: 'pasted' })), updateInput = vi.fn()
    await renderComposer({ handleTextPaste, updateInput }, async screen => {
      await pressKey(screen, 'v', { ctrl: true })
      expect(handleTextPaste).toHaveBeenCalledTimes(1)
      const arg = handleTextPaste.mock.calls[0]![0] as Record<string, unknown>
      expect(arg.hotkey).toBe(true); expect(arg.bracketed).toBe(false)
      expect(typeof arg.cursor).toBe('number'); expect(typeof arg.value).toBe('string')
      expect(updateInput).toHaveBeenCalledWith('pasted')
    })
  })

  it('does not route a null paste result to the composer draft', async () => {
    const handleTextPaste = vi.fn(async () => null), updateInput = vi.fn()
    await renderComposer({ handleTextPaste, updateInput }, async screen => {
      await pressKey(screen, 'v', { ctrl: true })
      expect(handleTextPaste).toHaveBeenCalledTimes(1)
      expect(updateInput).not.toHaveBeenCalled()
    })
  })

  it('does not overwrite keystrokes typed while the clipboard read is pending', async () => {
    const pending = makeDeferred<{ cursor: number; value: string }>()
    const updateInput = vi.fn()
    await renderComposer({ handleTextPaste: vi.fn(() => pending.promise), updateInput }, async screen => {
      await pressKey(screen, 'v', { ctrl: true }); await typeText(screen, 'later')
      pending.resolve({ cursor: 6, value: 'pasted' }); await settle(screen)
      expect(updateInput).toHaveBeenLastCalledWith('pastedlater')
    })
  })

  it('ignores plain v and meta+v so typing and terminal chords stay intact', async () => {
    const handleTextPaste = vi.fn()
    await renderComposer({ handleTextPaste }, async screen => {
      await pressKeys(screen, ['v', 'META+v'])
      expect(handleTextPaste).not.toHaveBeenCalled()
    })
  })

  it('submits the composer value when OpenTUI reports Enter', async () => {
    const submit = vi.fn()
    await renderComposer({ submit, updateInput: vi.fn() }, async screen => {
      await typeText(screen, 'steer this turn')
      act(() => screen.mockInput.pressEnter()); await settle(screen)
      expect(submit).toHaveBeenCalledWith('steer this turn')
    })
  })

  it('documents the chord in the hotkey help', () => {
    const entry = HOTKEYS.find(([chord]) => chord.startsWith('Ctrl+V'))
    expect(entry).toBeDefined(); expect(entry![1]).toContain('image')
  })
})
