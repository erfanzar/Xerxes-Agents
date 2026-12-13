// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { type CopyOutcome, copyableMessages } from '../lib/copyText.js'
import { CopyPicker } from '../opentui/copyPicker.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, type RenderScreen, withScreen } from './support/overlayRenderHarness.js'

const items = copyableMessages([
  { role: 'user', text: 'first user message about copying' }, { role: 'assistant', text: 'first assistant reply' },
  { role: 'user', text: 'second user message' }, { role: 'assistant', text: 'latest assistant reply' },
])
const nativeCopy = () => vi.fn(async (text: string): Promise<CopyOutcome> => ({ backend: 'native', characters: text.length }))
const withPicker = (
  fn: (ctx: { screen: RenderScreen; copyFn: ReturnType<typeof vi.fn>; onCancel: ReturnType<typeof vi.fn>; onCopied: ReturnType<typeof vi.fn> }) => Promise<void>,
  copyFn: ReturnType<typeof vi.fn> = nativeCopy(),
) => {
  const onCopied = vi.fn(), onCancel = vi.fn()
  patchOverlayState({ copyPicker: { items } })
  return withScreen(
    <box flexDirection="column" height="100%" width="100%"><text>transcript stays underneath</text><CopyPicker copyFn={copyFn as never} onCancel={onCancel} onCopied={onCopied} t={DEFAULT_THEME} /></box>,
    ({ screen }) => fn({ screen, copyFn, onCancel, onCopied }),
    { height: 18, width: 96 },
  )
}

describe('OpenTUI copy picker', () => {
  afterEach(() => resetOverlayState())

  it('lists recent messages of all roles, newest last, selected by default', () =>
    withPicker(async ({ screen }) => { expectFrame(screen, ['Copy message', 'you #1', 'xerxes #1', 'you #2', 'xerxes #2', 'latest assistant reply', 'Enter copy']) }))

  it('Enter copies the selected (newest) message and closes with a confirmation', () =>
    withPicker(async ({ screen, copyFn, onCopied }) => {
      await pressKey(screen, 'RETURN')
      expect(copyFn).toHaveBeenCalledWith('latest assistant reply')
      expect(onCopied).toHaveBeenCalledWith(`copied ${'latest assistant reply'.length} characters`)
      expect(getOverlayState().copyPicker).toBeNull()
    }))

  it('arrow keys move the selection to older messages before copying', () =>
    withPicker(async ({ screen, copyFn, onCopied }) => {
      await pressKeys(screen, [{ arrow: 'up', repeat: 3 }, 'RETURN'])
      expect(copyFn).toHaveBeenCalledWith('first user message about copying')
      expect(onCopied).toHaveBeenCalledWith(`copied ${'first user message about copying'.length} characters`)
      expect(getOverlayState().copyPicker).toBeNull()
    }))

  it('Esc cancels without copying and restores the prior screen', () =>
    withPicker(async ({ screen, copyFn, onCancel }) => {
      expectFrame(screen, ['Copy message']); await pressEscape(screen)
      expect(copyFn).not.toHaveBeenCalled(); expect(onCancel).toHaveBeenCalled(); expect(getOverlayState().copyPicker).toBeNull()
      expectFrame(screen, ['transcript stays underneath'], ['Copy message'])
    }, vi.fn()))

  it('a failed copy still closes the picker and reports the failure', () =>
    withPicker(async ({ screen, onCopied }) => {
      await pressKey(screen, 'RETURN')
      expect(onCopied).toHaveBeenCalledWith(expect.stringContaining('copy failed')); expect(getOverlayState().copyPicker).toBeNull()
    }, vi.fn(async (): Promise<CopyOutcome> => ({ backend: null, characters: 5 }))))

  it('renders nothing when the overlay is closed', () =>
    withScreen(<CopyPicker t={DEFAULT_THEME} />, async ({ screen }) => { expectFrame(screen, [], ['Copy message']) }, { height: 12, width: 60 }))
})
