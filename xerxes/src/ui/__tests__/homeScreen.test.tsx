// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
//
// The home screen against its design.
//
// Every assertion here is a sentence from the canvas's own DECISIONS list,
// turned into something that fails: chips carry their consequence, a chip
// with nothing true to say is not shown, and the composer never degrades.

import { testRender } from '@opentui/react/test-utils'
import { beforeEach, describe, expect, it } from 'vitest'

import { $uiState, $uiTheme } from '../app/uiStore.js'
import type { AppLayoutProps } from '../app/interfaces.js'
import { StartupWelcome } from '../opentui/appLayout.js'
import { DEFAULT_THEME } from '../theme.js'

const composer = {
  cols: 120,
  compIdx: 0,
  compReplace: false,
  completions: [],
  empty: true,
  handleTextPaste: async () => null,
  input: '',
  inputBuf: [],
  queueEditIdx: -1,
  queuedDisplay: [],
  submit: () => undefined,
  updateInput: () => undefined
} as unknown as AppLayoutProps['composer']

const render = async (cols = 120, rows = 40) => {
  const session = await testRender(
    <StartupWelcome cols={cols} composer={{ ...composer, cols }} rows={rows} />,
    { height: rows, width: cols }
  )
  await session.flush()

  return session
}

describe('home screen', () => {
  beforeEach(() => {
    $uiTheme.set(DEFAULT_THEME)
    $uiState.set({
      ...$uiState.get(),
      info: { cwd: '/repo', model: 'claude-opus-5', reasoning_effort: 'high', version: '0.8.70' } as never
    })
  })

  it('renders a clean text-only top-left header with identity metadata and zero emblem or quick-start clutter', async () => {
    const session = await render(120, 40)

    try {
      const frame = session.captureCharFrame()
      const lines = frame.split('\n')
      const emblemRows = lines.filter(line => /[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/.test(line)).length

      expect(emblemRows).toBe(0)
      expect(frame).toContain('Xerxes v0.8.70')
      expect(frame).toContain('claude-opus-5 · high')
      expect(frame).toContain('/repo')
      expect(frame).toContain('Many agents, one terminal.')
      expect(frame).not.toContain('START WITH')
      expect(frame).not.toContain('What are we working on?')
      expect(frame).not.toContain('map this repo')
      expect(frame).not.toContain('/features explore')
    } finally {
      session.renderer.destroy()
    }
  })

  it('prompts for model setup inline when no model is configured', async () => {
    $uiState.set({ ...$uiState.get(), info: { cwd: '/repo', model: '', version: '0.8.70' } as never })
    const session = await render(120, 40)

    try {
      const frame = session.captureCharFrame()
      expect(frame).toContain('Xerxes v0.8.70')
      expect(frame).toContain('choose model (/provider)')
    } finally {
      session.renderer.destroy()
    }
  })

  it('keeps the flush top-left text header clean across narrow and tiny viewports', async () => {
    const small = await render(40, 18)
    const tiny = await render(40, 12)

    try {
      const smallFrame = small.captureCharFrame()
      expect(smallFrame.split('\n').filter(line => /[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/.test(line)).length).toBe(0)
      expect(smallFrame).toContain('Xerxes v0.8.70')
      expect(smallFrame).toContain('Many agents, one terminal.')

      const tinyFrame = tiny.captureCharFrame()
      expect(tinyFrame.split('\n').filter(line => /[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/.test(line)).length).toBe(0)
      expect(tinyFrame).toContain('Xerxes v0.8.70')
      expect(tinyFrame).toContain('Many agents, one terminal.')
    } finally {
      small.renderer.destroy()
      tiny.renderer.destroy()
    }
  })
})
