// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { beforeEach, describe, expect, it } from 'vitest'
import { $uiState, $uiTheme } from '../app/uiStore.js'
import { StartupWelcome } from '../opentui/appLayout.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, frameText, makeLayoutFixtures, withScreen } from './support/overlayRenderHarness.js'

const renderHome = (cols = 120, rows = 40) =>
  withScreen(<StartupWelcome cols={cols} composer={makeLayoutFixtures(cols).props.composer} rows={rows} />, async ({ screen }) => frameText(screen), { height: rows, width: cols })
const emblemRows = (frame: string) => frame.split('\n').filter(line => /[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/.test(line)).length

describe('home screen', () => {
  beforeEach(() => {
    $uiTheme.set(DEFAULT_THEME)
    $uiState.set({ ...$uiState.get(), info: { cwd: '/repo', model: 'claude-opus-5', reasoning_effort: 'high', version: '0.8.70' } as never })
  })
  it('renders a clean text-only top-left header with identity metadata and zero emblem or quick-start clutter', async () => {
    const frame = await renderHome(120, 40)
    expect(emblemRows(frame)).toBe(0)
    expectFrame(frame, ['Xerxes v0.8.70', 'claude-opus-5 · high', '/repo', 'Many agents, one terminal.'], ['START WITH', 'What are we working on?', 'map this repo', '/features explore'])
  })
  it('prompts for model setup inline when no model is configured', async () => {
    $uiState.set({ ...$uiState.get(), info: { cwd: '/repo', model: '', version: '0.8.70' } as never })
    expectFrame(await renderHome(120, 40), ['Xerxes v0.8.70', 'choose model (/provider)'])
  })
  it('keeps the flush top-left text header clean across narrow and tiny viewports', async () => {
    for (const rows of [18, 12]) {
      const frame = await renderHome(40, rows)
      expect(emblemRows(frame)).toBe(0); expectFrame(frame, ['Xerxes v0.8.70', 'Many agents, one terminal.'])
    }
  })
})
