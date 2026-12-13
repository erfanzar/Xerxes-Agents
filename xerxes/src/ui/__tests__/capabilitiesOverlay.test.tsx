// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { scheduleDescription } from '../lib/scheduleTemplates.js'
import { CapabilitiesOverlay, toolGroup } from '../opentui/capabilitiesOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKeys, typeText, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

afterEach(() => resetOverlayState())

it.each([[140, 42], [40, 18]])('searches and previews capabilities at %ix%i without activating a skill', async (width, height) => {
  patchOverlayState({ capabilities: true })
  const rpc = vi.fn(async (m: string) => m === 'capabilities.list'
    ? { ok: true, skills: [{ name: 'review', description: 'Review code', uses: 3 }, { name: 'testing', description: 'Test code', uses: 0 }], tools: [] }
    : { ok: true, instructions: 'Review instructions here' })
  await withGateway(<CapabilitiesOverlay t={DARK_THEME} />, async ({ screen }) => {
    await waitForFrame(screen, 'review')
    expect(rpc).toHaveBeenCalledWith('capabilities.inspect', { name: 'review' }); expectFrame(screen, ['Esc close'])
    if (width > 100) await waitForFrame(screen, 'Review instructions here')
    await typeText(screen, 'testing'); await waitForCond(() => expect(rpc).toHaveBeenCalledWith('capabilities.inspect', { name: 'testing' }))
    await pressEscape(screen); await waitForCond(() => expect(getOverlayState().capabilities).toBe(false))
    expect(rpc.mock.calls.every(([m]) => m.startsWith('capabilities.'))).toBe(true)
  }, { width, height, rpc })
})

it('shows retry on inventory failure and opens controls with the keyboard', () =>
  withGateway(<CapabilitiesOverlay t={DARK_THEME} />, async ({ screen }) => {
    await waitForFrame(screen, 'Ctrl+R retry'); await pressKeys(screen, ['TAB:2', { type: 'Models' }, 'RETURN'])
    expect(getOverlayState().modelPicker).toBe(true); expect(getOverlayState().capabilities).toBe(false)
  }, { width: 120, height: 35, rpc: async () => ({ ok: false, error: 'Daemon unavailable' }) }))

it('renders full-screen Capabilities without placeholder cursor stomp, with aligned rows, styled markdown headings, and Keyboard footer', () =>
  withGateway(<CapabilitiesOverlay t={DARK_THEME} />, async ({ screen }) => {
    const frame = await waitForFrame(screen, f => f.includes('1password') && f.includes('When to Use'))
    expectFrame(frame, ['1password', 'When to Use', 'Type to search names, descriptions, or groups...', 'Keyboard:', '1Password CLI', 'Service account'], ['█', '## When to Use', '### Service account'])
    const lines = frame.split('\n')
    expect((lines.find(l => l.includes('airtable')) ?? '').indexOf('airtable')).toBe((lines.find(l => l.includes('Manage Airtable')) ?? '').indexOf('Manage Airtable'))
  }, {
    width: 160, height: 42,
    rpc: async m => m === 'capabilities.list'
      ? { ok: true, skills: [{ name: '1password', description: 'Set up the 1Password CLI', tags: ['security', 'secrets'], uses: 0 }, { name: 'airtable', description: 'Manage Airtable records cleanly without awkward middle truncation', uses: 0 }], tools: [] }
      : { ok: true, instructions: '# 1Password CLI\n\n## When to Use\n\n- Install `op` CLI\n\n### Service account\n\nSet `OP_SERVICE_ACCOUNT_TOKEN`.' },
  }))

it('describes common schedules while preserving complex cron expressions', () => {
  expect(scheduleDescription('0 9 * * 1-5', 'Europe/Istanbul')).toBe('Weekdays at 09:00 (Europe/Istanbul)')
  expect(scheduleDescription('0 16 * * 5', 'UTC')).toBe('Every Friday at 16:00 (UTC)')
  expect(scheduleDescription('0 9 1 * *', 'UTC')).toBe('Custom cron: 0 9 1 * * (UTC)')
  expect(scheduleDescription('', '', 0)).toBe('Enter a positive interval'); expect(toolGroup('ExecCommand')).toBe('Terminal & processes')
})
