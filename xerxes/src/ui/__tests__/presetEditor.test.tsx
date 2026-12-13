// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it } from 'vitest'
import { getOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import { PresetEditor } from '../opentui/presetEditor.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const preset = { id: 'my-agent', name: 'My agent', description: 'Research and coding', manageable: true }
const original = 'version: 1\nagent:\n  name: my-agent\n'
afterEach(() => resetOverlayState())

it('exposes composition management without replacing the transcript', () => {
  findSlashCommand('preset')!.run('manage', {} as never, 'preset')
  expect(getOverlayState().presetEditor).toBe(true); resetFlowOverlays(); expect(getOverlayState().presetEditor).toBe(true)
})

it.each([[140, 40], [60, 24]])('retains rejected drafts and saves the exact original guard at %ix%i', async (width, height) => {
  let reject = true
  await withGateway(<PresetEditor t={DARK_THEME} sessionId={`preset-${width}`} onClose={() => {}} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'version: 1'); await pressKey(screen, 'e'); await waitForFrame(screen, 'Edit composition')
    await pressKeys(screen, [{ type: '# retained draft\n' }, 'CTRL+s']); await waitForFrame(screen, 'Composition changed')
    expect(rpc).toHaveBeenCalledWith('agentPreset.write', { agent_preset: preset.id, content: expect.stringContaining('retained draft'), expected_content: original })
    await pressEscape(screen); await waitForFrame(screen, 'Discard changes?')
    await pressKey(screen, 'n'); await waitForFrame(screen, 'retained draft')
    reject = false; await pressKey(screen, 's', { ctrl: true }); await waitForFrame(screen, 'Agent compositions')
    await pressKey(screen, 'o'); await waitForFrame(screen, '/home/agents/my-agent')
  }, {
    width, height,
    rpc: async m => m === 'agentPreset.list' ? { ok: true, presets: [preset] }
      : m === 'agentPreset.read' ? { ok: true, content: original, guarded_write: true }
      : m === 'agentPreset.openDocument' ? { ok: true, opened: false, path: '/home/agents/my-agent' }
      : reject ? { ok: false, error: 'Composition changed on disk' } : { ok: true, preset },
  })
})

it.each([false, true])('keeps shipped or unguarded compositions read-only (guard %s)', guarded =>
  withGateway(<PresetEditor t={DARK_THEME} sessionId="readonly" onClose={() => {}} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'version: 1'); await pressKey(screen, 'e')
    expectFrame(screen, [], ['Edit composition']); expect(rpc.mock.calls.some(([m]) => m === 'agentPreset.write')).toBe(false)
  }, { width: 100, height: 30, rpc: async m => m === 'agentPreset.list' ? { ok: true, presets: [{ ...preset, manageable: !guarded }] } : { ok: true, content: original, guarded_write: guarded } }))
