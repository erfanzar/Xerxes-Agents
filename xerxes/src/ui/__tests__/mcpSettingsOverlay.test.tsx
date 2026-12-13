// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { McpSettingsOverlay } from '../opentui/mcpSettingsOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const settings = { ok: true, revision: 'a'.repeat(64), servers: [{ name: 'fixture', enabled: true, transport: 'stdio', timeout_ms: null, configured_fields: ['command', 'env'] }] }
const withMcp = (rpc: RpcFn, fn: (screen: RenderScreen, spy: ReturnType<typeof vi.fn>) => Promise<void>, width = 120, height = 36) =>
  withGateway(<McpSettingsOverlay t={DARK_THEME} />, ({ screen, rpc: spy }) => fn(screen, spy), { width, height, rpc })
afterEach(() => resetOverlayState())

it.each([[220, 65], [40, 18]])('preserves failed drafts and closes cleanly at %ix%i', (width, height) =>
  withMcp(async m => m === 'mcp.settings.get' ? settings : { ok: false, error: 'Settings changed' }, async (screen, rpc) => {
    await waitForFrame(screen, 'fixture'); await pressKeys(screen, ['RETURN', 'CTRL+s'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('mcp.settings.save', { name: 'fixture', revision: settings.revision, changes: { enabled: false } }))
    await waitForFrame(screen, f => f.includes('false') && !f.includes('Saving/loading'))
    patchOverlayState({ mcpSettings: true }); await pressEscape(screen); await waitForFrame(screen, 'Discard changes?')
    expect(getOverlayState().mcpSettings).toBe(true)
    for (const k of ['CTRL+y', 'META+y']) { await pressKeys(screen, [k]); expect(getOverlayState().mcpSettings).toBe(true) }
    await pressKey(screen, 'y'); await waitForCond(() => expect(getOverlayState().mcpSettings).toBe(false))
  }, width, height))

it('commits entered command without echoing the saved launch fields and reuses the new revision', () =>
  withMcp(async m => m === 'mcp.settings.get' ? settings : { ok: true, revision: 'b'.repeat(64) }, async (screen, rpc) => {
    await waitForFrame(screen, 'fixture'); await pressKeys(screen, ['TAB:2', 'RETURN', { type: 'bun' }, 'CTRL+s'])
    expectFrame(screen, ['(replacement entered)']); await pressKey(screen, 's', { ctrl: true })
    expect(rpc).not.toHaveBeenCalledWith('mcp.settings.save', expect.anything())
    await pressKey(screen, 'F6')
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('mcp.settings.save', { name: 'fixture', revision: settings.revision, changes: { command: 'bun' } }))
    await waitForFrame(screen, 'Saved.')
  }))

it('creates a server from an empty configuration using the keyboard', () =>
  withMcp(async m => m === 'mcp.settings.get' ? { ...settings, servers: [] } : { ok: true, revision: 'c'.repeat(64) }, async (screen, rpc) => {
    await waitForFrame(screen, 'F2  Add server')
    await pressKeys(screen, ['F2', { type: 'new-server' }, 'RETURN', 'RETURN', { type: 'bun' }, 'RETURN', 'CTRL+s'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('mcp.settings.save', { name: 'new-server', revision: settings.revision, create: true, changes: { command: 'bun' } }))
    await waitForFrame(screen, '1/1 · new-server')
  }))
