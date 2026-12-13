// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { LspSettingsOverlay } from '../opentui/lspSettingsOverlay.js'
import { DARK_THEME } from '../theme.js'
import { pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const row = { name: 'typescript', enabled: true, languageId: 'typescript', extensions: ['.ts'], timeoutMs: 30000, configuredFields: ['command', 'env'] }
const settings = { ok: true, revision: 'a'.repeat(64), servers: [row] }
const withLsp = (rpc: RpcFn, fn: (screen: RenderScreen, spy: ReturnType<typeof vi.fn>) => Promise<void>, width = 120, height = 36) =>
  withGateway(<LspSettingsOverlay t={DARK_THEME} />, ({ screen, rpc: spy }) => fn(screen, spy), { width, height, rpc })
afterEach(() => resetOverlayState())

it.each([[220, 65], [40, 18]])('keeps failed drafts and closes without losing the transcript at %ix%i', (width, height) =>
  withLsp(async m => m === 'lsp.settings.get' ? settings : { ok: false, error: 'Settings changed' }, async (screen, rpc) => {
    await waitForFrame(screen, 'typescript'); await pressKeys(screen, ['RETURN', 'CTRL+s'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('lsp.settings.save', { name: 'typescript', revision: settings.revision, action: 'update', changes: { enabled: false } }))
    await waitForFrame(screen, f => f.includes('false') && !f.includes('Saving/loading'))
    patchOverlayState({ lspSettings: true }); await pressEscape(screen); await waitForFrame(screen, 'Discard changes?')
    await pressKey(screen, 'y'); await waitForCond(() => expect(getOverlayState().lspSettings).toBe(false))
  }, width, height))

it('confirms removal and uses the saved revision for later edits', () =>
  withLsp(async (m, p) => m === 'lsp.settings.get' ? settings : { ...settings, revision: 'b'.repeat(64), servers: p?.action === 'remove' ? [] : [{ ...row, enabled: false }] }, async (screen, rpc) => {
    await waitForFrame(screen, 'typescript'); await pressKeys(screen, ['RETURN', 'CTRL+s']); await waitForFrame(screen, 'Saved.')
    await pressKeys(screen, ['F4', 'n']); expect(rpc.mock.calls.filter(([m]) => m === 'lsp.settings.save')).toHaveLength(1)
    await pressKeys(screen, ['F4', 'y'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('lsp.settings.save', { name: 'typescript', revision: 'b'.repeat(64), action: 'remove' }))
  }))

it('creates a server by entering language, suffixes and command', () =>
  withLsp(async m => m === 'lsp.settings.get' ? { ...settings, servers: [] } : settings, async (screen, rpc) => {
    await waitForFrame(screen, 'F2  Add server')
    await pressKeys(screen, ['F2', { type: 'typescript' }, 'RETURN', 'RETURN', { type: 'typescript' }, 'RETURN', 'TAB', 'RETURN', { type: '[".ts"]' }, 'CTRL+s', 'CTRL+s'])
    expect(rpc).not.toHaveBeenCalledWith('lsp.settings.save', expect.anything())
    await pressKeys(screen, ['TAB', 'RETURN', { type: 'language-server' }, 'RETURN', 'CTRL+s'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('lsp.settings.save', { name: 'typescript', revision: settings.revision, action: 'create', changes: { languageId: 'typescript', extensions: ['.ts'], command: 'language-server' } }))
  }))
