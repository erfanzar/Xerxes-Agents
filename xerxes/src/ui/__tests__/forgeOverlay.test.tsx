// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { expect, it } from 'vitest'
import { getOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import { forgePackage } from '../lib/forge.js'
import { ForgeOverlay } from '../opentui/forgeOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, makeDeferred, pressEscape, pressKey, pressKeys, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const pkg = { name: 'report', version: '1.0.0', description: 'Reusable report', created_at: '2026-09-15', template: 'Report: {{topic}}', parameters: [{ name: 'topic', description: 'Report topic', required: true, default: 'Build' }] }

it('discovers Forge as a local panel and retains it across turn completion', () => {
  resetOverlayState()
  const cmd = findSlashCommand('forge')!
  expect(cmd.group).toBe('tools'); cmd.run('', {} as never, 'forge'); resetFlowOverlays()
  expect(getOverlayState().forge).toBe(true); resetOverlayState()
  expect(() => forgePackage({ ...pkg, parameters: [{}] })).toThrow('Invalid Forge parameter')
})

it.each([[140, 40], [80, 28], [40, 18]])('runs declared inputs and confirms removal at %ix%i', (width, height) =>
  withGateway(<ForgeOverlay t={DARK_THEME} sessionId={`forge-${width}`} onClose={() => {}} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'Reusable report'); await pressKey(screen, 'RETURN'); await waitForFrame(screen, 'topic')
    await pressKey(screen, 's', { ctrl: true }); await waitForFrame(screen, 'Report: Build')
    expect(rpc).toHaveBeenCalledWith('forge.run', { name: 'report', version: '1.0.0', input: { topic: 'Build' } })
    await pressEscape(screen); await waitForFrame(screen, 'Forge packages')
    await pressKey(screen, 'd'); await waitForFrame(screen, 'Remove package?')
    await pressKey(screen, 'n'); await waitForFrame(screen, 'Forge packages')
    expect(rpc.mock.calls.some(([m]) => m === 'forge.undefine')).toBe(false)
    await pressKey(screen, 'd'); await waitForFrame(screen, 'Remove package?'); await pressKey(screen, 'y')
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('forge.undefine', { name: 'report', version: '1.0.0', confirm: true }))
  }, { width, height, rpc: async m => m === 'forge.list' ? { ok: true, packages: [pkg] } : m === 'forge.run' ? { ok: true, output: 'Report: Build' } : { ok: true, package: pkg } }))

it('cancels removal when a pending refresh reorders the selected package', async () => {
  const other = { ...pkg, name: 'other', description: 'Other package' }, delayed = makeDeferred<void>()
  let lists = 0
  try {
    await withGateway(<ForgeOverlay t={DARK_THEME} sessionId="reorder" onClose={() => {}} />, async ({ screen, rpc }) => {
      await waitForFrame(screen, 'Reusable report'); await pressKey(screen, 'r'); await waitForFrame(screen, 'Reusable report')
      await pressKey(screen, 'd'); await waitForFrame(screen, 'Remove report@1.0.0?')
      delayed.resolve(); await waitForFrame(screen, 'Other package')
      await pressKey(screen, 'y'); expect(rpc).not.toHaveBeenCalledWith('forge.undefine', expect.anything())
    }, { width: 120, height: 35, rpc: async (m, p) => m === 'forge.list' ? (++lists > 1 && await delayed.promise, { ok: true, packages: lists > 1 ? [other, pkg] : [pkg, other] }) : { ok: true, package: p?.name === other.name ? other : pkg } })
  } finally { delayed.resolve() }
})

it('keeps a rejected definition for review and requires explicit save confirmation', () =>
  withGateway(<ForgeOverlay t={DARK_THEME} sessionId="new-forge" onClose={() => {}} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'No Forge packages.'); await pressKey(screen, 'n'); await waitForFrame(screen, 'Package name')
    await pressKeys(screen, [{ type: 'release-note' }, 'TAB']); await waitForFrame(screen, 'Version')
    await pressKey(screen, 'TAB'); await waitForFrame(screen, 'Description')
    await pressKeys(screen, [{ type: 'Release summary' }, 'TAB']); await waitForFrame(screen, 'Template')
    await pressKeys(screen, [{ type: 'Hello from template' }, 'CTRL+s']); await waitForFrame(screen, 'Review definition')
    expect(rpc.mock.calls.some(([m]) => m === 'forge.define')).toBe(false)
    await pressKey(screen, 's', { ctrl: true }); await waitForFrame(screen, 'Version already exists'); expectFrame(screen, ['Hello from template'])
    expect(rpc).toHaveBeenCalledWith('forge.define', expect.objectContaining({ name: 'release-note', version: '1.0.0', description: 'Release summary', template: 'Hello from template', parameters: [], confirm: true }))
    await pressEscape(screen); await waitForFrame(screen, 'Forge packages'); await pressKey(screen, 'n'); await waitForFrame(screen, 'release-note')
  }, { width: 100, height: 32, rpc: async m => m === 'forge.list' ? { ok: true, packages: [] } : { ok: false, error: 'Version already exists' } }))
