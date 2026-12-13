// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { MachinePicker } from '../opentui/machinePicker.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, makeDeferred, pressEscape, pressKey, pressKeys, sendParsedKey, settle, withGateway, type RpcFn } from './support/overlayRenderHarness.js'

const cmdOf = (params?: Record<string, unknown>) => String(params?.command ?? '')
const openPicker = <T,>(rpc: RpcFn, fn: Parameters<typeof withGateway<T>>[1], opts: { width?: number; height?: number; connect?: (m: never) => Promise<void>; onCancel?: () => void; initialAlias?: string } = {}) =>
  withGateway(
    <MachinePicker t={DEFAULT_THEME} onCancel={opts.onCancel ?? (() => undefined)} {...(opts.connect ? { connect: opts.connect } : {})} {...(opts.initialAlias ? { initialAlias: opts.initialAlias } : {})} />,
    fn, { width: opts.width ?? 100, height: opts.height ?? 30, rpc },
  )

describe('machine picker', () => {
  it('retries a failed workspace list without offering the empty-state action', async () => {
    const rpc = vi.fn().mockRejectedValueOnce(new Error('temporarily offline')).mockResolvedValue({ ok: true, machines: [] })
    await openPicker(rpc, async ({ screen }) => {
      expectFrame(screen, ['R retry'], ['No remote workspaces'])
      await pressKey(screen, 'r')
      expect(rpc).toHaveBeenCalledTimes(2); expectFrame(screen, ['No remote workspaces yet'])
    }, { width: 50, height: 18 })
  })

  it.each([[220, 65], [50, 18]])('creates a workspace through the form at %sx%s and retains failed drafts', async (width, height) => {
    let fail = true
    const machine = { alias: 'gpu', target: 'me@host', workspacePath: '/work/my repo' }
    await openPicker(async (_m, p) => cmdOf(p) === 'machine list' ? { ok: true, machines: [] } : fail ? { ok: false, error: 'Name already exists' } : { ok: true, machines: [machine] }, async ({ screen, rpc }) => {
      expectFrame(screen, ['Add workspace'])
      await pressKeys(screen, ['RETURN', { type: 'gpu' }, 'TAB', { type: 'me@host' }, 'TAB', { type: '/work/my repo' }, 'RETURN'])
      expect(rpc).toHaveBeenLastCalledWith('slash.exec', { command: 'machine add "gpu" "me@host" "/work/my repo"' })
      expectFrame(screen, ['Name already exists', '/work/my repo'])
      fail = false; await pressKey(screen, 'RETURN')
      expectFrame(screen, ['gpu · me@host'], ['Name already exists'])
    }, { width, height })
  })

  it('connects through the saved-machine RPC and keeps failures in the picker', async () => {
    const machine = { alias: 'gpu', target: 'host', workspacePath: '/work/repo' }
    const connect = vi.fn(async () => { throw new Error('SSH unavailable') }), onCancel = vi.fn()
    await openPicker(async (_m, p) => cmdOf(p) === 'machine list' ? { ok: true, machines: [machine] } : { ok: true, machine }, async ({ screen, rpc }) => {
      expectFrame(screen, ['gpu · host'])
      sendParsedKey(screen, 'return', '\r'); await settle(screen)
      expectFrame(screen, ['Remote setup']); expect(connect).not.toHaveBeenCalled()
      await pressKey(screen, 'RETURN')
      expect(rpc).toHaveBeenCalledWith('slash.exec', { command: 'machine connect gpu' })
      expect(connect).toHaveBeenCalledOnce(); expectFrame(screen, ['SSH unavailable', 'Enter prepare task'])
      await pressKey(screen, 'RETURN')
      expect(connect).toHaveBeenCalledTimes(2); expect(onCancel).not.toHaveBeenCalled()
    }, { width: 140, height: 40, connect, onCancel })
  })
})

it('shows setup guidance and closes with Escape in a narrow terminal', () => {
  const onCancel = vi.fn()
  return openPicker(async () => ({ ok: true, machines: [] }), async ({ screen }) => {
    expectFrame(screen, ['No remote workspaces'])
    await pressEscape(screen); expect(onCancel).toHaveBeenCalledOnce()
  }, { width: 50, height: 18, onCancel })
})

it.each([[220, 65], [50, 18]])('chooses SSH hosts and remote folders at %sx%s', (width, height) =>
  openPicker(async (_m, p) => {
    const cmd = cmdOf(p)
    if (cmd === 'machine list') return { ok: true, machines: [] }
    if (cmd === 'machine hosts') return { ok: true, hosts: ['gpu'] }
    if (cmd === 'machine browse gpu') return { ok: true, path: '/home/me', directories: ['project folder'] }
    if (cmd.startsWith('machine browse')) return { ok: true, path: '/home/me/project folder', directories: [] }
    return { ok: true, machines: [{ alias: 'compute', target: 'gpu', workspacePath: '/home/me/project folder' }] }
  }, async ({ screen, rpc }) => {
    await pressKeys(screen, ['RETURN', { type: 'compute' }, 'TAB', 'F2']); expectFrame(screen, ['Choose SSH host', 'gpu'])
    await pressKey(screen, 'RETURN'); expectFrame(screen, ['compute'])
    await pressKeys(screen, ['TAB', 'F2']); expectFrame(screen, ['/home/me'])
    await pressKey(screen, 'RETURN'); expectFrame(screen, ['No subfolders'])
    await pressKey(screen, 'SPACE'); expectFrame(screen, ['/home/me/project folder'])
    await pressKeys(screen, ['F2', 'ESCAPE']); expectFrame(screen, ['/home/me/project folder'])
    await pressKey(screen, 'RETURN')
    expect(rpc).toHaveBeenLastCalledWith('slash.exec', { command: 'machine add "compute" "gpu" "/home/me/project folder"' })
  }, { width, height }))

it('leaves a pending browse and ignores its late response', async () => {
  const pending = makeDeferred<unknown>()
  try {
    await openPicker(async (_m, p) => cmdOf(p) === 'machine list' ? { ok: true, machines: [] } : pending.promise, async ({ screen }) => {
      await pressKeys(screen, ['RETURN', 'TAB', { type: 'gpu' }, 'TAB', 'F2']); expectFrame(screen, ['Loading'])
      await pressEscape(screen)
      await act(async () => { pending.resolve({ ok: true, path: '/late', directories: [] }); await pending.promise })
      await settle(screen); expectFrame(screen, ['Add workspace', 'gpu'], ['/late'])
    })
  } finally { pending.resolve({}) }
})

it.each([[80, 24], [40, 18]])('reviews every integration before remote setup at %sx%s without reading credentials', (width, height) => {
  const machine = { alias: 'audit', target: 'review-host', workspacePath: '/workspace/review' }, connect = vi.fn(), onCancel = vi.fn()
  const titles = ['Overview', 'Providers and API credentials', 'Subscription authentication', 'Models and reasoning', 'Search', 'MCP connections', 'Skills and assets', 'Agent definitions', 'Plugins, hooks and LSP', 'Browser', 'Channels and webhooks', 'SSH and persistence']
  return openPicker(async () => ({ ok: true, machines: [machine] }), async ({ screen, rpc }) => {
    await pressKey(screen, 'RETURN')
    for (const title of titles) {
      expectFrame(screen, [...title.split(' '), 'review-host'])
      await pressKey(screen, 'END'); expectFrame(screen, ['Enter prepare task']); await pressKey(screen, 'TAB')
    }
    expect(rpc).toHaveBeenCalledTimes(1); expect(connect).not.toHaveBeenCalled()
    await pressEscape(screen); expectFrame(screen, ['audit · review-host']); expect(onCancel).not.toHaveBeenCalled()
  }, { width, height, connect, onCancel })
})

it('rejects a destination changed since review instead of connecting to it', () => {
  const machine = { alias: 'audit', target: 'review-host', workspacePath: '/workspace' }, connect = vi.fn()
  return openPicker(async (_m, p) => cmdOf(p) === 'machine list' ? { ok: true, machines: [machine] } : { ok: true, machine: { ...machine, target: 'different-host' } }, async ({ screen }) => {
    await pressKeys(screen, ['RETURN', 'RETURN'])
    expectFrame(screen, ['Saved destination changed']); expect(connect).not.toHaveBeenCalled()
  }, { connect })
})

it('cancels a pending reviewed connection and does not adopt its late response', async () => {
  const machine = { alias: 'audit', target: 'review-host', workspacePath: '/workspace' }, pending = makeDeferred<unknown>(), connect = vi.fn()
  try {
    await openPicker(async (_m, p) => cmdOf(p) === 'machine list' ? { ok: true, machines: [machine] } : pending.promise, async ({ screen, rpc }) => {
      await pressKey(screen, 'RETURN')
      act(() => { screen.mockInput.pressKey('RETURN'); screen.mockInput.pressKey('RETURN') }); await settle(screen)
      expect(rpc.mock.calls.filter(c => cmdOf(c[1] as Record<string, unknown>) === 'machine connect audit')).toHaveLength(1)
      await pressEscape(screen)
      await act(async () => { pending.resolve({ ok: true, machine }); await pending.promise })
      await settle(screen); expectFrame(screen, ['audit · review-host'], ['Remote session closed']); expect(connect).not.toHaveBeenCalled()
    }, { connect })
  } finally { pending.resolve({}) }
})

it('opens an explicitly named workspace at review without connecting', () => {
  const machines = [{ alias: 'first', target: 'first-host', workspacePath: '/first' }, { alias: 'chosen', target: 'chosen-host', workspacePath: '/chosen' }], connect = vi.fn()
  return openPicker(async () => ({ ok: true, machines }), async ({ screen }) => {
    expectFrame(screen, ['Remote setup', 'chosen-host'], ['first-host']); expect(connect).not.toHaveBeenCalled()
  }, { width: 80, height: 24, connect, initialAlias: 'chosen' })
})
