// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { expect, it, vi } from 'vitest'

import { MonitorCreate } from '../opentui/monitorCreate.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, makeDeferred, pressKey, pressKeys, settle, waitForCond, waitForFrame, withGateway, type RpcFn } from './support/overlayRenderHarness.js'

const buildTerm = { id: 'build', label: 'Build server', running: true, kind: 'background' }
const watchRes = (id: string, extra: Record<string, unknown> = {}) => ({ ok: true, monitor: { id, terminalId: 'build', state: 'watching', match: 'error', expiresAt: 1000, ...extra } })
const openMonitor = <T,>(rpc: RpcFn, fn: Parameters<typeof withGateway<T>>[1], opts: { onCreated?: (id: string) => void; width?: number; height?: number } = {}) =>
  withGateway(<MonitorCreate t={DARK_THEME} onCreated={opts.onCreated ?? (() => {})} onClose={() => {}} />, fn, { width: opts.width ?? 110, height: opts.height ?? 35, rpc })

it.each([[150, 40], [40, 18]])('creates a notification watch from the form at %ix%i', (width, height) => {
  const created = vi.fn()
  return openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [buildTerm] } : watchRes('new'), async ({ screen, rpc }) => {
    expectFrame(screen, ['Build server'])
    await pressKeys(screen, ['TAB:2', { type: 'error' }, 'RETURN'])
    await waitForCond(() => expect(created).toHaveBeenCalledWith('new'))
    expect(rpc).toHaveBeenCalledWith('monitor.create', { terminal_id: 'build', trigger: 'output', match: 'error', duration_seconds: 3600, react: false, max_reactions: 3 })
  }, { onCreated: created, width, height })
})

it('does not send a create request without a live source', () =>
  openMonitor(async () => ({ ok: true, terminals: [] }), async ({ screen, rpc }) => {
    await pressKey(screen, 'RETURN'); expectFrame(screen, ['Start a terminal command first']); expect(rpc).toHaveBeenCalledTimes(1)
  }, { width: 80, height: 24 }))

it('preserves settings after a rejected reaction request and permits retry', () => {
  const created = vi.fn()
  let requests = 0
  return openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [buildTerm] } : ++requests === 1 ? { ok: false, error: 'Reaction host unavailable' } : watchRes('new'), async ({ screen, rpc }) => {
    await pressKeys(screen, ['TAB:2', { type: 'error' }, 'TAB:2', 'ARROW_RIGHT', 'RETURN'])
    await waitForFrame(screen, 'Reaction host unavailable')
    expect(created).not.toHaveBeenCalled(); expectFrame(screen, ['Match: error', 'Automatic reactions: Enabled'])
    await pressKey(screen, 'RETURN')
    await waitForCond(() => expect(created).toHaveBeenCalledWith('new'))
    expect(rpc).toHaveBeenLastCalledWith('monitor.create', { terminal_id: 'build', trigger: 'output', match: 'error', duration_seconds: 3600, react: true, max_reactions: 3 })
  }, { onCreated: created })
})

it('creates a completion watch without match text for a finished command', () => {
  const created = vi.fn()
  return openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [{ id: 'done', label: 'Finished build', running: false, kind: 'background' }] }
    : watchRes('watch', { terminalId: 'done', state: 'source-ended', match: 'Command completion' }), async ({ screen, rpc }) => {
    await pressKeys(screen, ['TAB:7', 'ARROW_RIGHT']); expectFrame(screen, ['Trigger: Command completion'])
    await pressKey(screen, 'RETURN'); await waitForCond(() => expect(created).toHaveBeenCalledWith('watch'))
    expect(rpc).toHaveBeenCalledWith('monitor.create', expect.objectContaining({ terminal_id: 'done', trigger: 'completion', match: '' }))
  }, { onCreated: created })
})

it.each([[220, 65], [40, 18]])('configures a reaction token threshold at %ix%i', (width, height) =>
  openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [{ ...buildTerm, label: 'Build' }] } : watchRes('watch'), async ({ screen, rpc }) => {
    await pressKeys(screen, ['TAB:2', { type: 'error' }, 'TAB:2', 'ARROW_RIGHT', 'TAB:4', { type: '2000' }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('monitor.create', expect.objectContaining({ react: true, max_total_tokens: 2000 })))
  }, { width, height }))

it('creates a file-change monitor without terminal-only fields', () => {
  const created = vi.fn()
  return openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [] }
    : watchRes('file-watch', { terminalId: '', source: { kind: 'file', path: 'src/app.ts', workspace: '/repo' }, trigger: 'change', match: '' }), async ({ screen, rpc }) => {
    await pressKey(screen, 'ARROW_RIGHT'); expectFrame(screen, ['Source: File changes'])
    await pressKeys(screen, ['TAB', { type: 'src/app.ts' }]); expectFrame(screen, ['File path: src/app.ts'])
    await pressKeys(screen, ['TAB', 'RETURN']); await waitForCond(() => expect(created).toHaveBeenCalledWith('file-watch'))
    expect(rpc).toHaveBeenCalledWith('monitor.create', { source_kind: 'file', file_path: 'src/app.ts', trigger: 'change', duration_seconds: 3600, react: false, max_reactions: 3 })
  }, { onCreated: created })
})

it('creates a websocket monitor with text matching and a token threshold', () => {
  const created = vi.fn()
  return openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [] }
    : watchRes('socket-watch', { terminalId: '', source: { kind: 'websocket', url: 'wss://events.example/ws' }, trigger: 'output', match: 'failure' }), async ({ screen, rpc }) => {
    await pressKeys(screen, ['ARROW_RIGHT:2']); expectFrame(screen, ['Source: Websocket server push'])
    await pressKeys(screen, ['TAB', { type: 'wss://events.example/ws' }, 'TAB', { type: 'failure' }, 'TAB:2', 'ARROW_RIGHT', 'TAB:3', { type: '2000' }, 'TAB', 'RETURN'])
    await waitForCond(() => expect(created).toHaveBeenCalledWith('socket-watch'))
    expect(rpc).toHaveBeenCalledWith('monitor.create', { source_kind: 'websocket', websocket_url: 'wss://events.example/ws', trigger: 'output', match: 'failure', duration_seconds: 3600, react: true, max_reactions: 3, max_total_tokens: 2000 })
  }, { onCreated: created, width: 120, height: 40 })
})

it('keeps websocket match required after switching from terminal completion and cycles source backwards', () =>
  openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [{ id: 'done', label: 'Finished build', running: false, kind: 'background' }] }
    : watchRes('socket-watch', { terminalId: '', source: { kind: 'websocket', url: 'wss://events.example/ws' }, trigger: 'output', match: 'failure' }), async ({ screen }) => {
    await pressKeys(screen, ['TAB:7', 'ARROW_RIGHT', 'TAB:2', 'ARROW_RIGHT:2'])
    expectFrame(screen, ['Source: Websocket server push', 'Match: (required)'])
    await pressKey(screen, 'ARROW_LEFT'); expectFrame(screen, ['Source: File changes'])
    await pressKey(screen, 'ARROW_LEFT'); expectFrame(screen, ['Source: Terminal output'])
  }, { width: 120, height: 40 }))

it('discovers a configured webhook and submits its name without secrets', () => {
  const created = vi.fn()
  return openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [] } : m === 'monitor.sources' ? { ok: true, webhooks: [{ name: 'deploy-events' }] }
    : watchRes('webhook-watch', { terminalId: '', source: { kind: 'webhook', name: 'deploy-events' }, trigger: 'output', match: 'failure' }), async ({ screen, rpc }) => {
    await pressKeys(screen, ['ARROW_RIGHT:3']); await waitForFrame(screen, 'Webhook name: deploy-events')
    await pressKeys(screen, ['TAB:2', { type: 'failure' }, 'RETURN']); await waitForCond(() => expect(created).toHaveBeenCalledWith('webhook-watch'))
    expect(rpc).toHaveBeenCalledWith('monitor.create', { source_kind: 'webhook', webhook_name: 'deploy-events', trigger: 'output', match: 'failure', duration_seconds: 3600, react: false, max_reactions: 3 })
  }, { onCreated: created, width: 120, height: 40 })
})

it('reports missing webhook configuration without sending a create request', () =>
  openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [] } : m === 'monitor.sources' ? { ok: true, webhooks: [] } : { ok: true }, async ({ screen, rpc }) => {
    await pressKeys(screen, ['ARROW_RIGHT:3']); await waitForFrame(screen, '(no configured webhooks)')
    await pressKey(screen, 'RETURN'); expectFrame(screen, ['> Webhook name:', 'No configured webhook sources'])
    expect(rpc).not.toHaveBeenCalledWith('monitor.create', expect.anything())
  }))

it('keeps the webhook form usable after source discovery fails', () =>
  openMonitor(async m => m === 'terminal.list' ? { ok: true, terminals: [] } : m === 'monitor.sources' ? { ok: false, error: 'Webhook host unavailable' } : { ok: true }, async ({ screen }) => {
    await pressKeys(screen, ['ARROW_RIGHT:3']); await waitForFrame(screen, 'Webhook host unavailable')
    await pressKeys(screen, ['TAB:2', { type: 'failure' }]); expectFrame(screen, ['Match: failure', 'Webhook host unavailable'])
  }))

it('ignores a late webhook discovery response after leaving the source form', () => {
  const sources = makeDeferred<unknown>()
  return openMonitor(m => m === 'terminal.list' ? Promise.resolve({ ok: true, terminals: [{ ...buildTerm, label: 'Build' }] }) : m === 'monitor.sources' ? sources.promise : Promise.resolve({ ok: true }), async ({ screen }) => {
    await pressKeys(screen, ['ARROW_RIGHT:3', 'ARROW_LEFT'])
    await act(async () => { sources.resolve({ ok: true, webhooks: [{ name: 'late-secret-looking-name' }] }); await sources.promise })
    await settle(screen); expectFrame(screen, ['Source: Websocket server push'], ['late-secret-looking-name'])
  })
})
