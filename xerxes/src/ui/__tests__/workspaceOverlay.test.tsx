// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, expect, it } from 'vitest'

import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { opsCommands } from '../app/slash/commands/ops.js'
import type { SlashRunCtx } from '../app/slash/types.js'
import { WorkspaceOverlay } from '../opentui/workspaceOverlay.js'
import { DARK_THEME } from '../theme.js'
import { clickText, expectFrame, makeDeferred, pressEscape, pressKey, pressKeys, settle, waitForCond, waitForFrame, withGateway, type RpcFn } from './support/overlayRenderHarness.js'

const row = { id: 'one', taskId: 'Fix runtime', path: '/repo/agent-one', branch: 'agent-one' }
const detail = { ...row, base: 'abc123', head: 'abc123', status: ' M file.ts', diff: 'diff --git a/file.ts b/file.ts\n--- a/file.ts\n+++ b/file.ts\n@@ -1 +1 @@\n-old code\n+new code\n' }
const openWorkspace = <T,>(rpc: RpcFn, fn: Parameters<typeof withGateway<T>>[1], width = 160, height = 40) =>
  withGateway(<WorkspaceOverlay t={DARK_THEME} />, async ctx => { await settle(ctx.screen); return fn(ctx) }, { width, height, rpc })
afterEach(() => resetOverlayState())

it.each([[220, 65], [110, 35], [60, 24], [40, 18]])('renders workspace review at %ix%i', (width, height) =>
  openWorkspace(async m => m === 'workspace.list' ? { ok: true, inventory: { records: [row] } } : { ok: true, review: detail }, async ({ screen, rpc }) => {
    expectFrame(screen, ['Agent workspaces', 'Fix runtime', 'Esc close', ...(height >= 24 ? ['new code'] : [])])
    expect(rpc).toHaveBeenCalledWith('workspace.inspect', { workspace_id: 'one' })
  }, width, height))

it('opens from /workspaces and preserves the panel across turn completion', () => {
  opsCommands.find(command => command.name === 'workspaces')!.run('', {} as SlashRunCtx, 'workspaces')
  expect(getOverlayState().workspaces).toBe(true)
  resetFlowOverlays()
  expect(getOverlayState().workspaces).toBe(true)
})

it('ignores stale reviews, handles paging and closes on Escape', async () => {
  const old = makeDeferred<unknown>()
  patchOverlayState({ workspaces: true })
  try {
    await openWorkspace(async (m, p) => m === 'workspace.list'
      ? { ok: true, inventory: { records: p?.after ? [{ ...row, id: 'three', taskId: 'Third task' }] : [row, { ...row, id: 'two', taskId: 'Second task' }], ...(p?.after ? {} : { next: 'two' }) } }
      : p?.workspace_id === 'one' ? old.promise
      : { ok: true, review: { ...detail, id: p?.workspace_id, taskId: p?.workspace_id === 'two' ? 'Second task' : 'Third task', diff: '+current result' } }, async ({ screen, rpc }) => {
      await pressKeys(screen, [{ arrow: 'down' }])
      old.resolve({ ok: true, review: { ...detail, diff: '+STALE RESULT' } })
      await waitForFrame(screen, 'current result'); expectFrame(screen, [], ['STALE RESULT'])
      await pressKey(screen, 'n'); await waitForFrame(screen, 'Third task')
      expect(rpc).toHaveBeenCalledWith('workspace.list', { after: 'two' })
      await pressKey(screen, 'p'); await waitForFrame(screen, 'Page 1')
      await pressEscape(screen); await waitForCond(() => expect(getOverlayState().workspaces).toBe(false))
    }, 180, 45)
  } finally { old.resolve({}) }
})

it('shows inspection errors and recovers on refresh without retaining the old diff', async () => {
  let failed = true
  await openWorkspace(async m => m === 'workspace.list' ? { ok: true, inventory: { records: [row] } } : failed ? { ok: false, error: 'Workspace identity changed' } : { ok: true, review: detail }, async ({ screen }) => {
    expectFrame(screen, ['Workspace identity changed'])
    failed = false
    await pressKey(screen, 'r'); await settle(screen)
    expectFrame(screen, ['new code'], ['Workspace identity changed'])
  })
})

it('lets users scroll horizontally to inspect the end of a long changed line', () => {
  const long = { ...detail, diff: 'diff --git a/file.ts b/file.ts\n--- a/file.ts\n+++ b/file.ts\n@@ -1 +1 @@\n-old\n+' + 'x'.repeat(220) + 'TAIL_VISIBLE\n' }
  return openWorkspace(async m => m === 'workspace.list' ? { ok: true, inventory: { records: [row] } } : { ok: true, review: long }, async ({ screen }) => {
    expectFrame(screen, [], ['TAIL_VISIBLE'])
    for (let i = 0; i < 20; i++) act(() => screen.mockInput.pressArrow('right'))
    await settle(screen); expectFrame(screen, ['TAIL_VISIBLE'])
  }, 110, 35)
})

it('checks only the reviewed content and discards the check after selecting another workspace', async () => {
  const check = makeDeferred<unknown>(), reviewId = 'a'.repeat(64)
  try {
    await openWorkspace(async (m, p) => m === 'workspace.list' ? { ok: true, inventory: { records: [row, { ...row, id: 'two' }] } }
      : m === 'workspace.checkApply' ? check.promise : { ok: true, review: { ...detail, id: p?.workspace_id, reviewId } }, async ({ screen, rpc }) => {
      await pressKey(screen, 'c')
      expect(rpc).toHaveBeenCalledWith('workspace.checkApply', { workspace_id: 'one', review_id: reviewId })
      await pressKeys(screen, [{ arrow: 'down' }]); await settle(screen)
      act(() => check.resolve({ ok: true, check: { reviewId, canApply: true, destination: '/OLD_DESTINATION' } }))
      await settle(screen)
      expectFrame(screen, [], ['OLD_DESTINATION'])
      expect(rpc).not.toHaveBeenCalledWith('workspace.apply', expect.anything())
    })
  } finally { check.resolve({}) }
})

it.each([40, 160])('requires check and cancellable confirmation before applying at width %i', async width => {
  const pending = makeDeferred<unknown>(), reviewId = 'a'.repeat(64), destinationState = 'b'.repeat(64)
  try {
    await openWorkspace(async m => m === 'workspace.list' ? { ok: true, inventory: { records: [row] } }
      : m === 'workspace.checkApply' ? { ok: true, check: { reviewId, destinationState, destination: '/parent', canApply: true } }
      : m === 'workspace.apply' ? pending.promise : { ok: true, review: { ...detail, reviewId } }, async ({ screen, rpc }) => {
      act(() => { screen.mockInput.pressKey('a'); screen.mockInput.pressKey('y') })
      expect(rpc).not.toHaveBeenCalledWith('workspace.apply', expect.anything())
      await pressKey(screen, 'c'); await settle(screen); await pressKey(screen, 'a')
      expectFrame(screen, ['Apply to /parent?', 'Y confirm'])
      await clickText(screen, 'Esc back'); await waitForFrame(screen, f => !f.includes('Y confirm'))
      expect(rpc).not.toHaveBeenCalledWith('workspace.apply', expect.anything())
      await pressKey(screen, 'a')
      act(() => { screen.mockInput.pressKey('y'); screen.mockInput.pressKey('y') }); await settle(screen)
      expect(rpc.mock.calls.filter(([m]) => m === 'workspace.apply')).toHaveLength(1)
      expect(rpc).toHaveBeenCalledWith('workspace.apply', { workspace_id: 'one', review_id: reviewId, destination_state: destinationState, confirm: true })
      await act(async () => { pending.resolve({ ok: false, error: 'Destination changed; check again' }); await pending.promise })
      await waitForFrame(screen, 'Destination changed')
      await pressKey(screen, 'a'); expectFrame(screen, [], ['Y confirm'])
    }, width, 30)
  } finally { pending.resolve({}) }
})

it.each([[40, 'prepared'], [160, 'prepared'], [40, 'preparing'], [160, 'preparing']] as const)('recovers an interrupted integration at width %i (%s)', async (width, status) => {
  const pending = makeDeferred<unknown>()
  let restored = false
  try {
    await openWorkspace(async m => m === 'workspace.list' ? { ok: true, inventory: { records: [row] } }
      : m === 'workspace.integrations' ? { ok: true, inventory: { records: [{ id: 'apply-one', status: restored ? (status === 'preparing' ? 'abandoned' : 'rolled-back') : status, backupPath: '/backups/one', destination: '/parent', paths: status === 'preparing' ? [] : ['file.ts'] }] } }
      : m === 'workspace.recover' ? pending.promise : { ok: true, review: detail }, async ({ screen, rpc }) => {
      await pressKey(screen, 'i'); await settle(screen); expectFrame(screen, ['Integration recovery'])
      await pressKey(screen, 'b'); expectFrame(screen, ['Y confirm'])
      await clickText(screen, '↑↓ scroll'); expectFrame(screen, ['Y confirm'])
      expect(rpc).not.toHaveBeenCalledWith('workspace.recover', expect.anything())
      await clickText(screen, 'Esc back'); await waitForFrame(screen, f => !f.includes('Y confirm'))
      expect(rpc).not.toHaveBeenCalledWith('workspace.recover', expect.anything())
      await pressKey(screen, 'b')
      act(() => { screen.mockInput.pressKey('y'); screen.mockInput.pressKey('y') }); await settle(screen)
      expect(rpc.mock.calls.filter(([m]) => m === 'workspace.recover')).toHaveLength(1)
      expect(rpc).toHaveBeenCalledWith('workspace.recover', { integration_id: 'apply-one', confirm: true })
      restored = true
      await act(async () => { pending.resolve({ ok: true, recovery: { id: 'apply-one', status: status === 'preparing' ? 'abandoned' : 'rolled-back', conflicts: [] } }); await pending.promise })
      await waitForFrame(screen, status === 'preparing' ? 'abandoned.' : 'Original files restored.')
      expectFrame(screen, [], ['B · Restore'])
      await pressEscape(screen); await waitForFrame(screen, 'Agent workspaces')
    }, width, 30)
  } finally { pending.resolve({}) }
})

it('shows per-file recovery actions and ignores an old selection inspection', async () => {
  const old = makeDeferred<unknown>()
  try {
    await openWorkspace(async (m, p) => m === 'workspace.list' ? { ok: true, inventory: { records: [row] } }
      : m === 'workspace.integrations' ? { ok: true, inventory: { records: ['one', 'two'].map(id => ({ id, status: 'prepared', backupPath: '/backup/' + id, destination: '/parent', paths: ['file.ts'] })) } }
      : m === 'workspace.integration.inspect' ? (p?.integration_id === 'one' ? old.promise : { ok: true, inspection: { id: 'two', files: [{ path: 'newer.ts', action: 'conflict', reason: 'Contains newer content' }] } })
      : { ok: true, review: detail }, async ({ screen, rpc }) => {
      await pressKey(screen, 'i'); await settle(screen)
      await pressKeys(screen, [{ arrow: 'down' }]); await settle(screen)
      expectFrame(screen, ['conflict · newer.ts'])
      await act(async () => { old.resolve({ ok: true, inspection: { id: 'one', files: [{ path: 'OLD_FILE.ts', action: 'restore', reason: 'Matches prepared result' }] } }); await old.promise })
      await settle(screen); expectFrame(screen, [], ['OLD_FILE'])
      expect(rpc).not.toHaveBeenCalledWith('workspace.recover', expect.anything())
    })
  } finally { old.resolve({}) }
})
