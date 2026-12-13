// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { opsCommands } from '../app/slash/commands/ops.js'
import type { SlashRunCtx } from '../app/slash/types.js'
import { SnapshotOverlay } from '../opentui/snapshotOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, makeDeferred, pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn, settle, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const row = { id: 'one', label: 'Before runtime edit', created_at: '2026-09-05', turn_index: 3 }
const preview = { ok: true, snapshot_id: 'one', revision: 'a'.repeat(64), diff: 'diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ a/a.txt\n@@ -1 +1 @@\n-current\n+restored\n', truncated: false }
const withSnap = (rpc: RpcFn, fn: (screen: RenderScreen, spy: ReturnType<typeof vi.fn>) => Promise<void>, width = 220, height = 65) =>
  withGateway(<SnapshotOverlay t={DARK_THEME} />, ({ screen, rpc: spy }) => fn(screen, spy), { width, height, rpc })
afterEach(() => resetOverlayState())

it.each([[220, 65], [100, 30], [40, 18]])('renders snapshot timeline and guarded confirmation at %ix%i', (width, height) =>
  withSnap(async m => m === 'snapshot.list' ? { ok: true, snapshots: [row] } : m === 'snapshot.preview' ? preview : { ok: true }, async (screen, rpc) => {
    await waitForFrame(screen, 'restored')
    expectFrame(screen, ['Snapshot timeline', 'Before turn 3', 'restored', 'List: ↑↓ select'])
    await pressKey(screen, 'TAB'); expectFrame(screen, ['Diff: ↑↓ scroll'], ['↑↓ select'])
    await pressKey(screen, 'a'); expectFrame(screen, ['Y restore'])
    expect(rpc.mock.calls.some(([m]) => m === 'slash.exec')).toBe(false)
    await pressEscape(screen); expect(rpc.mock.calls.some(([m]) => m === 'slash.exec')).toBe(false)
    await pressKeys(screen, ['a', 'y']); await waitForFrame(screen, 'Files restored')
    expect(rpc).toHaveBeenCalledWith('slash.exec', { command: `rollback apply one ${preview.revision}` })
  }, width, height))

it('opens the timeline without erasing chat and keeps it across turn completion', () => {
  opsCommands.find(c => c.name === 'snapshots')!.run('', {} as SlashRunCtx, 'snapshots')
  expect(getOverlayState().snapshots).toBe(true); resetFlowOverlays(); expect(getOverlayState().snapshots).toBe(true)
})

it('ignores a stale preview and requires refresh after restore rejection', async () => {
  const pending = makeDeferred<unknown>()
  try {
    await withSnap(async (m, p) => m === 'snapshot.list' ? { ok: true, snapshots: [{ ...row, id: 'two' }, row] }
      : m === 'snapshot.preview' ? (p?.snapshot_id === 'one' ? pending.promise : { ...preview, snapshot_id: 'two', diff: '+CURRENT' })
      : { ok: false, error: 'Snapshot preview is stale' }, async screen => {
      await waitForFrame(screen, 'Before turn 3'); await pressKeys(screen, [{ arrow: 'down' }])
      pending.resolve({ ...preview, diff: '+STALE' }); await settle(screen); expectFrame(screen, [], ['STALE'])
      await pressKeys(screen, ['a', 'y']); await waitForFrame(screen, 'Snapshot preview is stale')
      await pressKey(screen, 'a'); expectFrame(screen, [], ['Y restore'])
    })
  } finally { pending.resolve(preview) }
})

it('keeps an empty or failed timeline usable and prevents duplicate restores', async () => {
  let listFailed = true
  const completion = makeDeferred<unknown>()
  try {
    await withSnap(async m => m === 'snapshot.list' ? (listFailed ? { ok: false, error: 'Capture store unavailable' } : { ok: true, snapshots: [row] })
      : m === 'snapshot.preview' ? preview : completion.promise, async (screen, rpc) => {
      await waitForFrame(screen, 'Capture store unavailable'); listFailed = false
      await pressKeys(screen, ['r', 'a'])
      act(() => { screen.mockInput.pressKey('y'); screen.mockInput.pressKey('y') }); await settle(screen)
      expect(rpc.mock.calls.filter(([m]) => m === 'slash.exec')).toHaveLength(1); expectFrame(screen, ['Restoring'])
      completion.resolve({ ok: true }); await settle(screen)
    }, 100, 30)
  } finally { completion.resolve({ ok: true }) }
})

it.each([[220, 65], [40, 18]])('selects a file and confirms removal explicitly at %ix%i', (width, height) =>
  withSnap(async (m, p) => m === 'snapshot.list' ? { ok: true, snapshots: [row] }
    : m === 'snapshot.preview' ? { ...preview, files: ['new file.txt'], ...(p?.path ? { action: 'remove' } : {}) } : { ok: true }, async (screen, rpc) => {
    await waitForFrame(screen, 'Before turn 3')
    await pressKey(screen, 'f'); await waitForFrame(screen, 'Remove: new file.txt')
    expect(rpc).toHaveBeenCalledWith('snapshot.preview', { snapshot_id: 'one', path: 'new file.txt' })
    await pressKey(screen, 'a'); expectFrame(screen, ['Remove new file.txt?'])
    await pressKey(screen, 'y')
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('snapshot.restoreFile', { snapshot_id: 'one', path: 'new file.txt', revision: preview.revision }))
    expect(rpc.mock.calls.some(([m]) => m === 'slash.exec')).toBe(false)
  }, width, height))

it('shows unfinished restore recovery and opens its backup without restoring', () =>
  withSnap(async (m, p) => m === 'snapshot.list'
    ? { ok: true, snapshots: [{ ...row, id: 'backup', label: 'Recovery backup' }, row], restore_attempts: [{ backupId: 'backup', phase: 'failed' }] }
    : { ...preview, snapshot_id: p?.snapshot_id }, async (screen, rpc) => {
    await waitForFrame(screen, 'unfinished restore')
    await pressKey(screen, 'b'); await waitForCond(() => expect(rpc).toHaveBeenCalledWith('snapshot.preview', { snapshot_id: 'backup' }))
    expect(rpc.mock.calls.some(([m]) => m === 'slash.exec' || m === 'snapshot.restoreFile')).toBe(false)
  }))
