// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { RunOverlay } from '../opentui/runOverlay.js'
import { DARK_THEME } from '../theme.js'
import { advanceTimers, expectFrame, frameText, makeDeferred, pressEscape, pressKey, pressKeys, settle, waitForCond, waitForFrame, withFakeTimers, withGateway, type RpcFn } from './support/overlayRenderHarness.js'

const row = { id: 'run-1', title: 'Build application', kind: 'terminal', state: 'failed', revision: 2, unread: true, startedAt: 1, endedAt: 2000, exitCode: 1, terminalKind: 'background', ownerSessionId: 'session-1', workspace: '/repo', sourceId: 'process-1' }
const openRuns = <T,>(rpc: RpcFn, fn: Parameters<typeof withGateway<T>>[1], opts: { width?: number; height?: number; onClose?: () => void } = {}) =>
  withGateway(<RunOverlay t={DARK_THEME} {...(opts.onClose ? { onClose: opts.onClose } : {})} />, async ctx => { await settle(ctx.screen); return fn(ctx) }, { width: opts.width ?? 150, height: opts.height ?? 40, rpc })
afterEach(() => resetOverlayState())

it('hides old results during a filter change and if the new query fails', async () => {
  const filtered = makeDeferred<unknown>()
  try {
    await openRuns(async (m, p) => m === 'run.list' ? (p?.kind ? filtered.promise : { ok: true, runs: [row] }) : { ok: true, run: { ...row, output: 'Old result' } }, async ({ screen }) => {
      await waitForFrame(screen, row.title)
      await pressKey(screen, 'k'); expectFrame(screen, ['Loading runs…'], [row.title])
      await act(async () => filtered.resolve({ ok: false, error: 'Filter failed' }))
      await settle(screen); expectFrame(screen, ['Filter failed'], [row.title])
    }, { width: 125, height: 30 })
  } finally { filtered.resolve({}) }
})

it('keeps the scrolled result visible while a newer revision of the same run loads', () => withFakeTimers(async () => {
  let revision = row.revision, refreshing = false
  const pending = makeDeferred<void>()
  try {
    await openRuns(async m => {
      if (m === 'run.list') return { ok: true, runs: [{ ...row, revision }] }
      if (revision > row.revision) { refreshing = true; await pending.promise }
      return { ok: true, run: { ...row, revision, output: 'Earlier output\n'.repeat(100) + 'Retained tail' } }
    }, async ({ screen }) => {
      await pressKey(screen, 'END'); expectFrame(screen, ['Retained tail'])
      revision++; await advanceTimers(screen, 2000)
      expect(refreshing).toBe(true); expectFrame(screen, ['Retained tail'])
      await act(async () => pending.resolve()); await settle(screen)
      expectFrame(screen, [`revision ${revision}`])
    }, { width: 125, height: 30 })
  } finally { pending.resolve() }
}))

it.each([[220, 65], [110, 35], [60, 24], [40, 18]])('renders populated runs with readable controls at %ix%i', (width, height) =>
  openRuns(async m => m === 'run.list' ? { ok: true, runs: [row] } : { ok: true, run: { ...row, output: 'Typecheck failed at app.ts:12', error: 'exit 1' } }, async ({ screen }) => {
    expectFrame(screen, ['Runs', 'Build application', 'Esc close', 'Typecheck failed', ...(width >= 110 ? ['source process-1', 'background · exit 1', 'revision 2'] : [])])
  }, { width, height }))

it('preserves user-opened runs across turn completion and acknowledges the inspected revision', () => {
  patchOverlayState({ runs: true }); resetFlowOverlays(); expect(getOverlayState().runs).toBe(true)
  return openRuns(async m => m === 'run.list' ? { ok: true, runs: [row] } : { ok: true, run: { ...row, output: 'failure details' } }, async ({ screen, rpc }) => {
    await pressKey(screen, 'a')
    expect(rpc).toHaveBeenCalledWith('run.acknowledge', { run_id: row.id, revision: 2, scope: 'workspace' })
    await pressEscape(screen); await waitForCond(() => expect(getOverlayState().runs).toBe(false))
  }, { width: 120, height: 30 })
})

it('shows a daemon failure instead of fabricating an empty successful inbox', () =>
  openRuns(async () => ({ ok: false, error: 'History storage unavailable' }), async ({ screen }) => { expectFrame(screen, ['History storage unavailable']) }, { width: 100, height: 25 }))

it('shows unresolved reaction cleanup and its limits separately from the watch outcome', () => {
  const watch = { ...row, kind: 'monitor', state: 'succeeded' }
  return openRuns(async m => m === 'run.list' ? { ok: true, runs: [watch] } : { ok: true, run: {
    ...watch, output: 'error: compiler failed',
    reaction_health: { state: 'awaiting-cleanup', attempts: 2, maxReactions: 3, pendingEvents: 4, lastError: 'provider unavailable', usage: { inputTokens: 120, outputTokens: 30, complete: false } },
  } }, async ({ screen }) => {
    expectFrame(screen, ['awaiting-cleanup', '2/3 attempts', '4 queued events', 'provider unavailable', '120 input', 'incomplete usage'])
  }, { width: 160, height: 40 })
})

it('pages older results and resets the cursor when the scope changes', () => {
  const first = Array.from({ length: 100 }, (_, i) => ({ ...row, id: `run-${i}`, startedAt: 200 - i }))
  return openRuns(async (m, p) => m === 'run.list'
    ? { ok: true, runs: p?.before_id ? [{ ...row, id: 'older', title: 'Older result' }] : first, has_more: !p?.before_id }
    : { ok: true, run: { ...row, id: p?.run_id, output: 'Output' } }, async ({ screen, rpc }) => {
    await pressKey(screen, 'n'); await settle(screen)
    expect(rpc).toHaveBeenCalledWith('run.list', expect.objectContaining({ before_id: 'run-99', before_started_at: 101 }))
    await waitForFrame(screen, 'Older result'); expectFrame(screen, ['Page 2'])
    await pressKey(screen, 'w'); await settle(screen); expectFrame(screen, ['Page 1'])
    expect(rpc.mock.calls.filter(([m]) => m === 'run.list').at(-1)?.[1]).not.toHaveProperty('before_id')
  })
})

it('passes kind and state filters to the daemon rather than filtering only the current page', () =>
  openRuns(async (m, p) => m === 'run.list'
    ? { ok: true, runs: [{ ...row, title: p?.state === 'failed' ? 'Old failure' : 'Recent result' }], has_more: false }
    : { ok: true, run: { ...row, output: 'Output' } }, async ({ screen, rpc }) => {
    await pressKeys(screen, ['k', 's', 's']); await settle(screen)
    expect(rpc).toHaveBeenLastCalledWith(expect.any(String), expect.any(Object))
    const req = rpc.mock.calls.filter(([m]) => m === 'run.list').at(-1)?.[1]
    expect(req).toMatchObject({ kind: 'agent', state: 'failed' })
    expect(req).not.toHaveProperty('before_id')
    await waitForFrame(screen, 'Old failure'); expectFrame(screen, ['S failed'])
  }))

it('shows daemon-provided cancellation and submits the inspected revision', () => {
  const active = { ...row, state: 'running', cancel_label: 'Stop process', output: 'Building' }
  return openRuns(async m => m === 'run.list' ? { ok: true, runs: [active] } : m === 'run.cancel' ? { ok: false, error: 'Run changed; refresh before cancelling' } : { ok: true, run: active }, async ({ screen, rpc }) => {
    expectFrame(screen, ['X · Stop process'])
    await pressKey(screen, 'x'); await settle(screen)
    expect(rpc).toHaveBeenCalledWith('run.cancel', { run_id: row.id, revision: row.revision, scope: 'workspace' })
    expectFrame(screen, ['Run changed'])
  })
})

it('keeps an inspection failure visible through successful list polling and clears it after retry', () => withFakeTimers(async () => {
  let available = false, lists = 0
  await openRuns(async m => {
    if (m === 'run.list') { lists++; return { ok: true, runs: [row] } }
    if (!available) throw new Error('Result storage unavailable')
    return { ok: true, run: { ...row, output: 'Recovered result' } }
  }, async ({ screen }) => {
    expectFrame(screen, ['Result storage unavailable'])
    await advanceTimers(screen, 2000); expect(lists).toBeGreaterThan(1)
    expectFrame(screen, ['Result storage unavailable'])
    available = true; await pressKey(screen, 'r'); await settle(screen)
    expectFrame(screen, ['Recovered result'], ['Result storage unavailable'])
  }, { width: 120, height: 30 })
}))

it.each([true, false])('renders historical schedule usage with completeness %s', complete => {
  const schedule = { ...row, kind: 'schedule' }
  return openRuns(async m => m === 'run.list' ? { ok: true, runs: [schedule] } : { ok: true, run: { ...schedule, output: 'Saved evidence', tokenUsage: { input_tokens: 123, output_tokens: 45, complete } } }, async ({ screen }) => {
    expectFrame(screen, ['123 input'])
    expect(frameText(screen).includes('some usage unavailable')).toBe(!complete)
  }, { width: 160, height: 40 })
})

it.each([[220, 65], [40, 18]])('shows upcoming workspace jobs and opens schedule management at %ix%i', (width, height) =>
  openRuns(async () => ({ ok: true, runs: [], upcoming_total: 1, upcoming: [{ id: 'job', title: 'Review builds', next_run_at: '2099-01-01T09:00:00Z', timezone: 'UTC', execution_state: 'idle' }] }), async ({ screen }) => {
    expectFrame(screen, ['Scheduled next', '2099-01-01'])
    await pressKey(screen, 't')
    expect(getOverlayState().schedules).toBe(true); expect(getOverlayState().runs).toBe(false)
  }, { width, height }))

it.each([[220, 65], [40, 18]])('shows session attention and returns to chat without approving at %ix%i', (width, height) => {
  const close = vi.fn()
  return openRuns(async () => ({ ok: true, runs: [], attention_total: 1, attention: [{ id: 'approval', kind: 'approval', title: 'Write report' }] }), async ({ screen, rpc }) => {
    expectFrame(screen, ['Session attention', 'Write report'])
    await pressKey(screen, 'e')
    expect(close).toHaveBeenCalledOnce()
    expect(rpc.mock.calls.every(call => call[0] === 'run.list')).toBe(true)
  }, { width, height, onClose: close })
})
