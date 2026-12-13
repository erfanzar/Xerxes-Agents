// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act, useState } from 'react'
import { expect, it, vi } from 'vitest'
import type { GatewayRpc } from '../app/interfaces.js'
import { readRunEvents } from '../lib/runEvents.js'
import { RunEvents } from '../opentui/runEvents.js'
import { RunOverlay } from '../opentui/runOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, makeDeferred, pressEscape, pressKey, settle, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const event = (sequence: number) => ({ sequence, text: `Compiler evidence ${sequence}\nsource/path.ts:42`, at: 1789473976000 + sequence })

it.each([
  { events: [event(2), event(1)], next_cursor: 1, has_more: false },
  { events: [event(1)], next_cursor: 9, has_more: true },
  { events: [], next_cursor: 0, has_more: true },
  { events: [{ ...event(1), text: 3 }], next_cursor: 1, has_more: false },
])('rejects invalid evidence pages without silently advancing (%j)', async page => {
  await expect(readRunEvents(vi.fn(async () => ({ ok: true, ...page })) as unknown as GatewayRpc, 'run', 'workspace')).rejects.toThrow('Invalid run event')
})

it.each([[140, 40], [80, 28], [40, 18]])('pages events and returns after errors at %ix%i', async (width, height) => {
  let fail = true
  const close = vi.fn()
  await withGateway(<RunEvents t={DARK_THEME} runId="run" title="Compile project" scope="workspace" onClose={close} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'Compiler evidence 1'); expectFrame(screen, ['Esc back'])
    await pressKey(screen, 'n'); await waitForFrame(screen, 'Disconnected'); expectFrame(screen, ['Page 1', 'Compiler evidence 1'])
    fail = false; await pressKey(screen, 'r'); await waitForFrame(screen, 'Compiler evidence 21'); expectFrame(screen, ['Page 2'])
    await pressKey(screen, 'p'); await waitForFrame(screen, 'Page 1')
    await pressKey(screen, 'r'); expect(rpc).toHaveBeenLastCalledWith('run.events', { run_id: 'run', scope: 'workspace', after_sequence: 0, limit: 20 })
    await pressEscape(screen); await waitForCond(() => expect(close).toHaveBeenCalledOnce())
    expect(rpc.mock.calls.every(([m]) => m === 'run.events')).toBe(true)
  }, {
    width, height,
    rpc: async (_, p) => {
      if (p?.after_sequence === 20 && fail) return { ok: false, error: 'Disconnected. Reconnect and retry.' }
      const s = Number(p?.after_sequence)
      return { ok: true, events: s ? [event(21)] : Array.from({ length: 20 }, (_, i) => event(i + 1)), next_cursor: s ? 21 : 20, has_more: !s }
    },
  })
})

it('ignores an old request after switching runs and shows the genuine empty state', async () => {
  const old = makeDeferred<unknown>()
  let switchRun!: (id: string) => void
  function Harness() { const [id, setId] = useState('old'); switchRun = setId; return <RunEvents t={DARK_THEME} runId={id} title={id} scope="workspace" onClose={() => {}} /> }
  await withGateway(<Harness />, async ({ screen }) => {
    act(() => switchRun('new')); await waitForFrame(screen, 'No saved events.')
    old.resolve({ ok: true, events: [event(1)], next_cursor: 1, has_more: false }); await settle(screen)
    expectFrame(screen, [], ['Compiler evidence'])
  }, { width: 80, height: 24, rpc: (_, p) => p?.run_id === 'old' ? old.promise : Promise.resolve({ ok: true, events: [], next_cursor: 0, has_more: false }) })
})

it('opens events from Runs and Escape returns to the selected result without acknowledging', async () => {
  const row = { id: 'run', title: 'Selected build', ownerSessionId: 'owner', kind: 'monitor', state: 'succeeded', revision: 2, unread: true, startedAt: 1, workspace: '/repo', sourceId: 'watch' }
  const close = vi.fn()
  await withGateway(<RunOverlay t={DARK_THEME} onClose={close} />, async ({ screen, rpc }) => {
    await waitForFrame(screen, 'Output tail'); await pressKey(screen, 'v'); await waitForFrame(screen, 'Compiler evidence 1')
    await pressEscape(screen); await waitForFrame(screen, 'Output tail')
    expect(close).not.toHaveBeenCalled(); expect(rpc.mock.calls.some(([m]) => m === 'run.acknowledge')).toBe(false)
  }, {
    width: 110, height: 35,
    rpc: async m => m === 'run.list' ? { ok: true, runs: [row] } : m === 'run.events' ? { ok: true, events: [event(1)], next_cursor: 1, has_more: false } : { ok: true, run: { ...row, output: 'Output tail' } },
  })
})
