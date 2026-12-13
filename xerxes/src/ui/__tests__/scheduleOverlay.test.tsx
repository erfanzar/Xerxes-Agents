// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, expect, it, vi } from 'vitest'
import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { ScheduleOverlay } from '../opentui/scheduleOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, makeDeferred, pressEscape, pressKey, pressKeys, type RenderScreen, type RpcFn, settle, typeText, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const job = { id: 'daily', prompt: 'Review changes', schedule: '0 9 * * *', paused: false, execution_state: 'idle', next_run_at: '2026-09-06T09:00:00Z', metadata: { delivery_state: 'failed', delivery_error: 'Destination offline' } }
const withSched = (rpc: RpcFn, fn: (screen: RenderScreen, spy: ReturnType<typeof vi.fn>) => Promise<void>, width = 120, height = 30, followupsOnly = false) =>
  withGateway(<ScheduleOverlay t={DARK_THEME} {...(followupsOnly ? { followupsOnly } : {})} />, ({ screen, rpc: spy }) => fn(screen, spy), { width, height, rpc })
afterEach(() => resetOverlayState())

it('opens a bounded schedule editor with grouped settings and a separate preview on a large terminal', () =>
  withSched(async () => ({ ok: true, jobs: [], next_run_at: '2099-01-01T09:00:00.000Z' }), async (screen, rpc) => {
    await pressKey(screen, 'n')
    const frame = expectFrame(screen, ['01  TASK & TIMING', '04  BUDGET & LIFETIME', 'EDIT · 1/17', 'RUN PREVIEW'], ['╭'])
    expect(frame.split('\n').findIndex(line => line.includes('New schedule'))).toBeGreaterThanOrEqual(0)
    await typeText(screen, 'Review the repository'); await pressKey(screen, 'TAB', { shift: true }); expectFrame(screen, ['EDIT · 17/17'])
    await pressKey(screen, 'TAB'); expectFrame(screen, ['Review the repository'])
    await pressEscape(screen); await waitForFrame(screen, 'Discard changes?')
    await pressKey(screen, 'y'); await waitForFrame(screen, 'Schedules · current workspace')
    expect(rpc.mock.calls.some(([m]) => m === 'schedule.create')).toBe(false)
  }, 220, 65))

it.each([[220, 65], [110, 35], [60, 24], [40, 18]])('renders schedules at %ix%i', (width, height) =>
  withSched(async () => ({ ok: true, jobs: [job] }), async screen => {
    expectFrame(screen, ['Review changes', 'P pause/resume', 'Esc', ...(width >= 100 ? ['Destination offline'] : [])])
  }, width, height))

it('keeps cancellation accessible while a manual run is pending and restores overlay state', async () => {
  patchOverlayState({ schedules: true }); resetFlowOverlays(); expect(getOverlayState().schedules).toBe(true)
  const pending = makeDeferred<{ ok: boolean }>()
  await withSched(async m => m === 'schedule.list' ? { ok: true, jobs: [job] } : m === 'schedule.run' ? pending.promise : { ok: true }, async (screen, rpc) => {
    await pressKey(screen, 'g'); expect(rpc).not.toHaveBeenCalledWith('schedule.run', { schedule_id: 'daily' })
    await pressKeys(screen, ['y', 'x']); expect(rpc).not.toHaveBeenCalledWith('schedule.cancel', { schedule_id: 'daily' })
    await pressKey(screen, 'RETURN'); expect(rpc).toHaveBeenCalledWith('schedule.cancel', { schedule_id: 'daily' })
    pending.resolve({ ok: true }); await settle(screen)
    await pressKey(screen, 'p'); expect(rpc).toHaveBeenCalledWith('schedule.pause', { schedule_id: 'daily' })
    await pressEscape(screen); await waitForCond(() => expect(getOverlayState().schedules).toBe(false))
  })
})

it('opens selected schedule history and returns to schedules on Escape', async () => {
  patchOverlayState({ schedules: true })
  await withSched(async m => m === 'schedule.list' ? { ok: true, jobs: [job] } : { ok: true, runs: [] }, async (screen, rpc) => {
    await pressKey(screen, 'h'); await waitForFrame(screen, 'Schedule history')
    expect(rpc).toHaveBeenCalledWith('run.list', { unread_only: false, scope: 'workspace', source_id: 'daily', kind: 'schedule' })
    await pressEscape(screen); await waitForFrame(screen, 'Schedules · current workspace'); expect(getOverlayState().schedules).toBe(true)
  })
})

it('explains uncertain execution before offering resume', async () => {
  let recoveryRequired = false
  await withSched(async () => ({ ok: true, jobs: [{ ...job, paused: true, metadata: { execution_recovery_required: recoveryRequired } }] }), async (screen, rpc) => {
    expectFrame(screen, [], ['may execute again']); recoveryRequired = true
    await pressKey(screen, 'p'); await waitForFrame(screen, 'may execute again')
    await pressKeys(screen, ['CTRL+y', 'META+y']); expect(rpc).not.toHaveBeenCalledWith('schedule.resume', { schedule_id: 'daily' })
    await pressKey(screen, 'y'); expect(rpc).toHaveBeenCalledWith('schedule.resume', { schedule_id: 'daily' })
  }, 150, 40)
})

it('labels partial token usage instead of presenting it as an exact total', () =>
  withSched(async () => ({ ok: true, jobs: [{ ...job, metadata: { token_usage: { input_tokens: 8, output_tokens: 3, complete: false } } }] }), async screen => {
    expectFrame(screen, ['8 input', 'some usage unavailable'])
  }, 160, 40))

it.each([[220, 65], [40, 18]])('opens scoped follow-ups and a bounded new draft at %ix%i', async (width, height) => {
  patchOverlayState({ loops: true }); resetFlowOverlays(); expect(getOverlayState().loops).toBe(true)
  await withSched(async () => ({ ok: true, jobs: [], destinations: [], next_run_at: '2099-01-01T00:00:00Z' }), async (screen, rpc) => {
    expect(rpc).toHaveBeenCalledWith('schedule.list', { scope: 'session' }); expectFrame(screen, ['Follow-ups'])
    await pressKey(screen, 'n'); expectFrame(screen, ['New conversation follow-up'])
    await pressEscape(screen); expect(getOverlayState().loops).toBe(true); await waitForFrame(screen, 'Follow-ups')
    await pressEscape(screen); await waitForCond(() => expect(getOverlayState().loops).toBe(false))
  }, width, height, true)
})

it('opens a template as a paused editable draft without creating a job on selection or cancel', () =>
  withSched(async () => ({ ok: true, jobs: [], next_run_at: '2099-01-01T09:00:00.000Z' }), async (screen, rpc) => {
    await pressKey(screen, 'b'); expectFrame(screen, ['Morning briefing'])
    await pressKey(screen, 'RETURN'); expectFrame(screen, ['Weekdays at 09:00 (UTC)', 'Summarize recent changes', 'Paused'])
    await pressEscape(screen); expect(rpc.mock.calls.some(([m]) => m === 'schedule.create')).toBe(false)
  }, 140, 42))
