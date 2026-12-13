// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { expect, it, vi } from 'vitest'
import { ScheduleForm } from '../opentui/scheduleForm.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressKeys, settle, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const BASE_PAYLOAD = {
  timezone: 'UTC', missed_run_policy: 'coalesce', misfire_grace_seconds: 300, deliver: 'none', recipient: '',
  max_model_calls: null, max_runs: null, expires_at: null, target: 'independent', timeout_seconds: 300, max_retries: 3,
}
const NEXT_RUN = '2099-01-01T09:00:00.000Z'
const okRpc = (id: string) => vi.fn(async () => ({ ok: true, job: { id }, next_run_at: NEXT_RUN }))
const mountForm = (
  rpc: (...args: any[]) => any,
  props: Partial<React.ComponentProps<typeof ScheduleForm>> = {},
  size: { width?: number; height?: number } = {},
) => (fn: Parameters<typeof withGateway>[1]) =>
  withGateway(<ScheduleForm onClose={() => {}} onSaved={() => {}} t={DARK_THEME} {...props} />, fn, { rpc, ...size })

it('previews timing without saving and ignores obsolete responses', async () => {
  vi.useFakeTimers()
  try {
    let resolveOld!: (v: unknown) => void
    const rpc = vi.fn().mockImplementationOnce(() => new Promise(r => { resolveOld = r }))
      .mockResolvedValue({ ok: false, error: 'Enter a future ISO time' })
    await mountForm(rpc)(async ({ screen }) => {
      await act(async () => { await vi.advanceTimersByTimeAsync(350) })
      expect(rpc).toHaveBeenCalledWith('schedule.preview', { timezone: 'UTC', schedule: '0 9 * * *' })
      await pressKeys(screen, ['TAB', { arrow: 'right' }])
      await act(async () => { await vi.advanceTimersByTimeAsync(350) })
      await settle(screen)
      expectFrame(screen, ['Enter a future ISO time'])
      await act(async () => resolveOld({ ok: true, next_run_at: NEXT_RUN }))
      await settle(screen)
      expectFrame(screen, ['Paused · enable when ready'], ['2099-01-01'])
      expect(rpc.mock.calls.every(c => c[0] === 'schedule.preview')).toBe(true)
    })
  } finally { vi.useRealTimers() }
})

it('shows the next eligible UTC instant before saving', async () => {
  vi.useFakeTimers()
  try {
    const rpc = vi.fn(async () => ({ ok: true, next_run_at: NEXT_RUN }))
    await mountForm(rpc)(async ({ screen }) => {
      await act(async () => { await vi.advanceTimersByTimeAsync(350) })
      await settle(screen)
      expectFrame(screen, [NEXT_RUN])
    })
  } finally { vi.useRealTimers() }
})

it.each([[150, 40], [40, 18]])('creates a paused schedule at %ix%i', async (width, height) => {
  const saved = vi.fn(), rpc = okRpc('created')
  await mountForm(rpc, { onSaved: saved }, { width, height })(async ({ screen }) => {
    await pressKeys(screen, [{ type: 'Review changes' }, 'END', 'RETURN'])
    expect(saved).not.toHaveBeenCalled()
    await pressKeys(screen, [{ type: 'Report findings' }, 'CTRL+s'])
    await waitForCond(() => expect(saved).toHaveBeenCalledWith('created'))
    expect(rpc).toHaveBeenCalledWith('schedule.create', { ...BASE_PAYLOAD, prompt: 'Review changes\nReport findings', schedule: '0 9 * * *', paused: true })
  })
})

it('retains an edited prompt after stale revision rejection', async () => {
  const saved = vi.fn(), rpc = vi.fn(async () => ({ ok: false, error: 'Schedule changed; refresh before editing' }))
  await mountForm(rpc, { onSaved: saved, initial: { id: 'job', revision: 'old', prompt: 'Review', schedule: '0 8 * * *', timezone: 'America/New_York', paused: false } })(async ({ screen }) => {
    await pressKeys(screen, ['CTRL+s'])
    await waitForFrame(screen, 'Schedule changed')
    expectFrame(screen, ['Review'])
    expect(saved).not.toHaveBeenCalled()
    expect(rpc).toHaveBeenCalledWith('schedule.update', { ...BASE_PAYLOAD, timezone: 'America/New_York', schedule_id: 'job', revision: 'old', prompt: 'Review', schedule: '0 8 * * *', paused: false })
  })
})

it('edits an interval schedule without converting its timing mode', async () => {
  const saved = vi.fn(), rpc = okRpc('interval')
  await mountForm(rpc, { onSaved: saved, initial: { id: 'interval', revision: 'v1', prompt: 'Watch build', schedule: '', interval_seconds: 30, paused: true } })(async ({ screen }) => {
    expectFrame(screen, ['Interval seconds: 30'])
    await pressKeys(screen, ['CTRL+s'])
    await waitForCond(() => expect(saved).toHaveBeenCalledWith('interval'))
    expect(rpc).toHaveBeenCalledWith('schedule.update', { ...BASE_PAYLOAD, schedule_id: 'interval', revision: 'v1', prompt: 'Watch build', interval_seconds: 30, paused: true })
  })
})

it('lets the keyboard select and edit the recurring timezone', async () => {
  const rpc = okRpc('zone')
  await mountForm(rpc, { initial: { id: 'zone', revision: 'v1', prompt: 'Review', schedule: '0 9 * * *', timezone: '', paused: true } }, { width: 150, height: 40 })(async ({ screen }) => {
    await pressKeys(screen, ['TAB:6'])
    expectFrame(screen, ['> Recurring timezone:'])
    await pressKeys(screen, [{ type: 'Asia/Tokyo' }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ timezone: 'Asia/Tokyo', schedule: '0 9 * * *' })))
  })
})

it('loads and saves the selected missed-run policy using the keyboard', async () => {
  const saved = vi.fn(), rpc = okRpc('policy')
  await mountForm(rpc, { onSaved: saved, initial: { id: 'policy', revision: 'v1', prompt: 'Review', schedule: '0 9 * * *', paused: true, missed_run_policy: 'skip', misfire_grace_seconds: 45 } })(async ({ screen }) => {
    expectFrame(screen, ['Missed runs: Skip overdue occurrences', 'Lateness allowance seconds: 45'])
    await pressKeys(screen, ['TAB:7', { arrow: 'right' }])
    expectFrame(screen, ['Missed runs: Run once after returning'])
    await pressKeys(screen, ['RETURN'])
    await waitForCond(() => expect(saved).toHaveBeenCalledWith('policy'))
    expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ missed_run_policy: 'coalesce', misfire_grace_seconds: 45 }))
  })
})

it.each([[110, 35], [40, 18]])('selects a configured delivery channel and saves its recipient at %ix%i', async (width, height) => {
  const saved = vi.fn()
  const rpc = vi.fn(async (method: string) => method === 'schedule.options'
    ? { ok: true, destinations: [{ name: 'none', enabled: true }, { name: 'disabled', enabled: false }, { name: 'recording', enabled: true }] }
    : { ok: true, job: { id: 'delivery' }, next_run_at: NEXT_RUN })
  await mountForm(rpc, { onSaved: saved, initial: { id: 'delivery', revision: 'v1', prompt: 'Review', schedule: '0 9 * * *', paused: true } }, { width, height })(async ({ screen }) => {
    await pressKeys(screen, ['TAB:9'])
    await waitForFrame(screen, 'recording')
    await pressKeys(screen, [{ arrow: 'down' }])
    expectFrame(screen, ['Delivery channel: recording'])
    await pressKeys(screen, ['TAB', { type: 'room-42' }, 'RETURN'])
    await waitForCond(() => expect(saved).toHaveBeenCalledWith('delivery'))
    expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ deliver: 'recording', recipient: 'room-42', paused: true }))
    await pressKeys(screen, ['SHIFT+TAB', { arrow: 'up' }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ deliver: 'none', recipient: '' })))
  })
})

it.each(['max_model_calls', 'max_runs', 'expires_at'] as const)('saves and removes %s without changing other settings', async limit => {
  const rpc = okRpc('limited')
  await mountForm(rpc, { initial: { id: 'limited', revision: 'v1', prompt: 'Review', schedule: '0 9 * * *', paused: true } }, { width: 80, height: 18 })(async ({ screen }) => {
    const backTabs = limit === 'expires_at' ? 4 : limit === 'max_runs' ? 5 : 6
    await pressKeys(screen, [`SHIFT+TAB:${backTabs}`])
    if (limit !== 'expires_at') {
      await pressKeys(screen, [{ type: '10x' }, 'TAB', 'RETURN'])
      expectFrame(screen, ['1 to 10000'])
      expect(rpc).not.toHaveBeenCalledWith('schedule.update', expect.anything())
      await pressKeys(screen, ['END', 'BACKSPACE:3'])
    }
    const val = limit === 'expires_at' ? '2099-01-01T00:00:00Z' : '3'
    await pressKeys(screen, [{ type: val }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ [limit]: limit === 'expires_at' ? val : 3 })))
    await waitForFrame(screen, f => !f.includes('Saving…'))
    await pressKeys(screen, [`BACKSPACE:${limit === 'expires_at' ? 20 : 1}`, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ [limit]: null })))
  })
})

it('selects a bounded follow-up in this conversation', async () => {
  const rpc = okRpc('followup')
  await mountForm(rpc, { initial: { id: 'followup', revision: 'v1', prompt: 'Check back', schedule: '', interval_seconds: 60, paused: true, max_runs: 3, expires_at: '2099-01-01T00:00:00Z' } }, { width: 80, height: 18 })(async ({ screen }) => {
    await pressKeys(screen, ['SHIFT+TAB:3', { arrow: 'right' }])
    expectFrame(screen, ['This conversation'])
    await pressKeys(screen, ['RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ target: 'session', max_runs: 3, expires_at: '2099-01-01T00:00:00Z' })))
  })
})

it('creates a paused conversation loop with explicit bounded defaults', async () => {
  const rpc = okRpc('loop'), before = Date.now()
  await mountForm(rpc, { followup: true }, { width: 80, height: 18 })(async ({ screen }) => {
    await pressKeys(screen, [{ type: 'Check deployment' }, 'CTRL+s'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.create', expect.objectContaining({ target: 'session', paused: true, interval_seconds: 600, max_runs: 10, prompt: 'Check deployment' })))
    const req = (rpc.mock.calls as unknown as Array<[string, Record<string, unknown>]>).find(c => c[0] === 'schedule.create')![1]
    expect(Date.parse(String(req.expires_at))).toBeGreaterThanOrEqual(before + 86_400_000)
    expect(Date.parse(String(req.expires_at))).toBeLessThanOrEqual(Date.now() + 86_400_000)
  })
})

it.each([[220, 65], [40, 18]])('edits and clears a follow-up stop condition at %ix%i', async (width, height) => {
  const rpc = okRpc('check')
  await mountForm(rpc, { initial: { id: 'check', revision: 'v1', prompt: 'Check deployment', schedule: '', paused: true, interval_seconds: 60, target_session_id: 'owner', max_runs: 3, expires_at: '2099-01-01T00:00:00Z', stop_condition: 'Healthy' } }, { width, height })(async ({ screen }) => {
    await pressKeys(screen, ['SHIFT+TAB:2'])
    expectFrame(screen, ['Stop condition'])
    await pressKeys(screen, ['END', 'BACKSPACE:7', 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ stop_condition: null, target: 'session' })))
    await waitForFrame(screen, f => !f.includes('Saving…'))
    await pressKeys(screen, [{ type: 'All checks pass' }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ stop_condition: 'All checks pass' })))
  })
})

it.each([[220, 65], [40, 18]])('edits, validates and clears the lifetime token threshold at %ix%i', async (width, height) => {
  const rpc = okRpc('budget')
  await mountForm(rpc, { initial: { id: 'budget', revision: 'v1', prompt: 'Check', schedule: '', paused: true, max_total_tokens: 100 } }, { width, height })(async ({ screen }) => {
    await pressKeys(screen, ['SHIFT+TAB'])
    expectFrame(screen, ['Lifetime token'])
    await pressKeys(screen, ['END', 'BACKSPACE:3', { type: 'bad' }, 'RETURN'])
    expect(rpc.mock.calls.some(c => (c as unknown[])[0] === 'schedule.update')).toBe(false)
    await pressKeys(screen, ['BACKSPACE:3', 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ max_total_tokens: null })))
    await waitForFrame(screen, f => !f.includes('Saving…'))
    await pressKeys(screen, [{ type: '250' }, 'RETURN'])
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith('schedule.update', expect.objectContaining({ max_total_tokens: 250 })))
  })
})
