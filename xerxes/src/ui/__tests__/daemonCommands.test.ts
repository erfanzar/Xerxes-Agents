// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it, vi } from 'vitest'
import { findSlashCommand } from '../app/slash/registry.js'
import { getOverlayState } from '../app/overlayStore.js'

const wait = (fn: () => void) => vi.waitFor(fn, { interval: 2 })
const mkCtx = (rpc: ReturnType<typeof vi.fn>, stale: () => boolean, extra: Record<string, unknown> = {}) => {
  const page = vi.fn(), sys = vi.fn(), error = vi.fn()
  return { page, sys, error, ctx: { gateway: { rpc }, stale, guarded: (fn: unknown) => fn, guardedErr: error, transcript: { page, sys }, ...extra } as never }
}

it('makes global restart explicit, rejects stale confirmation, and preserves busy work', async () => {
  let stale = false
  const rpc = vi.fn().mockResolvedValueOnce({ ok: false, busy: true }).mockRejectedValueOnce(new Error('offline'))
  const { sys, error, ctx } = mkCtx(rpc, () => stale)
  findSlashCommand('restart')!.run('', ctx, 'restart'); expect(rpc).not.toHaveBeenCalled()
  stale = true; getOverlayState().confirm!.onConfirm(); expect(rpc).not.toHaveBeenCalled()
  stale = false; getOverlayState().confirm!.onConfirm()
  await wait(() => expect(sys).toHaveBeenCalledWith(expect.stringContaining('Nothing was stopped')))
  expect(rpc).toHaveBeenCalledWith('runtime.restart_if_idle', { requested_by: '/daemon restart in a TUI' })
  getOverlayState().confirm!.onConfirm(); await wait(() => expect(error).toHaveBeenCalled())
})
it('exposes daemon identity and confirms shutdown of all workspaces', async () => {
  const rpc = vi.fn().mockResolvedValueOnce({ ok: true, pid: 123, daemon_protocol: 35, daemon_build_id: 'test', runtime_ready: true, active_subagents: 8 }).mockResolvedValueOnce({ ok: true })
  const die = vi.fn(), { page, ctx } = mkCtx(rpc, () => false, { session: { die } })
  findSlashCommand('daemon')!.run('status', ctx, 'daemon')
  await wait(() => expect(page).toHaveBeenCalledWith(expect.stringContaining('active subagents: 8'), 'Daemon'))
  findSlashCommand('daemon')!.run('stop', ctx, 'daemon')
  expect(rpc).toHaveBeenCalledTimes(1); expect(getOverlayState().confirm!.detail).toContain('every workspace')
  getOverlayState().confirm!.onConfirm()
  await wait(() => expect(rpc).toHaveBeenCalledWith('shutdown', { requested_by: '/daemon stop in a TUI' }))
  await wait(() => expect(die).toHaveBeenCalledOnce())
})
