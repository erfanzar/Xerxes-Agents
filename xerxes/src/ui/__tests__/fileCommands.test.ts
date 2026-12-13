// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it, vi } from 'vitest'
import { findSlashCommand } from '../app/slash/registry.js'
import { getOverlayState } from '../app/overlayStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'

const run = (name: string, args: string, ctx: unknown) => findSlashCommand(name)!.run(args, ctx as never, name)
const wait = (fn: () => void) => vi.waitFor(fn, { interval: 2 })
const mkCtx = (rpc: ReturnType<typeof vi.fn>, extra: Record<string, unknown> = {}) => {
  const page = vi.fn(), error = vi.fn()
  return { page, error, ctx: { gateway: { rpc }, guarded: (fn: unknown) => fn, guardedErr: error, transcript: { page, sys: vi.fn() }, ...extra } }
}

it('pages scoped search results and preserves index coverage warnings', async () => {
  const rpc = vi.fn().mockResolvedValueOnce({ ok: true, results: [{ session_id: 'one', message_index: 4, role: 'assistant', excerpt: 'found this', title: 'Saved work' }], stats: { unrecognized_messages: 2 } }).mockRejectedValueOnce(new Error('offline'))
  const { page, error, ctx } = mkCtx(rpc)
  run('search', '--session one --limit 3 found', ctx); await wait(() => expect(page).toHaveBeenCalled())
  expect(rpc).toHaveBeenCalledWith('session.search', { query: 'found', limit: 3, session_id: 'one' })
  expect(page.mock.calls[0]![0]).toContain('/resume one'); expect(page.mock.calls[0]![0]).toContain('2 messages could not be indexed')
  run('search', 'found', ctx); await wait(() => expect(error).toHaveBeenCalled())
})
it('opens full prior-turn output independently of the current tool record', () => {
  resetTurnState()
  try {
    patchTurnState({ toolRecords: { current: { name: 'ReadFile', result: 'current result' } } })
    const page = vi.fn(), full = `first\n${'x'.repeat(1000)}\nlast`
    run('tool-output', 'old', { local: { getHistoryItems: () => [{ toolRecords: { old: { name: 'Exec', result: full } } }] }, transcript: { page, sys: vi.fn() } })
    expect(page.mock.calls[0]![0]).toContain(full); expect(page.mock.calls[0]![0]).not.toContain('current result')
  } finally { resetTurnState() }
})
it('previews numbered multiline text, reports truncation, and propagates read errors', async () => {
  const rpc = vi.fn().mockResolvedValueOnce({ ok: true, path: 'deep/file.txt', content: 'one\n\nthree', truncated: true }).mockRejectedValueOnce(new Error('outside workspace'))
  const { page, error, ctx } = mkCtx(rpc)
  run('file', 'deep/file.txt', ctx); await wait(() => expect(page).toHaveBeenCalled())
  expect(page.mock.calls[0]![0]).toContain('1  one\n2  \n3  three'); expect(page.mock.calls[0]![0]).toContain('128 KiB')
  run('file', '../outside', ctx); await wait(() => expect(error).toHaveBeenCalled()); expect(page).toHaveBeenCalledTimes(1)
})
it('requires confirmation, refuses a stale session, and reports partial recorded-edit failures', async () => {
  let stale = false
  const rpc = vi.fn().mockResolvedValue({ ok: false, results: [{ path: '/a', ok: true, reverted: 2 }, { path: '/b', ok: false, error: 'file changed' }] })
  const { page, ctx } = mkCtx(rpc, { sid: 'session-a', stale: () => stale })
  run('undo-edits', '--all', ctx); expect(rpc).not.toHaveBeenCalled()
  const confirm = getOverlayState().confirm!
  stale = true; confirm.onConfirm(); expect(rpc).not.toHaveBeenCalled()
  stale = false; confirm.onConfirm(); await wait(() => expect(page).toHaveBeenCalled())
  expect(rpc).toHaveBeenCalledWith('changes.undo', { session_id: 'session-a', path: '' })
  expect(page.mock.calls[0]![0]).toContain('/a: 2 edits reversed'); expect(page.mock.calls[0]![0]).toContain('/b: file changed')
})
