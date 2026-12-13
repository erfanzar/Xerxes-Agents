// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { FileMonitorChange, FileMonitorSource } from '../src/runtime/fileMonitorSource.js'
import { ReactionMailbox } from '../src/runtime/reactionMailbox.js'
import { RunHistory } from '../src/runtime/runHistory.js'
import { TerminalMonitors } from '../src/runtime/terminalMonitors.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import { registerMonitorTools } from '../src/tools/monitorTools.js'
import { waitUntil } from './support/tempWorkspace.js'

function fixture() {
  const history = new RunHistory(':memory:'), events: string[] = [], errors: unknown[] = []
  const subs: Array<{ change: (e: FileMonitorChange) => void; error: (e: unknown) => void; closed: boolean }> = []
  const source: FileMonitorSource = { async open(workspace, path, change, error, signal) { signal?.throwIfAborted(); const item = { change, error, closed: false }; subs.push(item); return { workspace, path: `${workspace}/${path}`, close: () => { item.closed = true } } } }
  const monitors = new TerminalMonitors(new TerminalRegistry(), history, (_w, e) => events.push(e.text), e => errors.push(e), undefined, { source, resolveWorkspace: o => `/repo/${o}` })
  return { history, monitors, subs, events, errors, close() { monitors.close(); history.close() } }
}

test('file watches retain bounded events, isolate owners, and detach at the event limit', async () => {
  const f = fixture()
  try {
    const watch = await f.monitors.startFile('owner', { path: 'build.log', maxEvents: 2 })
    expect(watch.source).toEqual({ kind: 'file', path: '/repo/owner/build.log', workspace: '/repo/owner' }); expect(f.events).toEqual([])
    const s = f.subs[0]!
    s.change({ identity: 'changed:1', text: 'changed' }); s.change({ identity: 'changed:1', text: 'duplicate' }); s.change({ identity: 'deleted:1', text: 'deleted' }); s.change({ identity: 'recreated:2', text: 'late event' }); s.error(new Error('late error'))
    expect(f.events).toEqual(['changed', 'deleted']); expect([f.monitors.inspect('owner', watch.id).state, s.closed]).toEqual(['limit-reached', true])
    expect(f.history.events('owner', watch.id).events.map(e => e.text)).toEqual(f.events)
    expect(() => f.monitors.inspect('other', watch.id)).toThrow('Unknown monitor'); expect(() => f.monitors.stop('other', watch.id)).toThrow('Unknown monitor')
    expect([f.monitors.list('other'), f.errors]).toEqual([[], []])
  } finally { f.close() }
})

test('file watch failures and expiry release sources and retain their outcomes', async () => {
  const f = fixture()
  try {
    const failed = await f.monitors.startFile('owner', { path: 'a' }); f.subs[0]!.error(new Error('parent replaced'))
    expect([f.monitors.inspect('owner', failed.id).state, f.history.inspect('owner', failed.id)?.error, f.subs[0]!.closed]).toEqual(['failed', 'parent replaced', true])
    const expiring = await f.monitors.startFile('owner', { path: 'b', durationMs: 100 })
    await waitUntil(() => f.monitors.inspect('owner', expiring.id).state === 'expired', 500, 5)
    expect([f.monitors.inspect('owner', expiring.id).state, f.subs[1]!.closed]).toEqual(['expired', true])
    const interrupted = await f.monitors.startFile('owner', { path: 'c' }); f.monitors.close()
    const restored = new TerminalMonitors(new TerminalRegistry(), f.history)
    try { expect(restored.inspect('owner', interrupted.id)).toMatchObject({ state: 'interrupted', terminalId: '', sourceStatus: expect.stringContaining('Changes during downtime were not observed'), source: { kind: 'file' } }) }
    finally { restored.close() }
  } finally { f.close() }
})

test('pending file attachments count against capacity and owner disposal aborts them', async () => {
  const history = new RunHistory(':memory:'); let opened = 0, aborted = 0
  const source: FileMonitorSource = { open(_w, _p, _c, _e, sig) { opened++; return new Promise((_r, rej) => sig!.addEventListener('abort', () => { aborted++; rej(new Error('attachment aborted')) }, { once: true })) } }
  const monitors = new TerminalMonitors(new TerminalRegistry(), history, undefined, undefined, undefined, { source, resolveWorkspace: () => '/repo' })
  try {
    const pending = Array.from({ length: 16 }, () => monitors.startFile('owner', { path: 'a' }).catch(e => String(e)))
    await expect(monitors.startFile('owner', { path: 'b' })).rejects.toThrow('Session monitor limit'); expect(opened).toBe(16)
    monitors.disposeOwner('owner')
    expect((await Promise.all(pending)).every(e => typeof e === 'string' && e.includes('attachment aborted'))).toBe(true)
    expect([aborted, monitors.list('owner')]).toEqual([16, []])
  } finally { monitors.close(); history.close() }
})

test('native file tool uses trusted ownership and forbids autonomous reaction escalation', async () => {
  const f = fixture(), reg = new ToolRegistry(); registerMonitorTools(reg, f.monitors)
  const call = { id: 'watch', type: 'function' as const, function: { name: 'monitor_file', arguments: { file_path: 'a' } } }
  try {
    await expect(reg.execute(call, { metadata: {} })).rejects.toThrow('authenticated session')
    const res = JSON.parse(await reg.execute(call, { sessionId: 'owner', metadata: {} })); expect(res.source.workspace).toBe('/repo/owner')
    await expect(reg.execute({ ...call, function: { ...call.function, arguments: { file_path: 'a', react: true } } }, { sessionId: 'owner', metadata: {} })).rejects.toThrow('direct user turn')
    expect(f.subs).toHaveLength(1); f.monitors.stop('owner', res.id); expect(f.subs[0]!.closed).toBe(true)
  } finally { f.close() }
})

test('file reactions require explicit grants, obey attempt limits, and revoke queued work on stop', async () => {
  const history = new RunHistory(':memory:'), mailbox = new ReactionMailbox(':memory:'), cbs: Array<(e: FileMonitorChange) => void> = []
  const source: FileMonitorSource = { async open(workspace, path, change) { cbs.push(change); return { workspace, path: `${workspace}/${path}`, close() {} } } }
  const monitors = new TerminalMonitors(new TerminalRegistry(), history, (w, e) => mailbox.offer(w.owner, w.id, e.sequence), undefined, mailbox, { source, resolveWorkspace: () => '/repo' })
  const reg = new ToolRegistry(); registerMonitorTools(reg, monitors)
  try {
    await monitors.startFile('owner', { path: 'notification' }); cbs[0]!({ identity: '1', text: 'changed' }); expect(mailbox.claim('owner')).toBeUndefined()
    const reactive = JSON.parse(await reg.execute({ id: 'r', type: 'function', function: { name: 'monitor_file', arguments: { file_path: 'reactive', react: true, max_reactions: 1 } } }, { sessionId: 'owner', metadata: { goal_turn_human: true } }))
    cbs[1]!({ identity: '1', text: 'changed' }); expect(mailbox.claim('other')).toBeUndefined()
    const claim = mailbox.claim('owner')!; expect([claim.runId, claim.throughSequence]).toEqual([reactive.id, 1])
    mailbox.settle(claim, 'completed'); cbs[1]!({ identity: '2', text: 'changed again' }); expect(mailbox.claim('owner')).toBeUndefined()
    const pending = await monitors.startFile('owner', { path: 'cancel', reaction: { maxReactions: 1, maxDurationMs: 1000 } })
    cbs[2]!({ identity: '1', text: 'changed' }); monitors.stop('owner', pending.id); expect(mailbox.claim('owner')).toBeUndefined()
  } finally { monitors.close(); mailbox.close(); history.close() }
})
