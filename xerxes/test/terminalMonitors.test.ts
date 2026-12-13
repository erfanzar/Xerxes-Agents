// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { ReactionDispatcher } from '../src/runtime/reactionDispatcher.js'
import { ReactionMailbox } from '../src/runtime/reactionMailbox.js'
import { RunHistory } from '../src/runtime/runHistory.js'
import { TerminalMonitors } from '../src/runtime/terminalMonitors.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import { registerMonitorTools } from '../src/tools/monitorTools.js'
import { toolCall } from './support/mockProvider.js'
import { waitUntil } from './support/tempWorkspace.js'

interface FixtureOpts {
  readonly id?: string
  readonly withMailbox?: boolean
  readonly onEvent?: (watch: { owner: string; id: string }, ev: { sequence: number; text: string }, mailbox?: ReactionMailbox) => void
}

function withFixture(
  fn: (f: { history: RunHistory; terminals: TerminalRegistry; monitors: TerminalMonitors; terminal: ReturnType<TerminalRegistry['open']>; events: string[]; errors: unknown[]; mailbox?: ReactionMailbox }) => Promise<void> | void,
  opts: FixtureOpts = {},
): Promise<void> | void {
  const history = new RunHistory(':memory:'); const terminals = new TerminalRegistry()
  const events: string[] = []; const errors: unknown[] = []
  const mailbox = opts.withMailbox ? new ReactionMailbox(':memory:') : undefined
  const monitors = new TerminalMonitors(
    terminals, history,
    (w, ev) => { if (opts.onEvent) opts.onEvent(w, ev, mailbox); else { events.push(ev.text); mailbox?.offer(w.owner, w.id, ev.sequence) } },
    err => errors.push(err), mailbox,
  )
  const terminal = terminals.open({ ownerSessionId: 'owner', id: opts.id ?? 'source', cwd: '/repo', kind: 'background', command: 'build' })
  const close = () => { monitors.close(); mailbox?.close(); history.close() }
  try {
    const out = fn({ history, terminals, monitors, terminal, events, errors, ...(mailbox ? { mailbox } : {}) })
    return out && typeof out.then === 'function' ? out.finally(close) : (close(), undefined)
  } catch (e) { close(); throw e }
}

test('monitor framing deduplicates matches without model polling or consuming terminal output', () => withFixture(f => {
  const watch = f.monitors.start('owner', { terminalId: 'source', match: 'error', maxEvents: 2 })
  f.terminal.append('healthy\n'.repeat(3000)); expect(f.events).toEqual([])
  f.terminal.append('ERR'); f.terminal.append('OR one\nERROR one\n'); expect(f.events).toEqual(['ERROR one'])
  f.terminal.append('error two\nerror three\n'); expect(f.events).toEqual(['ERROR one', 'error two'])
  expect(f.monitors.list('owner')[0]?.state).toBe('limit-reached')
  expect(f.history.inspect('owner', watch.id)?.state).toBe('succeeded')
  expect(f.terminals.inspect('owner', 'source')?.output).toContain('error three')
  expect(f.terminals.inspect('owner', 'source')?.running).toBe(true)
}))

test('monitor expiry and explicit stop detach observers without killing the source', () => withFixture(async f => {
  const watch = f.monitors.start('owner', { terminalId: 'source', match: 'error', durationMs: 100 })
  await waitUntil(() => f.monitors.list('owner')[0]?.state === 'expired', 500, 5)
  expect(f.monitors.list('owner')[0]?.state).toBe('expired')
  expect(f.history.inspect('owner', watch.id)?.unread).toBe(false)
  f.terminal.append('error after expiry\n'); expect(f.events).toEqual([])
  const second = f.monitors.start('owner', { terminalId: 'source', match: 'error' })
  expect(() => f.monitors.stop('other', second.id)).toThrow('Unknown monitor')
  f.monitors.stop('owner', second.id)
  expect(f.terminals.inspect('owner', 'source')?.running).toBe(true)
  expect(() => f.monitors.start('other', { terminalId: 'source', match: 'error' })).toThrow('owned')
}))

test('source completion flushes the final unterminated line and closes the watch', () => withFixture(f => {
  f.monitors.start('owner', { terminalId: 'source', match: 'failed' })
  f.terminal.append('build failed'); f.terminal.close(1)
  expect(f.events).toEqual(['build failed']); expect(f.monitors.list('owner')[0]?.state).toBe('source-ended')
}))

test('registered monitor tools enforce trusted session ownership and validated bounds', () => withFixture(async f => {
  const tools = new ToolRegistry(); registerMonitorTools(tools, f.monitors)
  const call = toolCall('monitor_terminal', { terminal_id: 'source', match: 'error', duration_seconds: 60 })
  await expect(tools.execute(call, { metadata: {} })).rejects.toThrow()
  expect(JSON.parse(await tools.execute(call, { sessionId: 'owner', metadata: {} })).state).toBe('watching')
  f.monitors.disposeOwner('owner'); expect(f.monitors.list('owner')[0]?.state).toBe('stopped')
  expect(() => f.monitors.start('owner', { terminalId: 'source', match: 'error', durationMs: Infinity })).toThrow()
}))

test('matches survive oversized unterminated lines and split boundaries with bounded evidence', () => withFixture(f => {
  f.monitors.start('owner', { terminalId: 'source', match: 'error' })
  f.terminal.append('ERROR early '); f.terminal.append('x'.repeat(100_000)); expect(f.events).toHaveLength(0)
  f.terminal.append('\n'); expect(f.events).toHaveLength(1)
  expect(f.events[0]).toStartWith('ERROR early '); expect(f.events[0]).toEndWith('[suffix omitted]'); expect(f.events[0]!.length).toBeLessThan(8300)
  f.terminal.append('x'.repeat(100_000) + 'ERR'); f.terminal.append('OR late\r\nhealthy\n'); expect(f.events).toHaveLength(2)
  expect(f.events[1]).toContain('ERROR late'); expect(f.events[1]).toStartWith('[prefix omitted]'); expect(f.events[1]).not.toContain('\r')
  f.terminal.append('error final' + 'y'.repeat(100_000)); f.terminal.close(1)
  expect(f.events).toHaveLength(3); expect(f.events[2]).toContain('error final'); expect(f.monitors.list('owner')[0]?.state).toBe('source-ended')
}))

test('monitor stops scanning a large burst at its event limit', () => withFixture(f => {
  f.monitors.start('owner', { terminalId: 'source', match: 'error', maxEvents: 1 })
  f.terminal.append('error first\n' + 'error more\n'.repeat(50_000))
  expect(f.events).toEqual(['error first']); expect(f.monitors.list('owner')[0]?.state).toBe('limit-reached')
}))

test('storage failure fails and detaches a monitor without losing other watches or killing commands', () => withFixture(f => {
  const checkpoint = f.history.checkpointOutput.bind(f.history)
  const broken = f.monitors.start('owner', { terminalId: 'source', match: 'error' })
  const healthy = f.monitors.start('owner', { terminalId: 'source', match: 'ready' })
  f.history.checkpointOutput = (owner, id, output, truncated) => { if (id === broken.id) throw new Error('disk full'); checkpoint(owner, id, output, truncated) }
  f.terminal.append('error failed\nready now\n')
  const failed = f.monitors.list('owner').find(w => w.id === broken.id)
  expect(failed?.state).toBe('failed'); expect(failed?.error).toBe('disk full')
  expect(f.history.inspect('owner', broken.id)?.state).toBe('failed'); expect(f.events).toEqual(['ready now'])
  f.terminal.append('error again\n'); expect(f.errors).toHaveLength(1)
  expect(f.monitors.list('owner').find(w => w.id === healthy.id)?.state).toBe('watching')
  expect(f.terminals.inspect('owner', 'source')?.running).toBe(true)
}))

test('an unavailable history store leaves failed health visible and shutdown detaches every watch', () => withFixture(f => {
  f.monitors.start('owner', { terminalId: 'source', match: 'error' })
  f.monitors.start('owner', { terminalId: 'source', match: 'ready' })
  f.history.close()
  expect(() => f.monitors.close()).not.toThrow()
  expect(f.monitors.list('owner').map(w => w.state)).toEqual(['failed', 'failed'])
  expect(f.monitors.list('owner').every(w => Boolean(w.error))).toBe(true)
  f.terminal.append('error later\nready later\n')
  expect(f.events).toEqual([]); expect(f.errors.length).toBeGreaterThan(0); expect(f.terminals.inspect('owner', 'source')?.running).toBe(true)
}))

test('stopping a reactive watch aborts its reaction while leaving the source alive', async () => {
  const history = new RunHistory(':memory:'); const mailbox = new ReactionMailbox(':memory:'); const terminals = new TerminalRegistry()
  const running = Promise.withResolvers<void>(); let signal: AbortSignal | undefined; let work: Promise<void> | undefined
  const dispatcher = new ReactionDispatcher(mailbox, {
    admit: async (_o, exec) => exec(),
    run: async (_c, abort) => { signal = abort; running.resolve(); await new Promise<void>(r => abort.addEventListener('abort', () => r(), { once: true })) },
  })
  const monitors = new TerminalMonitors(terminals, history, (w, ev) => { mailbox.offer(w.owner, w.id, ev.sequence); work = dispatcher.dispatch(w.owner) }, undefined, mailbox)
  const tools = new ToolRegistry(); registerMonitorTools(tools, monitors)
  try {
    const terminal = terminals.open({ ownerSessionId: 'owner', id: 'source', cwd: '/repo', kind: 'background', command: 'build' })
    const watch = monitors.start('owner', { terminalId: 'source', match: 'error', reaction: { maxReactions: 2, maxDurationMs: 5000 } })
    terminal.append('error now\n'); await running.promise
    await tools.execute(toolCall('stop_monitor', { monitor_id: watch.id }), { sessionId: 'owner', metadata: {} })
    expect(signal?.aborted).toBe(true); await work
    expect(mailbox.unresolved('owner')).toEqual([]); expect(mailbox.offer('owner', watch.id, 2)).toBe(false)
    expect(terminals.inspect('owner', 'source')?.running).toBe(true)
  } finally { await dispatcher.close(); monitors.close(); mailbox.close(); history.close() }
})

test.each([false, true])('completion watch records one durable reaction when attached after exit: %s', alreadyExited => withFixture(f => {
  f.terminal.append('final diagnostic')
  if (alreadyExited) f.terminal.close(7)
  expect(() => f.monitors.start('other', { terminalId: 'build', trigger: 'completion' })).toThrow('owned')
  const watch = f.monitors.start('owner', { terminalId: 'build', trigger: 'completion', reaction: { maxReactions: 1, maxDurationMs: 1000 } })
  if (!alreadyExited) { expect(f.mailbox!.claim('owner')).toBeUndefined(); f.terminal.close(7) }
  f.terminal.close(7)
  const evs = f.history.events('owner', watch.id, 0, 20).events
  expect(evs).toHaveLength(1); expect(JSON.parse(evs[0]!.text)).toMatchObject({ exit_code: 7, output: 'final diagnostic' })
  expect(f.monitors.inspect('owner', watch.id).state).toBe('source-ended')
  const claim = f.mailbox!.claim('owner')!; expect(claim.throughSequence).toBe(1)
  f.mailbox!.settle(claim, 'completed'); expect(f.mailbox!.claim('owner')).toBeUndefined()
}, { id: 'build', withMailbox: true }))

test('a reaction without a timeout may run until its watch expires, not 60 seconds', () => withFixture(f => {
  const startedAt = Date.now()
  const watch = f.monitors.start('owner', { terminalId: 'build', trigger: 'completion', durationMs: 86_400_000, reaction: { maxReactions: 1 } })
  f.terminal.close(0)
  const claim = f.mailbox!.claim('owner')!
  expect(claim.deadline).toBeGreaterThan(startedAt + 86_400_000 - 5_000); expect(claim.deadline).toBeLessThanOrEqual(watch.expiresAt)
  f.mailbox!.settle(claim, 'completed')
  const second = f.terminals.open({ ownerSessionId: 'owner', id: 'second', cwd: '/repo', command: 'test', kind: 'background' })
  f.monitors.start('owner', { terminalId: 'second', trigger: 'completion', durationMs: 86_400_000, reaction: { maxReactions: 1, maxDurationMs: 3_600_000 } })
  second.close(0)
  const timed = f.mailbox!.claim('owner')!
  expect(timed.deadline - Date.now()).toBeGreaterThan(3_600_000 - 5_000); expect(timed.deadline - Date.now()).toBeLessThanOrEqual(3_600_000)
  f.mailbox!.settle(timed, 'completed')
}, { id: 'build', withMailbox: true }))

test('stopping a completion watch revokes follow-up and captures no exit event', () => withFixture(f => {
  const watch = f.monitors.start('owner', { terminalId: 'source', trigger: 'completion' })
  f.monitors.stop('owner', watch.id); f.terminal.close(0)
  expect(f.events).toHaveLength(0); expect(f.history.events('owner', watch.id, 0, 20).events).toHaveLength(0)
}))

test('completion evidence fits the durable event limit after JSON escaping', () => withFixture(f => {
  const watch = f.monitors.start('owner', { terminalId: 'source', trigger: 'completion' })
  f.terminal.append('\u0001'.repeat(20_000)); f.terminal.close(0)
  const ev = f.history.events('owner', watch.id, 0, 20).events[0]!
  expect(ev.text.length).toBeLessThanOrEqual(8300)
  expect(JSON.parse(ev.text)).toMatchObject({ output_truncated: true, exit_code: 0 })
  expect(f.monitors.inspect('owner', watch.id).state).toBe('source-ended')
}))

test.each([false, true])('completion delivery failure preserves durable success and the accepted reaction (already exited: %s)', alreadyExited => withFixture(f => {
  if (alreadyExited) f.terminal.close(0)
  const watch = f.monitors.start('owner', { terminalId: 'build', trigger: 'completion', reaction: { maxReactions: 1, maxDurationMs: 1000 } })
  if (!alreadyExited) f.terminal.close(0)
  expect(f.monitors.inspect('owner', watch.id)).toMatchObject({ state: 'source-ended', deliveryError: 'UI disconnected' })
  expect(f.history.inspect('owner', watch.id)?.state).toBe('succeeded')
  expect(f.history.events('owner', watch.id, 0, 10).events).toHaveLength(1)
  expect(f.errors).toHaveLength(1)
  const claim = f.mailbox!.claim('owner')!; expect(claim.throughSequence).toBe(1)
  f.mailbox!.settle(claim, 'completed'); expect(f.mailbox!.claim('owner')).toBeUndefined()
}, { id: 'build', withMailbox: true, onEvent: (w, ev, mb) => { mb?.offer(w.owner, w.id, ev.sequence); throw new Error('UI disconnected') } }))

test('output watch reports notification failure and clears it after later successful delivery', () => {
  let fail = true
  withFixture(f => {
    const watch = f.monitors.start('owner', { terminalId: 'build', match: 'error' })
    f.terminal.append('error first\n')
    expect(f.monitors.inspect('owner', watch.id)).toMatchObject({ state: 'watching', deliveryError: 'delivery failed' })
    fail = false; f.terminal.append('error second\n')
    expect(f.monitors.inspect('owner', watch.id).deliveryError).toBeUndefined()
    expect(f.history.events('owner', watch.id, 0, 10).events).toHaveLength(2)
    expect(f.errors).toHaveLength(1)
  }, { id: 'build', onEvent: () => { if (fail) throw new Error('delivery failed') } })
})
