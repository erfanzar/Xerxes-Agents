// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { readdir, rm } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { EventSubscriptions } from '../src/daemon/eventSubscriptions.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { PROVIDER_FLOW_EDIT_LABEL } from '../src/daemon/providerFlow.js'
import { RemoteProviderBindings } from '../src/daemon/remoteProviderBindings.js'
import { InMemoryDaemonRuntime, type DaemonEvent } from '../src/daemon/runtime.js'
import { DaemonServer, type DaemonServerOptions } from '../src/daemon/server.js'
import { TransportEventJournal } from '../src/daemon/transportEventJournal.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import { InMemoryDaemonClient, SocketDaemonClient } from './support/daemonHarness.js'
import { makeTempDir, waitUntil } from './support/tempWorkspace.js'

const directories: string[] = []
afterEach(async () => { for (const dir of directories.splice(0)) await rm(dir, { recursive: true, force: true }) })
async function directory(): Promise<string> { const p = await makeTempDir('xerxes-events-'); directories.push(p); return p }
function eventFrameBytes(payload: unknown): number { return Buffer.byteLength(JSON.stringify({ jsonrpc: '2.0', id: 1, result: payload })) }

async function serverAt(root: string, extra: Partial<DaemonServerOptions> = {}): Promise<DaemonServer> {
  return new DaemonServer({
    socketPath: join(root, 'daemon.sock'), projectDirectory: root, autoTitle: false, autoSnapshotTurns: false,
    eventJournal: { directory: join(root, 'events') },
    runtime: new InMemoryDaemonRuntime({ async *run(): AsyncGenerator<DaemonEvent> { yield { type: 'text_part', payload: { text: 'one-emission' } } } },
      { currentProjectDirectory: root, model: 'protocol-model', sessionDirectory: join(root, 'sessions') }),
    ...extra,
  })
}

test('journal commits before delivery and survives a new process identity', async () => {
  const root = await directory(); const first = new TransportEventJournal({ directory: root }); await first.start(); let delivered = false
  first.append({ project_dir: root, type: 'text_part', payload: { text: 'hello' } }, () => { expect(first.read(first.cursor(0)).events).toHaveLength(1); delivered = true })
  expect(delivered).toBe(false); await first.flush(); expect(delivered).toBe(true); const original = first.read(first.cursor(0)).events[0]!; await first.close()
  const second = new TransportEventJournal({ directory: root }); await second.start(); expect(second.streamId).toBe(first.streamId); expect(second.runtimeId).toBe(first.runtimeId); expect(second.instanceId).not.toBe(first.instanceId)
  second.append({ project_dir: root, type: 'turn_end', payload: {} }); await second.flush(); const replay = second.read(second.cursor(0)).events
  expect(replay.map(e => e.sequence)).toEqual([1, 2]); expect(replay[0]?.event_id).toBe(original.event_id); await second.close()
})

test('subscribe installs before replay, then emits live without a boundary duplicate', async () => {
  const root = await directory(); const journal = new TransportEventJournal({ directory: root }); await journal.start()
  journal.append({ project_dir: root, type: 'text_part', payload: { text: 'backfill' } }); await journal.flush(); const batches: Record<string, unknown>[] = []; const subscriptions = new EventSubscriptions(journal)
  const result = subscriptions.subscribe({}, { project_dirs: [root], detail: 'conversation', after_cursor: journal.cursor(0) }, (type, payload) => { batches.push({ type, ...payload }) })
  journal.append({ project_dir: root, type: 'turn_end', payload: {} }); await journal.flush()
  const allEvents = () => batches.flatMap(b => Array.isArray(b.events) ? b.events : []) as { sequence: number }[]
  await waitUntil(() => allEvents().length >= 2, 2_000, 5, 'subscribe backfill + live'); expect(result.ok).toBe(true); expect(allEvents().map(e => e.sequence)).toEqual([1, 2]); subscriptions.close(); await journal.close()
})

test('a backlog replay waits while the subscriber transport is backed up, then resumes', async () => {
  const root = await directory(); const journal = new TransportEventJournal({ directory: root }); await journal.start()
  for (let i = 0; i < 40; i++) journal.append({ project_dir: root, type: 'text_part', payload: { text: 'x'.repeat(2000) } })
  await journal.flush(); const owner = {}; let blocked = true; const checked: object[] = []; const batches: { sequence: number }[][] = []
  const subscriptions = new EventSubscriptions(journal, undefined, c => { checked.push(c); return blocked })
  subscriptions.subscribe(owner, { project_dirs: [root], detail: 'conversation', max_batch_bytes: 4096, after_cursor: journal.cursor(0) },
    (type, payload) => { if (type === 'event_batch' && Array.isArray(payload.events)) batches.push(payload.events as { sequence: number }[]) })
  await waitUntil(() => checked.length > 1, 2_000, 10, 'backpressure probe')
  expect(batches).toHaveLength(0); expect(checked.every(c => c === owner)).toBe(true); expect(checked.length).toBeGreaterThan(1); blocked = false
  await waitUntil(() => batches.flat().length >= 40, 3_000, 10, 'backlog replay resume')
  expect(batches.flat().map(e => e.sequence)).toEqual(Array.from({ length: 40 }, (_, i) => i + 1)); subscriptions.close(); await journal.close()
})

test('retention expires cursors, write failures are observable, private frames are excluded', async () => {
  const root = await directory(); let fail = false
  const journal = new TransportEventJournal({ directory: root, maxBytes: 1200, segmentBytes: 600, beforeWrite: () => { if (fail) throw new Error('disk full') } })
  await journal.start()
  for (let i = 0; i < 5; i++) { journal.append({ project_dir: root, type: 'text_part', payload: { text: 'x'.repeat(200) } }); await journal.flush() }
  expect(journal.read(journal.cursor(0)).reason).toBe('retention'); const count = journal.sequence
  journal.append({ project_dir: root, type: 'provider.remote.request', payload: { token: 'private' } }); await journal.flush()
  expect(journal.sequence).toBe(count); const frames: string[] = []; const subscriptions = new EventSubscriptions(journal)
  subscriptions.subscribe({}, { project_dirs: [root], detail: 'conversation' }, type => { frames.push(type) }); fail = true; let legacyDelivered = false
  journal.append({ project_dir: root, type: 'turn_end', payload: {} }, () => { legacyDelivered = true }); await journal.flush()
  expect(legacyDelivered).toBe(true); expect(journal.available).toBe(false); expect(frames).toContain('event_gap')
  expect(journal.read().reason).toBe('journal_unavailable'); subscriptions.close(); await journal.close()
})

test('summary filters deltas; bounded reads substitute oversized events and redact secrets', async () => {
  const root = await directory(); const journal = new TransportEventJournal({ directory: root }); await journal.start()
  for (const type of ['text_part', 'think_part', 'tool_result']) journal.append({ project_dir: root, type, payload: { text: 'z'.repeat(8000), api_key: 'never-store-this' } })
  await journal.flush(); const subscriptions = new EventSubscriptions(journal); const owner = {}
  const result = subscriptions.subscribe(owner, { project_dirs: [root], detail: 'summary', after_cursor: journal.cursor(0), max_batch_bytes: 1024 }, () => undefined)
  const page = subscriptions.read(owner, { subscription_id: result.subscription_id, after_cursor: journal.cursor(0), max_bytes: 1024 })
  expect(JSON.stringify(page).length).toBeLessThanOrEqual(1024); expect(page.events).toHaveLength(1)
  expect(page.events).toMatchObject([{ type: 'tool_result', payload: { truncated: true, type: 'tool_result' } }])
  expect(JSON.stringify(journal.read(journal.cursor(0)))).not.toContain('never-store-this')
  expect(subscriptions.unsubscribe(owner, { subscription_id: result.subscription_id })).toEqual({ ok: true })
  expect(() => subscriptions.read(owner, { subscription_id: result.subscription_id })).toThrow(); subscriptions.close(); await journal.close()
})

test('daemon assigns one identity before session observer and global fan-out, with unchanged legacy frames', async () => {
  const root = await directory(); let allowWrite: (() => void) | undefined; let block = false
  const server = await serverAt(root, { eventJournal: { directory: join(root, 'events'), beforeWrite: async () => { if (block) await new Promise<void>(r => { allowWrite = r }) } } })
  await server.start()
  const [first, second, stream] = await Promise.all([SocketDaemonClient.connect(join(root, 'daemon.sock')), SocketDaemonClient.connect(join(root, 'daemon.sock')), SocketDaemonClient.connect(join(root, 'daemon.sock'))])
  try {
    const init = { session_key: 'shared', project_dir: root, session_owned_turns: true, history_limit: 0 }; await first.call('initialize', init); await second.call('initialize', init)
    expect(await stream.call('runtime.status')).toMatchObject({ event_stream_supported: true, runtime_id: expect.any(String), instance_id: expect.any(String) })
    const sub = await stream.call('events.subscribe', { project_dirs: [root], detail: 'conversation' }); await first.call('turn.submit', { text: 'test' })
    await first.next(f => f.params?.type === 'text_part'); await second.next(f => f.params?.type === 'text_part')
    await stream.next(f => f.params?.type === 'event_batch' && JSON.stringify(f.params.payload).includes('one-emission'))
    const read = await stream.call('events.read', { subscription_id: sub.subscription_id, after_cursor: sub.watermark })
    expect((read.events as { type: string; event_id: string }[]).filter(e => e.type === 'text_part')).toHaveLength(1)
    expect(first.frames.find(f => f.params?.type === 'text_part')).toEqual(second.frames.find(f => f.params?.type === 'text_part'))
    expect(first.frames.some(f => f.params?.type === 'event_batch')).toBe(false); block = true; server.broadcast('notification', { message: 'commit-probe' })
    await waitUntil(() => allowWrite !== undefined, 1_000, 2, 'beforeWrite hook'); expect(allowWrite).toBeDefined(); expect(first.frames.some(f => f.params?.payload?.message === 'commit-probe')).toBe(false); block = false; allowWrite!()
    await first.next(f => f.params?.payload?.message === 'commit-probe'); await second.next(f => f.params?.payload?.message === 'commit-probe')
    const global = await stream.call('events.read', { subscription_id: sub.subscription_id, after_cursor: sub.watermark })
    expect((global.events as { payload: JsonRpcPayload }[]).filter(e => e.payload.message === 'commit-probe')).toHaveLength(1)
    await stream.call('events.unsubscribe', { subscription_id: sub.subscription_id })
  } finally { first.close(); second.close(); stream.close(); await server.stop() }
})

test('new DaemonServer on the same state root retains stream and sequence, changes instance', async () => {
  const root = await directory(); const first = await serverAt(root); await first.start()
  let client = await SocketDaemonClient.connect(join(root, 'daemon.sock')); const before = await client.call('runtime.status'); const sub = await client.call('events.subscribe', { project_dirs: [root], detail: 'conversation' })
  first.broadcast('notification', { message: 'restart-event' }); await client.next(f => f.params?.type === 'notification'); client.close(); await first.stop()
  const second = await serverAt(root); await second.start(); client = await SocketDaemonClient.connect(join(root, 'daemon.sock'))
  try {
    const after = await client.call('runtime.status'); expect(after.runtime_id).toBe(before.runtime_id); expect(after.instance_id).not.toBe(before.instance_id)
    const resumed = await client.call('events.subscribe', { project_dirs: [root], detail: 'conversation', after_cursor: sub.watermark })
    expect(resumed.stream_id).toBe(sub.stream_id); expect(resumed.reset_required).toBe(false)
    const page = await client.call('events.read', { subscription_id: resumed.subscription_id, after_cursor: sub.watermark })
    expect(page.events).toMatchObject([{ sequence: 1, type: 'notification', payload: { message: 'restart-event' } }])
    second.broadcast('notification', { message: 'next' }); await client.next(f => f.params?.payload?.message === 'next')
    const next = await client.call('events.read', { subscription_id: resumed.subscription_id, after_cursor: page.next_cursor })
    expect(next.events).toMatchObject([{ sequence: 2 }])
  } finally { client.close(); await second.stop() }
})

test('daemon failure sends a journal_unavailable gap but still delivers legacy events', async () => {
  const root = await directory(); let fail = false
  const server = await serverAt(root, { eventJournal: { directory: join(root, 'events'), beforeWrite: () => { if (fail) throw new Error('injected write failure') } } })
  await server.start(); const client = await SocketDaemonClient.connect(join(root, 'daemon.sock'))
  try {
    await client.call('events.subscribe', { project_dirs: [root], detail: 'conversation' }); fail = true
    server.broadcast('notification', { message: 'legacy-still-works' })
    expect((await client.next(f => f.params?.type === 'event_gap')).params?.payload?.reason).toBe('journal_unavailable')
    await client.next(f => f.params?.payload?.message === 'legacy-still-works')
    expect((await client.call('runtime.status')).event_stream_supported).toBe(false)
  } finally { client.close(); await server.stop() }
})

test('event subscription ownership is read-only, scope is enforced and live overflow explicitly gaps', async () => {
  const root = await directory(); const journal = new TransportEventJournal({ directory: root }); await journal.start()
  const subscriptions = new EventSubscriptions(journal, 1024); const owner = {}; const frames: { type: string; payload: JsonRpcPayload }[] = []
  const subscription = subscriptions.subscribe(owner, { project_dirs: [root], session_ids: ['s1'], detail: 'conversation', max_batch_bytes: 1024 }, (type, payload) => { frames.push({ type, payload }) })
  expect(() => subscriptions.read({}, { subscription_id: subscription.subscription_id })).toThrow()
  for (let i = 0; i < 5; i++) journal.append({ project_dir: root, session_id: 's1', type: 'text_part', payload: { text: 'x'.repeat(900) } })
  await journal.flush(); await waitUntil(() => frames.some(f => f.type === 'event_gap'), 2_000, 5, 'overflow event_gap')
  const gapIndex = frames.findIndex(f => f.type === 'event_gap'); expect(gapIndex).toBeGreaterThanOrEqual(0); expect(frames[gapIndex]!.payload).toMatchObject({ reason: 'retention' }); expect(frames.slice(gapIndex + 1)).toEqual([])
  const delivered = frames.slice(0, gapIndex).flatMap(f => { expect(f.type).toBe('event_batch'); return (f.payload.events as { sequence: number }[]).map(e => e.sequence) })
  expect(delivered).toEqual(delivered.map((_, i) => i + 1)); expect(frames[gapIndex]!.payload.requested_cursor).toBe(journal.cursor(delivered.length))
  const page = subscriptions.read(owner, { subscription_id: subscription.subscription_id, after_cursor: frames[gapIndex]!.payload.requested_cursor })
  expect(page.reset_required).toBe(false); expect(page.events).toHaveLength(1); expect((page.events as { sequence: number }[])[0]!.sequence).toBe(delivered.length + 1)
  await Bun.sleep(20)
  for (const frame of frames) expect(Buffer.byteLength(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: frame }))).toBeLessThanOrEqual(1024)
  subscriptions.close(); await journal.close()
})

test('all daemon event serialization sinks remain behind the journal choke point or private transport', async () => {
  const server = await Bun.file(new URL('../src/daemon/server.ts', import.meta.url)).text(); expect([...server.matchAll(/daemonEvent\(/g)]).toHaveLength(2) // subscription wrappers + committed legacy delivery
  expect([...server.matchAll(/websocketGateway\?\.broadcast\(/g)]).toHaveLength(1); expect(server).toContain('private publishEvent('); expect(server).toContain('this.eventJournal.append(')
  expect(server).toContain("this.connectionLeases.sendPrivate(connection, { jsonrpc: '2.0', method: 'provider.remote.request'")
  const sources = await Array.fromAsync(new Bun.Glob('*.ts').scan({ cwd: new URL('../src/daemon/', import.meta.url).pathname }))
  for (const path of sources.filter(p => !['server.ts', 'websocketGateway.ts'].includes(p))) {
    expect(await Bun.file(new URL(`../src/daemon/${path}`, import.meta.url)).text()).not.toMatch(/daemonEvent\(/)
  }
})

test('native appends preserve multiple batches on the same segment and restart from its tail', async () => {
  const root = await directory(); const journal = new TransportEventJournal({ directory: root, fsync: 'batch' }); await journal.start()
  for (let i = 0; i < 4; i++) { journal.append({ project_dir: root, type: 'text_part', payload: { text: String(i) } }); journal.append({ project_dir: root, type: 'think_part', payload: { text: String(i) } }); await journal.flush() }
  await journal.close(); const restart = new TransportEventJournal({ directory: root }); await restart.start(); expect(restart.available).toBe(true); expect(restart.read(restart.cursor(0)).events.map(e => e.sequence)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]); await restart.close()
})

/** Writes one event per file and returns the files in order. */
async function journalFiles(root: string, count: number): Promise<{ readonly files: string[]; readonly streamId: string; readonly runtimeId: string }> {
  const journal = new TransportEventJournal({ directory: root, segmentBytes: 1 }); await journal.start()
  for (let i = 1; i <= count; i++) { journal.append({ project_dir: root, type: 'text_part', payload: { text: `event ${i}` } }); await journal.flush() }
  await journal.close()
  const files = (await readdir(root)).filter(name => name.startsWith('events-')).sort().map(name => join(root, name))
  expect(files).toHaveLength(count)
  return { files, streamId: journal.streamId, runtimeId: journal.runtimeId }
}

test('a leftover older file does not turn live events off', async () => {
  const root = await directory(); const { files, streamId } = await journalFiles(root, 5); await rm(files[1]!); await rm(files[2]!)
  const journal = new TransportEventJournal({ directory: root }); await journal.start()
  expect(journal.available).toBe(true); expect(journal.streamId).toBe(streamId); expect(journal.sequence).toBe(5)
  expect(journal.read(journal.cursor(0))).toMatchObject({ reset_required: true, reason: 'retention' })
  expect(journal.read(journal.cursor(3)).events.map(e => e.sequence)).toEqual([4, 5])
  journal.append({ project_dir: root, type: 'turn_end', payload: {} }); await journal.flush(); await journal.close()
  const again = new TransportEventJournal({ directory: root }); await again.start()
  expect(again.available).toBe(true); expect(again.read(again.cursor(3)).events.map(e => e.sequence)).toEqual([4, 5, 6]); await again.close()
})

test('an unreadable older line is skipped and reported as a gap, never replayed', async () => {
  const root = await directory(); const { files, streamId } = await journalFiles(root, 4)
  await Bun.write(files[1]!, `${'\0'.repeat(64)}${await Bun.file(files[1]!).text()}`)
  const journal = new TransportEventJournal({ directory: root }); await journal.start()
  expect(journal.available).toBe(true); expect(journal.streamId).toBe(streamId)
  expect(journal.read(journal.cursor(0))).toMatchObject({ reset_required: true, reason: 'retention' })
  expect(journal.read(journal.cursor(2)).events.map(e => e.sequence)).toEqual([3, 4]); await journal.close()
})

test('a damaged or missing newest event starts a new stream so no cursor is reused', async () => {
  for (const damage of ['unreadable', 'missing'] as const) {
    const root = await directory(); const { files, streamId, runtimeId } = await journalFiles(root, 3)
    if (damage === 'missing') await rm(files[2]!); else await Bun.write(files[2]!, `${'\0'.repeat(64)}\n`)
    const journal = new TransportEventJournal({ directory: root }); await journal.start()
    expect(journal.available).toBe(true); expect(journal.runtimeId).toBe(runtimeId); expect(journal.streamId).not.toBe(streamId)
    expect(journal.read(`${streamId}:2`)).toMatchObject({ reset_required: true, reason: 'stream_replaced' })
    journal.append({ project_dir: root, type: 'turn_end', payload: {} }); await journal.flush()
    expect(journal.read(journal.cursor(journal.sequence - 1)).events).toMatchObject([{ type: 'turn_end' }]); const current = journal.streamId; await journal.close()
    const again = new TransportEventJournal({ directory: root }); await again.start()
    expect(again.available).toBe(true); expect(again.streamId).toBe(current); await again.close()
  }
})

test('a large event is saved without padding', async () => {
  // Bun.write on an append descriptor pads writes over 256 KiB with zero bytes on Linux.
  const root = await directory(); const journal = new TransportEventJournal({ directory: root }); await journal.start()
  journal.append({ project_dir: root, type: 'tool_result', payload: { text: 'x'.repeat(600_000) } }); await journal.flush(); await journal.close()
  const [name] = (await readdir(root)).filter(n => n.startsWith('events-')); const text = await Bun.file(join(root, name!)).text()
  expect(text.includes('\0')).toBe(false); expect(text.length).toBeLessThan(601_000)
  const again = new TransportEventJournal({ directory: root }); await again.start(); expect(again.available).toBe(true); expect(again.sequence).toBe(1); await again.close()
})

test('time retention and foreign cursors return explicit reset gaps', async () => {
  const root = await directory(); let now = Date.now(); const journal = new TransportEventJournal({ directory: root, now: () => now, maxAgeMs: 100 }); await journal.start()
  journal.append({ project_dir: root, type: 'text_part', payload: { text: 'expires' } }); await journal.flush(); now += 101
  expect(journal.read(journal.cursor(0))).toMatchObject({ reset_required: true, reason: 'retention', oldest_cursor: journal.watermark })
  expect(journal.read('another-stream:0')).toMatchObject({ reset_required: true, reason: 'stream_replaced' })
  const subscriptions = new EventSubscriptions(journal); const frames: JsonRpcPayload[] = []
  const result = subscriptions.subscribe({}, { project_dirs: [root], detail: 'conversation', after_cursor: journal.cursor(0) }, (_t, p) => { frames.push(p) })
  expect(result.reset_required).toBe(true); await waitUntil(() => frames.length >= 1, 1_000, 5, 'retention gap')
  expect(frames).toMatchObject([{ reason: 'retention', requested_cursor: journal.cursor(0) }]); subscriptions.close(); await journal.close()
})

test('multi-page replay stays ordered with live commits during backfill, filters scopes, and fits UTF-8 envelopes', async () => {
  const root = await directory(); const journal = new TransportEventJournal({ directory: root }); await journal.start()
  for (let i = 0; i < 8; i++) journal.append({ project_dir: root, session_id: 's1', type: 'tool_result', payload: { text: '你好'.repeat(500) } })
  journal.append({ project_dir: root, session_id: 's2', type: 'tool_result', payload: { text: 'out-of-scope' } })
  journal.append({ project_dir: join(root, 'other'), session_id: 's1', type: 'tool_result', payload: { text: 'out-of-scope' } })
  journal.append({ project_dir: root, session_id: 's1', type: 'cron_event', payload: { event_type: 'text_part', payload: { text: 'summary-hidden' } } })
  await journal.flush(); const subscriptions = new EventSubscriptions(journal); const sequences: number[] = []; const batches: JsonRpcPayload[] = []; let committedLive = false; const owner = {}
  const sub = subscriptions.subscribe(owner, { project_dirs: [root], session_ids: ['s1'], detail: 'summary', after_cursor: journal.cursor(0), max_batch_bytes: 1024 }, (type, payload) => {
    expect(type).toBe('event_batch'); batches.push(payload); sequences.push(...(payload.events as { sequence: number }[]).map(e => e.sequence))
    if (!committedLive) { committedLive = true; journal.append({ project_dir: root, session_id: 's1', type: 'turn_end', payload: {} }) }
  })
  await waitUntil(() => sequences.length >= 9, 2_000, 5, 'multi-page replay'); expect(sequences).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 12])
  for (const payload of batches) expect(Buffer.byteLength(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'event_batch', payload } }))).toBeLessThanOrEqual(1024)
  subscriptions.unsubscribe(owner, { subscription_id: sub.subscription_id }); const delivered = batches.length
  journal.append({ project_dir: root, session_id: 's1', type: 'turn_end', payload: {} }); await journal.flush(); await Bun.sleep(10)
  expect(batches).toHaveLength(delivered); subscriptions.close(); await journal.close()
})

test('oversized metadata also produces a bounded progressing stub', async () => {
  const root = await directory(); const journal = new TransportEventJournal({ directory: root }); await journal.start()
  journal.append({ project_dir: root + '/long'.repeat(600), type: 'tool_result', payload: { text: 'oversized path' } }); await journal.flush()
  const page = journal.read(journal.cursor(0), { maxBytes: 1024 }); expect(page.events).toMatchObject([{ sequence: 1, truncated: true }]); expect(page.next_cursor).toBe(journal.cursor(1)); expect(eventFrameBytes(page)).toBeLessThanOrEqual(1024)
  await journal.close()
})

test('actual private desktop provider requests never enter transport replay', async () => {
  const root = await directory(); const bindings = new RemoteProviderBindings()
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, model: 'protocol-model', sessionDirectory: join(root, 'sessions') })
  const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), runtime, remoteProviderBindings: bindings, projectDirectory: root })
  await server.start(); const client = new InMemoryDaemonClient(server, 'p1')
  try {
    await client.call('initialize', { session_key: 'private', project_dir: root, history_limit: 0 })
    expect(await client.call('provider.remote.bind', { consent: true, source: 'workstation', profile: 'local', model: 'gpt-4o' })).toMatchObject({ ok: true })
    const sub = await client.call('events.subscribe', { project_dirs: [root], detail: 'conversation' })
    const iterator = bindings.client(runtime.sessionStatus('private')!, 'gpt-4o')!.stream({ model: 'gpt-4o', messages: [{ role: 'user', content: 'private-context-never-journaled' }] })[Symbol.asyncIterator]()
    const pending = iterator.next(); const request = await client.next(f => f.method === 'provider.remote.request'); const params = request.params as unknown as JsonRpcPayload
    expect(JSON.stringify(request)).toContain('private-context-never-journaled')
    await client.call('provider.remote.reply', { binding: params.binding, request_id: params.request_id, reply: { done: true } }); await pending
    const page = await client.call('events.read', { subscription_id: sub.subscription_id, after_cursor: sub.watermark }); expect(page.events).toEqual([]); expect(page.next_cursor).toBe(sub.watermark); expect(JSON.stringify(page)).not.toContain('private-context-never-journaled')
  } finally { client.close(); await server.stop() }
})

test('one terminal observation gets one identity even with multiple attached watchers', async () => {
  const root = await directory(); const registry = new TerminalRegistry()
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, model: 'protocol-model', sessionDirectory: join(root, 'sessions') })
  const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), runtime, terminalRegistry: registry, projectDirectory: root }); await server.start(); const [first, second] = [new InMemoryDaemonClient(server, 'w1'), new InMemoryDaemonClient(server, 'w2')]
  try {
    for (const c of [first, second]) await c.call('initialize', { session_key: 'watchers', project_dir: root, history_limit: 0 })
    const terminal = registry.open({ id: 'test-terminal', ownerSessionId: runtime.sessionStatus('watchers')!.id, kind: 'pty', command: 'test', cwd: root })
    for (const c of [first, second]) expect(await c.call('terminal.attach', { terminal_id: terminal.id })).toMatchObject({ ok: true })
    const sub = await first.call('events.subscribe', { project_dirs: [root], detail: 'conversation' }); terminal.append('one shared terminal observation')
    await first.next(f => f.params?.type === 'terminal_output'); await second.next(f => f.params?.type === 'terminal_output')
    const page = await first.call('events.read', { subscription_id: sub.subscription_id, after_cursor: sub.watermark })
    expect((page.events as { type: string }[]).filter(e => e.type === 'terminal_output')).toHaveLength(1); terminal.close(0)
  } finally { first.close(); second.close(); await server.stop() }
})

test('subscribing to interaction events does not grant answer authority', async () => {
  const root = await directory(); const board = new DaemonInteractionBoard(); const done = Promise.withResolvers<void>()
  const runtime = new InMemoryDaemonRuntime({ async *run(session): AsyncGenerator<DaemonEvent> {
    yield { type: 'approval_request', payload: { request_id: 'owned-approval', session_id: session.id, tool_name: 'test' } }
    yield { type: 'question_request', payload: { id: 'owned-question', session_id: session.id, questions: [] } }; await done.promise
  } }, { currentProjectDirectory: root, model: 'protocol-model', sessionDirectory: join(root, 'sessions') })
  const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), projectDirectory: root, runtime, interactions: board, autoTitle: false, autoSnapshotTurns: false })
  await server.start(); const [first, reader] = [new InMemoryDaemonClient(server, 'i1'), new InMemoryDaemonClient(server, 'i2')]
  try {
    await first.call('initialize', { session_key: 'interaction', project_dir: root, session_owned_turns: true, history_limit: 0 })
    await reader.call('events.subscribe', { project_dirs: [root], detail: 'conversation' }); await first.call('turn.submit', { text: 'test' })
    await reader.next(f => f.params?.type === 'event_batch' && JSON.stringify(f.params.payload).includes('owned-question'))
    expect(await reader.call('permission_response', { request_id: 'owned-approval', response: 'accept' })).toMatchObject({ ok: false, error: 'approval owned by another connection' })
    expect(await reader.call('question_response', { request_id: 'owned-question', answers: { value: 'try' } })).toMatchObject({ ok: false, error: 'question owned by another connection' })
  } finally { done.resolve(); first.close(); reader.close(); await server.stop() }
})

test('provider editor answers with a generic value key stay legacy-only', async () => {
  const root = await directory(); const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'example', provider: 'openai', model: 'protocol-model', baseUrl: 'https://example.invalid/v1', apiKey: '' })
  const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), profileStore: profiles, projectDirectory: root,
    runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, model: 'protocol-model', sessionDirectory: join(root, 'sessions') }) })
  await server.start(); const client = new InMemoryDaemonClient(server, 'p2')
  try {
    await client.call('initialize', { project_dir: root, history_limit: 0 })
    const sub = await client.call('events.subscribe', { project_dirs: [root], detail: 'conversation' }); await client.call('slash', { command: '/provider' })
    for (const answer of [PROVIDER_FLOW_EDIT_LABEL, 'example', 'api_key', 'opaque-test-fixture-not-a-real-credential']) {
      const question = client.frames.filter(f => f.params?.type === 'question_request').at(-1)!.params!.payload!
      const id = (question.questions as { id: string }[])[0]!.id
      expect(await client.call('question_response', { request_id: question.id, answers: { [id]: answer } })).toMatchObject({ ok: true })
    }
    expect(JSON.stringify(client.frames.filter(f => f.params?.type === 'question_response'))).toContain('opaque-test-fixture-not-a-real-credential')
    const page = await client.call('events.read', { subscription_id: sub.subscription_id, after_cursor: sub.watermark })
    expect(JSON.stringify(page)).not.toContain('opaque-test-fixture-not-a-real-credential')
    expect((page.events as { type: string }[]).some(e => e.type === 'question_response')).toBe(false)
  } finally { client.close(); await server.stop() }
})
