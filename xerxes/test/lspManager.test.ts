// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { mkdir, mkdtemp, rm, symlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { parseLspConfig } from '../src/lsp/config.js'
import { LspManager } from '../src/lsp/manager.js'

const roots: string[] = [], managers: LspManager[] = []
afterEach(async () => { await Promise.all(managers.splice(0).map(m => m.close().catch(() => {}))); await Promise.all(roots.splice(0).map(r => rm(r, { recursive: true, force: true }))) })
const workspace = async () => { const r = await mkdtemp(join(tmpdir(), 'xerxes-lsp-manager-')); roots.push(r); return r }
const mk = (cfg: ConstructorParameters<typeof LspManager>[0], factory: ConstructorParameters<typeof LspManager>[1]) => { const m = new LspManager(cfg, factory); managers.push(m); return m }
const server = { name: 'typescript', command: 'configured-server', languageId: 'typescript', extensions: ['.ts'] }, request = { action: 'hover', filePath: 'main.ts', line: 0, character: 0 }

test('configuration rejects invalid and ambiguous executable settings without echoing secrets', () => {
  for (const value of [null, {}, { servers: [server, server] }, { servers: [{ ...server, args: [1] }] }, { servers: [{ ...server, env: { KEY: 1 } }] }, { servers: [{ ...server, enabled: 'false' }] }, { servers: [{ ...server, extensions: ['ts'] }] }, { servers: [{ ...server, timeoutMs: 0 }] }, { servers: [{ ...server, secret: 'sensitive-value' }] }, { servers: [server, { ...server, name: 'other' }] }]) {
    expect(() => parseLspConfig(value)).toThrow(); try { parseLspConfig(value) } catch (e) { expect(String(e)).not.toContain('sensitive-value') }
  }
  expect(parseLspConfig({ servers: [server, { ...server, name: 'disabled', enabled: false }] })).toHaveLength(2)
})
test('reuses canonical workspace hosts, isolates workspaces, and chooses the longest suffix', async () => {
  const root = await workspace(), second = join(root, 'second'), alias = join(root, 'alias'), launches: string[] = []; await mkdir(second); await symlink(second, alias); let closes = 0
  const m = mk({ servers: [server, { ...server, name: 'declarations', command: 'declaration-server', extensions: ['.d.ts'] }] }, async o => (launches.push(`${o.command}:${o.cwd}:${o.languageId}`), { execute: async r => r.filePath, close: async () => { closes++ } }))
  await Promise.all([m.forWorkspace(root).execute(request), m.forWorkspace(root).execute(request)]); expect(launches).toHaveLength(1)
  await m.forWorkspace(second).execute(request); await m.forWorkspace(alias).execute(request); expect(launches).toHaveLength(2)
  await m.forWorkspace(root).execute({ ...request, filePath: 'types.d.ts' }); expect(launches).toHaveLength(3); expect(launches[2]).toStartWith('declaration-server:')
  await expect(m.forWorkspace(root).execute({ ...request, filePath: '../escape.ts' })).rejects.toThrow('escapes'); await expect(m.forWorkspace(root).execute({ ...request, filePath: 'main.rs' })).rejects.toThrow('No enabled')
  await m.close(); expect(closes).toBe(3); await expect(m.forWorkspace(root).execute(request)).rejects.toThrow('closed')
})
test('cancelled caller does not cancel shared initialization or another caller', async () => {
  const root = await workspace(), gate = Promise.withResolvers<void>(), ready = Promise.withResolvers<void>(); let startupSignal!: AbortSignal, calls = 0
  const m = mk({ servers: [server] }, async (_o, s) => { startupSignal = s; ready.resolve(); await gate.promise; return { execute: async () => (calls++, 'ok'), close: async () => {} } })
  const c = new AbortController(), assertion = m.forWorkspace(root).execute(request, c.signal).catch(e => e); await ready.promise; const second = m.forWorkspace(root).execute(request)
  c.abort(); expect(String(await assertion)).toContain('cancelled'); expect(startupSignal.aborted).toBe(false); gate.resolve(); expect(await second).toBe('ok'); expect(calls).toBe(1)
})
test('failed initialization can retry; pre-cancelled requests never launch', async () => {
  const root = await workspace(); let launches = 0
  const m = mk({ servers: [server] }, async () => { if (++launches === 1) throw new Error('initialization failed'); return { execute: async () => 'ok', close: async () => {} } })
  await expect(m.forWorkspace(root).execute(request, AbortSignal.abort())).rejects.toThrow('cancelled'); expect(launches).toBe(0)
  await expect(m.forWorkspace(root).execute(request)).rejects.toThrow('initialization failed'); expect(await m.forWorkspace(root).execute(request)).toBe('ok'); expect(launches).toBe(2)
})
test('shutdown aborts initialization and closes a late host without executing requests', async () => {
  const root = await workspace(), gate = Promise.withResolvers<void>(), ready = Promise.withResolvers<void>(); let startupSignal!: AbortSignal, closed = false, calls = 0
  const m = mk({ servers: [server] }, async (_o, s) => { startupSignal = s; ready.resolve(); await gate.promise; return { execute: async () => { calls++ }, close: async () => { closed = true } } })
  const assertion = m.forWorkspace(root).execute(request).catch(e => e); await ready.promise; const closing = m.close()
  expect(startupSignal.aborted).toBe(true); gate.resolve(); await closing; expect(String(await assertion)).toContain('closed'); expect(closed).toBe(true); expect(calls).toBe(0)
})
test('bounds distinct workspace hosts and reports shutdown failures', async () => {
  const root = await workspace(); let launches = 0, closes = 0
  const m = mk({ servers: [server] }, async () => (launches++, { execute: async () => 'ok', close: async () => { if (++closes === 1) throw new Error('shutdown failed') } }))
  for (let i = 0; i < 33; i++) { const child = join(root, String(i)); await mkdir(child); if (i === 32) await expect(m.forWorkspace(child).execute(request)).rejects.toThrow('limit'); else await m.forWorkspace(child).execute(request) }
  expect(launches).toBe(32); await expect(m.close()).rejects.toThrow('Failed to close'); expect(closes).toBe(32)
})
test('health reflects lazy startup, failures, retry, disconnect and shutdown without launch secrets', async () => {
  const root = await workspace(), other = await workspace(), gate = Promise.withResolvers<void>(), ready = Promise.withResolvers<void>(); let connected = true, attempts = 0
  const m = mk({ servers: [{ ...server, command: 'secret-command', env: { SECRET: 'secret-value' } }, { ...server, name: 'off', enabled: false }] }, async () => {
    if (++attempts === 1) { ready.resolve(); await gate.promise; throw new Error('secret-value') }
    return { get connected() { return connected }, execute: async () => 'ok', close: async () => { connected = false } }
  })
  expect((await m.health(root)).map(r => r.state)).toEqual(['idle', 'disabled']); expect(attempts).toBe(0)
  const work = m.forWorkspace(root).execute(request).catch(e => e); await ready.promise
  expect((await m.health(root))[0]?.state).toBe('starting'); expect((await m.health(other))[0]?.state).toBe('idle')
  gate.resolve(); await work; expect((await m.health(root))[0]?.state).toBe('failed'); expect(JSON.stringify(await m.health(root))).not.toContain('secret')
  expect(await m.forWorkspace(root).execute(request)).toBe('ok'); expect((await m.health(root))[0]?.state).toBe('ready')
  connected = false; expect((await m.health(root))[0]?.state).toBe('failed'); await m.close(); expect((await m.health(root)).every(r => r.state === 'closed')).toBe(true)
})
test('release is workspace-scoped and blocks replacement until cleanup finishes', async () => {
  const root = await workspace(), other = await workspace(), gate = Promise.withResolvers<void>(); let closes = 0, starts = 0
  const m = mk({ servers: [server] }, async () => (starts++, { execute: async () => 'ok', close: async () => { closes++; await gate.promise } }))
  await m.forWorkspace(root).execute(request); await m.forWorkspace(other).execute(request)
  const releasing = m.release(root, server.name); while ((await m.health(root))[0]?.state !== 'stopping') await Bun.sleep(1)
  const duplicate = m.release(root, server.name); await expect(m.forWorkspace(root).execute(request)).rejects.toThrow('stopping')
  expect(await m.forWorkspace(other).execute(request)).toBe('ok'); expect(starts).toBe(2)
  gate.resolve(); await Promise.all([releasing, duplicate]); expect(closes).toBe(1); expect((await m.health(root))[0]?.state).toBe('idle')
  await m.forWorkspace(root).execute(request); expect(starts).toBe(3)
})
test('failed release remains observable and prevents a second server until cleanup succeeds', async () => {
  const root = await workspace(); let closes = 0, starts = 0
  const m = mk({ servers: [server] }, async () => (starts++, { execute: async () => 'ok', close: async () => { if (++closes === 1) throw new Error('secret-close-error') } }))
  await m.forWorkspace(root).execute(request); await expect(m.release(root, server.name)).rejects.toThrow('cleanup failed')
  expect((await m.health(root))[0]).toMatchObject({ state: 'failed', detail: 'Language server cleanup failed; retry release before reconnecting.' })
  await expect(m.forWorkspace(root).execute(request)).rejects.toThrow('cleanup'); expect(starts).toBe(1)
  await m.release(root, server.name); await m.forWorkspace(root).execute(request); expect(starts).toBe(2); await expect(m.release(root, 'unknown')).rejects.toThrow('Unknown')
})
test('release during initialization closes a late host and prevents its request from executing', async () => {
  const root = await workspace(), launched = Promise.withResolvers<void>(), gate = Promise.withResolvers<void>(); let calls = 0, closes = 0
  const m = mk({ servers: [server] }, async () => { launched.resolve(); await gate.promise; return { execute: async () => { calls++ }, close: async () => { closes++ } } })
  const work = m.forWorkspace(root).execute(request).catch(e => e); await launched.promise; const releasing = m.release(root, server.name)
  while ((await m.health(root))[0]?.state !== 'stopping') await Bun.sleep(1)
  gate.resolve(); await releasing; expect(await work).toBeInstanceOf(Error); expect(calls).toBe(0); expect(closes).toBe(1)
})
test('reconfiguration closes changed hosts before commit and retains unchanged hosts', async () => {
  const root = await workspace(), events: string[] = [], other = { ...server, name: 'rust', extensions: ['.rs'] }
  const m = mk({ servers: [server, other] }, async o => (events.push(`start:${o.command}`), { execute: async () => o.command, close: async () => { events.push(`close:${o.command}`) } }))
  await m.forWorkspace(root).execute(request); await m.forWorkspace(root).execute({ ...request, filePath: 'main.rs' })
  await m.reconfigure({ servers: [{ ...server, command: 'new-server' }, other] }, () => { events.push('commit'); return undefined })
  expect(events).toEqual(['start:configured-server', 'start:configured-server', 'close:configured-server', 'commit']); expect(await m.forWorkspace(root).execute(request)).toBe('new-server')
  await m.forWorkspace(root).execute({ ...request, filePath: 'main.rs' }); expect(events.filter(e => e.startsWith('start'))).toHaveLength(3)
})
test('failed persistence and cancellation retain prior configuration without replaying work', async () => {
  const root = await workspace(), m = mk({ servers: [server] }, async o => ({ execute: async () => o.command, close: async () => {} }))
  await m.forWorkspace(root).execute(request)
  await expect(m.reconfigure({ servers: [{ ...server, command: 'new' }] }, () => { throw new Error('stale revision') })).rejects.toThrow('stale revision')
  expect(await m.forWorkspace(root).execute(request)).toBe('configured-server'); let committed = false
  await expect(m.reconfigure({ servers: [] }, () => { committed = true; return undefined }, AbortSignal.abort())).rejects.toThrow('cancelled'); expect(committed).toBe(false); expect(m.configured).toBe(true)
})
test('settings updates reject concurrent edits and new requests while cleanup is pending', async () => {
  const root = await workspace(), gate = Promise.withResolvers<void>(), m = mk({ servers: [server] }, async () => ({ execute: async () => 'ok', close: async () => { await gate.promise } }))
  await m.forWorkspace(root).execute(request); const changing = m.reconfigure({ servers: [] }, () => undefined)
  await expect(m.reconfigure({ servers: [] }, () => undefined)).rejects.toThrow('already in progress'); await expect(m.forWorkspace(root).execute(request)).rejects.toThrow('update in progress')
  gate.resolve(); await changing; expect(m.configured).toBe(false)
})
test('cleanup failure prevents committing a new configuration', async () => {
  const root = await workspace(); let committed = false, fail = true
  const m = mk({ servers: [server] }, async () => ({ execute: async () => 'ok', close: async () => { if (fail) throw new Error('cleanup failed') } }))
  await m.forWorkspace(root).execute(request)
  try { await expect(m.reconfigure({ servers: [] }, () => { committed = true; return undefined })).rejects.toThrow('not saved'); expect(committed).toBe(false); expect(m.configured).toBe(true); expect((await m.health(root))[0]?.state).toBe('failed') } finally { fail = false }
})
