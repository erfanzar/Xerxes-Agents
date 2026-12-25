// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer, type Server, type Socket as NetSocket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, expect, setSystemTime, test } from 'bun:test'

import { DaemonRpc, MAX_FRAME_BYTES } from '../src/desktop/main/daemon.js'
import { bunBinaryOf, daemonArgv, daemonEntryOf } from '../src/desktop/main/spawn.js'

class FakeDaemon {
  readonly connections: NetSocket[] = []
  requests: Array<{ id: unknown; method: string; params?: Record<string, unknown> }> = []
  private server: Server
  private readonly autoReply: Set<string>
  constructor(readonly socketPath: string, autoReply: string[] = []) {
    this.autoReply = new Set(autoReply)
    this.server = createServer(socket => {
      this.connections.push(socket)
      socket.setEncoding('utf8')
      socket.on('error', () => {})
      let buffer = ''
      socket.on('data', chunk => {
        buffer += chunk
        for (let nl = buffer.indexOf('\n'); nl !== -1; nl = buffer.indexOf('\n')) {
          const line = buffer.slice(0, nl); buffer = buffer.slice(nl + 1)
          if (!line.trim()) continue
          try {
            const parsed = JSON.parse(line) as { id?: unknown; method?: string; params?: Record<string, unknown> }
            const method = String(parsed.method ?? '')
            this.requests.push({ id: parsed.id, method, ...(parsed.params ? { params: parsed.params } : {}) })
            if (parsed.id !== undefined && this.autoReply.has(method)) setImmediate(() => this.reply(parsed.id, { ok: true }))
          } catch {}
        }
      })
    })
  }
  listen(): Promise<void> { return new Promise(resolve => this.server.listen(this.socketPath, resolve)) }
  reply(id: unknown, result: unknown): void { this.send(`${JSON.stringify({ jsonrpc: '2.0', id, result })}\n`) }
  failWith(id: unknown, code: number, message: string): void { this.send(`${JSON.stringify({ jsonrpc: '2.0', id, error: { code, message } })}\n`) }
  event(type: string, payload: Record<string, unknown>): void { this.send(`${JSON.stringify({ method: 'event', params: { type, payload } })}\n`) }
  raw(text: string): void { this.send(text) }
  private send(text: string): void {
    const conn = this.connections.findLast(c => !c.destroyed)
    if (!conn) return
    conn.write(text)
    ;(conn as NetSocket & { flush?: () => void }).flush?.()
  }
  close(): void { for (const c of this.connections) c.destroy(); this.server.close() }
}

let dir: string, socketPath: string
beforeEach(() => { dir = mkdtempSync(join(tmpdir(), 'xd')); socketPath = join(dir, 'd.sock') })
afterEach(() => { rmSync(dir, { recursive: true, force: true }) })

const env = (): Record<string, string> => ({ XERXES_DAEMON_SOCKET: socketPath, XERXES_HOME: join(dir, 'home') })
const client = (deadlineMs = 2000) => new DaemonRpc({ projectDir: join(dir, 'project'), env: env(), deadlineMs })
const touch = (p: string): string => { mkdirSync(join(p, '..'), { recursive: true }); writeFileSync(p, ''); return p }
const until = async (check: () => boolean, what: string, budgetMs = 3000): Promise<void> => {
  const deadline = Date.now() + budgetMs
  while (!check()) { if (Date.now() > deadline) throw new Error(`timed out waiting for ${what}`); await Bun.sleep(10) }
}
const withDaemon = async (autoReply: string[], fn: (d: FakeDaemon, rpc: DaemonRpc) => Promise<void>, deadlineMs = 2000) => {
  const daemon = new FakeDaemon(socketPath, autoReply); await daemon.listen()
  const rpc = client(deadlineMs)
  try { await fn(daemon, rpc) } finally { rpc.dispose(); daemon.close() }
}

test('slow daemon startup retries reuse the child and recover when its socket appears', async () => {
  const directory = mkdtempSync(join(tmpdir(), 'xds-')), path = join(directory, 'daemon.sock')
  const child = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' })
  const exited = new Promise<void>(resolve => child.once('exit', () => resolve()))
  let launches = 0
  const rpc = new DaemonRpc({ projectDir: directory, env: { XERXES_DAEMON_SOCKET: path }, startupTimeoutMs: 25, launch: () => { launches += 1; return child } })
  const daemon = new FakeDaemon(path, ['runtime.status'])
  try {
    await expect(rpc.call('runtime.status', {})).rejects.toThrow('still starting')
    await expect(rpc.call('runtime.status', {})).rejects.toThrow('still starting')
    expect(launches).toBe(1)
    await daemon.listen()
    expect(await rpc.call<{ ok: boolean }>('runtime.status', {})).toEqual({ ok: true })
    expect(launches).toBe(1)
  } finally { rpc.dispose(); daemon.close(); child.kill('SIGTERM'); await exited; rmSync(directory, { recursive: true, force: true }) }
})

test('a runtime that is still closing when the app reconnects is replaced as soon as it is gone', async () => {
  const directory = mkdtempSync(join(tmpdir(), 'xds-')), path = join(directory, 'daemon.sock')
  const closing = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 1500)'], { stdio: 'ignore' }), next = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' })
  const exited = new Promise<void>(resolve => next.once('exit', () => resolve()))
  const daemon = new FakeDaemon(path, ['runtime.status'])
  let launches = 0
  const rpc = new DaemonRpc({ projectDir: directory, env: { XERXES_DAEMON_SOCKET: path }, startupTimeoutMs: 1_000, launch: () => {
    launches += 1
    if (launches === 1) return closing
    void daemon.listen(); return next
  } })
  try {
    await expect(rpc.call('runtime.status', {})).rejects.toThrow('still starting'); expect(launches).toBe(1)
    expect(await rpc.call<{ ok: boolean }>('runtime.status', {})).toEqual({ ok: true })
    expect(launches).toBe(2); expect(closing.exitCode).toBe(0)
  } finally { rpc.dispose(); daemon.close(); next.kill('SIGTERM'); await exited; rmSync(directory, { recursive: true, force: true }) }
})

test('requests correlate by id; results resolve', () => withDaemon([], async (daemon, rpc) => {
  const pending = rpc.call<{ ok: boolean }>('ping', { n: 1 })
  await until(() => daemon.requests.length === 1, 'request frame')
  daemon.reply(daemon.requests[0]!.id, { ok: true })
  expect(await pending).toEqual({ ok: true })
}))

test('rpc-level errors reject with code and message', () => withDaemon([], async (daemon, rpc) => {
  const pending = rpc.call('nope')
  await until(() => daemon.requests.length === 1, 'request frame')
  daemon.failWith(daemon.requests[0]!.id, -32000, 'no active session')
  await expect(pending).rejects.toThrow(/rpc -32000: no active session/)
}))

test('events fan out with type and payload', () => withDaemon(['bootstrap'], async (daemon, rpc) => {
  const seen: string[] = []
  rpc.onEvent(t => seen.push(t))
  await rpc.call('bootstrap', {})
  daemon.event('turn_begin', { session_id: 's' })
  daemon.event('text_part', { text: 'hi' })
  await until(() => seen.length === 2, 'two events')
  expect(seen).toEqual(['turn_begin', 'text_part'])
}))

test('frames split across writes reassemble; neighbouring frames survive', () => withDaemon(['warm'], async (_daemon, rpc) => {
  const events: string[] = []
  rpc.onEvent(t => events.push(t))
  await rpc.call('warm', {})
  const feed = (rpc as unknown as { onData: (chunk: string) => void }).onData.bind(rpc)
  const response = JSON.stringify({ jsonrpc: '2.0', id: 7, result: { part: true } })
  feed(response.slice(0, 12))
  feed(`${response.slice(12)}\n${JSON.stringify({ method: 'event', params: { type: 'joined', payload: {} } })}\n`)
  await until(() => events.includes('joined'), 'cross-frame event', 3000)
}))

test('oversized frames reject the waiters and drop the connection', () => withDaemon(['warm'], async (daemon, rpc) => {
  const errors: string[] = [], rejected = { done: false, message: '' }
  rpc.on('protocol_error', p => errors.push(String((p as { message: string }).message)))
  await rpc.call('warm', {})
  rpc.call('big').catch(e => { rejected.done = true; rejected.message = e.message })
  await until(() => daemon.requests.length === 1, 'request frame')
  ;(rpc as unknown as { onData: (chunk: string) => void }).onData(`x${'é'.repeat(MAX_FRAME_BYTES + 64)}\n`)
  await until(() => rejected.done && rejected.message.includes('maximum size'), 'waiter rejection', 3000)
  await until(() => errors.some(m => m.includes('maximum size')), 'protocol error', 3000)
  expect(rpc.online).toBe(false)
}))

test('daemon hangup rejects in-flight requests', () => withDaemon(['warm'], async (daemon, rpc) => {
  await rpc.call('warm', {})
  const pending = rpc.call('dies')
  await until(() => daemon.requests.length >= 2, 'second request frame')
  daemon.connections[0]?.destroy()
  await expect(pending).rejects.toThrow(/connection closed/)
}))

test('dispose stops retry loops and rejects new calls immediately', () => withDaemon(['warm'], async (_daemon, rpc) => {
  await rpc.call('warm', {})
  rpc.dispose()
  expect(rpc.online).toBe(false)
  await expect(rpc.call('after')).rejects.toThrow(/disposed/)
}))

test('daemon entry resolution: source first, dist fallback, explicit override', () => {
  const source = touch(join(dir, 'p', 'xerxes', 'src', 'cli.ts'))
  expect(daemonEntryOf(join(dir, 'p'), env())).toBe(source)
  const dist = touch(join(dir, 'q', 'xerxes', 'dist', 'cli.js'))
  expect(daemonEntryOf(join(dir, 'q'), env())).toBe(dist)
  const custom = touch(join(dir, 'custom.ts'))
  expect(daemonEntryOf(dir, { XERXES_TUI_BUN_DAEMON: custom })).toBe(custom)
  expect(() => daemonEntryOf(dir, { XERXES_TUI_BUN_DAEMON: '/missing/cli.ts' })).toThrow(/does not exist/)
})

test('daemon entry resolution falls back to the app checkout for any workspace', () => {
  const builtCli = touch(join(dir, 'checkout', 'src', 'cli.ts'))
  expect(daemonEntryOf(join(dir, 'some-workspace'), {}, join(dir, 'checkout', 'dist', 'desktop'))).toBe(builtCli)
  expect(daemonEntryOf(join(dir, 'other-workspace'), {}, join(dir, 'checkout', 'src', 'desktop', 'main'))).toBe(builtCli)
  const monoCli = touch(join(dir, 'repo', 'xerxes', 'src', 'cli.ts'))
  expect(daemonEntryOf(join(dir, 'elsewhere'), {}, join(dir, 'repo', 'xerxes', 'dist', 'desktop'))).toBe(monoCli)
  const ownCli = touch(join(dir, 'own', 'xerxes', 'src', 'cli.ts'))
  expect(daemonEntryOf(join(dir, 'own'), {}, join(dir, 'checkout', 'dist', 'desktop'))).toBe(ownCli)
  const packagedCli = touch(join(dir, 'packaged', 'Contents', 'Resources', 'runtime', 'cli.js'))
  expect(daemonEntryOf(join(dir, 'chosen-workspace'), {}, join(dir, 'packaged', 'Contents', 'Resources', 'app'))).toBe(packagedCli)
  expect(() => daemonEntryOf(dir, {}, join(dir, 'nowhere'))).toThrow(/Could not locate the Bun daemon entry/)
})

test('argv matches the frozen daemon launch contract', () => {
  const root = join(touch(join(dir, 'argv', 'xerxes', 'src', 'cli.ts')), '..', '..', '..')
  const { binary, args } = daemonArgv(root, '/s/d.sock', '/s/d.pid', {})
  expect(binary).toBe('bun')
  expect(args.slice(1)).toEqual(['daemon', '--project-dir', root, '--socket', '/s/d.sock', '--pid-file', '/s/d.pid'])
  expect(bunBinaryOf({ XERXES_TUI_BUN: '/opt/bun' })).toBe('/opt/bun')
})

test('SSH socket attachment keeps the remote project path and never launches locally', async () => {
  const fake = new FakeDaemon(socketPath, ['runtime.status']); await fake.listen()
  const rpc = new DaemonRpc({ projectDir: '/remote/project', socketPath, env: { XERXES_BUN: '/must-not-launch' }, deadlineMs: 2000 })
  try { expect(await rpc.call<Record<string, unknown>>('runtime.status')).toEqual({ ok: true }); expect(rpc.projectDir).toBe('/remote/project') } finally { rpc.dispose(); fake.close() }
  const missing = new DaemonRpc({ projectDir: '/remote/project', socketPath: join(dir, 'missing.sock'), env: { XERXES_BUN: '/must-not-launch' } })
  try { await expect(missing.call('runtime.status')).rejects.toThrow('SSH transport unavailable') } finally { missing.dispose() }
})

test('runtime update refuses remote transports without issuing a shutdown', async () => {
  const rpc = new DaemonRpc({ projectDir: '/remote', socketPath: '/missing' })
  expect(await rpc.restartRuntime()).toMatchObject({ ok: false, error: expect.stringContaining('remote machine') })
  rpc.dispose()
})

test('managed SSH update uses its host callback and reports the installed remote build', async () => {
  const fake = new FakeDaemon(socketPath, ['initialize']); await fake.listen()
  let updates = 0
  const rpc = new DaemonRpc({ projectDir: '/remote', socketPath, expectedRemoteBuildId: () => 'abcdef0123456789', remoteUpdate: async () => { updates++; return { ok: false, busy: true } } })
  try {
    expect(await rpc.call('initialize')).toMatchObject({ desktop_expected_daemon_build_id: 'abcdef0123456789' })
    expect(await rpc.restartRuntime()).toEqual({ ok: false, busy: true })
    expect(updates).toBe(1)
    expect(fake.requests.map(r => r.method)).toEqual(['initialize'])
  } finally { rpc.dispose(); fake.close() }
})

test('runtime update leaves busy and unsupported daemons connected', () => withDaemon([], async (daemon, rpc) => {
  const pending = rpc.restartRuntime()
  await until(() => daemon.requests.length === 1, 'restart request')
  expect(daemon.requests[0]!.method).toBe('runtime.restart_if_idle')
  daemon.reply(daemon.requests[0]!.id, { ok: false, busy: true })
  expect(await pending).toEqual({ ok: false, busy: true })
  expect(rpc.online).toBe(true)
  const unsupported = rpc.restartRuntime()
  await until(() => daemon.requests.length === 2, 'second restart request')
  daemon.reply(daemon.requests[1]!.id, { ok: false, error: 'Unknown method' })
  expect(await unsupported).toMatchObject({ ok: false, error: expect.stringContaining('older runtime') })
  expect(rpc.online).toBe(true)
}))

test('runtime update waits for the old connection to close before reconnecting', () => withDaemon([], async (daemon, rpc) => {
  let completed = false
  const pending = rpc.restartRuntime().then(r => { completed = true; return r })
  await until(() => daemon.requests.length === 1, 'restart request')
  daemon.reply(daemon.requests[0]!.id, { ok: true })
  await Bun.sleep(40)
  expect(completed).toBe(false)
  daemon.connections[0]!.destroy()
  expect(await pending).toEqual({ ok: true })
  expect(daemon.connections.length).toBeGreaterThan(1)
}))

test('explicit legacy restart checks activity and shuts down before reconnecting', () => withDaemon([], async (daemon, rpc) => {
  const pending = rpc.restartRuntime(true)
  const replies: Array<[string, Record<string, unknown>]> = [
    ['runtime.restart_if_idle', { ok: false, error: 'Unknown method: runtime.restart_if_idle' }],
    ['runtime.status', { ok: true, active_subagents: 0, channels_configured: false }],
    ['session.active_list', { ok: true, sessions: [{ key: 'session', status: 'idle', active_turn_id: '' }] }],
    ['terminal.list', { ok: true, terminals: [] }], ['monitor.list', { ok: true, monitors: [] }], ['shutdown', { ok: true }],
  ]
  for (const [index, [method, reply]] of replies.entries()) {
    await until(() => daemon.requests.length > index, method)
    expect(daemon.requests[index]!.method).toBe(method)
    daemon.reply(daemon.requests[index]!.id, reply)
  }
  await Bun.sleep(30)
  daemon.connections[0]!.destroy()
  expect(await pending).toEqual({ ok: true })
}))

test('explicit legacy restart refuses another session that is working', () => withDaemon([], async (daemon, rpc) => {
  const pending = rpc.restartRuntime(true)
  const seq: Record<string, unknown>[] = [{ ok: false, error: 'Unknown method' }, { ok: true, active_subagents: 0, channels_configured: false }, { ok: true, sessions: [{ key: 'other', status: 'working' }] }]
  for (const [i, rep] of seq.entries()) { await until(() => daemon.requests.length > i, `step ${i}`); daemon.reply(daemon.requests[i]!.id, rep) }
  expect(await pending).toEqual({ ok: false, busy: true })
  expect(daemon.requests.some(r => r.method === 'shutdown')).toBe(false)
}))

test('opening and resuming a desktop session uses its window target on the shared daemon', async () => {
  const fake = new FakeDaemon(socketPath, ['initialize', 'session.open', 'runtime.status']); await fake.listen()
  const rpc = new DaemonRpc({ projectDir: '/second/workspace', socketPath, deadlineMs: 2000 })
  try {
    await rpc.call('initialize', { session_key: 'second' })
    await rpc.call('initialize', { resume_session_id: 'saved', project_dir: '/wrong' })
    await rpc.call('session.open', { session_key: 'another' })
    await rpc.call('runtime.status')
    expect(fake.requests.filter(r => r.method === 'initialize' || r.method === 'session.open').map(r => r.params)).toEqual([
      { session_key: 'second', project_dir: '/second/workspace', session_owned_turns: true },
      { resume_session_id: 'saved', project_dir: '/second/workspace', session_owned_turns: true },
      { session_key: 'another', project_dir: '/second/workspace' },
    ])
    expect(fake.requests.findLast(r => r.method === 'runtime.status')?.params).toEqual({})
  } finally { rpc.dispose(); fake.close() }
})

test('initialize uses structured history without duplicate legacy replay events', async () => {
  const fake = new FakeDaemon(socketPath); await fake.listen()
  const rpc = new DaemonRpc({ projectDir: '/project', socketPath, deadlineMs: 2000 })
  const events: string[] = []; rpc.onEvent((_t, p) => events.push(String(p.body)))
  try {
    const initializing = rpc.call('initialize', { resume_session_id: 'saved' })
    await until(() => fake.requests.some(r => r.method === 'initialize'), 'initialize')
    const req = fake.requests.find(r => r.method === 'initialize')!
    fake.raw(JSON.stringify({ method: 'event', params: { type: 'notification', payload: { category: 'history', type: 'replay_user', body: 'Stored message' } } }) + '\n')
    fake.raw(JSON.stringify({ method: 'event', params: { type: 'notification', payload: { category: 'runtime', body: 'Live warning' } } }) + '\n')
    fake.reply(req.id, { ok: true, session: { messages: [{ role: 'user', content: 'Stored message' }] } })
    expect(await initializing).toMatchObject({ session: { messages: [{ content: 'Stored message' }] } })
    expect(events).toEqual(['Live warning'])
    fake.raw(JSON.stringify({ method: 'event', params: { type: 'notification', payload: { category: 'history', body: 'Explicit slash replay' } } }) + '\n')
    await until(() => events.length >= 2, 'slash replay')
    expect(events).toEqual(['Live warning', 'Explicit slash replay'])
  } finally { rpc.dispose(); fake.close() }
})

test('dead SSH tunnel is rebuilt once for concurrent requests without a local launch', async () => {
  const fake = new FakeDaemon(socketPath, ['initialize', 'runtime.status']); await fake.listen()
  let reconnects = 0
  const rpc = new DaemonRpc({ projectDir: '/remote/project', socketPath: join(dir, 'dead.sock'), launch: () => { throw new Error('Must not launch locally') }, reconnectRemote: async () => { reconnects++; await Bun.sleep(10); return socketPath } })
  try {
    const [initialized, status] = await Promise.all([rpc.call('initialize', { resume_session_id: 'original' }), rpc.call('runtime.status')])
    expect(initialized).toEqual({ ok: true }); expect(status).toEqual({ ok: true }); expect(reconnects).toBe(1)
    expect(fake.requests.find(r => r.method === 'initialize')?.params).toMatchObject({ resume_session_id: 'original', project_dir: '/remote/project' })
  } finally { rpc.dispose(); fake.close() }
})

test('SSH recovery errors remain actionable and disposal cancels an outstanding reconnect', async () => {
  const rejected = new DaemonRpc({ socketPath: join(dir, 'dead.sock'), reconnectRemote: async () => { throw new Error('Host key verification failed') } })
  try { await expect(rejected.call('runtime.status')).rejects.toThrow('Host key verification failed') } finally { rejected.dispose() }
  let started = false, aborted = false
  const rpc = new DaemonRpc({ socketPath: join(dir, 'dead.sock'), reconnectRemote: signal => new Promise((_res, rej) => { started = true; signal.addEventListener('abort', () => { aborted = true; rej(new Error('Connection cancelled')) }, { once: true }) }) })
  const result = rpc.call('runtime.status').catch(e => e)
  await until(() => started, 'SSH recovery start')
  rpc.dispose(); expect((await result).message).toBe('Connection cancelled'); expect(aborted).toBe(true); expect(rpc.online).toBe(false)
})

test('desktop negotiates a lease and reclaims it before resuming after a socket loss', async () => {
  const fake = new FakeDaemon(socketPath); await fake.listen()
  const rpc = new DaemonRpc({ projectDir: '/remote/project', socketPath, deadlineMs: 2000 })
  try {
    const opening = rpc.call('initialize', { resume_session_id: 'saved' })
    await until(() => fake.requests.length === 1, 'initialize')
    expect(fake.requests[0]!.params).toMatchObject({ session_owned_turns: true })
    fake.reply(fake.requests[0]!.id, { ok: true, connection_lease_supported: true })
    await until(() => fake.requests.length === 2, 'enable lease')
    expect(fake.requests[1]!.method).toBe('connection.lease')
    fake.reply(fake.requests[1]!.id, { ok: true, token: 'private-lease' })
    await opening
    fake.connections.at(-1)!.destroy()
    await until(() => !rpc.online, 'disconnected')
    const resuming = rpc.call('initialize', { resume_session_id: 'saved' })
    await until(() => fake.requests.length === 3, 'reclaim lease')
    expect(fake.requests[2]).toMatchObject({ method: 'connection.lease', params: { token: 'private-lease', project_dir: '/remote/project' } })
    fake.reply(fake.requests[2]!.id, { ok: true, token: 'private-lease' })
    await until(() => fake.requests.length === 4, 'resume initialize')
    expect(fake.requests[3]).toMatchObject({ method: 'initialize', params: { resume_session_id: 'saved' } })
    fake.reply(fake.requests[3]!.id, { ok: true, connection_lease_supported: true })
    await resuming
    expect(fake.requests).toHaveLength(4)
  } finally { rpc.dispose(); fake.close() }
})

test('private provider frames bypass desktop events, bound concurrency, and sanitize failures', async () => {
  const fake = new FakeDaemon(socketPath, ['warm', 'provider.remote.reply']); await fake.listen()
  const events: unknown[] = [], diagnostics: unknown[] = []
  let release: () => void = () => {}, aborted = false
  const pending = new Promise<void>(r => { release = r })
  const rpc = new DaemonRpc({ projectDir: dir, socketPath, providerRelay: async (_b, _f, signal) => { signal.addEventListener('abort', () => { aborted = true }, { once: true }); await pending; throw Error('private-sentinel') } })
  rpc.onEvent((type, payload) => events.push({ type, payload })); rpc.on('protocol_error', v => diagnostics.push(v))
  try {
    await rpc.call('warm')
    for (let i = 0; i < 17; i++) fake.raw(JSON.stringify({ method: 'provider.remote.request', params: { binding: 'a'.repeat(32), request_id: i.toString(16).padStart(32, '0'), frame: { op: 'next', id: 'stream' + i, request: { messages: [{ content: 'private-sentinel' }] } } } }) + '\n')
    await until(() => fake.requests.some(r => r.method === 'provider.remote.reply'), 'overflow reply')
    expect(fake.requests.find(r => r.method === 'provider.remote.reply')?.params?.reply).toEqual({ error: 'grant_unavailable' })
    release()
    await until(() => fake.requests.filter(r => r.method === 'provider.remote.reply').length === 17, 'private replies')
    expect(JSON.stringify(fake.requests)).not.toContain('private-sentinel')
    expect(JSON.stringify(events)).not.toContain('private-sentinel'); expect(diagnostics).toHaveLength(0)
    fake.raw('{"method":"provider.remote.request","secret":"private-sentinel"BROKEN\n')
    await until(() => diagnostics.length > 0, 'safe diagnostic'); expect(JSON.stringify(diagnostics)).not.toContain('private-sentinel')
    expect(aborted).toBe(false)
  } finally { release(); rpc.dispose(); fake.close() }
})

test('restart now asks an older busy runtime to shut down; a newer one is forced directly', () => withDaemon([], async (daemon, rpc) => {
  const legacy = rpc.restartRuntime(false, true)
  await until(() => daemon.requests.length === 1, 'forced restart request')
  expect(daemon.requests[0]).toMatchObject({ method: 'runtime.restart_if_idle', params: { force: true } })
  daemon.reply(daemon.requests[0]!.id, { ok: false, busy: true })
  await until(() => daemon.requests.length === 2, 'shutdown request')
  expect(daemon.requests[1]!.method).toBe('shutdown')
  daemon.reply(daemon.requests[1]!.id, { ok: false, error: 'kept running for the test' })
  expect(await legacy).toMatchObject({ ok: false })
  const modern = rpc.restartRuntime(false, true)
  await until(() => daemon.requests.length === 3, 'modern forced restart')
  daemon.reply(daemon.requests[2]!.id, { ok: false, busy: true, force_supported: true, blockers: ['x'] })
  expect(await modern).toMatchObject({ ok: false, busy: true, blockers: ['x'] })
  expect(daemon.requests.map(r => r.method)).toEqual(['runtime.restart_if_idle', 'shutdown', 'runtime.restart_if_idle'])
}))

test('a live SSH tunnel in front of a dead remote daemon is rebuilt instead of re-attached forever', async () => {
  const tunnelPath = join(dir, 'tunnel.sock'); let tunnelConnections = 0, reconnects = 0
  const tunnel = createServer(s => { tunnelConnections++; s.on('error', () => {}); setTimeout(() => s.destroy(), 20) })
  await new Promise<void>(r => tunnel.listen(tunnelPath, r))
  const fake = new FakeDaemon(socketPath, ['runtime.status']); await fake.listen()
  const online: boolean[] = []
  const rpc = new DaemonRpc({ projectDir: '/remote/project', socketPath: tunnelPath, deadlineMs: 2000, launch: () => { throw new Error('Must not launch locally') }, reconnectRemote: async () => { reconnects++; return socketPath } })
  rpc.onConnection(v => online.push(v))
  try {
    await expect(rpc.call('runtime.status')).rejects.toThrow('connection closed')
    await until(() => reconnects === 1, 'remote rebuild after silent closes')
    expect(await rpc.call<Record<string, unknown>>('runtime.status')).toEqual({ ok: true })
    expect(tunnelConnections).toBe(2)
    await Bun.sleep(300)
    expect(reconnects).toBe(1); expect(online.at(-1)).toBe(true)
  } finally { rpc.dispose(); fake.close(); tunnel.close() }
})

test('restart now reaches the SSH host with force; a busy host is not re-bootstrapped on every heartbeat', async () => {
  const forced: boolean[] = []
  const rpc = new DaemonRpc({ projectDir: '/remote', socketPath, remoteUpdate: async f => { forced.push(f); return { ok: false, busy: true, blockers: ['Messaging channels are connected'] } } })
  try {
    expect(await rpc.restartRuntime()).toEqual({ ok: false, busy: true, blockers: ['Messaging channels are connected'] })
    expect(await rpc.restartRuntime()).toEqual({ ok: false, busy: true, blockers: ['Messaging channels are connected'] })
    expect(forced).toEqual([false])
    await rpc.restartRuntime(true, true)
    expect(forced).toEqual([false, true])
  } finally { rpc.dispose() }
})

test('a host waiting on a goal round is asked again well inside its two-minute hold; a busy host only after minutes', async () => {
  const calls: number[] = []; let goalRound = true
  const rpc = new DaemonRpc({ projectDir: '/remote', socketPath, remoteUpdate: async () => { calls.push(Date.now()); return goalRound ? { ok: false, busy: true, blockers: ['Goal round in “Ship it”'], waiting_for_goal_round: true } : { ok: false, busy: true, blockers: ['Work in “Ship it”'] } } })
  const start = Date.now()
  try {
    await rpc.restartRuntime()
    setSystemTime(new Date(start + 10_000)); expect(await rpc.restartRuntime()).toMatchObject({ busy: true, waiting_for_goal_round: true }); expect(calls).toHaveLength(1)
    setSystemTime(new Date(start + 30_000)); await rpc.restartRuntime(); expect(calls).toHaveLength(2)
    goalRound = false
    setSystemTime(new Date(start + 60_000)); await rpc.restartRuntime(); expect(calls).toHaveLength(3)
    setSystemTime(new Date(start + 120_000)); await rpc.restartRuntime(); expect(calls).toHaveLength(3)
    setSystemTime(new Date(start + 181_000)); await rpc.restartRuntime(); expect(calls).toHaveLength(4)
  } finally { setSystemTime(); rpc.dispose() }
})

test('a remote update does not rebuild the tunnel while the host daemon restarts behind it', async () => {
  const before = new FakeDaemon(socketPath, ['runtime.status']); await before.listen()
  let after: FakeDaemon | undefined, reconnects = 0, tunnelConnections = 0
  const rpc = new DaemonRpc({
    projectDir: '/remote/project', socketPath, deadlineMs: 2000, launch: () => { throw new Error('Must not launch locally') },
    reconnectRemote: async () => { reconnects++; return socketPath },
    remoteUpdate: async () => {
      before.close(); rmSync(socketPath, { force: true })
      const tunnel = createServer(s => { tunnelConnections++; s.on('error', () => {}); setTimeout(() => s.destroy(), 20) })
      await new Promise<void>(r => tunnel.listen(socketPath, r))
      await until(() => tunnelConnections >= 3, 'reattaching through the update', 6000)
      await new Promise<void>(r => tunnel.close(() => r()))
      rmSync(socketPath, { force: true })
      after = new FakeDaemon(socketPath, ['runtime.status']); await after.listen()
      return { ok: true }
    },
  })
  try {
    expect(await rpc.call<Record<string, unknown>>('runtime.status')).toEqual({ ok: true })
    expect(await rpc.restartRuntime()).toEqual({ ok: true })
    expect(reconnects).toBe(0)
    expect(await rpc.call<Record<string, unknown>>('runtime.status')).toEqual({ ok: true })
    expect(reconnects).toBe(0)
  } finally { rpc.dispose(); before.close(); after?.close() }
}, 10000)

test('a call stays alive while the runtime keeps sending events, and times out once it goes quiet', () => withDaemon([], async (daemon, rpc) => {
  const compacting = rpc.call<{ ok: boolean }>('slash', { command: '/compact' })
  await until(() => daemon.requests.length === 1, 'slash frame')
  for (let step = 0; step < 6; step++) { await Bun.sleep(75); daemon.event('status_update', { kind: 'compressing', text: `Compacting: summary request ${step + 1}…` }) }
  daemon.reply(daemon.requests[0]!.id, { ok: true })
  expect(await compacting).toEqual({ ok: true })
  const quiet = rpc.call('slash', { command: '/compact' })
  await until(() => daemon.requests.length === 2, 'second slash frame')
  await expect(quiet).rejects.toThrow('rpc timeout: slash (150ms)')
}, 150))
