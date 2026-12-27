// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { appendFileSync } from 'node:fs'
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createLocalServer, savedConversationLimits, ServerError, type ServerPorts } from '../src/local/server.js'

let dir: string
beforeEach(async () => { dir = await mkdtemp(join(tmpdir(), 'xerxes-local-srv-')) })
afterEach(async () => { await rm(dir, { recursive: true, force: true }) })

interface Fake {
  readonly ports: ServerPorts; readonly spawned: { argv: string[]; logPath: string; env?: Readonly<Record<string, string>> }[]; readonly signals: { pid: number; signal: string }[]
  readonly alive: Set<number>; readonly commands: Map<number, string>
  health: 'ok' | 'down'; portBusy: boolean; binary: string | undefined; ignoreSigterm: boolean
  exitImmediately: number | undefined; logLine: string; ran: string[][]; versionOutput: string | undefined
}

function fake(): Fake {
  let clock = 1_000_000
  const state: Fake = {
    spawned: [], signals: [], alive: new Set(), commands: new Map(), health: 'ok', portBusy: false, binary: '/opt/bin/llama-server',
    ignoreSigterm: false, exitImmediately: undefined, logLine: 'loading model...', ran: [], versionOutput: undefined, ports: undefined as unknown as ServerPorts,
  }
  const ports: ServerPorts = {
    which: () => state.binary, exists: async p => p === state.binary, portInUse: async () => state.portBusy,
    isPidAlive: pid => state.alive.has(pid), commandOf: async pid => state.commands.get(pid),
    sleep: async ms => { clock += ms }, now: () => clock,
    fetch: async () => { if (state.health === 'down') throw new Error('ECONNREFUSED'); return { status: 200 } },
    signal(pid, signal) { state.signals.push({ pid, signal }); if (signal === 'SIGKILL' || !state.ignoreSigterm) state.alive.delete(pid) },
    run: async argv => { state.ran.push([...argv]); if (state.versionOutput === undefined) throw new Error('not found'); return { exitCode: 0, output: state.versionOutput } },
    spawn(argv, { logPath, env }) {
      state.spawned.push({ argv, logPath, ...(env === undefined ? {} : { env }) }); appendFileSync(logPath, `${state.logLine}\n`)
      const pid = 4242
      if (state.exitImmediately !== undefined) return { pid, exited: Promise.resolve(state.exitImmediately) }
      state.alive.add(pid); state.commands.set(pid, argv.join(' '))
      return { pid, exited: new Promise<number>(() => undefined) }
    },
  }
  return Object.assign(state, { ports })
}

const start = { modelPath: '/models/bonsai-9b.gguf', port: 11581, ctxSize: 8192 }

describe('createLocalServer', () => {
  test('spawns the exact argv, writes state, and returns once /health is 200', async () => {
    const f = fake(), status = await createLocalServer(f.ports, { stateDir: dir }).start(start)
    expect(f.spawned).toHaveLength(1)
    expect(f.spawned[0]?.argv).toEqual(['/opt/bin/llama-server', '-m', '/models/bonsai-9b.gguf', '--host', '127.0.0.1', '--port', '11581', '--ctx-size', '8192', '--parallel', '1', '--jinja'])
    expect(status).toMatchObject({ running: true, healthy: true, pid: 4242, port: 11581 })
    const state = JSON.parse(await readFile(join(dir, 'server.json'), 'utf8'))
    expect(state).toMatchObject({ pid: 4242, port: 11581, model: '/models/bonsai-9b.gguf', logPath: join(dir, 'llama-server.log') })
    expect(typeof state.startedAt).toBe('string')
  })

  test('limits what llama-server keeps of earlier conversations to a share of the memory here', async () => {
    const f = fake(); await createLocalServer(f.ports, { stateDir: dir, totalMemBytes: 24 * 1024 ** 3 }).start(start)
    expect(f.spawned[0]?.env).toEqual({ LLAMA_ARG_CACHE_RAM: '2048', LLAMA_ARG_CTX_CHECKPOINTS: '8', LLAMA_ARG_BATCH: '512' })
    expect(savedConversationLimits(4 * 1024 ** 3).LLAMA_ARG_CACHE_RAM).toBe('512')
    expect(savedConversationLimits(256 * 1024 ** 3)).toEqual({ LLAMA_ARG_CACHE_RAM: '8192', LLAMA_ARG_CTX_CHECKPOINTS: '16' })
  })

  test('a configured llama_server_path is used, and a missing binary is an actionable error', async () => {
    const f = fake(); f.binary = undefined
    const error = await createLocalServer(f.ports, { stateDir: dir }).start(start).catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ServerError); expect((error as ServerError).code).toBe('BINARY_NOT_FOUND')
    expect((error as ServerError).message).toContain('brew install llama.cpp'); expect((error as ServerError).message).toContain('github.com/ggml-org/llama.cpp/releases'); expect(f.spawned).toEqual([])
    const missing = await createLocalServer(f.ports, { stateDir: dir, binaryPath: '/nowhere/llama-server' }).start(start).catch((e: unknown) => e)
    expect((missing as ServerError).message).toContain('/nowhere/llama-server')
  })

  test('a port in use is refused before spawning', async () => {
    const f = fake(); f.portBusy = true
    const error = await createLocalServer(f.ports, { stateDir: dir }).start(start).catch((e: unknown) => e)
    expect((error as ServerError).code).toBe('PORT_IN_USE'); expect((error as ServerError).message).toContain('11581'); expect(f.spawned).toEqual([])
  })

  test('health timeout kills the child, removes state and reports the log tail', async () => {
    const f = fake(); f.health = 'down'; f.logLine = 'error: failed to load model'
    const error = await createLocalServer(f.ports, { stateDir: dir, pollMs: 100, graceMs: 1000 }).start({ ...start, timeoutMs: 1000 }).catch((e: unknown) => e)
    expect((error as ServerError).code).toBe('START_TIMEOUT'); expect((error as ServerError).message).toContain('failed to load model')
    expect(f.signals).toEqual([{ pid: 4242, signal: 'SIGTERM' }]); expect(f.alive.has(4242)).toBe(false)
    await expect(stat(join(dir, 'server.json'))).rejects.toThrow()
  })

  test('a child that ignores SIGTERM is SIGKILLed after the grace period', async () => {
    const f = fake(); f.health = 'down'; f.ignoreSigterm = true
    await createLocalServer(f.ports, { stateDir: dir, pollMs: 100, graceMs: 500 }).start({ ...start, timeoutMs: 300 }).catch(() => undefined)
    expect(f.signals.map(s => s.signal)).toEqual(['SIGTERM', 'SIGKILL'])
  })

  test('a child that exits before becoming healthy fails fast with its log', async () => {
    const f = fake(); f.health = 'down'; f.exitImmediately = 3; f.logLine = 'unknown model architecture'
    const error = await createLocalServer(f.ports, { stateDir: dir, pollMs: 50 }).start({ ...start, timeoutMs: 60_000 }).catch((e: unknown) => e)
    expect((error as ServerError).code).toBe('START_FAILED'); expect((error as ServerError).message).toContain('code 3')
    expect((error as ServerError).message).toContain('unknown model architecture'); await expect(stat(join(dir, 'server.json'))).rejects.toThrow()
  })

  test('status with a stale pid reports stale and not running', async () => {
    await writeFile(join(dir, 'server.json'), JSON.stringify({ pid: 999, port: 11581, model: '/m.gguf', startedAt: 'x', logPath: '/l', bin: '/opt/bin/llama-server' }))
    expect(await createLocalServer(fake().ports, { stateDir: dir }).status()).toMatchObject({ running: false, healthy: false, stale: true, pid: 999 })
  })

  test('status with no state file is simply not running', async () => {
    expect(await createLocalServer(fake().ports, { stateDir: dir }).status()).toEqual({ running: false, healthy: false, stale: false })
  })

  test('status reflects /health of a running server', async () => {
    const f = fake(), server = createLocalServer(f.ports, { stateDir: dir })
    await server.start(start); f.health = 'down'
    expect(await server.status()).toMatchObject({ running: true, healthy: false })
  })

  test('stop sends SIGTERM to our server and removes state', async () => {
    const f = fake(), server = createLocalServer(f.ports, { stateDir: dir, graceMs: 500 })
    await server.start(start)
    expect(await server.stop()).toEqual({ stopped: true, pid: 4242, forced: false })
    expect(f.signals).toEqual([{ pid: 4242, signal: 'SIGTERM' }]); await expect(stat(join(dir, 'server.json'))).rejects.toThrow()
  })

  test('stop never signals a recycled pid whose command does not match', async () => {
    const f = fake(); f.alive.add(777); f.commands.set(777, '/usr/bin/some-other-program --serve')
    await writeFile(join(dir, 'server.json'), JSON.stringify({ pid: 777, port: 11581, model: '/m.gguf', startedAt: 'x', logPath: '/l', bin: '/opt/bin/llama-server' }))
    expect(await createLocalServer(f.ports, { stateDir: dir }).stop()).toEqual({ stopped: false, reason: 'foreign-process', pid: 777 })
    expect(f.signals).toEqual([]); expect(f.alive.has(777)).toBe(true)
  })

  test('stop with a dead recorded pid cleans up without signalling', async () => {
    await writeFile(join(dir, 'server.json'), JSON.stringify({ pid: 5, port: 1, model: '/m.gguf', startedAt: 'x', logPath: '/l', bin: '/b/llama-server' }))
    const server = createLocalServer(fake().ports, { stateDir: dir })
    expect(await server.stop()).toEqual({ stopped: false, reason: 'stale', pid: 5 }); expect(await server.stop()).toEqual({ stopped: false, reason: 'not-running' })
  })

  test('starting while one is already running is refused', async () => {
    const f = fake(), server = createLocalServer(f.ports, { stateDir: dir })
    await server.start(start)
    expect((await server.start(start).catch((e: unknown) => e) as ServerError).code).toBe('ALREADY_RUNNING')
    expect(f.spawned).toHaveLength(1)
  })
})
