// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn as spawnChild } from 'node:child_process'
import { closeSync, openSync } from 'node:fs'
import { mkdir, open, rm } from 'node:fs/promises'
import { createServer } from 'node:net'
import { totalmem } from 'node:os'
import { basename, dirname, join } from 'node:path'

import { XerxesError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { findLlamaServer } from './engineInstall.js'
import { whichEngine } from './enginePath.js'
import type { EngineRecovery, EngineTarget } from './engineRecovery.js'
import { pollUntil, posInt, readStateJson, spawnCaptured, writePrivateJson } from './shared.js'

export const DEFAULT_HEALTH_TIMEOUT_MS = 180_000
const VERSION_TIMEOUT_MS = 10_000, DEFAULT_POLL_MS = 500, DEFAULT_GRACE_MS = 10_000, LOG_TAIL_BYTES = 4096, PS_TIMEOUT_MS = 5000

export type ServerErrorCode =
  | 'BINARY_NOT_FOUND' | 'PORT_IN_USE' | 'ALREADY_RUNNING' | 'START_FAILED' | 'START_TIMEOUT' | 'LOAD_FAILED' | 'STOP_FAILED'

export class ServerError extends XerxesError {
  readonly code: ServerErrorCode
  constructor(code: ServerErrorCode, message: string, details: Record<string, unknown> = {}) { super(message, { code, ...details }); this.code = code }
}

export interface SpawnedProcess { readonly pid: number; readonly exited: Promise<number> }
export interface ServerPorts {
  which(name: string): string | undefined; exists(path: string): Promise<boolean>
  spawn(argv: string[], options: { readonly logPath: string; readonly env?: Readonly<Record<string, string>> }): SpawnedProcess
  fetch(url: string, init: { readonly signal?: AbortSignal }): Promise<{ readonly status: number }>
  isPidAlive(pid: number): boolean; commandOf(pid: number): Promise<string | undefined>
  signal(pid: number, signal: 'SIGTERM' | 'SIGKILL'): void; portInUse(port: number): Promise<boolean>
  run(argv: readonly string[], timeoutMs: number): Promise<{ readonly exitCode: number; readonly output: string }>
  sleep(ms: number): Promise<void>; now(): number
}
export type ManagedEngine = 'llama-server' | 'mlx'
export interface LocalServerState {
  readonly pid: number; readonly port: number; readonly model: string
  readonly startedAt: string; readonly logPath: string; readonly bin: string; readonly ctxSize?: number
}
export interface ServerStatus {
  readonly running: boolean; readonly healthy: boolean; readonly stale: boolean
  readonly pid?: number; readonly port?: number; readonly model?: string
  readonly startedAt?: string; readonly logPath?: string; readonly contextLength?: number
}
export interface StartOptions { readonly modelPath: string; readonly port: number; readonly ctxSize: number; readonly timeoutMs?: number }
export type StopResult =
  | { readonly stopped: true; readonly pid: number; readonly forced: boolean }
  | { readonly stopped: false; readonly reason: 'not-running' | 'stale' | 'foreign-process'; readonly pid?: number }
export interface LocalServer {
  readonly engine: ManagedEngine
  findBinary(): Promise<string | undefined>; version(): Promise<string | undefined>
  start(options: StartOptions): Promise<ServerStatus>; stop(): Promise<StopResult>
  /** Restarts an engine Xerxes started that exited, or that is alive but whose log shows its GPU backend failed after its last reply. */
  status(): Promise<ServerStatus>; recover(target: EngineTarget): Promise<EngineRecovery>
}
export interface LocalServerOptions {
  readonly engine?: ManagedEngine; readonly binaryPath?: string; readonly stateDir?: string
  readonly pollMs?: number; readonly graceMs?: number; readonly totalMemBytes?: number
}

export const BINARY_INSTALL_HELP =
  'llama-server (llama.cpp) was not found. Install it with `brew install llama.cpp` (macOS/Linux) or from ' +
  'https://github.com/ggml-org/llama.cpp/releases, then put `llama-server` on PATH or set ' +
  '`runtime.local.llama_server_path` in ~/.xerxes/daemon/config.json (or XERXES_LOCAL_LLAMA_SERVER).'

export const MLX_INSTALL_HELP =
  'mlx_lm.server (mlx-lm) was not found. Install it on Apple silicon with `uv tool install mlx-lm` ' +
  '(or `pip install mlx-lm`), then put `mlx_lm.server` on PATH or set `runtime.local.mlx_server_path` ' +
  'in ~/.xerxes/daemon/config.json (or XERXES_LOCAL_MLX_SERVER).'

interface EngineSpec {
  readonly label: string; readonly binary: string; readonly stateFile: string; readonly logFile: string; readonly installHelp: string
  argv(bin: string, start: StartOptions): string[]; versionArgv(bin: string): string[]
  env?(totalMemBytes: number): Readonly<Record<string, string>>
}

const MIB = 1024 ** 2
/**
 * What llama-server may keep of earlier conversations, on top of the model itself. Its own defaults (8 GiB of saved
 * conversations, 32 checkpoints in the open one) let a 27B model grow to 12 GB on a 24 GB Mac and push other apps to
 * disk. Given as environment, not flags: a build too old to know one ignores it instead of refusing to start.
 */
export function savedConversationLimits(totalMemBytes: number): Readonly<Record<string, string>> {
  const cacheMib = Math.min(8_192, Math.max(512, Math.round(totalMemBytes / 12 / MIB / 256) * 256))
  return { LLAMA_ARG_CACHE_RAM: String(cacheMib), LLAMA_ARG_CTX_CHECKPOINTS: totalMemBytes >= 48 * 1024 ** 3 ? '16' : '8' }
}

/**
 * How many tokens of a prompt llama.cpp reads before it looks whether anyone still wants the reply. Its own 2,048 take a
 * 27B model on a laptop over ten seconds, in which Stop does nothing. It computes 512 at a time either way. Work already
 * handed to the GPU still finishes, so the next request waits about 9 seconds (27B, M4 Pro), not one step of 512.
 */
const STOPPABLE_BATCH = '512'

const ENGINES: Readonly<Record<ManagedEngine, EngineSpec>> = {
  'llama-server': {
    label: 'llama-server', binary: 'llama-server', stateFile: 'server.json', logFile: 'llama-server.log', installHelp: BINARY_INSTALL_HELP,
    // One slot, as LM Studio and mlx_lm.server run here and as Prism's Bonsai cards ask: left alone,
    // llama.cpp opens four, so a lead's parallel child agents decode at once on one GPU.
    argv: (bin, s) => [bin, '-m', s.modelPath, '--host', '127.0.0.1', '--port', String(s.port), '--ctx-size', String(s.ctxSize), '--parallel', '1', '--jinja'],
    versionArgv: bin => [bin, '--version'],
    env: memory => ({ ...savedConversationLimits(memory), LLAMA_ARG_BATCH: STOPPABLE_BATCH }),
  },
  mlx: {
    label: 'mlx_lm.server', binary: 'mlx_lm.server', stateFile: 'mlx-server.json', logFile: 'mlx-server.log', installHelp: MLX_INSTALL_HELP,
    argv: (bin, s) => [bin, '--model', s.modelPath, '--host', '127.0.0.1', '--port', String(s.port), '--decode-concurrency', '1', '--prompt-concurrency', '1', '--prompt-cache-size', '2'],
    versionArgv: bin => [join(dirname(bin), 'mlx_lm'), '--version'],
  },
}

const isState = (v: unknown): v is LocalServerState =>
  isRecord(v) && posInt(v.pid) !== undefined && typeof v.port === 'number' && typeof v.model === 'string' &&
  typeof v.startedAt === 'string' && typeof v.logPath === 'string' && typeof v.bin === 'string' &&
  (v.ctxSize === undefined || posInt(v.ctxSize) !== undefined)

/** Enough of llama-server's log to hold one failed request's error lines. */
const BACKEND_LOG_TAIL_BYTES = 16_384

/** llama.cpp's lines when a GPU backend has failed ("recreate the backend to recover"). */
const BACKEND_FAILED = /backend is in error state|failed to compute graph|decode\(\) failed: Compute error/g
const GPU_OUT_OF_MEMORY = /Insufficient Memory|OutOfMemory|out of memory/i

/**
 * Whether llama-server's log tail shows its GPU backend failed after its last
 * reply (it prints timings only while it answers), and whether it ran out of
 * GPU memory. Undefined when the server answered since, or never failed.
 */
export function backendFailure(logTail: string): 'out-of-memory' | 'failed' | undefined {
  let lastFailure = -1
  for (const match of logTail.matchAll(BACKEND_FAILED)) lastFailure = match.index
  if (lastFailure < 0 || logTail.lastIndexOf('print_timing') > lastFailure) return undefined
  return GPU_OUT_OF_MEMORY.test(logTail) ? 'out-of-memory' : 'failed'
}

/** Last bytes of a log file; empty string when the log is missing. */
export async function readLogTail(path: string, bytes = LOG_TAIL_BYTES): Promise<string> {
  let handle
  try { handle = await open(path, 'r') } catch { return '' }
  try {
    const { size } = await handle.stat(), length = Math.min(size, bytes), buffer = Buffer.alloc(length)
    await handle.read(buffer, 0, length, size - length)
    let start = 0
    if (size > length) while (start < length && (buffer[start]! & 0xc0) === 0x80) start += 1
    return buffer.subarray(start).toString('utf8').trim()
  } finally { await handle.close() }
}

export function createLocalServer(ports: ServerPorts, options: LocalServerOptions = {}): LocalServer {
  const engine = options.engine ?? 'llama-server', spec = ENGINES[engine]
  const stateDir = options.stateDir ?? join(xerxesHome(), 'local')
  const statePath = join(stateDir, spec.stateFile), logPath = join(stateDir, spec.logFile)
  const pollMs = options.pollMs ?? DEFAULT_POLL_MS, graceMs = options.graceMs ?? DEFAULT_GRACE_MS
  const readState = () => readStateJson(statePath, isState), removeState = () => rm(statePath, { force: true })

  const findBinary = async (): Promise<string | undefined> =>
    options.binaryPath !== undefined ? ((await ports.exists(options.binaryPath)) ? options.binaryPath : undefined) : ports.which(spec.binary)

  async function version(): Promise<string | undefined> {
    const bin = await findBinary()
    if (bin === undefined) return undefined
    const argv = spec.versionArgv(bin)
    if (argv[0] !== bin && !(await ports.exists(argv[0]!))) return undefined
    try { const out = (await ports.run(argv, VERSION_TIMEOUT_MS)).output.trim(); return out === '' ? undefined : out }
    catch { return undefined }
  }

  async function ownership(state: LocalServerState): Promise<'running' | 'dead' | 'foreign'> {
    if (!ports.isPidAlive(state.pid)) return 'dead'
    const cmd = await ports.commandOf(state.pid)
    return cmd !== undefined && cmd.includes(basename(state.bin)) && cmd.includes(state.model) ? 'running' : 'foreign'
  }

  const healthy = async (port: number): Promise<boolean> => {
    try { return (await ports.fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) })).status === 200 }
    catch { return false }
  }
  const waitForExit = async (pid: number, withinMs: number): Promise<boolean> =>
    (await pollUntil(ports, withinMs, Math.min(pollMs, 200), async () => ports.isPidAlive(pid) ? undefined : true)) === true

  async function terminateOwnChild(pid: number): Promise<void> {
    try { ports.signal(pid, 'SIGTERM') } catch { return }
    if (await waitForExit(pid, graceMs)) return
    try { ports.signal(pid, 'SIGKILL') } catch { /* already gone */ }
  }

  async function status(): Promise<ServerStatus> {
    const state = await readState()
    if (state === undefined) return { running: false, healthy: false, stale: false }
    if ((await ownership(state)) !== 'running') return { running: false, healthy: false, stale: true, pid: state.pid, port: state.port, model: state.model }
    return {
      running: true, healthy: await healthy(state.port), stale: false,
      pid: state.pid, port: state.port, model: state.model, startedAt: state.startedAt, logPath: state.logPath,
      ...(state.ctxSize === undefined ? {} : { contextLength: state.ctxSize }),
    }
  }

  async function start(opts: StartOptions): Promise<ServerStatus> {
    const existing = await readState()
    if (existing !== undefined) {
      if ((await ownership(existing)) === 'running') {
        throw new ServerError('ALREADY_RUNNING', `A local server is already running (pid ${existing.pid}, port ${existing.port}). Run \`xerxes local stop\` first.`, { pid: existing.pid, port: existing.port })
      }
      await removeState()
    }
    const bin = await findBinary()
    if (bin === undefined) {
      throw new ServerError('BINARY_NOT_FOUND', options.binaryPath === undefined ? spec.installHelp : `${spec.label} not found at the configured path ${options.binaryPath}. ${spec.installHelp}`)
    }
    if (await ports.portInUse(opts.port)) {
      throw new ServerError('PORT_IN_USE', `Port ${opts.port} is already in use. Stop whatever is listening on it or choose another with \`runtime.local.port\` (or XERXES_LOCAL_PORT).`, { port: opts.port })
    }
    await mkdir(stateDir, { recursive: true, mode: 0o700 }); await rm(logPath, { force: true })
    let child: SpawnedProcess
    const env = spec.env?.(options.totalMemBytes ?? totalmem())
    try { child = ports.spawn(spec.argv(bin, opts), { logPath, ...(env === undefined ? {} : { env }) }) }
    catch (error) { throw new ServerError('START_FAILED', `Could not start ${bin}: ${errorMessage(error)}`) }
    const startedAt = new Date(ports.now()).toISOString()
    await writePrivateJson(statePath, { pid: child.pid, port: opts.port, model: opts.modelPath, startedAt, logPath, bin, ctxSize: opts.ctxSize })

    let exitCode: number | undefined
    void child.exited.then(code => { exitCode = code })
    const timeoutMs = opts.timeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS
    const outcome = await pollUntil<'healthy' | number>(ports, timeoutMs, pollMs, async () =>
      exitCode !== undefined ? exitCode : (await healthy(opts.port)) ? 'healthy' : undefined,
    )
    if (outcome !== 'healthy') {
      if (outcome === undefined) await terminateOwnChild(child.pid)
      await removeState()
      const tail = await readLogTail(logPath), suffix = tail === '' ? '' : `\nLog tail (${logPath}):\n${tail}`
      throw outcome === undefined
        ? new ServerError('START_TIMEOUT', `${spec.label} did not report healthy on port ${opts.port} within ${Math.round(timeoutMs / 1000)}s and was stopped.${suffix}`, { timeoutMs, logPath })
        : new ServerError('START_FAILED', `${spec.label} exited with code ${outcome} before it became healthy.${suffix}`, { exitCode: outcome, logPath })
    }
    return { running: true, healthy: true, stale: false, pid: child.pid, port: opts.port, model: opts.modelPath, startedAt, logPath }
  }

  async function stop(): Promise<StopResult> {
    const state = await readState()
    if (state === undefined) return { stopped: false, reason: 'not-running' }
    const own = await ownership(state)
    if (own !== 'running') { await removeState(); return { stopped: false, reason: own === 'dead' ? 'stale' : 'foreign-process', pid: state.pid } }
    ports.signal(state.pid, 'SIGTERM')
    let forced = false
    if (!(await waitForExit(state.pid, graceMs)) && (await ownership(state)) === 'running') {
      ports.signal(state.pid, 'SIGKILL'); forced = true; await waitForExit(state.pid, graceMs)
    }
    await removeState()
    return { stopped: true, pid: state.pid, forced }
  }

  async function recover(target: EngineTarget): Promise<EngineRecovery> {
    const state = await readState()
    if (state === undefined || state.ctxSize === undefined) return { recovered: false, reason: 'not-managed' }
    if (state.port !== target.port) return { recovered: false, reason: 'other-endpoint' }
    if ((await ownership(state)) === 'running') {
      // A live process may be loading or busy and is left alone, unless its
      // own log says its GPU backend failed after its last reply: llama.cpp
      // then answers every request with "Compute error" until it restarts.
      const failure = engine === 'llama-server' ? backendFailure(await readLogTail(state.logPath, BACKEND_LOG_TAIL_BYTES)) : undefined
      if (failure === undefined) return { recovered: false, reason: 'still-running' }
      await stop()
      await start({ modelPath: state.model, port: state.port, ctxSize: state.ctxSize })
      return {
        recovered: true,
        message: failure === 'out-of-memory'
          ? `${spec.label} ran out of GPU memory and stopped answering (another app or model server may be using the GPU). Xerxes restarted it with its ${state.ctxSize}-token window and is retrying the step once.`
          : `${spec.label}'s GPU backend failed and it stopped answering. Xerxes restarted it with its ${state.ctxSize}-token window and is retrying the step once.`,
      }
    }
    await start({ modelPath: state.model, port: state.port, ctxSize: state.ctxSize })
    return { recovered: true, message: `${spec.label} had stopped (it may have run out of memory). Xerxes restarted it with its ${state.ctxSize}-token window and is retrying the step once.` }
  }

  return { engine, findBinary, version, start, stop, status, recover }
}

export const systemServerPorts = (): ServerPorts => ({
  which: name => name === 'llama-server' ? findLlamaServer() : whichEngine(name),
  exists: path => Bun.file(path).exists(),
  spawn(argv, { logPath, env }) {
    const [command, ...args] = argv
    if (command === undefined) throw new Error('empty argv')
    const fd = openSync(logPath, 'a', 0o600)
    try {
      const child = spawnChild(command, args, { detached: true, stdio: ['ignore', fd, fd], ...(env === undefined ? {} : { env: { ...env, ...process.env } }) })
      const exited = new Promise<number>(resolve => { child.once('exit', c => resolve(c ?? 1)); child.once('error', () => resolve(127)) })
      child.unref()
      if (child.pid === undefined) throw new Error(`${command} could not be started (is it executable?)`)
      return { pid: child.pid, exited }
    } finally { closeSync(fd) }
  },
  fetch: (url, init) => fetch(url, init),
  isPidAlive(pid) {
    try { process.kill(pid, 0); return true } catch (e) { return (e as NodeJS.ErrnoException).code === 'EPERM' }
  },
  async commandOf(pid) {
    if (process.platform === 'win32') return undefined
    try {
      const { exitCode, stdout } = await spawnCaptured(['ps', '-o', 'command=', '-p', String(pid)], PS_TIMEOUT_MS)
      const cmd = stdout.trim()
      return exitCode === 0 && cmd !== '' ? cmd : undefined
    } catch { return undefined }
  },
  signal: (pid, sig) => process.kill(pid, sig),
  portInUse: port => new Promise(resolve => {
    const probe = createServer()
    probe.once('error', (e: NodeJS.ErrnoException) => resolve(e.code === 'EADDRINUSE'))
    probe.once('listening', () => probe.close(() => resolve(false)))
    probe.listen(port, '127.0.0.1')
  }),
  async run(argv, timeoutMs) {
    const { exitCode, stdout, stderr } = await spawnCaptured(argv, timeoutMs, true)
    return { exitCode, output: `${stdout}\n${stderr}` }
  },
  sleep: ms => Bun.sleep(ms),
  now: () => Date.now(),
})
