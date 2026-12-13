// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { rm } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

import { errorMessage, isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { whichEngine } from './enginePath.js'
import type { EngineRecovery, EngineTarget } from './engineRecovery.js'
import { parseLmStudioModels, systemWindowFetch, type LmStudioModelEntry, type WindowFetch } from './loadedWindow.js'
import { ServerError, type ServerStatus } from './server.js'
import { pollUntil, posInt, readStateJson, spawnCaptured, writePrivateJson } from './shared.js'

export const DEFAULT_LOAD_TIMEOUT_MS = 300_000
const SERVER_START_TIMEOUT_MS = 60_000, COMMAND_TIMEOUT_MS = 30_000, HTTP_TIMEOUT_MS = 3000, DEFAULT_POLL_MS = 500, OUTPUT_TAIL_CHARS = 2000

export const LMS_INSTALL_HELP =
  "LM Studio's `lms` CLI was not found. Install LM Studio from https://lmstudio.ai and open it once " +
  '(it installs `lms` into ~/.lmstudio/bin), or set `runtime.local.lms_path` in ~/.xerxes/daemon/config.json ' +
  '(or XERXES_LOCAL_LMS).'

export interface LmsRunResult { readonly exitCode: number; readonly stdout: string; readonly stderr: string }
export interface LmStudioPorts {
  which(name: string): string | undefined; exists(path: string): Promise<boolean>
  run(argv: readonly string[], options: { readonly timeoutMs: number }): Promise<LmsRunResult>
  readonly fetch: WindowFetch; sleep(ms: number): Promise<void>; now(): number
}
export interface LmStudioOptions { readonly lmsPath?: string; readonly homeDir?: string; readonly stateDir?: string; readonly pollMs?: number }
export interface LmStudioModel { readonly modelKey: string; readonly displayName?: string; readonly format?: string; readonly maxContextLength?: number }
export interface LmStudioServerInfo { readonly running: boolean; readonly port?: number }
export interface LmStudioStartOptions {
  readonly modelKey: string; readonly identifier: string; readonly contextLength?: number
  readonly port?: number; readonly timeoutMs?: number; readonly onProgress?: (text: string) => void
}
export type LmStudioStopResult =
  | { readonly stopped: true; readonly model: string; readonly unloaded: boolean; readonly serverStopped: boolean }
  | { readonly stopped: false; readonly reason: 'not-running' | 'stale' }
export interface LmStudioEngine {
  findBinary(): Promise<string | undefined>; listModels(): Promise<LmStudioModel[]>; serverInfo(): Promise<LmStudioServerInfo>
  start(options: LmStudioStartOptions): Promise<ServerStatus>; stop(): Promise<LmStudioStopResult>
  status(): Promise<ServerStatus>; recover(target: EngineTarget): Promise<EngineRecovery>
}

interface LmStudioState {
  readonly engine: 'lmstudio'; readonly port: number; readonly modelKey: string; readonly identifier: string
  readonly contextLength: number; readonly startedAt: string; readonly startedServer: boolean; readonly loadedModel: boolean
}

const isState = (v: unknown): v is LmStudioState =>
  isRecord(v) && v.engine === 'lmstudio' && typeof v.port === 'number' && Number.isInteger(v.port) &&
  typeof v.modelKey === 'string' && typeof v.identifier === 'string' && typeof v.contextLength === 'number' &&
  typeof v.startedAt === 'string' && typeof v.startedServer === 'boolean' && typeof v.loadedModel === 'boolean'

function parseJsonOrThrow(text: string, label: string): unknown {
  try { return JSON.parse(text) } catch { throw new Error(`\`${label}\` did not print JSON`) }
}

export function parseLmsModelList(text: string): LmStudioModel[] {
  const parsed = parseJsonOrThrow(text, 'lms ls --json')
  if (!Array.isArray(parsed)) throw new Error('`lms ls --json` did not print a list')
  const models: LmStudioModel[] = []
  for (const item of parsed) {
    if (!isRecord(item) || typeof item.modelKey !== 'string' || item.modelKey.trim() === '') continue
    if (item.type !== undefined && item.type !== 'llm') continue
    const max = posInt(item.maxContextLength)
    models.push({
      modelKey: item.modelKey,
      ...(typeof item.displayName === 'string' ? { displayName: item.displayName } : {}),
      ...(typeof item.format === 'string' ? { format: item.format } : {}),
      ...(max === undefined ? {} : { maxContextLength: max }),
    })
  }
  return models
}

export function parseLmsServerStatus(text: string): LmStudioServerInfo {
  const parsed = parseJsonOrThrow(text, 'lms server status --json')
  if (!isRecord(parsed) || typeof parsed.running !== 'boolean') throw new Error('`lms server status --json` printed an unexpected object')
  const port = posInt(parsed.port)
  return { running: parsed.running, ...(port === undefined ? {} : { port }) }
}

function outputOf(result: LmsRunResult): string {
  const trimmed = [result.stderr, result.stdout].filter(p => p.trim() !== '').join('\n').trim()
  const text = trimmed.length > OUTPUT_TAIL_CHARS ? `…${trimmed.slice(-OUTPUT_TAIL_CHARS)}` : trimmed
  return text === '' ? '' : `\n${text}`
}

export function createLmStudioEngine(ports: LmStudioPorts, options: LmStudioOptions = {}): LmStudioEngine {
  const statePath = join(options.stateDir ?? join(xerxesHome(), 'local'), 'lmstudio.json'), pollMs = options.pollMs ?? DEFAULT_POLL_MS
  const readState = () => readStateJson(statePath, isState), removeState = () => rm(statePath, { force: true })

  async function findBinary(): Promise<string | undefined> {
    if (options.lmsPath !== undefined) return (await ports.exists(options.lmsPath)) ? options.lmsPath : undefined
    const onPath = ports.which('lms')
    if (onPath !== undefined) return onPath
    const bundled = join(options.homeDir ?? homedir(), '.lmstudio', 'bin', 'lms')
    return (await ports.exists(bundled)) ? bundled : undefined
  }

  async function requireBinary(): Promise<string> {
    const bin = await findBinary()
    if (bin !== undefined) return bin
    throw new ServerError('BINARY_NOT_FOUND', options.lmsPath === undefined ? LMS_INSTALL_HELP : `lms not found at the configured path ${options.lmsPath}. ${LMS_INSTALL_HELP}`)
  }

  async function lms(args: readonly string[], timeoutMs: number, code: 'START_FAILED' | 'LOAD_FAILED' | 'STOP_FAILED'): Promise<LmsRunResult> {
    const bin = await requireBinary()
    let result: LmsRunResult
    try { result = await ports.run([bin, ...args], { timeoutMs }) }
    catch (error) { throw new ServerError(code, `\`lms ${args.join(' ')}\` failed: ${errorMessage(error)}`) }
    if (result.exitCode !== 0) {
      throw new ServerError(code, `\`lms ${args.join(' ')}\` exited with code ${result.exitCode}.${outputOf(result)}`, { exitCode: result.exitCode })
    }
    return result
  }

  async function lmsJson<T>(args: readonly string[], what: string, parse: (stdout: string) => T): Promise<T> {
    const { stdout } = await lms(args, COMMAND_TIMEOUT_MS, 'START_FAILED')
    try { return parse(stdout) } catch (e) { throw new ServerError('START_FAILED', `Could not read LM Studio's ${what}: ${errorMessage(e)}`) }
  }

  async function loadedModels(port: number): Promise<LmStudioModelEntry[] | undefined> {
    try {
      const res = await ports.fetch(`http://127.0.0.1:${port}/api/v0/models`, { signal: AbortSignal.timeout(HTTP_TIMEOUT_MS), headers: { Accept: 'application/json' } })
      if (!res.ok) { await res.body?.cancel().catch(() => undefined); return undefined }
      return parseLmStudioModels(await res.json())
    } catch { return undefined }
  }

  const listModels = () => lmsJson(['ls', '--llm', '--json'], 'model list', parseLmsModelList)
  const serverInfo = () => lmsJson(['server', 'status', '--json'], 'server status', parseLmsServerStatus)

  async function status(): Promise<ServerStatus> {
    const state = await readState()
    if (state === undefined) return { running: false, healthy: false, stale: false }
    const entry = (await loadedModels(state.port))?.find(c => c.id === state.identifier && c.state === 'loaded')
    if (entry === undefined) return { running: false, healthy: false, stale: true, port: state.port, model: state.identifier }
    return { running: true, healthy: true, stale: false, port: state.port, model: state.identifier, startedAt: state.startedAt, contextLength: entry.loadedContextLength ?? state.contextLength }
  }

  async function start(opts: LmStudioStartOptions): Promise<ServerStatus> {
    const progress = opts.onProgress ?? (() => undefined), existing = await readState()
    if (existing !== undefined) {
      if ((await status()).running) {
        throw new ServerError('ALREADY_RUNNING', `Xerxes already has ${existing.identifier} loaded in LM Studio (port ${existing.port}). Run \`xerxes local stop --engine lmstudio\` first.`, { port: existing.port })
      }
      await removeState()
    }
    await requireBinary()

    const before = await serverInfo()
    let port: number, startedServer = false
    if (before.running && before.port !== undefined) {
      port = before.port
      if (opts.port !== undefined && opts.port !== port) progress(`LM Studio's server is already running on port ${port}; using it instead of port ${opts.port}.`)
    } else {
      progress(`Starting LM Studio's server${opts.port === undefined ? '' : ` on 127.0.0.1:${opts.port}`}…`)
      await lms(['server', 'start', ...(opts.port === undefined ? [] : ['--port', String(opts.port)])], SERVER_START_TIMEOUT_MS, 'START_FAILED')
      startedServer = true
      const after = await serverInfo(), resolved = after.port ?? opts.port
      if (!after.running || resolved === undefined) throw new ServerError('START_FAILED', '`lms server start` returned, but LM Studio reports its server is not running.')
      port = resolved
    }

    try {
      const listed = await pollUntil(ports, SERVER_START_TIMEOUT_MS, pollMs, () => loadedModels(port))
      if (listed === undefined) throw new ServerError('START_FAILED', `LM Studio's server did not answer on http://127.0.0.1:${port}/api/v0/models.`, { port })
      const present = listed.find(e => e.id === opts.identifier && e.state === 'loaded')
      let loadedModel = false
      if (present !== undefined) {
        if (opts.contextLength !== undefined && present.loadedContextLength !== opts.contextLength) {
          throw new ServerError('ALREADY_RUNNING', `LM Studio already has ${opts.identifier} loaded with a ${present.loadedContextLength ?? 'unknown'}-token window, not ${opts.contextLength}. Unload it with \`lms unload ${opts.identifier}\`, or set runtime.local.ctx_size to ${present.loadedContextLength ?? 'its window'}.`, { port })
        }
        progress(`LM Studio already has ${opts.identifier} loaded; using it.`)
      } else {
        const args = ['load', opts.modelKey, ...(opts.contextLength === undefined ? [] : ['--context-length', String(opts.contextLength)]), '--parallel', '1', '--gpu', 'max', '--identifier', opts.identifier, '-y']
        progress(`Loading ${opts.modelKey} (${opts.contextLength === undefined ? "LM Studio's default window" : `${opts.contextLength}-token window`}, one slot)…`)
        await lms(args, opts.timeoutMs ?? DEFAULT_LOAD_TIMEOUT_MS, 'LOAD_FAILED')
        loadedModel = true
      }

      const loaded = await pollUntil(ports, 10_000, pollMs, async () => {
        const e = (await loadedModels(port))?.find(c => c.id === opts.identifier)
        return e?.state === 'loaded' && e.loadedContextLength !== undefined ? e : undefined
      })
      if (loaded?.loadedContextLength === undefined) {
        if (loadedModel) await ports.run([await requireBinary(), 'unload', opts.identifier], { timeoutMs: COMMAND_TIMEOUT_MS }).catch(() => undefined)
        throw new ServerError('LOAD_FAILED', `\`lms load\` finished, but LM Studio does not report ${opts.identifier} as loaded with a window.`)
      }
      if (opts.contextLength !== undefined && loaded.loadedContextLength !== opts.contextLength) {
        progress(`LM Studio loaded a ${loaded.loadedContextLength}-token window (asked for ${opts.contextLength}).`)
      }
      const startedAt = new Date(ports.now()).toISOString()
      await writePrivateJson(statePath, { engine: 'lmstudio', port, modelKey: opts.modelKey, identifier: opts.identifier, contextLength: loaded.loadedContextLength, startedAt, startedServer, loadedModel })
      return { running: true, healthy: true, stale: false, port, model: opts.identifier, startedAt, contextLength: loaded.loadedContextLength }
    } catch (error) {
      if (startedServer) await ports.run([await requireBinary(), 'server', 'stop'], { timeoutMs: COMMAND_TIMEOUT_MS }).catch(() => undefined)
      throw error
    }
  }

  async function stop(): Promise<LmStudioStopResult> {
    const state = await readState()
    if (state === undefined) return { stopped: false, reason: 'not-running' }
    const entries = await loadedModels(state.port)
    if (entries === undefined || !entries.some(e => e.id === state.identifier && e.state === 'loaded')) {
      await removeState(); return { stopped: false, reason: 'stale' }
    }
    let unloaded = false, serverStopped = false
    if (state.loadedModel) { await lms(['unload', state.identifier], COMMAND_TIMEOUT_MS, 'STOP_FAILED'); unloaded = true }
    if (state.startedServer && ((await loadedModels(state.port))?.filter(e => e.state === 'loaded') ?? []).length === 0) {
      await lms(['server', 'stop'], COMMAND_TIMEOUT_MS, 'STOP_FAILED'); serverStopped = true
    }
    await removeState()
    return { stopped: true, model: state.identifier, unloaded, serverStopped }
  }

  async function recover(target: EngineTarget): Promise<EngineRecovery> {
    const state = await readState()
    if (state === undefined) return { recovered: false, reason: 'not-managed' }
    if (state.port !== target.port || state.identifier !== target.model) return { recovered: false, reason: 'other-endpoint' }
    if ((await status()).running) return { recovered: false, reason: 'still-running' }
    const reloaded = await start({ modelKey: state.modelKey, identifier: state.identifier, contextLength: state.contextLength, port: state.port })
    const after = await readState()
    if (after !== undefined && state.startedServer && !after.startedServer) await writePrivateJson(statePath, { ...after, startedServer: true })
    return {
      recovered: true,
      message: `LM Studio no longer had ${state.identifier} loaded (it may have run out of memory). Xerxes reloaded it with its ${reloaded.contextLength ?? state.contextLength}-token window and is retrying the step once.`,
    }
  }

  return { findBinary, listModels, serverInfo, start, stop, status, recover }
}

export const systemLmStudioPorts = (): LmStudioPorts => ({
  which: name => whichEngine(name),
  exists: path => Bun.file(path).exists(),
  async run(argv, { timeoutMs }) {
    const { exitCode, stdout, stderr, timedOut } = await spawnCaptured(argv, timeoutMs, true)
    if (timedOut) throw new Error(`timed out after ${Math.round(timeoutMs / 1000)}s`)
    return { exitCode, stdout, stderr }
  },
  fetch: systemWindowFetch,
  sleep: ms => Bun.sleep(ms),
  now: () => Date.now(),
})
