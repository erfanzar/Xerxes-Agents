// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'

import { isRecord, stringArray } from '../core/parse.js'

/** Out-of-process child harness (plain JS; must not import Xerxes sources). */
const HOST_SCRIPT = String.raw`import { createRequire } from 'node:module'
const cache = createRequire(import.meta.url).cache, send = m => { try { process.send(m) } catch {} }
const err = e => e && typeof e.message === 'string' ? e.message : String(e)
const clone = v => { if (v === undefined) return undefined; try { const t = JSON.stringify(v); return t === undefined ? undefined : JSON.parse(t) } catch { return undefined } }
let allowedHosts = [], closed = false, loaded = false
const realFetch = globalThis.fetch, hostOk = h => allowedHosts.some(p => p.startsWith('*.') ? h.endsWith(p.slice(1)) : h === p)
const guardedFetch = function fetch(input, init) {
  let url; try { url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : String(input && input.url)) } catch { return Promise.reject(new TypeError('Plugin fetch needs an absolute URL')) }
  const host = url.hostname.toLowerCase().replace('[', '').replace(']', '')
  return hostOk(host) ? realFetch(input, init) : Promise.reject(new TypeError('Plugin fetch to ' + host + ' refused: the plugin did not declare it in permissions.network'))
}
Object.assign(guardedFetch, realFetch); globalThis.fetch = guardedFetch
const calls = [], tools = new Map(), commands = new Map(), names = [], controllers = new Map()
const open = () => { if (closed) throw new Error('Plugin registration is closed; capabilities must be registered before register() settles') }
const note = m => { if (m && typeof m === 'object' && typeof m.name === 'string' && !names.includes(m.name)) names.push(m.name) }
const recTool = t => {
  if (typeof t === 'function') return { kind: 'positional' }
  if (!t || typeof t !== 'object') return { kind: 'invalid' }
  let parameters, parametersError = false
  try { const s = JSON.stringify(t.parameters); parameters = s === undefined ? undefined : JSON.parse(s) } catch { parametersError = true }
  return { kind: 'structured', description: typeof t.description === 'string' ? t.description : undefined, parameters, parametersError, timeoutMs: t.timeoutMs === undefined ? undefined : typeof t.timeoutMs === 'number' ? t.timeoutMs : -1, hasExecute: typeof t.execute === 'function' }
}
const registry = {
  get pluginNames() { return [...names] }, inventory() { return [] },
  registerPlugin(meta) { open(); note(meta); calls.push({ op: 'plugin', meta: clone(meta) }); return { meta } },
  registerTool(name, tool, meta, pluginName) { open(); note(meta); calls.push({ op: 'tool', name: clone(name), tool: recTool(tool), meta: clone(meta), pluginName: clone(pluginName) }); if (typeof name === 'string' && !tools.has(name)) tools.set(name, tool) },
  registerCommand(name, handler, options, meta, pluginName) { open(); note(meta); calls.push({ op: 'command', name: clone(name), handler: typeof handler === 'function', options: clone(options), meta: clone(meta), pluginName: clone(pluginName) }); const tok = typeof name === 'string' ? name.trim().replace(/^\/+/, '').toLowerCase() : ''; if (tok && !commands.has(tok)) commands.set(tok, handler) },
  registerHook(name, _cb, meta, pluginName) { open(); calls.push({ op: 'hook', name: clone(name), meta: clone(meta), pluginName: clone(pluginName) }) },
  registerProvider(name, _p, meta, pluginName) { open(); calls.push({ op: 'provider', name: clone(name), meta: clone(meta), pluginName: clone(pluginName) }) },
  registerChannel(name, _c, meta, pluginName) { open(); calls.push({ op: 'channel', name: clone(name), meta: clone(meta), pluginName: clone(pluginName) }) },
  unregisterPlugin(name) { open(); calls.push({ op: 'unregister', name: clone(name) }) },
}
process.on('message', async msg => {
  if (!msg || typeof msg !== 'object') return
  if (msg.t === 'load') {
    if (loaded) { send({ t: 'loadError', message: 'Plugin process already loaded its module' }); return }
    loaded = true
    try {
      const mod = await import(msg.href); if (typeof mod.register === 'function') await mod.register(registry)
      closed = true
      allowedHosts = calls.flatMap(c => { const n = c.meta && c.meta.permissions && c.meta.permissions.network; return Array.isArray(n) ? n.filter(e => typeof e === 'string').map(e => e.toLowerCase()) : [] })
      const folders = Array.isArray(msg.folders) ? msg.folders.filter(f => typeof f === 'string') : []
      send({ t: 'loaded', calls, files: Object.keys(cache).filter(f => folders.some(d => f.startsWith(d)) && !f.includes('/node_modules/') && !f.includes('\\node_modules\\')) })
    } catch (e) { closed = true; send({ t: 'loadError', message: err(e) }) }
    return
  }
  if (msg.t === 'abort') { const c = controllers.get(msg.id); if (c) c.abort(new Error('Plugin call cancelled')); return }
  if (msg.t !== 'call' && msg.t !== 'command') return
  const id = msg.id, ac = new AbortController(); controllers.set(id, ac)
  try {
    const ctx = msg.context && typeof msg.context === 'object' ? msg.context : {}
    let val
    if (msg.t === 'call') {
      const tool = tools.get(msg.name); if (!tool) throw new Error('Plugin does not provide tool ' + msg.name)
      val = typeof tool === 'function' ? await tool(...(Array.isArray(msg.args) ? msg.args : [])) : await tool.execute(msg.input && typeof msg.input === 'object' && !Array.isArray(msg.input) ? msg.input : {}, { ...ctx, signal: ac.signal })
    } else {
      const fn = commands.get(msg.name); if (typeof fn !== 'function') throw new Error('Plugin does not provide /' + msg.name)
      val = await fn(typeof msg.args === 'string' ? msg.args : '', { ...ctx })
    }
    let enc; try { const s = JSON.stringify(val); enc = s === undefined ? null : JSON.parse(s) } catch { throw new Error('Plugin result is not JSON-serializable') }
    send({ t: 'result', id, ok: true, value: enc })
  } catch (e) { send({ t: 'result', id, ok: false, error: err(e) }) } finally { controllers.delete(id) }
})
process.on('unhandledRejection', e => { process.stderr.write('Unhandled rejection in plugin: ' + err(e) + '\n') })
process.on('uncaughtException', e => { process.stderr.write('Uncaught exception in plugin: ' + err(e) + '\n') })
process.on('disconnect', () => process.exit(0))`

let harnessPath: string | undefined
function harness(): string {
  if (harnessPath && existsSync(harnessPath)) return harnessPath
  const dir = mkdtempSync(join(tmpdir(), 'xerxes-plugin-host-')), path = join(dir, 'host.mjs')
  writeFileSync(path, HOST_SCRIPT, { mode: 0o600 })
  process.once('exit', () => { try { rmSync(dir, { recursive: true, force: true }) } catch { /* best effort */ } })
  return (harnessPath = path)
}

export interface PluginProcessLoad { readonly calls: readonly unknown[]; readonly files: readonly string[] }
export interface PluginProcessOptions { readonly path: string; readonly folders: readonly string[]; readonly env?: Readonly<Record<string, string>>; readonly loadTimeoutMs?: number; readonly executable?: string }
export interface PluginInvokeOptions { readonly timeoutMs: number; readonly signal?: AbortSignal; readonly label: string }
interface PendingCall { settled: boolean; readonly resolve: (value: unknown) => void; readonly reject: (error: Error) => void; readonly cleanup: () => void }

const ABORT_GRACE_MS = 2_000, DEFAULT_LOAD_TIMEOUT_MS = 30_000, STDERR_TAIL_CHARS = 2_000
export const PLUGIN_BASELINE_ENV = Object.freeze(['PATH', 'TMPDIR', 'LANG'] as const)

export function pluginBaselineEnvironment(source: Readonly<Record<string, string | undefined>> = process.env): Record<string, string> {
  const env: Record<string, string> = {}
  for (const key of PLUGIN_BASELINE_ENV) { const v = source[key]; if (typeof v === 'string' && v) env[key] = v }
  return env
}

/** One child process serving one plugin module over Bun IPC. */
export class PluginProcess {
  private child: Bun.Subprocess<'ignore', 'pipe', 'pipe'> | undefined
  private readonly pending = new Map<number, PendingCall>()
  private loading: { resolve(v: PluginProcessLoad): void; reject(e: Error): void } | undefined
  private nextId = 1
  private ended: string | undefined
  private stderr = ''

  constructor(private readonly options: PluginProcessOptions) {}

  get alive(): boolean { return this.child !== undefined && this.ended === undefined }

  load(): Promise<PluginProcessLoad> {
    if (this.child) return Promise.reject(new Error('Plugin process already started'))
    const timeout = this.options.loadTimeoutMs ?? DEFAULT_LOAD_TIMEOUT_MS
    const child = Bun.spawn([this.options.executable ?? process.execPath, '--no-env-file', harness()], {
      cwd: dirname(this.options.path), env: { ...pluginBaselineEnvironment(), ...(this.options.env ?? {}) },
      stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', serialization: 'json',
      ipc: msg => this.receive(msg),
      onExit: (_p, code, sig) => this.exit(sig ? `was stopped (${String(sig)})` : `exited with code ${code ?? 'unknown'}`),
    })
    this.child = child; child.unref()
    void this.drain(child.stdout, false); void this.drain(child.stderr, true)
    return new Promise<PluginProcessLoad>((resolve, reject) => {
      const timer = setTimeout(() => { this.loading = undefined; reject(new Error(`Plugin module did not finish loading within ${timeout} ms`)); this.terminate('was stopped: loading timed out') }, timeout)
      this.loading = { resolve: v => { clearTimeout(timer); resolve(v) }, reject: e => { clearTimeout(timer); reject(e) } }
      if (!this.post({ t: 'load', href: pathToFileURL(this.options.path).href, folders: this.options.folders })) this.terminate('could not be reached')
    })
  }

  invoke(kind: 'call' | 'command', payload: Readonly<Record<string, unknown>>, options: PluginInvokeOptions): Promise<unknown> {
    if (!this.alive) return Promise.reject(new Error(`Plugin process ${this.ended ?? 'is not running'}`))
    if (options.signal?.aborted) return Promise.reject(new Error(`${options.label} was cancelled`))
    const id = this.nextId++
    return new Promise<unknown>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined, grace: ReturnType<typeof setTimeout> | undefined
      const onAbort = () => {
        if (entry.settled) return
        this.post({ t: 'abort', id }); entry.reject(new Error(`${options.label} was cancelled`)); clearTimeout(timer)
        grace = setTimeout(() => { if (this.pending.has(id)) this.terminate(`was stopped: ${options.label} did not stop within ${ABORT_GRACE_MS} ms of being cancelled`) }, ABORT_GRACE_MS)
      }
      const entry: PendingCall = {
        settled: false,
        resolve: v => { if (!entry.settled) { entry.settled = true; resolve(v) } },
        reject: e => { if (!entry.settled) { entry.settled = true; reject(e) } },
        cleanup: () => { clearTimeout(timer); clearTimeout(grace); options.signal?.removeEventListener('abort', onAbort) },
      }
      this.pending.set(id, entry)
      timer = setTimeout(() => {
        entry.reject(new Error(`${options.label} timed out after ${options.timeoutMs} ms; its plugin process was stopped and starts again on the next call`))
        this.terminate(`was stopped after ${options.label} timed out`)
      }, options.timeoutMs)
      options.signal?.addEventListener('abort', onAbort, { once: true })
      if (!this.post({ ...payload, t: kind, id })) { this.pending.delete(id); entry.cleanup(); entry.reject(new Error('Could not reach the plugin process')) }
    })
  }

  terminate(reason = 'was stopped'): void {
    if (this.child && this.ended === undefined) { try { this.child.kill('SIGKILL') } catch { /* gone */ } }
    this.exit(reason)
  }

  private post(msg: Readonly<Record<string, unknown>>): boolean { try { this.child?.send(msg); return this.child !== undefined } catch { return false } }

  private receive(msg: unknown): void {
    if (!isRecord(msg)) return
    if (msg.t === 'loaded' || msg.t === 'loadError') {
      const loading = this.loading; this.loading = undefined; if (!loading) return
      if (msg.t === 'loadError') { loading.reject(new Error(typeof msg.message === 'string' && msg.message ? msg.message : 'Plugin module failed to load')); return }
      if (!Array.isArray(msg.calls)) { loading.reject(new Error('Malformed plugin registration')); return }
      loading.resolve({ calls: msg.calls, files: stringArray(msg.files) }); return
    }
    if (msg.t !== 'result' || typeof msg.id !== 'number') return
    const entry = this.pending.get(msg.id); if (!entry) return
    this.pending.delete(msg.id); entry.cleanup()
    msg.ok === true ? entry.resolve(msg.value ?? null) : entry.reject(new Error(typeof msg.error === 'string' && msg.error ? msg.error : 'Plugin call failed'))
  }

  private exit(reason: string): void {
    if (this.ended !== undefined) return
    this.ended = reason
    const tail = this.stderr.trim().slice(-500), error = new Error(`Plugin process ${reason}${tail ? `: ${tail}` : ''}`)
    this.loading?.reject(error); this.loading = undefined
    for (const [id, entry] of this.pending) { this.pending.delete(id); entry.cleanup(); entry.reject(error) }
  }

  private async drain(stream: ReadableStream<Uint8Array>, keep: boolean): Promise<void> {
    const decoder = new TextDecoder(), reader = stream.getReader()
    try {
      for (;;) {
        const { done, value } = await reader.read(); if (done) break
        if (keep && value) this.stderr = (this.stderr + decoder.decode(value, { stream: true })).slice(-STDERR_TAIL_CHARS)
      }
    } catch { /* exited */ } finally { reader.releaseLock() }
  }
}
