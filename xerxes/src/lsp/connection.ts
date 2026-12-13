// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { isRecord } from '../core/parse.js'
import { planSpawn } from '../core/windowsSpawn.js'
import { encodeLspMessage, LspMessageDecoder } from './framing.js'

interface Pending { resolve(value: unknown): void; reject(error: Error): void; cleanup(): void }
export interface LspConnectionOptions {
  readonly command: string; readonly args?: readonly string[]; readonly cwd: string; readonly env?: Record<string, string>
  readonly timeoutMs?: number; readonly onNotification?: (method: string, params: unknown) => void
  readonly onRequest?: (method: string, params: unknown) => { readonly result: unknown } | undefined
}
const aborted = () => new DOMException('LSP request cancelled', 'AbortError')

/** Owned stdio LSP transport. Stderr is drained without echoing launch secrets. */
export class LspConnection {
  private readonly child: Bun.PipedSubprocess; private readonly stdout: ReadableStreamDefaultReader<Uint8Array>; private readonly stderr: ReadableStreamDefaultReader<Uint8Array>
  private readonly pending = new Map<number, Pending>(); private readonly timeoutMs: number
  private nextId = 0; private closed: Error | undefined; private writes: Promise<void> = Promise.resolve()
  private queuedBytes = 0; private queuedMessages = 0; private termination: Promise<void> | undefined; private closing: Promise<void> | undefined

  constructor(private readonly options: LspConnectionOptions) {
    this.timeoutMs = options.timeoutMs ?? 30_000
    if (!Number.isSafeInteger(this.timeoutMs) || this.timeoutMs < 1 || this.timeoutMs > 120_000) throw new Error('LSP timeout must be 1–120000 milliseconds')
    const plan = planSpawn(options.command, options.args ?? [])
    try { this.child = Bun.spawn(plan.argv, { cwd: options.cwd, env: { ...process.env, ...options.env }, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe', ...(plan.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}) }) }
    catch { throw new Error('Cannot launch configured language server; verify its executable, arguments and workspace directory') }
    this.stdout = this.child.stdout.getReader(); const stderr = this.stderr = this.child.stderr.getReader()
    void this.read()
    void (async () => { try { while (!(await stderr.read()).done) {} } catch { if (!this.closed) this.fail(new Error('Language server stderr failed')) } })()
    void this.child.exited.then(code => this.fail(new Error(`Language server exited (${code})`)), () => this.fail(new Error('Language server process failed')))
  }
  get pid(): number { return this.child.pid }
  get connected(): boolean { return !this.closed }
  async request(method: string, params: unknown = null, signal?: AbortSignal, timeoutMs = this.timeoutMs): Promise<unknown> {
    if (this.closed) throw this.closed
    if (this.closing && method !== 'shutdown') throw new Error('Language server connection is closing')
    if (signal?.aborted) throw aborted()
    if (!method || method.length > 256 || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 120_000) throw new Error('Invalid LSP request options')
    if (this.pending.size >= 128) throw new Error('Language server request limit reached')
    const id = ++this.nextId
    return new Promise((resolve, reject) => {
      const cancel = (error: Error) => { if (this.settle(id, undefined, error)) void this.notify('$/cancelRequest', { id }).catch(() => {}) }
      const abort = () => cancel(aborted()), timer = setTimeout(() => cancel(new Error('Language server request timed out')), timeoutMs)
      this.pending.set(id, { resolve, reject, cleanup: () => { clearTimeout(timer); signal?.removeEventListener('abort', abort) } })
      signal?.addEventListener('abort', abort, { once: true })
      if (signal?.aborted) { abort(); return }
      void this.send({ jsonrpc: '2.0', id, method, params }, () => this.pending.has(id)).catch(e => this.settle(id, undefined, e instanceof Error ? e : new Error('LSP write failed')))
    })
  }
  async notify(method: string, params: unknown = null): Promise<void> {
    if (!method || method.length > 256) throw new Error('Invalid LSP notification method')
    if (this.closing && method !== 'exit') throw new Error('Language server connection is closing')
    return this.send({ jsonrpc: '2.0', method, params })
  }
  close(): Promise<void> {
    return this.closing ??= (async () => {
      if (!this.closed) try { await Promise.race([(async () => { await this.request('shutdown', null, undefined, 500); await this.notify('exit') })(), Bun.sleep(500)]) } catch {}
      this.fail(new Error('Language server connection closed')); await this.terminate()
      if (this.child.exitCode === null && this.child.signalCode === null) throw new Error(`Language server process ${this.child.pid} did not exit after termination`)
    })()
  }
  private async send(message: unknown, stillNeeded: () => boolean = () => true): Promise<void> {
    if (this.closed) throw this.closed
    let frame: Uint8Array; try { frame = encodeLspMessage(message) } catch { throw new Error('Invalid or oversized outbound LSP message') }
    if (this.queuedMessages >= 128 || this.queuedBytes + frame.length > 8 * 1024 * 1024) throw new Error('Language server output queue is full')
    this.queuedBytes += frame.length; this.queuedMessages++
    const writing = this.writes.then(async () => {
      if (!stillNeeded()) return
      if (this.closed) throw this.closed
      try { this.child.stdin.write(frame); await this.child.stdin.flush() } catch { this.fail(new Error('Language server stdin failed')); throw this.closed }
    }).finally(() => { this.queuedBytes -= frame.length; this.queuedMessages-- })
    this.writes = writing.catch(() => {}); return writing
  }
  private async read(): Promise<void> {
    const decoder = new LspMessageDecoder(m => this.receive(m))
    try { while (!this.closed) { const c = await this.stdout.read(); if (c.done) { decoder.end(); this.fail(new Error('Language server stdout closed')); return } decoder.push(c.value) } }
    catch { this.fail(new Error('Language server sent malformed protocol data or closed its output')) }
  }
  private receive(m: unknown): void {
    if (!isRecord(m) || m.jsonrpc !== '2.0') throw new Error('Invalid JSON-RPC envelope')
    if (typeof m.method === 'string') {
      if ('result' in m || 'error' in m) throw new Error('Invalid JSON-RPC request')
      if (!('id' in m)) { this.options.onNotification?.(m.method, m.params); return }
      if (typeof m.id === 'string' ? m.id.length > 128 : !Number.isSafeInteger(m.id)) throw new Error('Invalid server request ID')
      let answer: { readonly result: unknown } | undefined; try { answer = this.options.onRequest?.(m.method, m.params) } catch {}
      void this.send(answer ? { jsonrpc: '2.0', id: m.id, result: answer.result ?? null } : { jsonrpc: '2.0', id: m.id, error: { code: -32601, message: 'Client method not supported' } }).catch(() => this.fail(new Error('Cannot respond to language server request')))
      return
    }
    if (!Number.isSafeInteger(m.id) || (('result' in m) === ('error' in m))) throw new Error('Invalid JSON-RPC response')
    if ('error' in m) {
      if (!isRecord(m.error) || !Number.isInteger(m.error.code) || typeof m.error.message !== 'string') throw new Error('Invalid JSON-RPC error')
      this.settle(m.id as number, undefined, new Error(`Language server request failed (${m.error.code})`))
    } else this.settle(m.id as number, m.result)
  }
  private settle(id: number, result?: unknown, error?: Error): boolean {
    const p = this.pending.get(id); if (!p) return false
    this.pending.delete(id); p.cleanup(); if (error) p.reject(error); else p.resolve(result); return true
  }
  private fail(error: Error): void { if (this.closed) return; this.closed = error; for (const id of this.pending.keys()) this.settle(id, undefined, error); void this.terminate() }
  private terminate(): Promise<void> {
    return this.termination ??= (async () => {
      for (const sig of ['SIGTERM', 'SIGKILL'] as const) if (this.child.exitCode === null && this.child.signalCode === null) { try { this.child.kill(sig) } catch {} await Promise.race([this.child.exited, Bun.sleep(250)]) }
      await Promise.race([Promise.allSettled([this.stdout.cancel(), this.stderr.cancel()]), Bun.sleep(250)])
    })()
  }
}
