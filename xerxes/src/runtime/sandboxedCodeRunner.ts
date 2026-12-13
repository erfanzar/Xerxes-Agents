// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { errorMessage, isRecord } from '../core/parse.js'

export interface SandboxedRunOptions { readonly code: string; readonly timeoutMs?: number; readonly memoryMb?: number }
export interface SandboxedRunResult {
  readonly ok: boolean; readonly output?: unknown; readonly error?: string
  readonly bindingCalls?: readonly { readonly binding: string; readonly args: readonly unknown[]; readonly result: unknown }[]
}
export interface SandboxedCodeRunnerOptions {
  readonly bindings?: Readonly<Record<string, (...args: unknown[]) => unknown | Promise<unknown>>>
  readonly nodePath?: string
}

export class SandboxedCodeRunner {
  private readonly bindings: Readonly<Record<string, (...args: unknown[]) => unknown | Promise<unknown>>>
  private readonly nodePath: string

  private static resolveShimPath(): string | undefined {
    const here = dirname(fileURLToPath(import.meta.url))
    return [join(here, 'sandboxShim.ts'), join(here, 'sandboxShim.js'), join(here, 'runtime', 'sandboxShim.ts')].find(existsSync)
  }

  constructor(options: SandboxedCodeRunnerOptions = {}) {
    this.bindings = options.bindings ?? {}
    this.nodePath = options.nodePath ?? process.execPath
  }

  async run(options: SandboxedRunOptions): Promise<SandboxedRunResult> {
    const shimPath = SandboxedCodeRunner.resolveShimPath()
    if (!shimPath) return { ok: false, error: 'sandbox shim is missing from this installation; refusing to run guest code' }
    const child = spawn(this.nodePath, [shimPath], { stdio: ['pipe', 'pipe', 'pipe'], env: {} })
    const bindingCalls: Array<{ readonly binding: string; readonly args: readonly unknown[]; readonly result: unknown }> = []
    let stderr = '', timedOut = false, spawnError: string | undefined
    child.stderr!.on('data', chunk => { stderr += String(chunk) })
    child.on('error', err => { spawnError = errorMessage(err) })
    child.stdin!.write(`${JSON.stringify({ code: options.code, bindings: Object.keys(this.bindings), memoryMb: options.memoryMb })}\n`)
    const timeout = setTimeout(() => { timedOut = true; try { child.kill('SIGKILL') } catch { /* ignore */ } }, options.timeoutMs ?? 30_000)
    timeout.unref?.()
    try {
      let result: SandboxedRunResult | undefined
      for await (const line of lineIterator(child.stdout!)) {
        let msg: unknown
        try { msg = JSON.parse(line) as unknown } catch { continue }
        if (!isRecord(msg)) continue
        if (msg.type === 'binding_call' && typeof msg.binding === 'string' && typeof msg.id === 'number' && Array.isArray(msg.args)) {
          const bindingResult = await this.executeBinding(msg.binding, msg.args)
          bindingCalls.push({ binding: msg.binding, args: msg.args, result: bindingResult })
          child.stdin!.write(`${JSON.stringify({ type: 'binding_result', id: msg.id, result: bindingResult })}\n`)
        } else if (msg.type === 'result') {
          const error = typeof msg.error === 'string' ? msg.error : undefined
          result = { ok: msg.ok === true, output: msg.output, ...(error === undefined ? {} : { error }), bindingCalls }
          break
        }
      }
      child.stdin!.end()
      if (timedOut) return { ok: false, error: 'sandboxed execution timed out', bindingCalls }
      if (spawnError !== undefined && result === undefined) return { ok: false, error: `sandboxed runner could not start: ${spawnError}`, bindingCalls }
      if (stderr.trim() && result === undefined) return { ok: false, error: `sandboxed runner stderr: ${stderr.trim()}`, bindingCalls }
      return result ?? { ok: false, error: 'sandboxed runner produced no result frame', bindingCalls }
    } catch (err) {
      if (timedOut) return { ok: false, error: 'sandboxed execution timed out', bindingCalls }
      if (spawnError !== undefined) return { ok: false, error: `sandboxed runner could not start: ${spawnError}`, bindingCalls }
      return { ok: false, error: `sandboxed execution failed: ${errorMessage(err)}`, bindingCalls }
    } finally {
      clearTimeout(timeout)
      try { child.stdin?.end() } catch { /* ignore */ }
      if (!child.killed) try { child.kill('SIGKILL') } catch { /* ignore */ }
    }
  }

  private async executeBinding(name: string, args: unknown[]): Promise<unknown> {
    const binding = this.bindings[name]
    if (!binding) return { error: `unknown binding ${name}` }
    try { return await binding(...args) } catch (err) { return { error: errorMessage(err) } }
  }
}

async function* lineIterator(stream: NodeJS.ReadableStream): AsyncGenerator<string> {
  let buf = ''
  for await (const chunk of stream) {
    buf += String(chunk)
    let idx: number
    while ((idx = buf.indexOf('\n')) >= 0) { yield buf.slice(0, idx); buf = buf.slice(idx + 1) }
  }
  if (buf.length > 0) yield buf
}
