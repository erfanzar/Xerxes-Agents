// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Readable } from 'node:stream'

const CompileGuestBody = Function
const DISALLOWED_SYNTAX = /\b(import\s*\(|import\s+['"]|require\s*\(|export\s+(default\s+|const\s+|let\s+|var\s+|function\s+|class\s+|async\s+function\s+))/

interface RunRequest { readonly code: string; readonly bindings: readonly string[]; readonly memoryMb?: number }
type Frame =
  | { readonly type: 'binding_call'; readonly id: number; readonly binding: string; readonly args: readonly unknown[] }
  | { readonly type: 'result'; readonly ok: boolean; readonly output?: unknown; readonly error?: string }

let nextBindingId = 1
const pendingBindings = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>()

const send = (value: Frame): void => { process.stdout.write(`${JSON.stringify(value)}\n`) }
const errMsg = (err: unknown): string => (err instanceof Error ? err.message : String(err))
const isRec = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

function sealCodeConstructors(): void {
  const refuse = function sandboxedFunctionConstructor(): never { throw new Error('compiling new code is disabled in the sandbox') }
  const targets = [
    Function.prototype,
    Object.getPrototypeOf(async function noop() {}),
    Object.getPrototypeOf(function* noop() {}),
    Object.getPrototypeOf(async function* noop() {}),
  ]
  for (const target of targets) {
    try { Object.defineProperty(target, 'constructor', { value: refuse, configurable: false, writable: false }) } catch { /* frozen */ }
  }
  try {
    Object.defineProperty(globalThis, 'Function', { value: refuse, configurable: false, writable: false })
    Object.defineProperty(globalThis, 'eval', { value: refuse, configurable: false, writable: false })
  } catch { /* frozen */ }
}

function setupSandbox(request: RunRequest): void {
  process.env = {}
  try {
    Object.defineProperty(globalThis, 'Bun', { value: undefined, configurable: false })
    Object.defineProperty(process, 'env', { value: {}, configurable: true, writable: true })
    Object.defineProperty(process, 'argv', { value: [process.argv[0], __filename], configurable: true, writable: true })
    Object.defineProperty(globalThis, 'import', { value: async () => { throw new Error('dynamic imports are disabled in the sandbox') }, configurable: true, writable: true })
  } catch { /* frozen */ }
  sealCodeConstructors()
  const bindings: Record<string, (...args: unknown[]) => Promise<unknown>> = {}
  for (const name of request.bindings) {
    bindings[name] = (...args: unknown[]) => new Promise((resolve, reject) => {
      const id = nextBindingId++
      pendingBindings.set(id, { resolve, reject })
      send({ type: 'binding_call', id, binding: name, args })
    })
  }
  // @ts-expect-error injected binding surface
  globalThis.__sandbox_bindings__ = Object.freeze(bindings)
}

async function evaluateCode(code: string): Promise<Frame> {
  try {
    if (DISALLOWED_SYNTAX.test(code)) throw new Error('imports, requires, and module exports are disabled in the sandbox')
    const factory = CompileGuestBody(`return (async () => {\n${code}\n})()`) as () => Promise<unknown>
    return { type: 'result', ok: true, output: await factory() }
  } catch (err) {
    return { type: 'result', ok: false, error: errMsg(err) }
  }
}

async function* lineIterator(stream: Readable): AsyncGenerator<string> {
  let buf = ''
  for await (const chunk of stream) {
    buf += String(chunk)
    let idx: number
    while ((idx = buf.indexOf('\n')) >= 0) { yield buf.slice(0, idx); buf = buf.slice(idx + 1) }
  }
  if (buf.length > 0) yield buf
}

async function run(request: RunRequest): Promise<void> {
  setupSandbox(request)
  const evalPromise = evaluateCode(request.code)
  const responseLoop = (async () => {
    for await (const line of lineIterator(process.stdin)) {
      let msg: unknown
      try { msg = JSON.parse(line) as unknown } catch { continue }
      if (!isRec(msg) || msg.type !== 'binding_result' || typeof msg.id !== 'number') continue
      const pending = pendingBindings.get(msg.id)
      if (!pending) continue
      pendingBindings.delete(msg.id)
      if (isRec(msg.result) && typeof msg.result.error === 'string') pending.reject(new Error(msg.result.error))
      else pending.resolve(msg.result)
    }
  })()
  send(await evalPromise)
  await responseLoop
}

async function main(): Promise<void> {
  for await (const line of lineIterator(process.stdin)) {
    if (!line.trim()) continue
    let req: unknown
    try { req = JSON.parse(line) as unknown } catch (err) { send({ type: 'result', ok: false, error: `invalid request JSON: ${errMsg(err)}` }); return }
    if (!isRec(req) || typeof req.code !== 'string' || !Array.isArray(req.bindings)) { send({ type: 'result', ok: false, error: 'invalid sandbox request shape' }); return }
    await run(req as unknown as RunRequest)
    return
  }
  send({ type: 'result', ok: false, error: 'no sandbox request received' })
}

void main()
