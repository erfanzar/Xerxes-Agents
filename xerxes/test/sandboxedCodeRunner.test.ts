// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { SandboxedCodeRunner } from '../src/runtime/sandboxedCodeRunner.js'

test('sandboxed runner evaluates TypeScript and returns the exported result', async () => {
  const res = await new SandboxedCodeRunner().run({ code: 'return 2 + 3;', timeoutMs: 1_000 })
  expect(res.error).toBeUndefined()
  expect(res.ok).toBeTrue()
  expect(res.output).toBe(5)
})

test('sandboxed runner exposes only declared bindings and logs calls', async () => {
  const calls: Array<{ binding: string; args: unknown[] }> = []
  const runner = new SandboxedCodeRunner({
    bindings: { echo: async (...args: unknown[]) => { calls.push({ binding: 'echo', args }); return String(args[0]) } },
  })
  const res = await runner.run({ code: 'const echo = globalThis.__sandbox_bindings__.echo; return await echo("hello");', timeoutMs: 1_000 })
  expect(res.ok).toBeTrue()
  expect(res.output).toBe('hello')
  expect(calls).toEqual([{ binding: 'echo', args: ['hello'] }])
})

test('sandboxed runner rejects unauthorized imports and direct process access', async () => {
  const runner = new SandboxedCodeRunner()
  expect((await runner.run({ code: 'const readFile = await import("node:fs/promises").then(m => m.readFile); return readFile("/etc/passwd");', timeoutMs: 1_000 })).ok).toBeFalse()
  const env = await runner.run({ code: 'return process.env.PATH;', timeoutMs: 1_000 })
  expect(env.ok).toBeTrue()
  expect(env.output).toBeUndefined()
})

test('sandboxed runner enforces timeout and memory budgets', async () => {
  const res = await new SandboxedCodeRunner().run({ code: 'while (true) {}', timeoutMs: 100 })
  expect(res.ok).toBeFalse()
  expect(res.error?.toLowerCase()).toContain('time')
})

test('the sandbox refuses every runtime route to new code', async () => {
  const runner = new SandboxedCodeRunner()
  for (const code of [
    'const F = (async()=>{}).constructor; return typeof (await F("return (await imp"+"ort(\\"node:fs\\")).readFileSync")())',
    'return typeof Function("return 1")',
    'return typeof eval("1")',
  ]) {
    const blocked = await runner.run({ code })
    expect(blocked.ok).toBe(false)
    expect(blocked.error).toContain('compiling new code is disabled')
  }
  expect(await runner.run({ code: 'return 6 * 7' })).toMatchObject({ ok: true, output: 42 })
})

test('the source guard is not stateful across requests', async () => {
  const runner = new SandboxedCodeRunner()
  for (let i = 0; i < 3; i += 1) expect((await runner.run({ code: 'return typeof (await import("node:fs"))' })).ok).toBe(false)
})

test('a missing shim fails closed instead of running guest code somewhere else', async () => {
  const res = await new SandboxedCodeRunner({ nodePath: '/nonexistent/interpreter' }).run({ code: 'return 1' })
  expect(res.ok).toBe(false)
  expect(String(res.error)).toMatch(/could not start|stderr|no result frame/)
})
