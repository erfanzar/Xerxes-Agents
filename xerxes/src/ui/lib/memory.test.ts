// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtempSync, readdirSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Readable } from 'node:stream'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('node:v8', async importOriginal => ({
  ...(await importOriginal<typeof import('node:v8')>()),
  getHeapSnapshot: () => Readable.from(['{"snapshot":{}}'])
}))

import { performHeapDump } from './memory.js'

const ENV_KEYS = ['XERXES_AUTO_HEAPDUMP', 'XERXES_HEAPDUMP_DIR', 'XERXES_HEAPDUMP_MAX_BYTES'] as const
let saved: Record<string, string | undefined>, dir: string

beforeEach(() => {
  saved = {}
  for (const k of ENV_KEYS) { saved[k] = process.env[k]; delete process.env[k] }
  dir = mkdtempSync(join(tmpdir(), 'xerxes-heapdump-test-'))
  process.env.XERXES_HEAPDUMP_DIR = dir
})
afterEach(() => {
  for (const k of ENV_KEYS) { if (saved[k] === undefined) delete process.env[k]; else process.env[k] = saved[k] }
  rmSync(dir, { force: true, recursive: true })
})

describe('performHeapDump auto opt-in gate (#21767)', () => {
  it.each(['auto-high', 'auto-critical'] as const)('writes diagnostics only for %s without XERXES_AUTO_HEAPDUMP', async trigger => {
    const result = await performHeapDump(trigger)
    expect(result.success).toBe(true); expect(result.suppressed).toBe(true)
    expect(result.diagPath).toBeDefined(); expect(result.heapPath).toBeUndefined()
    const files = readdirSync(dir)
    expect(files.some(f => f.endsWith('.diagnostics.json'))).toBe(true)
    expect(files.some(f => f.endsWith('.heapsnapshot'))).toBe(false)
  })
  it('writes both diagnostics and snapshot for auto-high when XERXES_AUTO_HEAPDUMP=1', async () => {
    process.env.XERXES_AUTO_HEAPDUMP = '1'
    const result = await performHeapDump('auto-high')
    expect(result.success).toBe(true); expect(result.suppressed).toBeUndefined()
    expect(result.diagPath).toBeDefined(); expect(result.heapPath).toBeDefined()
    expect(readdirSync(dir).some(f => f.endsWith('.heapsnapshot'))).toBe(true)
  })
  it('accepts truthy spellings (true|yes|on, case-insensitive) as opt-in', async () => {
    for (const value of ['true', 'YES', 'On']) {
      process.env.XERXES_AUTO_HEAPDUMP = value
      const result = await performHeapDump('auto-high')
      expect(result.success).toBe(true); expect(result.heapPath).toBeDefined()
    }
  })
  it('treats other values (0, off, garbage) as opt-out for auto triggers', async () => {
    for (const value of ['0', 'off', 'nope']) {
      process.env.XERXES_AUTO_HEAPDUMP = value
      const result = await performHeapDump('auto-high')
      expect(result.success).toBe(true); expect(result.suppressed).toBe(true); expect(result.heapPath).toBeUndefined()
    }
  })
  it('writes both for manual triggers regardless of XERXES_AUTO_HEAPDUMP', async () => {
    const result = await performHeapDump('manual')
    expect(result.success).toBe(true); expect(result.suppressed).toBeUndefined(); expect(result.heapPath).toBeDefined()
    expect(readdirSync(dir).some(f => f.endsWith('.heapsnapshot'))).toBe(true)
  })
})

describe('heapdump retention guard (#21767)', () => {
  it('evicts oldest files when total bytes exceed the cap, retaining the newest', async () => {
    const blob = 'x'.repeat(1024), now = Date.now()
    for (let i = 0; i < 4; i++) {
      const p = join(dir, `old-${i}.heapsnapshot`), t = (now - (4 - i) * 60_000) / 1000
      writeFileSync(p, blob); utimesSync(p, t, t)
    }
    process.env.XERXES_HEAPDUMP_MAX_BYTES = String(2 * 1024)
    expect((await performHeapDump('auto-high')).success).toBe(true)
    const remaining = readdirSync(dir), totalBytes = remaining.reduce((acc, f) => acc + statSync(join(dir, f)).size, 0)
    expect(totalBytes <= 2 * 1024 || remaining.length === 1).toBe(true)
    expect(remaining.length).toBeLessThan(5)
    expect(remaining.some(f => f.endsWith('.diagnostics.json'))).toBe(true)
  })
})
