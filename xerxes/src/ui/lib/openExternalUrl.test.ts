// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ChildProcess, spawn as SpawnFn } from 'node:child_process'
import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import { openCommand, openExternalUrl, parseSafeUrl } from './openExternalUrl.js'

type SpawnLike = typeof SpawnFn

describe('parseSafeUrl', () => {
  it('accepts http and https URLs', () => {
    expect(parseSafeUrl('https://example.com')?.href).toBe('https://example.com/')
    expect(parseSafeUrl('http://example.com/path?q=1')?.href).toBe('http://example.com/path?q=1')
  })
  it.each<[string, unknown[]]>([
    ['rejects file: URLs (would let a hostile model trigger arbitrary local handlers)', ['file:///etc/passwd']],
    ['rejects javascript:, data:, and vbscript: URLs', ['javascript:alert(1)', 'data:text/html,<script>alert(1)</script>', 'vbscript:msgbox']],
    ['rejects mailto:, ftp:, and other non-web protocols', ['mailto:test@example.com', 'ftp://example.com', 'ssh://example.com']],
    ['rejects unparseable strings', ['not a url', '']],
    ['rejects non-string inputs defensively', [undefined, null, 123]]
  ])('%s', (_label, inputs) => { for (const input of inputs) expect(parseSafeUrl(input as string)).toBeNull() })
})

describe('openCommand', () => {
  it('returns macOS open(1) on darwin', () => { expect(openCommand('darwin')).toEqual({ command: 'open', args: [] }) })
  it('routes through explorer.exe on win32 — not cmd.exe — so URLs with & | ^ < > stay safe', () => {
    const cmd = openCommand('win32')
    expect(cmd?.command).toBe('explorer.exe'); expect(cmd?.args).toEqual([])
  })
  it('falls back to xdg-open on linux/bsd', () => {
    for (const p of ['linux', 'freebsd', 'openbsd']) expect(openCommand(p)).toEqual({ command: 'xdg-open', args: [] })
  })
  it('returns null for unknown platforms (aix, sunos, cygwin, etc.)', () => {
    for (const p of ['aix', 'sunos', 'cygwin', 'haiku', '']) expect(openCommand(p)).toBeNull()
  })
})

describe('openExternalUrl on unsupported platforms', () => {
  it('returns false without spawning when the platform has no known opener', () => {
    const spawn = vi.fn() as unknown as SpawnLike
    expect(openExternalUrl('https://example.com/', { spawn, platform: () => 'aix' })).toBe(false)
    expect(spawn).not.toHaveBeenCalled()
  })
})

describe('openExternalUrl', () => {
  type FakeChild = EventEmitter & { unref: () => void }
  function mockSpawn() {
    const calls: Array<{ command: string; args: readonly string[] }> = []
    let lastChild: FakeChild | undefined
    const spawn = vi.fn((command: string, args: readonly string[]) => {
      calls.push({ command, args })
      const child = Object.assign(new EventEmitter(), { unref: () => {} }) as FakeChild
      lastChild = child
      return child as unknown as ChildProcess
    }) as unknown as SpawnLike
    return { spawn, calls, lastChild: () => lastChild }
  }

  it('opens a normal https URL via the platform command', () => {
    const { spawn, calls } = mockSpawn()
    expect(openExternalUrl('https://example.com/foo', { spawn, platform: () => 'darwin' })).toBe(true)
    expect(calls).toHaveLength(1); expect(calls[0]!.command).toBe('open'); expect(calls[0]!.args).toEqual(['https://example.com/foo'])
  })
  it('uses xdg-open on linux', () => {
    const { spawn, calls } = mockSpawn()
    openExternalUrl('https://example.com/', { spawn, platform: () => 'linux' })
    expect(calls[0]!.command).toBe('xdg-open')
  })
  it.each([
    ['refuses to open file: URLs and does not spawn', 'file:///etc/passwd'],
    ['refuses to open javascript: URLs and does not spawn', 'javascript:alert(1)']
  ])('%s', (_label, url) => {
    const { spawn, calls } = mockSpawn()
    expect(openExternalUrl(url, { spawn, platform: () => 'darwin' })).toBe(false)
    expect(calls).toHaveLength(0)
  })
  it('passes URLs containing shell metacharacters as plain args (no shell interpolation)', () => {
    const { spawn, calls } = mockSpawn(), hostile = 'https://example.com/path%3Bevil%20%26%20rm%20-rf'
    openExternalUrl(hostile, { spawn, platform: () => 'darwin' })
    expect(calls).toHaveLength(1); expect(calls[0]!.args[calls[0]!.args.length - 1]).toBe(hostile)
  })
  it('on win32, a URL with & | ^ < > is forwarded as a single argv element via explorer.exe', () => {
    const { spawn, calls } = mockSpawn(), meta = 'https://example.com/q?a=1&b=2|c^d<e>f'
    expect(openExternalUrl(meta, { spawn, platform: () => 'win32' })).toBe(true)
    expect(calls).toHaveLength(1); expect(calls[0]!.command).toBe('explorer.exe'); expect(calls[0]!.args).toHaveLength(1)
    expect(calls[0]!.args[0]!).toContain('a=1&b=2'); expect(calls[0]!.args[0]!).toContain('|c^d')
  })
  it('on win32, common http URLs with & query params are forwarded intact', () => {
    const { spawn, calls } = mockSpawn(), url = 'https://example.com/search?q=foo&page=2&utm_source=xerxes'
    openExternalUrl(url, { spawn, platform: () => 'win32' })
    expect(calls[0]!.args).toEqual([url])
  })
  it('returns false on synchronous spawn failure', () => {
    const spawn = vi.fn(() => { throw new Error('ENOENT') }) as unknown as SpawnLike
    expect(openExternalUrl('https://example.com/', { spawn, platform: () => 'linux' })).toBe(false)
  })
  it('does not crash the host when the spawned process emits an async error', () => {
    const { spawn, lastChild } = mockSpawn()
    expect(openExternalUrl('https://example.com/', { spawn, platform: () => 'linux' })).toBe(true)
    const child = lastChild()
    expect(child).toBeDefined()
    expect(child!.listenerCount('error')).toBeGreaterThan(0)
    expect(() => child!.emit('error', new Error('ENOENT: xdg-open not found'))).not.toThrow()
  })
})
