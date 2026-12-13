// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  MemoryProviderRegistry, MemoryProviderRegistryError, UnknownMemoryProviderError, activeMemoryProvider,
  createMemoryToolCall, memoryProviderRegistry, registerMemoryProvider, setActiveMemoryProvider,
  type MemoryProvider, type MemoryToolCall,
} from '../src/memory/index.js'

function recordingProvider(name: string): MemoryProvider & { calls: MemoryToolCall[]; lifecycle: string[] } {
  const calls: MemoryToolCall[] = [], lifecycle: string[] = []
  return {
    name, calls, lifecycle,
    getToolSchemas: async () => [{ name: `${name}_search` }],
    handleToolCall: async c => { calls.push(c); return { ok: true } },
    initialize: async () => void lifecycle.push('initialize'),
    isAvailable: async () => true,
    onDelegation: async (p, c) => void lifecycle.push(`delegation:${p}:${c}`),
    onMemoryWrite: async (r, c) => void lifecycle.push(`write:${r}:${c}`),
    onPreCompress: async () => void lifecycle.push('pre-compress'),
    onSessionEnd: async () => void lifecycle.push('session-end'),
    onTurnStart: async () => void lifecycle.push('turn-start'),
    shutdown: async () => void lifecycle.push('shutdown'),
  }
}

test('memory provider registry lists, selects, replaces, and removes one active provider', () => {
  const reg = new MemoryProviderRegistry(), alpha = recordingProvider('alpha'), beta = recordingProvider('beta')
  reg.register(beta); reg.register(alpha)
  expect(reg.listNames()).toEqual(['alpha', 'beta'])
  expect(reg.active()).toBeUndefined()
  expect(reg.setActive('alpha')).toBe(alpha)
  expect(reg.active()).toBe(alpha)
  const replacement = recordingProvider('alpha')
  reg.register(replacement)
  expect(reg.active()).toBe(replacement)
  expect(reg.unregister('alpha')).toBeTrue()
  expect(reg.active()).toBeUndefined()
  expect(reg.unregister('alpha')).toBeFalse()
  expect(() => reg.setActive('missing')).toThrow(UnknownMemoryProviderError)
  expect(() => reg.register(recordingProvider(' '))).toThrow(MemoryProviderRegistryError)
})

test('memory provider tool calls and optional lifecycle hooks remain provider-owned', async () => {
  const p = recordingProvider('local-test'), call = createMemoryToolCall(' local-test_search ', { query: 'tea' })
  expect(call).toEqual({ arguments: { query: 'tea' }, name: 'local-test_search' })
  await p.initialize()
  expect(await p.isAvailable()).toBeTrue()
  expect(await p.getToolSchemas()).toEqual([{ name: 'local-test_search' }])
  expect(await p.handleToolCall(call)).toEqual({ ok: true })
  await p.onTurnStart?.({ turn: 1 })
  await p.onPreCompress?.({ messages: [] })
  await p.onMemoryWrite?.('memory:1', 'tea preference')
  await p.onDelegation?.('parent', 'child')
  await p.onSessionEnd?.({})
  await p.shutdown?.()
  expect(p.calls).toEqual([call])
  expect(p.lifecycle).toEqual(['initialize', 'turn-start', 'pre-compress', 'write:memory:1:tea preference', 'delegation:parent:child', 'session-end', 'shutdown'])
  expect(() => createMemoryToolCall('')).toThrow(MemoryProviderRegistryError)
})

test('default memory-provider helpers share one active registry slot', () => {
  const reg = memoryProviderRegistry(), prev = reg.active(), p = recordingProvider(`default-test-${crypto.randomUUID()}`)
  try {
    registerMemoryProvider(p)
    expect(setActiveMemoryProvider(p.name)).toBe(p)
    expect(activeMemoryProvider()).toBe(p)
    expect(setActiveMemoryProvider(null)).toBeUndefined()
  } finally { reg.unregister(p.name); if (prev) reg.setActive(prev.name) }
})
