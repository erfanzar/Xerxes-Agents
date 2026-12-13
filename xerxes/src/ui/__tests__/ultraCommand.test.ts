// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { findSlashCommand } from '../app/slash/registry.js'

it('is registered with set-on semantics documented', () => {
  const cmd = findSlashCommand('ultra')
  expect(cmd).toBeDefined(); expect(cmd?.name).toBe('ultra'); expect(cmd?.help).toContain('off')
})
it('forwards bare and off invocations to the daemon like /yolo', async () => {
  const sent: string[] = [], cmd = findSlashCommand('ultra')
  if (!cmd) throw new Error('ultra command missing')
  const ctx = {
    gateway: { gw: { request: async (_m: string, p: Record<string, unknown>) => (sent.push(String(p.command)), { ok: true }) }, rpc: async () => ({}) },
    guarded: <T>(fn: (v: T) => void) => fn, guardedErr: () => undefined, sid: 'test-session', stale: () => false,
    transcript: { page: () => undefined, sys: () => undefined }, ui: {},
  } as never
  cmd.run('', ctx); cmd.run('off', ctx); await new Promise(r => setTimeout(r, 0))
  expect(sent).toEqual(['ultra', 'ultra off'])
})
