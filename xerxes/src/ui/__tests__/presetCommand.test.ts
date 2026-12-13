// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { findSlashCommand } from '../app/slash/registry.js'

it('opens plugin creator with its preset and refuses switching during a busy turn', () => {
  const sessions: string[] = []; let busy = true
  const ctx = { session: { guardBusySessionSwitch: () => busy, newSession: (_m: string, _t: string, preset: string) => sessions.push(preset) } } as never
  const cmd = findSlashCommand('plugin-creator')!
  cmd.run('', ctx, 'plugin-creator'); expect(sessions).toEqual([])
  busy = false; cmd.run('', ctx, 'plugin-creator'); expect(sessions).toEqual(['plugin-creator'])
})

it('lists the DSH-style roster and selects Creator mode through typed RPCs', async () => {
  const calls: Array<{ method: string; params: Record<string, unknown> }> = [], pages: string[] = [], messages: string[] = []
  const command = findSlashCommand('preset'), creator = findSlashCommand('creator')
  if (!command || !creator) throw new Error('preset commands missing')
  const ctx = {
    gateway: { gw: {}, rpc: async (method: string, params: Record<string, unknown>) => {
      calls.push({ method, params })
      return method === 'agentPreset.list'
        ? { ok: true, presets: [{ id: 'default', name: 'Default', trust: 'system', is_default: true, description: 'Coding agent' }, { id: 'creator', name: 'Creator', trust: 'system', is_default: false, description: 'Authors presets' }] }
        : { ok: true, agent_preset: String(params.agent_preset ?? '') }
    } },
    guarded: <T>(fn: (v: T) => void) => fn, guardedErr: () => undefined, sid: 'session-1', stale: () => false, ui: {},
    session: { guardBusySessionSwitch: () => false, newSession: (m: string, t: string, p: string) => messages.push(`${t}|${p}|${m}`) },
    transcript: { config: (s: string) => messages.push(s), page: (s: string) => pages.push(s), sys: (s: string) => messages.push(s) },
  } as never
  command.run('list', ctx, 'preset'); command.run('creator', ctx, 'preset'); creator.run('', ctx, 'creator')
  await new Promise(r => setTimeout(r, 0))
  expect(calls).toEqual([{ method: 'agentPreset.list', params: {} }, { method: 'agentPreset.select', params: { agent_preset: 'creator' } }])
  expect(pages.join('\n')).toContain('Creator')
  expect(messages.join('\n')).toContain('fixed after the first turn')
  expect(messages.join('\n')).toContain('Creator mode|creator|Creator mode started')
})
