// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import {
  CircularDependencyError, DependencyResolver, HookRunner, PluginConflictError, PluginRegistry,
  PluginType, TOOL_PERMISSION_HOOK, VersionConstraint, parseDependency, resolveToolPermission,
} from '../src/index.js'
import { withTempDir } from './support/tempWorkspace.js'

test('plugin dependency constraints and load order preserve compatible releases', () => {
  expect(new VersionConstraint('>=1.2,<2.0').satisfies('1.4.0')).toBe(true)
  expect(new VersionConstraint('~=1.2.3').satisfies('1.3.0')).toBe(false)
  expect(parseDependency('tools>=2.0')).toEqual({ name: 'tools', versionConstraint: '>=2.0' })
  expect(new DependencyResolver().topologicalSort({ app: ['tools'], tools: [] })).toEqual(['tools', 'app'])
  expect(() => new DependencyResolver().topologicalSort({ app: ['tools'], tools: ['app'] })).toThrow(CircularDependencyError)
})

test('hook runner threads mutation values and isolates observer failures', async () => {
  const hooks = new HookRunner()
  hooks.register('before_tool_call', p => ({ ...(p.arguments as Record<string, unknown>), safe: true }))
  hooks.register('on_turn_end', () => { throw new Error('isolated') })
  hooks.register('on_turn_end', async () => 'recorded')
  const payload: Record<string, unknown> = { arguments: { path: 'file.ts' } }
  expect(await hooks.run('before_tool_call', payload)).toEqual({ path: 'file.ts', safe: true })
  expect(payload.arguments).toEqual({ path: 'file.ts', safe: true })
  expect(await hooks.runAsync('on_turn_end')).toEqual(['recorded'])
})

test('plugin registry owns resources, validates dependencies, and removes all owned capabilities', () => {
  const reg = new PluginRegistry()
  reg.registerPlugin({ name: 'base', version: '1.2.0', pluginType: PluginType.TOOL })
  reg.registerTool('base_tool', () => 'ok', undefined, 'base')
  reg.registerPlugin({ name: 'dependent', dependencies: ['base>=2.0'] })
  expect(reg.validateDependencies()).toEqual(["Plugin 'dependent' has version conflict: base: requires >=2.0, found 1.2.0"])
  expect(reg.getLoadOrder()).toEqual(['base', 'dependent'])
  expect(() => reg.registerTool('base_tool', () => 'again')).toThrow(PluginConflictError)
  reg.unregisterPlugin('base')
  expect(reg.getTool('base_tool')).toBeUndefined()
})

test('hook runner awaits asynchronous hooks and resolves the complete result list', async () => {
  const hooks = new HookRunner(), order: string[] = []
  hooks.register('on_turn_end', async () => { await Bun.sleep(10); order.push('async'); return 'async-result' })
  hooks.register('on_turn_end', () => { order.push('sync'); return 'sync-result' })
  expect(await hooks.run('on_turn_end')).toEqual(['async-result', 'sync-result'])
  expect(order).toEqual(['async', 'sync'])

  const payload: Record<string, unknown> = { arguments: { path: 'a.ts' } }
  hooks.register('before_tool_call', async cur => { await Bun.sleep(1); return { ...(cur.arguments as Record<string, unknown>), checked: true } })
  expect(await hooks.run('before_tool_call', payload)).toEqual({ path: 'a.ts', checked: true })
  expect(payload.arguments).toEqual({ path: 'a.ts', checked: true })
})

test('hook runner surfaces failures without breaking dispatch', async () => {
  const errors: unknown[][] = [], spy = spyOn(console, 'error').mockImplementation((...args: unknown[]) => void errors.push(args))
  try {
    const hooks = new HookRunner()
    hooks.register('on_turn_end', () => { throw new Error('observer exploded') })
    hooks.register('on_turn_end', () => 'healthy')
    expect(await hooks.run('on_turn_end')).toEqual(['healthy'])
    expect(errors).toHaveLength(1)
    expect(String(errors[0]?.[0])).toContain("Hook 'on_turn_end' callback failed: observer exploded")
  } finally { spy.mockRestore() }
})

test('plugin discovery rolls back partial registrations and reports the failure', () => withTempDir(async dir => {
  await Promise.all([
    writeFile(join(dir, 'broken.mjs'), `export function register(r){r.registerPlugin({name:'broken-plugin'});r.registerTool('broken_tool',()=>'nope',undefined,'broken-plugin');r.registerTool('standalone_tool',()=>'nope');r.registerHook('on_turn_end',()=>'nope');throw new Error('register exploded')}\n`, 'utf8'),
    writeFile(join(dir, 'counted.mjs'), `globalThis.__xerxesPluginExecutions=(globalThis.__xerxesPluginExecutions??0)+1\nexport function register(r){r.registerPlugin({name:'counted-plugin'})}\n`, 'utf8'),
    writeFile(join(dir, 'healthy.mjs'), `export function register(r){r.registerPlugin({name:'healthy-plugin'});r.registerTool('healthy_tool',()=>'ok',undefined,'healthy-plugin')}\n`, 'utf8'),
  ])
  const globalCount = globalThis as unknown as Record<string, number | undefined>
  delete globalCount.__xerxesPluginExecutions

  const reg = new PluginRegistry(), errors: unknown[][] = []
  const spy = spyOn(console, 'error').mockImplementation((...args: unknown[]) => void errors.push(args))
  let discovered: string[] = []
  try { discovered = await reg.discover(dir) } finally { spy.mockRestore() }

  expect([...discovered].sort()).toEqual(['counted-plugin', 'healthy-plugin'])
  expect([...reg.pluginNames].sort()).toEqual(['counted-plugin', 'healthy-plugin'])
  expect(reg.getPlugin('broken-plugin')).toBeUndefined()
  expect(reg.getTool('broken_tool')).toBeUndefined()
  expect(reg.getTool('standalone_tool')).toBeUndefined()
  expect(reg.getHooks('on_turn_end')).toEqual([])
  expect(reg.loadErrors).toHaveLength(1)
  expect(reg.loadErrors[0]).toContain('broken.mjs')
  expect(reg.loadErrors[0]).toContain('register exploded')
  expect(errors.some(a => String(a[0]).includes('broken.mjs'))).toBeTrue()

  expect(await reg.discover(dir)).toEqual([])
  expect((globalThis as unknown as Record<string, number | undefined>).__xerxesPluginExecutions).toBe(1)
  expect([...reg.pluginNames].sort()).toEqual(['counted-plugin', 'healthy-plugin'])
}, 'xerxes-plugins-'))

test('a permission hook can veto a tool call, and any deny beats every allow', async () => {
  const hooks = new HookRunner(), seen: Array<Record<string, unknown>> = []
  hooks.register(TOOL_PERMISSION_HOOK, p => { seen.push({ ...p }); return { allow: true } })
  hooks.register(TOOL_PERMISSION_HOOK, async p => {
    await Bun.sleep(1)
    return (p.arguments as { path?: string }).path === '/etc/shadow' ? { allow: false, reason: 'system credential file', source: 'path-guard' } : { allow: true }
  })
  hooks.register(TOOL_PERMISSION_HOOK, () => ({ allow: true }))

  expect(await resolveToolPermission(hooks, { toolName: 'read_file', arguments: { path: 'src/a.ts' } })).toEqual({ allowed: true, denials: [], reason: '' })
  expect(await resolveToolPermission(hooks, { toolName: 'read_file', arguments: { path: '/etc/shadow' } }))
    .toEqual({ allowed: false, reason: 'system credential file', denials: [{ allow: false, reason: 'system credential file', source: 'path-guard' }] })
  expect(seen.at(-1)).toEqual({ toolName: 'read_file', arguments: { path: '/etc/shadow' } })
})

test('permission hooks fail closed: a throwing or malformed guard denies instead of consenting', async () => {
  const spy = spyOn(console, 'error').mockImplementation(() => undefined)
  try {
    const throwing = new HookRunner()
    throwing.register(TOOL_PERMISSION_HOOK, () => { throw new Error('policy database offline') })
    throwing.register(TOOL_PERMISSION_HOOK, () => ({ allow: true }))
    const failed = await resolveToolPermission(throwing, { toolName: 'exec_command' })
    expect(failed.allowed).toBeFalse()
    expect(failed.reason).toContain('policy database offline')
    expect(failed.denials[0]?.source).toBe(TOOL_PERMISSION_HOOK)

    for (const badReturn of ['looks fine to me', undefined]) {
      const h = new HookRunner()
      h.register(TOOL_PERMISSION_HOOK, () => badReturn)
      const res = await resolveToolPermission(h, { toolName: 'exec_command' })
      expect(res.allowed).toBeFalse()
      expect(res.reason).toContain('not a permission verdict')
    }
    expect(await resolveToolPermission(new HookRunner(), { toolName: 'exec_command' })).toEqual({ allowed: true, denials: [], reason: '' })

    const terse = new HookRunner()
    terse.register(TOOL_PERMISSION_HOOK, () => ({ allow: false }))
    expect((await resolveToolPermission(terse, { toolName: 'exec_command' })).reason).toBe("tool 'exec_command' denied by a permission hook")
  } finally { spy.mockRestore() }
})
