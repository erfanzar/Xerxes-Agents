// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { CapabilityRegistry } from '../src/runtime/capabilityRegistry.js'

test('empty registry denies every capability request', () => {
  const reg = new CapabilityRegistry()
  for (const cap of ['filesystem:read', 'network:outbound', 'subprocess:spawn']) expect(reg.isAllowed('plugin-a', cap)).toBeFalse()
})

test('registering a manifest grants only declared capabilities', () => {
  const reg = new CapabilityRegistry()
  reg.register({
    id: 'plugin-a',
    capabilities: [
      { scope: 'filesystem', action: 'read', resources: ['README.md', 'src/**'] },
      { scope: 'network', action: 'outbound', hosts: ['api.example.com'] },
    ],
  })
  expect(reg.isAllowed('plugin-a', 'filesystem:read', 'README.md')).toBeTrue()
  expect(reg.isAllowed('plugin-a', 'filesystem:read', 'package.json')).toBeFalse()
  expect(reg.isAllowed('plugin-a', 'network:outbound', 'api.example.com')).toBeTrue()
  expect(reg.isAllowed('plugin-a', 'network:outbound', 'evil.com')).toBeFalse()
  expect(reg.isAllowed('plugin-a', 'subprocess:spawn')).toBeFalse()
})

test('transactional registration rolls back on failure and restores prior state', () => {
  const reg = new CapabilityRegistry()
  reg.register({ id: 'plugin-a', capabilities: [{ scope: 'filesystem', action: 'read' }] })
  let rolledBack = false
  try {
    reg.transaction(tx => {
      tx.register({ id: 'plugin-b', capabilities: [{ scope: 'network', action: 'outbound' }] })
      tx.register({ id: 'plugin-a', capabilities: [{ scope: 'filesystem', action: 'write' }] })
      throw new Error('planned failure')
    })
  } catch (e) { rolledBack = String(e).includes('planned failure') }
  expect(rolledBack).toBeTrue()
  expect(reg.isAllowed('plugin-b', 'network:outbound')).toBeFalse()
  expect(reg.isAllowed('plugin-a', 'filesystem:write')).toBeFalse()
  expect(reg.isAllowed('plugin-a', 'filesystem:read')).toBeTrue()
})

test('diff shows added, removed, and changed capabilities before commit', () => {
  const reg = new CapabilityRegistry()
  reg.register({ id: 'plugin-a', capabilities: [{ scope: 'filesystem', action: 'read' }] })
  const diff = reg.diff([
    { id: 'plugin-a', capabilities: [{ scope: 'filesystem', action: 'read' }, { scope: 'filesystem', action: 'write' }] },
    { id: 'plugin-b', capabilities: [{ scope: 'network', action: 'outbound' }] },
  ])
  expect(diff.added).toEqual([
    { pluginId: 'plugin-a', capability: { scope: 'filesystem', action: 'write' } },
    { pluginId: 'plugin-b', capability: { scope: 'network', action: 'outbound' } },
  ])
  expect(diff.removed).toEqual([])
})

test('wildcard capability grants all resources within a scope and action', () => {
  const reg = new CapabilityRegistry()
  reg.register({ id: 'plugin-a', capabilities: [{ scope: 'filesystem', action: 'read' }] })
  expect(reg.isAllowed('plugin-a', 'filesystem:read', 'anything')).toBeTrue()
})

test('unregister removes all capabilities for a plugin', () => {
  const reg = new CapabilityRegistry()
  reg.register({ id: 'plugin-a', capabilities: [{ scope: 'filesystem', action: 'read' }] })
  reg.unregister('plugin-a')
  expect(reg.isAllowed('plugin-a', 'filesystem:read')).toBeFalse()
})

test('an empty allow-list permits nothing, and a dual-axis grant is satisfiable', () => {
  const reg = new CapabilityRegistry()
  reg.register({ id: 'locked', capabilities: [{ scope: 'fs', action: 'read', resources: [] }] })
  expect(reg.isAllowed('locked', 'fs:read', '/etc/passwd')).toBe(false)
  reg.register({ id: 'open', capabilities: [{ scope: 'fs', action: 'read' }] })
  expect(reg.isAllowed('open', 'fs:read', '/etc/passwd')).toBe(true)
  reg.register({ id: 'scoped', capabilities: [{ scope: 'fs', action: 'read', resources: ['/work/**'] }] })
  expect(reg.isAllowed('scoped', 'fs:read', '/work/a.txt')).toBe(true)
  expect(reg.isAllowed('scoped', 'fs:read', '/etc/passwd')).toBe(false)
  reg.register({ id: 'both', capabilities: [{ scope: 'net', action: 'fetch', resources: ['/work/**'], hosts: ['api.example.com'] }] })
  expect(reg.isAllowed('both', 'net:fetch', 'api.example.com')).toBe(true)
  expect(reg.isAllowed('both', 'net:fetch', '/work/a.txt')).toBe(true)
  expect(reg.isAllowed('both', 'net:fetch', 'evil.example.com')).toBe(false)
})

test('an async transaction rolls back when it rejects', async () => {
  const reg = new CapabilityRegistry()
  reg.register({ id: 'p', capabilities: [{ scope: 'fs', action: 'read', resources: ['/work/**'] }] })
  await expect(reg.transaction(async tx => {
    tx.register({ id: 'p', capabilities: [{ scope: 'fs', action: 'read' }] })
    throw new Error('half applied')
  })).rejects.toThrow('half applied')
  expect(reg.isAllowed('p', 'fs:read', '/etc/passwd')).toBe(false)
  expect(reg.isAllowed('p', 'fs:read', '/work/a.txt')).toBe(true)
})
