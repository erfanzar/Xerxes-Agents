// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { canManageMcpName, mcpDiskStatus, startConfiguredMcpServers } from '../src/mcp/configured.js'
import { McpSettingsStore } from '../src/mcp/settingsStore.js'
import { MCPManager } from '../src/mcp/manager.js'
import { withTempDir } from './support/tempWorkspace.js'

test.each([false, true])('shared MCP startup preserves user precedence and workspace trust (trusted=%s)', allowWorkspace => withTempDir(async root => {
  const home = join(root, 'home'), workspace = join(root, 'workspace')
  const connected: string[] = [], messages: string[] = []
  const manager = new MCPManager({
    clientFactory: config => ({
      config, tools: [], resources: [], prompts: [],
      async connect() { connected.push(config.command!); if (config.name === 'broken') throw new Error('bad private-config-secret') },
      async disconnect() {}, async callTool() { return { content: [] } },
      async readResource() { return { contents: [] } }, async getPrompt() { return { messages: [] } },
    }),
  })
  try {
    await Bun.write(join(home, 'mcp.json'), JSON.stringify({
      off: { command: 'disabled-user', enabled: false }, working: { command: 'working-user' },
      broken: { command: 'broken-user', env: { TOKEN: 'private-config-secret' } },
      invalid: { command: 'must-not-launch', enabled: 'false', env: { TOKEN: 'private-config-secret' } },
    }))
    await Bun.write(join(workspace, '.mcp.json'), JSON.stringify([
      { name: 'off', command: 'must-not-override-disabled' }, { name: ' working ', command: 'must-not-override-user' },
      { name: 'project', command: 'project-first' }, { name: 'project', command: 'project-duplicate' },
    ]))
    await startConfiguredMcpServers(manager, { home, workspace, allowWorkspace, report: m => messages.push(m) })
    expect(connected).toEqual(allowWorkspace ? ['working-user', 'broken-user', 'project-first'] : ['working-user', 'broken-user'])
    expect(manager.status('off')?.state).toBe('disabled')
    expect(manager.status('broken')?.state).toBe('failed')
    expect(manager.status('invalid')).toBeUndefined()
    expect(messages.join('\n')).toContain('enabled must be a boolean')
    expect(messages.join('\n')).not.toContain('private-config-secret')
    expect(messages.join('\n')).toContain(allowWorkspace ? 'higher-priority' : 'not trusted')
  } finally { await manager.disconnectAll() }
}))

test('a passive inventory distinguishes shadowed, new project and runtime registrations without launching them', () => withTempDir(async root => {
  const store = new McpSettingsStore(join(root, 'mcp.json')), file = join(root, '.mcp.json')
  const manager = new MCPManager({ clientFactory: () => { throw new Error('Unexpected launch') } })
  try {
    await Bun.write(store.path, JSON.stringify({ mine: { command: 'fake', enabled: false, future: true } }))
    await Bun.write(file, JSON.stringify({ mine: { command: 'team', enabled: false } }))
    await startConfiguredMcpServers(manager, { home: root, workspace: root, allowWorkspace: true, report() {} })
    await manager.addServer({ name: 'extra', command: 'fake', enabled: false })
    await Bun.write(file, JSON.stringify({ mine: { command: 'team', enabled: false }, late: { command: 'late' } }))
    const status = mcpDiskStatus(manager, store)
    expect(status.servers).toMatchObject({
      mine: { source: 'user', shadows_project: true, enabled: false, pending: false },
      late: { source: 'project', live: false }, extra: { source: 'runtime' },
    })
    expect(canManageMcpName(manager, store.path, 'late', true)).toBe(false)
    expect(canManageMcpName(manager, store.path, 'extra', false)).toBe(false)
    expect(manager.listServers()).toEqual([])
    expect(manager.listConfiguredServers()).toEqual(['mine', 'extra'])
  } finally { await manager.disconnectAll() }
}))
