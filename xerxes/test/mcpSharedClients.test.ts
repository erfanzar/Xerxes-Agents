// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'
import { DaemonWorkspaces } from '../src/daemon/workspaceResources.js'
import type { MCPClientPort } from '../src/mcp/manager.js'
import type { MCPServerConfig } from '../src/mcp/types.js'
import { withTempDir } from './support/tempWorkspace.js'

class FakeServer implements MCPClientPort {
  connected = false
  stops = 0
  readonly prompts = []
  readonly resources = []
  readonly tools = [{ name: 'ping', inputSchema: { type: 'object' } }]
  constructor(readonly config: MCPServerConfig, private readonly fail: boolean) {}
  async connect() { if (this.fail) throw new Error('refused'); this.connected = true }
  async disconnect() { this.stops++; this.connected = false }
  async callTool() { return { content: [] } }
  async readResource() { return { contents: [] } }
  async getPrompt() { return { messages: [] } }
}

const withProjects = (run: (rig: { workspaces: DaemonWorkspaces; started: FakeServer[]; project: (name: string) => string; refuse: (on: boolean) => void }) => Promise<void>) =>
  withTempDir(async home => {
    await Bun.write(join(home, 'mcp.json'), JSON.stringify({ phone: { command: 'phone-server' } }))
    const started: FakeServer[] = []
    let refusing = false
    const workspaces = new DaemonWorkspaces({
      home, allowWorkspace: true, report() {},
      mcpClientFactory: config => { const server = new FakeServer(config, refusing); started.push(server); return server },
    })
    for (const name of ['a', 'b', 'c']) await mkdir(join(home, name))
    try { await run({ workspaces, started, project: name => join(home, name), refuse: on => { refusing = on } }) } finally { await workspaces.close() }
  })

const live = (servers: readonly FakeServer[]) => servers.filter(s => s.connected).length

test('open projects share one copy of a server, and the last one to close stops it', () => withProjects(async ({ workspaces, started, project }) => {
  const opened = await Promise.all(['a', 'b', 'c'].map(name => workspaces.get(project(name))))
  expect(started).toHaveLength(1)
  for (const { mcpManager } of opened) {
    expect(mcpManager.status('phone')).toMatchObject({ connected: true, tools: 1 })
    await mcpManager.callServerTool('phone', mcpManager.getServer('phone')!, 'ping')
  }
  await workspaces.release(project('a')); await workspaces.release(project('b'))
  expect(live(started)).toBe(1)
  expect(opened[2]!.mcpManager.status('phone')?.connected).toBe(true)
  await workspaces.release(project('c'))
  expect(live(started)).toBe(0)
  expect(started[0]!.stops).toBe(1)
}))

test('a project with different settings for a server gets its own copy', () => withProjects(async ({ workspaces, started, project }) => {
  await Bun.write(join(project('a'), '.mcp.json'), JSON.stringify({ tests: { command: 'tests', args: ['a'] } }))
  await Bun.write(join(project('b'), '.mcp.json'), JSON.stringify({ tests: { command: 'tests', args: ['b'] } }))
  await Promise.all([workspaces.get(project('a')), workspaces.get(project('b'))])
  expect(started.map(s => s.config.name).sort()).toEqual(['phone', 'tests', 'tests'])
}))

test('reconnecting gives that project a new server without interrupting the others', () => withProjects(async ({ workspaces, started, project }) => {
  const [a, b] = await Promise.all([workspaces.get(project('a')), workspaces.get(project('b'))])
  expect(await a.mcpManager.reconnect('phone')).toBe(true)
  expect(started).toHaveLength(2)
  expect(b.mcpManager.status('phone')?.connected).toBe(true)
  expect(live(started)).toBe(2)
  // The other project moves to the new copy, and the old one stops.
  expect(await b.mcpManager.reconnect('phone')).toBe(true)
  expect(started).toHaveLength(2)
  expect(started.map(s => s.connected)).toEqual([false, true])
}))

test('a server that crashed or never started is not handed to the next project', () => withProjects(async ({ workspaces, started, project, refuse }) => {
  const a = await workspaces.get(project('a'))
  started[0]!.connected = false
  expect(a.mcpManager.status('phone')?.connected).toBe(false)
  refuse(true)
  const b = await workspaces.get(project('b'))
  expect(b.mcpManager.status('phone')).toMatchObject({ connected: false, state: 'failed' })
  refuse(false)
  expect((await workspaces.get(project('c'))).mcpManager.status('phone')?.connected).toBe(true)
  expect(await b.mcpManager.reconnect('phone')).toBe(true)
  expect(live(started)).toBe(1)
}))
