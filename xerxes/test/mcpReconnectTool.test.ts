// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import { toolListAdmits } from '../src/agents/toolPatterns.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { MCPManager } from '../src/mcp/manager.js'
import { addMcpToolsToBuiltinAgents, mcpRuntimeToolName, RECONNECT_MCP_TOOL_NAME, registerMcpReconnectTool, registerMcpTools } from '../src/tools/mcpTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'

const context = { sessionId: 'owner', metadata: {} }

/** A real stdio server that reads its tool names from a file at startup and exits when `die` is called. */
const serverScript = (toolsFile: string): string => `
const names = (await Bun.file(${JSON.stringify(toolsFile)}).text()).split(',');
const send = v => process.stdout.write(JSON.stringify(v) + '\\n');
for await (const line of console) {
  if (!line.trim()) continue;
  const r = JSON.parse(line);
  if (r.id === undefined) continue;
  const reply = result => send({ jsonrpc: '2.0', id: r.id, result });
  if (r.method === 'initialize') reply({ protocolVersion: r.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: 'phone', version: '1' } });
  else if (r.method === 'tools/list') reply({ tools: names.map(name => ({ name, inputSchema: { type: 'object' } })) });
  else if (r.method === 'tools/call' && r.params.name === 'die') process.exit(1);
  else if (r.method === 'tools/call') reply({ content: [{ type: 'text', text: 'ran ' + r.params.name }] });
  else send({ jsonrpc: '2.0', id: r.id, error: { code: -32601, message: 'method not found' } });
}`

test('after a stdio server dies, the agent reconnects it in the same session and gets its updated tools', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-mcp-reconnect-')), toolsFile = join(dir, 'tools.txt')
  const manager = new MCPManager(), registry = new ToolRegistry(), definitions = new Map(BUILTIN_AGENTS)
  const name = (tool: string) => mcpRuntimeToolName('phone', tool)
  const run = (tool: string, args: JsonObject = {}) => registry.execute(toolCall(tool, args), context)
  let reloads = 0
  try {
    await Bun.write(toolsFile, 'echo,die,old')
    expect(await manager.addServer({ name: 'phone', command: process.execPath, args: ['-e', serverScript(toolsFile)], timeoutMs: 5_000 })).toBe(true)
    addMcpToolsToBuiltinAgents(definitions, [...registerMcpTools(registry, manager), ...registerMcpReconnectTool(registry, manager, () => { reloads += 1 })])
    expect(await run(name('echo'))).toContain('ran echo')

    await Bun.write(toolsFile, 'echo,die,swipe')
    await expect(run(name('die'))).rejects.toThrow()
    await expect(run(name('echo'))).rejects.toThrow(RECONNECT_MCP_TOOL_NAME)

    expect(JSON.parse(await run(RECONNECT_MCP_TOOL_NAME, { server: 'phone' }))).toMatchObject({ connected: true, added: [name('swipe')], removed: [name('old')] })
    expect(reloads).toBe(1)
    expect(await run(name('echo'))).toContain('ran echo')
    expect(await run(name('swipe'))).toContain('ran swipe')
    expect(registry.get(name('old'))).toBeUndefined()
    // The new tool was unknown when the agent's list was built.
    expect(toolListAdmits(definitions.get('default')!.tools, name('swipe'))).toBe(true)
    expect(toolListAdmits(definitions.get('researcher')!.tools, RECONNECT_MCP_TOOL_NAME)).toBe(false)
  } finally {
    await manager.disconnectAll()
    await rm(dir, { recursive: true, force: true })
  }
})

test('reconnecting refuses unknown and disabled servers, reports failure, and never restarts a connection someone else just made', async () => {
  let connects = 0, broken = false
  const manager = new MCPManager({
    reconnect: { policy: { maxAttempts: 2 }, sleep: async () => {} },
    clientFactory: config => ({
      config, connected: true, resources: [], prompts: [], tools: [{ name: 'echo', inputSchema: { type: 'object' } }],
      async connect() { connects += 1; if (broken) throw new Error('still down') }, async disconnect() {},
      async callTool() { return { content: [{ type: 'text', text: 'ok' }] } },
      async readResource() { return { contents: [] } }, async getPrompt() { return { messages: [] } },
    }),
  })
  const registry = new ToolRegistry()
  expect(registerMcpReconnectTool(registry, manager)).toEqual([])
  await manager.addServer({ name: 'phone' }); await manager.addServer({ name: 'off', enabled: false })
  registerMcpTools(registry, manager); registerMcpReconnectTool(registry, manager)
  const reconnect = (server: string, ctx: Parameters<ToolRegistry['execute']>[1] = context) => registry.execute(toolCall(RECONNECT_MCP_TOOL_NAME, { server }), ctx)
  expect(registry.capabilities(RECONNECT_MCP_TOOL_NAME)).toMatchObject({ readOnly: false })
  await expect(reconnect('phone', { metadata: {} })).rejects.toThrow('authenticated')
  await expect(reconnect('other')).rejects.toThrow('not configured')
  await expect(reconnect('off')).rejects.toThrow('disabled')
  expect(connects).toBe(1)

  await manager.reconnect('phone')
  expect(connects).toBe(2)
  await reconnect('phone')
  expect(connects).toBe(2)
  expect(await registry.execute(toolCall(mcpRuntimeToolName('phone', 'echo'), {}), context)).toContain('ok')

  broken = true
  await expect(reconnect('phone')).rejects.toThrow('could not be reconnected')
  expect(connects).toBe(4)
  await manager.disconnectAll()
})
