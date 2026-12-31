// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from '../agents/definitions.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { MCPManager } from '../mcp/manager.js'

const clean = (v: string, len: number) => v.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, len)

export function mcpRuntimeToolName(server: string, tool: string, source?: 'hosted'): string {
  const hash = new Bun.CryptoHasher('sha256').update(JSON.stringify([server, tool])).digest('hex').slice(0, 12)
  // A non-hex marker before the digest is unambiguous even if a manual server copies a catalog ID.
  return `mcp__${clean(server, 18)}__${clean(tool, 22)}_${source === 'hosted' ? 'p' : ''}${hash}`
}

export const isHostedToolName = (name: string): boolean => name.startsWith('mcp__') && /_p[a-f0-9]{12}$/.test(name)

export const isMcpRuntimeToolName = (name: string): boolean => name.startsWith('mcp__')

export function registerMcpTools(registry: ToolRegistry, manager: MCPManager): string[] {
  const names: string[] = []
  for (const server of manager.listServers()) {
    const client = manager.getServer(server)
    if (!client || client.connected === false) continue
    for (const tool of client.tools) {
      const name = mcpRuntimeToolName(server, tool.name)
      names.push(name)
      registry.register(
        { type: 'function', function: { name, description: `MCP ${server} / ${tool.name}. ${tool.description ?? ''}`, parameters: tool.inputSchema } },
        async (args, context, signal) => {
          if (!context.sessionId?.trim()) throw new Error('MCP tools require an authenticated session context')
          const result = await manager.callServerTool(server, client, tool.name, args, signal ? { signal } : {})
          if (result.isError) throw new Error(`MCP tool failed: ${JSON.stringify(result)}`)
          return JSON.stringify(result)
        },
      )
    }
  }
  return names
}

export function addMcpToolsToBuiltinAgents(definitions: Map<string, AgentDefinition>, names: readonly string[]): void {
  for (const name of ['default', 'creator']) {
    const def = definitions.get(name)
    if (def?.source === 'built-in') definitions.set(name, { ...def, tools: [...new Set([...def.tools, ...names])] })
  }
}
