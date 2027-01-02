// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from '../agents/definitions.js'
import { awaitWithAbort } from '../auth/oauthFlows.js'
import { ValidationError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { MCPClientPort, MCPManager } from '../mcp/manager.js'
import { mcpErrorText, renderMcpResult } from '../mcp/resultImages.js'
import { activeScratch } from '../runtime/sessionScratch.js'
import { requiredString } from './inputs.js'
import { sStr, toolDef } from './schemaKit.js'

const clean = (v: string, len: number) => v.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, len)

export function mcpRuntimeToolName(server: string, tool: string, source?: 'hosted'): string {
  const hash = new Bun.CryptoHasher('sha256').update(JSON.stringify([server, tool])).digest('hex').slice(0, 12)
  // A non-hex marker before the digest is unambiguous even if a manual server copies a catalog ID.
  return `mcp__${clean(server, 18)}__${clean(tool, 22)}_${source === 'hosted' ? 'p' : ''}${hash}`
}

export const isHostedToolName = (name: string): boolean => name.startsWith('mcp__') && /_p[a-f0-9]{12}$/.test(name)

export const isMcpRuntimeToolName = (name: string): boolean => name.startsWith('mcp__')

export const RECONNECT_MCP_TOOL_NAME = 'ReconnectMcpServerTool'

/** The connection each registry's tools are bound to, so a reconnect can replace exactly that server's tools. */
const bindings = new WeakMap<ToolRegistry, Map<string, { readonly client: MCPClientPort; readonly names: readonly string[] }>>()

export const registerMcpTools = (registry: ToolRegistry, manager: MCPManager): string[] =>
  manager.listServers().flatMap(server => bindServer(registry, manager, server))

function bindServer(registry: ToolRegistry, manager: MCPManager, server: string): string[] {
  const client = manager.getServer(server)
  if (!client || client.connected === false) return []
  const servers = bindings.get(registry) ?? new Map()
  bindings.set(registry, servers)
  const previous: readonly string[] = servers.get(server)?.names ?? []
  const names = client.tools.map(tool => mcpRuntimeToolName(server, tool.name))
  for (const name of previous) if (!names.includes(name)) registry.unregister(name)
  for (const tool of client.tools) {
    const name = mcpRuntimeToolName(server, tool.name)
    const definition = { type: 'function' as const, function: { name, description: `MCP ${server} / ${tool.name}. ${tool.description ?? ''}`, parameters: tool.inputSchema } }
    const handler: Parameters<ToolRegistry['register']>[1] = async (args, context, signal) => {
      if (!context.sessionId?.trim()) throw new Error('MCP tools require an authenticated session context')
      if ((manager.getServer(server) !== client || client.connected === false) && registry.get(RECONNECT_MCP_TOOL_NAME)) {
        throw new Error(`MCP server '${server}' changed or disconnected. Call ${RECONNECT_MCP_TOOL_NAME} with server ${JSON.stringify(server)}, then retry.`)
      }
      const result = await manager.callServerTool(server, client, tool.name, args, signal ? { signal } : {})
      if (result.isError) throw new Error(`MCP tool failed: ${mcpErrorText(result)}`)
      return renderMcpResult(result, activeScratch(xerxesHome())())
    }
    // Replacing keeps the tool's place in the list, and with it the provider's prompt cache.
    if (previous.includes(name)) registry.replace(definition, handler)
    else registry.register(definition, handler)
  }
  servers.set(server, { client, names })
  return names
}

/**
 * Let the agent restart one configured server. Returns the names to admit for built-in agents: the tool itself and a
 * pattern per server, because a restarted server may publish tools it did not have before.
 */
export function registerMcpReconnectTool(registry: ToolRegistry, manager: MCPManager, onReconnected?: () => void): string[] {
  const configured = manager.listConfiguredServers()
  if (!configured.length) return []
  registry.register(toolDef(
    RECONNECT_MCP_TOOL_NAME,
    `Reconnect one configured MCP server in this session and refresh its tool list. Use it when a call says the server changed or disconnected, or after the server needs a restart to load new settings. A running server is stopped and started again, which interrupts other agents using it, so do not call it for ordinary tool errors. It cannot add servers, change their configuration or start disabled ones. If it fails twice, report the error instead of retrying. Servers: ${configured.map(n => JSON.stringify(n)).join(', ')}.`,
    { server: sStr('Exact name of the configured MCP server.', { minLength: 1 }) }, ['server'],
  ), async (inputs, context, signal) => {
    if (!context.sessionId?.trim()) throw new Error('MCP tools require an authenticated session context')
    const server = requiredString(inputs, 'server'), status = manager.status(server)
    if (!status) throw new ValidationError('server', `is not configured; available servers: ${manager.listConfiguredServers().join(', ')}`, server)
    if (status.state === 'disabled') throw new ValidationError('server', 'is disabled in configuration; only the user can enable it', server)
    const before = bindings.get(registry)?.get(server), live = manager.getServer(server)
    // Another agent or the user may have reconnected it already. Then only pick up the new connection.
    const alreadyReplaced = live !== undefined && live.connected !== false && live !== before?.client
    if (!alreadyReplaced && !await awaitWithAbort(manager.reconnect(server), signal)) {
      throw new Error(`MCP server '${server}' could not be reconnected: ${manager.lastFailure(server)?.error ?? 'the connection failed'}`)
    }
    const names = bindServer(registry, manager, server), old = before?.names ?? []
    if (!manager.status(server)?.connected) throw new Error(`MCP server '${server}' disconnected again right after connecting`)
    onReconnected?.()
    return {
      server, connected: true, tools: names,
      added: names.filter(n => !old.includes(n)), removed: old.filter(n => !names.includes(n)),
      note: 'If a listed tool is not visible, load it with ToolSearchTool by its exact name.',
    }
  })
  return [RECONNECT_MCP_TOOL_NAME, ...configured.map(server => `mcp__${clean(server, 18)}__*`)]
}

export function addMcpToolsToBuiltinAgents(definitions: Map<string, AgentDefinition>, names: readonly string[]): void {
  for (const name of ['default', 'creator']) {
    const def = definitions.get(name)
    if (def?.source === 'built-in') definitions.set(name, { ...def, tools: [...new Set([...def.tools, ...names])] })
  }
}
