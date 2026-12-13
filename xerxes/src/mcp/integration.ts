// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { awaitWithAbort } from '../auth/oauthFlows.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { ToolRegistry, type ToolHandler } from '../executors/toolRegistry.js'
import type { JsonObject, JsonSchema, ToolDefinition } from '../types/toolCalls.js'
import type { MCPTool, MCPToolCallResult } from './types.js'

export interface MCPToolManagerPort {
  callTool(name: string, arguments_?: JsonObject, options?: { readonly signal?: AbortSignal }): Promise<MCPToolCallResult>
  getAllTools(): readonly MCPTool[]
}

export interface MCPToolAdapter { readonly definition: ToolDefinition; readonly handler: ToolHandler; readonly serverName: string | undefined }
export interface RegisterMcpToolsOptions { readonly agentId?: string; readonly serverNames?: readonly string[] }
export interface McpToolRegistrationSkip { readonly name: string; readonly reason: 'duplicate-registry-tool' | 'duplicate-source-tool'; readonly serverName?: string }
export interface McpToolRegistrationResult { readonly registered: readonly ToolDefinition[]; readonly skipped: readonly McpToolRegistrationSkip[] }

export class MCPToolIntegrationError extends Error {
  readonly serverName: string | undefined
  readonly toolName: string
  constructor(toolName: string, message: string, serverName?: string) {
    super(`MCP tool ${JSON.stringify(toolName)}${serverName === undefined ? '' : ` from server ${JSON.stringify(serverName)}`}: ${message}`)
    this.name = 'MCPToolIntegrationError'; this.toolName = toolName; this.serverName = serverName
  }
}

interface ToolIdentity { readonly name: string; readonly serverName: string | undefined }

function toolIdentity(tool: MCPTool): ToolIdentity {
  if (typeof tool !== 'object' || tool === null || typeof tool.name !== 'string') {
    throw new MCPToolIntegrationError('<unknown>', 'record must include a string name')
  }
  if (!tool.name || tool.name !== tool.name.trim() || tool.name.includes('\0')) {
    throw new MCPToolIntegrationError(String(tool.name), 'name must be non-empty, trimmed, and contain no null bytes')
  }
  const serverName = tool.serverName
  if (serverName !== undefined && (typeof serverName !== 'string' || !serverName.trim() || serverName !== serverName.trim())) {
    throw new MCPToolIntegrationError(tool.name, 'server name must be a non-empty trimmed string')
  }
  return { name: tool.name, serverName }
}

export function mcpToolToToolDefinition(tool: MCPTool): ToolDefinition {
  const id = toolIdentity(tool)
  if (tool.description !== undefined && typeof tool.description !== 'string') {
    throw new MCPToolIntegrationError(id.name, 'description must be a string', id.serverName)
  }
  if (!isRecord(tool.inputSchema)) {
    throw new MCPToolIntegrationError(id.name, 'input schema must be a JSON object', id.serverName)
  }
  const description = tool.description?.trim()
    || `Tool ${id.name} supplied by ${id.serverName === undefined ? 'an MCP server' : `MCP server ${id.serverName}`}.`
  return { type: 'function', function: { name: id.name, description, parameters: { ...(tool.inputSchema as JsonSchema) } } }
}

export function mcpToolToToolHandler(tool: MCPTool, manager: MCPToolManagerPort): ToolHandler {
  const id = toolIdentity(tool)
  return async (inputs, _context, signal) => {
    if (signal?.aborted) throw new MCPToolIntegrationError(id.name, 'call was cancelled before routing', id.serverName)
    try {
      const pending = Promise.resolve().then(() => manager.callTool(id.name, inputs, signal === undefined ? {} : { signal }))
      return await awaitWithAbort(pending, signal, () => new Error('MCP tool call cancelled'))
    } catch (error) {
      if (error instanceof MCPToolIntegrationError) throw error
      if (signal?.aborted) throw new MCPToolIntegrationError(id.name, 'call was cancelled while routing', id.serverName)
      throw new MCPToolIntegrationError(id.name, `could not route call: ${errorMessage(error)}`, id.serverName)
    }
  }
}

export function adaptMcpTool(tool: MCPTool, manager: MCPToolManagerPort): MCPToolAdapter {
  const id = toolIdentity(tool)
  return { definition: mcpToolToToolDefinition(tool), handler: mcpToolToToolHandler(tool, manager), serverName: id.serverName }
}

export function registerMcpTools(registry: ToolRegistry, manager: MCPToolManagerPort, options: RegisterMcpToolsOptions = {}): McpToolRegistrationResult {
  const agentId = options.agentId ?? 'default'
  let serverFilter: ReadonlySet<string> | undefined
  if (options.serverNames?.length) {
    const set = new Set<string>()
    for (const s of options.serverNames) {
      if (typeof s !== 'string' || !s.trim()) throw new MCPToolIntegrationError('<server filter>', 'server names must be non-empty strings')
      set.add(s.trim())
    }
    serverFilter = set
  }
  const existingNames = new Set(registry.definitions(agentId).map(d => d.function.name))
  const sourceNames = new Set<string>()
  const candidates: MCPToolAdapter[] = [], skipped: McpToolRegistrationSkip[] = []
  const mkSkip = (id: ToolIdentity, reason: McpToolRegistrationSkip['reason']): McpToolRegistrationSkip =>
    ({ name: id.name, reason, ...(id.serverName === undefined ? {} : { serverName: id.serverName }) })

  for (const tool of manager.getAllTools()) {
    const id = toolIdentity(tool)
    if (serverFilter && (id.serverName === undefined || !serverFilter.has(id.serverName))) continue
    const definition = mcpToolToToolDefinition(tool)
    if (sourceNames.has(id.name)) { skipped.push(mkSkip(id, 'duplicate-source-tool')); continue }
    sourceNames.add(id.name)
    if (existingNames.has(id.name)) { skipped.push(mkSkip(id, 'duplicate-registry-tool')); continue }
    existingNames.add(id.name)
    candidates.push({ definition, handler: mcpToolToToolHandler(tool, manager), serverName: id.serverName })
  }
  for (const c of candidates) registry.register(c.definition, c.handler, agentId)
  return { registered: candidates.map(c => c.definition), skipped }
}
