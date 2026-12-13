// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../../core/errors.js'
import { isRecord } from '../../core/parse.js'
import { ToolRegistry, type ToolExecutionContext } from '../../executors/toolRegistry.js'
import { MCPClient } from '../../mcp/client.js'
import type { MCPContent } from '../../mcp/types.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../../types/toolCalls.js'
import { optionalString, requiredString } from '../inputs.js'
import { sRec, sStr, toolDef } from '../schemaKit.js'

const MAX_MCP_CONTENT_CHARS = 32_000
const MAX_MCP_RESOURCE_ENTRIES = 500

export class MCPClientRegistry {
  private readonly clients = new Map<string, MCPClient>()

  register(client: MCPClient): void {
    const name = client.config.name.trim()
    if (!name) throw new ValidationError('mcp.server_name', 'must not be empty')
    this.clients.set(name, client)
  }

  get(name: string): MCPClient | undefined { return this.clients.get(name) }
  entries(): readonly [string, MCPClient][] { return Object.freeze([...this.clients.entries()].sort(([a], [b]) => a.localeCompare(b))) }
}

export interface MCPClientLookup { entries(): readonly [string, MCPClient][]; get(name: string): MCPClient | undefined }
export interface ClaudeMcpToolsOptions { readonly clients: MCPClientLookup }

export const CLAUDE_MCP_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  toolDef('MCPTool', 'Call one tool exposed by a connected Model Context Protocol server.', {
    server_name: sStr('Configured MCP server name.'), tool_name: sStr('Published MCP tool name.'),
    arguments: sRec('Tool arguments object.', { additionalProperties: true }),
  }, ['server_name', 'tool_name']),
  toolDef('ListMcpResourcesTool', 'List resources from one connected MCP server or all connected servers.', {
    server_name: sStr('Optional configured MCP server name.'),
  }),
  toolDef('ReadMcpResourceTool', 'Read one resource URI from a connected MCP server.', {
    server_name: sStr('Configured MCP server name.'), uri: sStr('Published MCP resource URI.'),
  }, ['server_name', 'uri']),
]

export function registerClaudeMcpTools(registry: ToolRegistry, options: ClaudeMcpToolsOptions, agentId = 'default'): readonly ToolDefinition[] {
  const adapter = new ClaudeMcpTools(options)
  for (const tool of CLAUDE_MCP_TOOL_DEFINITIONS) {
    registry.replace(tool, (inputs, context, signal) => adapter.execute(tool.function.name, inputs, context, signal), agentId)
  }
  return CLAUDE_MCP_TOOL_DEFINITIONS
}

export class ClaudeMcpTools {
  constructor(private readonly options: ClaudeMcpToolsOptions) {}

  async execute(name: string, inputs: JsonObject, _context: ToolExecutionContext, signal?: AbortSignal): Promise<unknown> {
    if (signal?.aborted) throw signal.reason ?? new Error('MCP tool call cancelled')
    if (name === 'MCPTool') {
      const serverName = requiredString(inputs, 'server_name'), toolName = requiredString(inputs, 'tool_name')
      const result = await abortable(this.requireClient(serverName).callTool(toolName, parseArguments(inputs.arguments), signal === undefined ? {} : { signal }), signal)
      return { server_name: serverName, tool_name: toolName, content: result.content.map(contentWire), is_error: result.isError ?? false, structured_content: boundedStructuredContent(result.structuredContent) }
    }
    if (name === 'ListMcpResourcesTool') {
      const requested = optionalString(inputs, 'server_name')?.trim()
      const entries = requested ? [[requested, this.requireClient(requested)] as const] : this.options.clients.entries()
      const resources: Record<string, unknown>[] = []
      let omitted = 0
      for (const [serverName, client] of entries) {
        for (const r of await abortable(client.listResources(), signal)) {
          if (resources.length >= MAX_MCP_RESOURCE_ENTRIES) { omitted += 1; continue }
          resources.push({ server_name: serverName, uri: r.uri, name: r.name, description: r.description === undefined ? null : boundedMcpText(r.description), mime_type: r.mimeType ?? null })
        }
      }
      if (omitted > 0) resources.push({ truncated: true, omitted_count: omitted, note: `resource listing truncated after ${MAX_MCP_RESOURCE_ENTRIES} entries; narrow with server_name` })
      return resources
    }
    if (name === 'ReadMcpResourceTool') {
      const serverName = requiredString(inputs, 'server_name'), uri = requiredString(inputs, 'uri')
      const result = await abortable(this.requireClient(serverName).readResource(uri), signal)
      return { server_name: serverName, uri, contents: result.contents.map(c => ({ uri: c.uri, mime_type: c.mimeType ?? null, text: c.text === undefined || c.text === null ? null : boundedMcpText(c.text) })) }
    }
    throw new ValidationError('tool', 'is not handled by ClaudeMcpTools', name)
  }

  private requireClient(serverName: string): MCPClient {
    const client = this.options.clients.get(serverName)
    if (client !== undefined) return client
    const known = this.options.clients.entries().map(([n]) => n)
    throw new ValidationError('server_name', known.length ? `is not configured; available servers: ${known.join(', ')}` : 'is not configured and no MCP clients are attached', serverName)
  }
}

function parseArguments(value: JsonValue | undefined): JsonObject {
  if (value === undefined || value === null) return {}
  if (isRecord(value)) return value as JsonObject
  if (typeof value === 'string') {
    try { const parsed = JSON.parse(value) as unknown; if (isRecord(parsed)) return parsed as JsonObject } catch { /* validated below */ }
  }
  throw new ValidationError('arguments', 'must be an object or JSON-encoded object', value)
}

function contentWire(c: MCPContent): Record<string, unknown> {
  if (c.type === 'text') return { type: c.type, text: boundedMcpText(c.text) }
  if (c.type === 'image') return { type: c.type, data: boundedMcpText(c.data), mime_type: c.mimeType }
  return { type: c.type, resource: { uri: c.resource.uri, mime_type: c.resource.mimeType ?? null, text: c.resource.text === undefined ? null : boundedMcpText(c.resource.text) } }
}

const boundedMcpText = (value: string): string =>
  value.length <= MAX_MCP_CONTENT_CHARS ? value : `${value.slice(0, MAX_MCP_CONTENT_CHARS)}… [truncated ${value.length - MAX_MCP_CONTENT_CHARS} chars]`

function boundedStructuredContent(value: unknown): unknown {
  if (value === undefined || value === null) return null
  let serialized: string | undefined
  try { serialized = JSON.stringify(value) } catch { return { truncated: true, note: 'structured content was not JSON-serializable and was omitted' } }
  if (serialized === undefined || serialized.length <= MAX_MCP_CONTENT_CHARS) return value
  return { truncated: true, omitted_chars: serialized.length, note: `structured content exceeded ${MAX_MCP_CONTENT_CHARS} characters and was omitted` }
}

async function abortable<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (signal?.aborted) throw signal.reason ?? new Error('MCP tool call cancelled')
  if (signal === undefined) return promise
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason ?? new Error('MCP tool call cancelled'))
    signal.addEventListener('abort', abort, { once: true })
    void promise.then(
      v => { signal.removeEventListener('abort', abort); resolve(v) },
      e => { signal.removeEventListener('abort', abort); reject(e) },
    )
  })
}
