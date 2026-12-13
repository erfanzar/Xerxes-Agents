// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import type { ToolDefinition } from '../types/toolCalls.js'

const MCP_TOOL_NAME = /^[A-Za-z0-9_-]{1,64}$/
export const CLAUDE_CODE_TOOL_SERVER = 'xerxes'
export const CLAUDE_CODE_TOOL_PREFIX = `mcp__${CLAUDE_CODE_TOOL_SERVER}__`

interface McpTool { readonly name: string; readonly description: string; readonly inputSchema: Readonly<Record<string, unknown>> }
export interface ClaudeCodeToolDeclaration { readonly url: string; toolName(reported: string): string | undefined; release(): void }

let server: ReturnType<typeof Bun.serve> | undefined
const routes = new Map<string, readonly McpTool[]>()

export function declareClaudeCodeTools(tools: readonly ToolDefinition[]): ClaudeCodeToolDeclaration {
  const names = new Map<string, string>(), declared: McpTool[] = []
  for (const tool of tools) {
    const raw = tool.function.name, base = MCP_TOOL_NAME.test(raw) ? raw : raw.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 64) || 'tool'
    let name = base
    for (let i = 2; names.has(name); i += 1) name = `${base.slice(0, 60)}_${i}`
    names.set(name, raw)
    declared.push({ name, description: tool.function.description ?? '', inputSchema: isRecord(tool.function.parameters) ? tool.function.parameters : { type: 'object', properties: {} } })
  }
  const token = crypto.randomUUID()
  routes.set(token, declared)
  server ??= Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: answer })
  const url = `http://127.0.0.1:${server.port}/mcp/${token}`
  let released = false
  return {
    url,
    toolName: reported => names.get(reported.startsWith(CLAUDE_CODE_TOOL_PREFIX) ? reported.slice(CLAUDE_CODE_TOOL_PREFIX.length) : reported),
    release: () => {
      if (released) return
      released = true; routes.delete(token)
      if (!routes.size && server) { void server.stop(true); server = undefined }
    },
  }
}

const rpcResult = (id: unknown, result: unknown) => ({ jsonrpc: '2.0', id, result })
const rpcError = (id: unknown, code: number, message: string) => ({ jsonrpc: '2.0', id, error: { code, message } })

async function answer(request: Request): Promise<Response> {
  const token = /^\/mcp\/([0-9a-f-]{36})$/.exec(new URL(request.url).pathname)?.[1]
  const tools = token ? routes.get(token) : undefined
  if (!tools) return new Response(null, { status: 404 })
  if (request.method === 'DELETE') return new Response(null, { status: 200 })
  if (request.method !== 'POST') return new Response(null, { status: 405 })
  let body: unknown
  try { body = await request.json() } catch { return Response.json(rpcError(null, -32700, 'Parse error'), { status: 400 }) }
  const replies = (Array.isArray(body) ? body : [body]).map(m => reply(m, tools)).filter(item => item !== undefined)
  return replies.length ? Response.json(Array.isArray(body) ? replies : replies[0]) : new Response(null, { status: 202 })
}

function reply(message: unknown, tools: readonly McpTool[]): unknown {
  if (!isRecord(message)) return rpcError(null, -32600, 'Invalid request')
  const id = message.id
  if (id === undefined) return undefined
  switch (message.method) {
    case 'initialize': {
      const p = isRecord(message.params) ? message.params : {}
      return rpcResult(id, { protocolVersion: typeof p.protocolVersion === 'string' ? p.protocolVersion : '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: CLAUDE_CODE_TOOL_SERVER, version: '1' } })
    }
    case 'tools/list': return rpcResult(id, { tools })
    case 'tools/call': return rpcResult(id, { isError: true, content: [{ type: 'text', text: 'Xerxes runs this tool itself; its result arrives in the next message.' }] })
    case 'ping': return rpcResult(id, {})
    default: return typeof message.method === 'string' && message.method.startsWith('server/') ? rpcResult(id, {}) : rpcError(id, -32601, 'Method not found')
  }
}
