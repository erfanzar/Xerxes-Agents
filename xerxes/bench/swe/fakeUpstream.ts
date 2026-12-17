// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Scripted OpenAI Chat Completions upstream on 127.0.0.1 for Tier 0 (traps) and the adapter smoke
 * gate. It records every request body and answers from a script, so nothing touches the network.
 */

import { isRecord } from './types.js'

export type ScriptStep = (index: number, body: Record<string, unknown>) => Response

export interface ScriptedUpstream {
  readonly url: string
  readonly bodies: readonly Record<string, unknown>[]
  stop(): Promise<void>
}

export function startScriptedUpstream(step: ScriptStep): ScriptedUpstream {
  const bodies: Record<string, unknown>[] = []
  const server = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    async fetch(request) {
      const path = new URL(request.url).pathname
      if (request.method === 'GET' && path.endsWith('/models')) {
        return Response.json({ object: 'list', data: [{ id: 'gpt-4o', object: 'model', owned_by: 'bench' }] })
      }
      let body: unknown
      try { body = await request.json() } catch { body = {} }
      const record = isRecord(body) ? body : {}
      bodies.push(record)
      return step(bodies.length - 1, record)
    },
  })
  return { url: server.url.toString().replace(/\/$/, ''), bodies, stop: () => server.stop(true) }
}

const USAGE = { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 }

const chunk = (delta: Record<string, unknown>, finishReason: string | null, usage?: Record<string, unknown>): Record<string, unknown> => ({
  id: 'chatcmpl-bench', object: 'chat.completion.chunk', created: 0, model: 'gpt-4o',
  choices: [{ index: 0, delta, finish_reason: finishReason }],
  ...(usage === undefined ? {} : { usage }),
})

export function sseResponse(chunks: readonly Record<string, unknown>[]): Response {
  const text = `${chunks.map(c => `data: ${JSON.stringify(c)}\n\n`).join('')}data: [DONE]\n\n`
  return new Response(text, { headers: { 'content-type': 'text/event-stream' } })
}

export const sseText = (content: string): Response =>
  sseResponse([chunk({ role: 'assistant', content }, null), chunk({}, 'stop', USAGE)])

export const sseToolCall = (id: string, name: string, args: unknown): Response => sseResponse([
  chunk({ role: 'assistant', tool_calls: [{ index: 0, id, type: 'function', function: { name, arguments: '' } }] }, null),
  chunk({ tool_calls: [{ index: 0, function: { arguments: JSON.stringify(args) } }] }, null),
  chunk({}, 'tool_calls', USAGE),
])

/** A tool call whose raw argument text is sent verbatim (may be invalid JSON). */
export const sseRawToolCall = (id: string, name: string, rawArgs: string, finishReason = 'tool_calls'): Response => sseResponse([
  chunk({ role: 'assistant', tool_calls: [{ index: 0, id, type: 'function', function: { name, arguments: '' } }] }, null),
  chunk({ tool_calls: [{ index: 0, function: { arguments: rawArgs } }] }, null),
  chunk({}, finishReason, USAGE),
])

/** A tool call whose argument JSON is cut off by the output limit (finish_reason = length). */
export const sseCutToolCall = (id: string, name: string, partialArgs: string): Response => sseRawToolCall(id, name, partialArgs, 'length')

export const messageCount = (body: Record<string, unknown> | undefined): number =>
  body !== undefined && Array.isArray(body.messages) ? body.messages.length : 0

/** Text of each request message from index `from` on, skipping `excludeRoles` (system by default). */
export function messageTexts(body: Record<string, unknown> | undefined, from = 0, excludeRoles: readonly string[] = ['system']): string[] {
  if (body === undefined || !Array.isArray(body.messages)) return []
  return body.messages.slice(from).filter(isRecord).filter(m => !excludeRoles.includes(String(m.role))).map(m => {
    if (typeof m.content === 'string') return m.content
    if (Array.isArray(m.content)) return m.content.filter(isRecord).map(p => typeof p.text === 'string' ? p.text : '').join('\n')
    return ''
  })
}

/** Text of the last `role: tool` message in a Chat Completions request body (undefined when absent). */
export function lastToolResultText(body: Record<string, unknown> | undefined): string | undefined {
  if (body === undefined || !Array.isArray(body.messages)) return undefined
  const tools = body.messages.filter(isRecord).filter(m => m.role === 'tool')
  const last = tools.at(-1)
  if (last === undefined) return undefined
  if (typeof last.content === 'string') return last.content
  if (Array.isArray(last.content)) {
    return last.content.filter(isRecord).map(p => typeof p.text === 'string' ? p.text : '').join('\n')
  }
  return ''
}
