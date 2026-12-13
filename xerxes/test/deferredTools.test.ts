// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'

import { AnthropicMessagesClient } from '../src/llms/anthropic.js'
import { OpenAiCompatibleClient, ResponsesApiClient, collectLlmCompletion, type CompletionRequest } from '../src/llms/client.js'
import { anthropicSupportsToolReferences, completionsDeferredToolsMode, responsesDeferredToolsMode, splitDeferredTools } from '../src/llms/deferredTools.js'
import { clearReportedCapabilities, reportModelCapability } from '../src/llms/modelsDev.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'
import { sseResponse } from './support/mockProvider.js'

const tc = (name: string, args: JsonObject, id: string): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })
const SEARCH: ToolDefinition = { type: 'function', function: { name: 'ToolSearchTool', description: 'Search tools.', parameters: { type: 'object', properties: {} } } }
const DEFERRED: ToolDefinition = { type: 'function', function: { name: 'deploy_service', description: 'Deploy a service.', parameters: { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] } } }
const DEPLOY_MSG: ChatMessage = { role: 'assistant', content: '', tool_calls: [tc('deploy_service', { name: 'api' }, 'call_deploy')] }
const HISTORY_WITH_LOAD: ChatMessage[] = [
  { role: 'user', content: 'deploy it' },
  { role: 'assistant', content: '', tool_calls: [tc('ToolSearchTool', { query: 'deploy' }, 'call_search')] },
  { role: 'tool', tool_call_id: 'call_search', content: '{"loaded_tool":"deploy_service"}', added_tool_names: ['deploy_service'] },
]

beforeEach(() => {
  reportModelCapability('openai', 'gpt-5.5', { additionalTools: true })
  reportModelCapability('openai-codex', 'gpt-5.5', { toolSearch: true })
  reportModelCapability('kimi', 'kimi-k3', { dynamicTools: true })
  reportModelCapability('anthropic', 'claude-sonnet-4-6', { toolReferences: true })
})
afterEach(() => clearReportedCapabilities())

test('splitDeferredTools keeps used tools immediate and added-but-unused ones deferred', () => {
  const split = splitDeferredTools([SEARCH, DEFERRED], HISTORY_WITH_LOAD, true)
  expect(split.immediate.map(t => t.function.name)).toEqual(['ToolSearchTool'])
  expect([...split.deferred.keys()]).toEqual(['deploy_service'])
  expect([...splitDeferredTools([SEARCH, DEFERRED], [...HISTORY_WITH_LOAD, DEPLOY_MSG], true).deferred.keys()]).toEqual(['deploy_service'])
  expect(splitDeferredTools([SEARCH, DEFERRED], [DEPLOY_MSG, ...HISTORY_WITH_LOAD], true).deferred.size).toBe(0)
  const disabled = splitDeferredTools([SEARCH, DEFERRED], HISTORY_WITH_LOAD, false)
  expect(disabled.immediate.length).toBe(2); expect(disabled.deferred.size).toBe(0)
})

test('deferred mode resolution follows what the provider reported', () => {
  expect(responsesDeferredToolsMode('openai', 'openai/gpt-5.5')).toBe('additional-tools')
  expect(responsesDeferredToolsMode('openai-codex', 'codex/gpt-5.5')).toBe('tool-search')
  expect(responsesDeferredToolsMode('openai', 'openai/gpt-4o')).toBeUndefined()
  expect(completionsDeferredToolsMode('kimi', 'kimi/kimi-k3')).toBe('kimi')
  expect(completionsDeferredToolsMode('openai', 'openai/gpt-4o')).toBeUndefined()
  expect(anthropicSupportsToolReferences('anthropic/claude-sonnet-4-6', 'anthropic')).toBe(true)
  expect(anthropicSupportsToolReferences('anthropic/claude-haiku-4-5-20251001', 'anthropic')).toBe(false)
  expect(anthropicSupportsToolReferences('claude-sonnet-4-6', 'openrouter')).toBe(false)
})

const captureAnthropic = async (tools: ToolDefinition[]) => {
  let payload: Record<string, unknown> | undefined
  const client = new AnthropicMessagesClient({
    apiKey: 'k', baseUrl: 'https://example.invalid',
    fetchImplementation: async (_i, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return Response.json({ content: [{ type: 'text', text: 'done' }], stop_reason: 'end_turn', usage: { input_tokens: 5, output_tokens: 2 } })
    },
  })
  await client.complete({ model: 'anthropic/claude-sonnet-4-6', messages: HISTORY_WITH_LOAD, tools })
  return payload
}

test('anthropic tool-reference mode defers loaded tools and displaces result content to siblings', async () => {
  const payload = await captureAnthropic([SEARCH, DEFERRED])
  const tools = payload?.tools as Record<string, unknown>[]
  expect(tools.map(t => t.name)).toEqual(['ToolSearchTool', 'deploy_service'])
  expect(tools[0]?.defer_loading).toBeUndefined(); expect(tools[1]?.defer_loading).toBe(true)
  const resultMsg = (payload?.messages as Record<string, unknown>[]).at(-1)
  expect(resultMsg?.role).toBe('user')
  const blocks = resultMsg?.content as Record<string, unknown>[]
  expect(blocks[0]).toMatchObject({ type: 'tool_result', tool_use_id: 'call_search', content: [{ type: 'tool_reference', tool_name: 'deploy_service' }] })
  expect(blocks[1]).toMatchObject({ type: 'text', text: '{"loaded_tool":"deploy_service"}' })
})

test('anthropic tool-reference mode promotes everything when nothing is immediate', async () => {
  const payload = await captureAnthropic([DEFERRED])
  expect((payload?.tools as Record<string, unknown>[])[0]?.defer_loading).toBeUndefined()
})

test('responses additional-tools mode emits developer load items at the revealing result', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_i, init) => { payload = JSON.parse(String(init?.body)) as Record<string, unknown>; return Response.json({ status: 'completed', output: [] }) },
  })
  await client.complete({ model: 'openai/gpt-5.5', messages: HISTORY_WITH_LOAD, tools: [SEARCH, DEFERRED] })
  expect(payload?.tools).toEqual([{ type: 'function', name: 'ToolSearchTool', description: 'Search tools.', parameters: { type: 'object', properties: {} }, strict: false }])
  expect(payload?.input).toEqual([
    { role: 'user', content: 'deploy it' },
    { type: 'function_call', call_id: 'call_search', name: 'ToolSearchTool', arguments: '{"query":"deploy"}' },
    { type: 'function_call_output', call_id: 'call_search', output: '{"loaded_tool":"deploy_service"}' },
    { type: 'additional_tools', role: 'developer', tools: [{ type: 'function', name: 'deploy_service', description: 'Deploy a service.', parameters: DEFERRED.function.parameters, strict: false }] },
  ])
})

test('responses tool-search mode replays a synthetic client-executed search pair', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai-codex', apiKey: 'k', baseUrl: 'https://example.invalid/codex',
    fetchImplementation: async (_i, init) => {
      const raw = init?.body
      payload = JSON.parse(raw instanceof Uint8Array ? new TextDecoder().decode(Bun.zstdDecompressSync(raw)) : String(raw)) as Record<string, unknown>
      return sseResponse(['data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":2,"output_tokens":1}}}\n\n', 'data: [DONE]\n\n'])
    },
  })
  for await (const _ of client.stream({ model: 'codex/gpt-5.5', messages: HISTORY_WITH_LOAD, tools: [SEARCH, DEFERRED] })) { /* drain */ }
  const input = payload?.input as Record<string, unknown>[]
  const searchCall = input.find(x => x.type === 'tool_search_call')
  const searchOut = input.find(x => x.type === 'tool_search_output')
  expect(searchCall).toMatchObject({ execution: 'client', status: 'completed', arguments: { query: 'deploy_service', limit: 1 } })
  expect(String(searchCall?.call_id)).toMatch(/^xerxes_tool_load_[0-9a-f]{12}$/)
  expect(searchOut).toMatchObject({ call_id: searchCall?.call_id, execution: 'client', status: 'completed' })
  expect((searchOut?.tools as Record<string, unknown>[])[0]).toMatchObject({ name: 'deploy_service', defer_loading: true })
})

test('Kimi load/use/reload requests preserve the cached prefix and alias deferred schemas and history together', async () => {
  const name = 'mcp.deploy/service'; const laterName = 'mcp.status/service'
  const loadedTool: ToolDefinition = { ...DEFERRED, function: { ...DEFERRED.function, name } }
  const laterTool: ToolDefinition = { ...DEFERRED, function: { ...DEFERRED.function, name: laterName } }
  const history: ChatMessage[] = [{ role: 'system', content: 'Stable session instructions.' }, { role: 'user', content: 'Deploy the API, then check it.' }]
  const loadHistory: ChatMessage[] = [...history, { role: 'assistant', content: '', tool_calls: [tc('ToolSearchTool', { query: 'deploy' }, 'search')] }, { role: 'tool', tool_call_id: 'search', name: 'ToolSearchTool', content: JSON.stringify({ loaded_tool: name }), added_tool_names: [name] }]
  const useHistory: ChatMessage[] = [...loadHistory, { role: 'assistant', content: '', tool_calls: [tc(name, { name: 'api' }, 'deploy')] }, { role: 'tool', tool_call_id: 'deploy', name, content: 'deployed' }]
  const reloadHistory: ChatMessage[] = [...useHistory, { role: 'assistant', content: '', tool_calls: [tc('ToolSearchTool', { query: 'deploy status' }, 'search-again')] }, { role: 'tool', tool_call_id: 'search-again', name: 'ToolSearchTool', content: JSON.stringify({ loaded_tools: [name, laterName] }), added_tool_names: [name, laterName] }]

  for (const providerName of ['kimi', 'kimi-code'] as const) {
    reportModelCapability(providerName, 'kimi-k3', { dynamicTools: true })
    for (const stream of [false, true]) {
      const payloads: { tools: unknown[]; messages: { role: string; content?: string; name?: string; tools?: { function: { name: string } }[]; tool_calls?: { function: { name: string } }[] }[] }[] = []
      const client = new OpenAiCompatibleClient({
        providerName, apiKey: 'test', baseUrl: 'https://example.invalid/v1',
        fetchImplementation: async (_u, init) => {
          payloads.push(JSON.parse(String(init?.body)))
          return stream
            ? sseResponse(['data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n', 'data: [DONE]\n\n'])
            : Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] })
        },
      })
      const requests: CompletionRequest[] = [
        { model: 'kimi-k3', tools: [SEARCH], messages: history },
        { model: 'kimi-k3', tools: [SEARCH, loadedTool], messages: loadHistory },
        { model: 'kimi-k3', tools: [loadedTool, SEARCH], messages: useHistory },
        { model: 'kimi-k3', tools: [laterTool, SEARCH, loadedTool], messages: reloadHistory },
      ]
      const before = JSON.stringify(requests)
      for (const req of requests) if (stream) await collectLlmCompletion(client.stream(req)); else await client.complete(req)
      expect(JSON.stringify(requests)).toBe(before)
      expect(payloads).toHaveLength(4)
      for (const [i, p] of payloads.entries()) {
        expect(JSON.stringify(p.tools)).toBe(JSON.stringify(payloads[0]?.tools))
        if (i > 0) expect(JSON.stringify(p.messages.slice(0, payloads[i - 1]?.messages.length))).toBe(JSON.stringify(payloads[i - 1]?.messages))
      }
      const loaded = payloads[1]?.messages.at(-1); const wireName = loaded?.tools?.[0]?.function.name
      expect(loaded?.role).toBe('system'); expect(loaded?.content).toBeUndefined(); expect(wireName).toMatch(/^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/)
      expect(payloads[2]?.messages.at(-2)?.tool_calls?.[0]?.function.name).toBe(wireName)
      expect(payloads[2]?.messages.at(-1)?.name).toBe(wireName)
      const reloaded = payloads[3]?.messages.filter(m => Array.isArray(m.tools))
      expect(reloaded).toHaveLength(2); expect(reloaded?.[0]).toEqual(loaded)
      const later = reloaded?.[1]?.tools
      expect(later).toHaveLength(1); expect(later?.[0]?.function.name).toMatch(/^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/); expect(later?.[0]?.function.name).not.toBe(wireName)
    }
  }
})

test('kimi deferred mode moves loaded tools into a system message after the result', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new OpenAiCompatibleClient({
    providerName: 'kimi', apiKey: 'k', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_i, init) => { payload = JSON.parse(String(init?.body)) as Record<string, unknown>; return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] }) },
  })
  await client.complete({ model: 'kimi/kimi-k3', messages: HISTORY_WITH_LOAD, tools: [SEARCH, DEFERRED] })
  expect(payload?.tools).toEqual([{ type: 'function', function: { name: 'ToolSearchTool', description: 'Search tools.', parameters: { type: 'object', properties: {} } } }])
  const synthetic = (payload?.messages as Record<string, unknown>[]).at(-1)
  expect(synthetic?.role).toBe('system'); expect(synthetic?.content).toBeUndefined()
  expect((synthetic?.tools as Record<string, unknown>[])[0]).toMatchObject({ type: 'function', function: { name: 'deploy_service' } })
})
