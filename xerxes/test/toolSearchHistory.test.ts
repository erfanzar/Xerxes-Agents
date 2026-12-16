// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { revealedToolNames } from '../src/executors/toolRegistry.js'
import { splitDeferredTools } from '../src/llms/deferredTools.js'
import { projectToolSearchHistory } from '../src/streaming/toolSearchHistory.js'
import type { ChatMessage, ToolMessage } from '../src/types/messages.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const tool: ToolDefinition = {
  type: 'function', function: { name: 'Lookup', description: 'Look up an entry', parameters: { type: 'object', properties: { key: { type: 'string' } } } },
}
const receipt = { loaded: true, loaded_tool: 'Lookup', name: 'Lookup' }
const hit = { description: tool.function.description, ...receipt, parameters: tool.function.parameters }
const result: ToolMessage = {
  role: 'tool', name: 'ToolSearchTool', tool_call_id: 'search', content: JSON.stringify([hit]), added_tool_names: ['Lookup'],
}

test('removes only duplicate schema text; native and fallback paths retain the complete definition and replay markers', () => {
  const messages: ChatMessage[] = [{ role: 'user', content: 'search' }, result]
  const projected = projectToolSearchHistory(messages, [tool])
  expect(projected[0]).toBe(messages[0])
  expect(projected[1]).toEqual({ ...result, content: JSON.stringify([receipt]) })
  expect(messages[1]?.content).toBe(JSON.stringify([hit]))
  expect(splitDeferredTools([tool], projected, true).deferred.get('Lookup')).toBe(tool)
  expect(splitDeferredTools([tool], projected, false).immediate[0]).toBe(tool)
  expect([...revealedToolNames(projected)]).toEqual(['Lookup'])
  const { added_tool_names: _names, ...legacy } = result
  const replay = projectToolSearchHistory([legacy], [tool])
  expect(replay[0]?.content).toBe(projected[1]?.content)
  expect([...revealedToolNames(replay)]).toEqual(['Lookup'])
  expect(projectToolSearchHistory(projected, [tool])).toBe(projected)
  const later = projectToolSearchHistory([...messages, { ...result, tool_call_id: 'again' }], [tool])
  expect(later.slice(0, 2)).toEqual([...projected])
  expect(later[2]?.content).toBe(projected[1]?.content)
})

test('mixed search preserves unavailable, stale, unloaded, failed and malformed entries', () => {
  const keep = [
    { ...hit, loaded_tool: 'Other', name: 'Other' }, { ...hit, loaded_tool: 'Other' },
    { ...hit, description: 'old' }, { ...hit, parameters: {} }, { ...hit, error: 'failed' },
    { loaded: false, name: 'Third', description: 'load separately' }, null,
  ]
  const mixed = { ...result, content: JSON.stringify([hit, ...keep]) }
  expect(projectToolSearchHistory([mixed], [tool])[0]?.content).toBe(JSON.stringify([receipt, ...keep]))
})

test('no-op for other tools, errors, spills, misses, broken JSON or an absent tool surface', () => {
  const messages = [
    { ...result, name: 'ReadFile' }, { ...result, is_error: true },
    ...['[]', '[spilled]', result.content.slice(0, -1), JSON.stringify(hit)].map(content => ({ ...result, content })),
  ]
  expect(projectToolSearchHistory(messages, [tool])).toBe(messages)
  const history = [result]
  expect(projectToolSearchHistory(history, undefined)).toBe(history)
  expect(projectToolSearchHistory(history, [])).toBe(history)
})

test('revalidates mutable live schemas and result text, including after reuse', () => {
  const live = structuredClone(tool)
  const tools = [live]
  const message = { ...result }
  const history = [message]
  expect(projectToolSearchHistory(history, tools)).not.toBe(history)
  Object.assign(live.function.parameters, { required: ['key'] })
  expect(projectToolSearchHistory(history, tools)).toBe(history)
  tools[0] = tool
  expect(projectToolSearchHistory(history, tools)).not.toBe(history)
  message.content = '[]'
  expect(projectToolSearchHistory(history, tools)).toBe(history)
})
