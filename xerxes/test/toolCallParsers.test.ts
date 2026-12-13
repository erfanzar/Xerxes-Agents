// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  TOOL_CALL_PARSER_REGISTRY, detectToolCallFormat, getToolCallParser,
  parseLlamaToolCalls, parseMistralToolCalls, parseToolCallBlocks, parseToolCallsForModel,
} from '../src/streaming/toolCallParsers.js'
import type { JsonObject } from '../src/types/toolCalls.js'

test('tool-call parser registry contains every raw-text provider format', () => {
  expect(Object.keys(TOOL_CALL_PARSER_REGISTRY).sort()).toEqual([
    'deepseek_v3', 'deepseek_v3_1', 'glm45', 'glm47', 'kimi_k2', 'llama', 'longcat', 'mistral', 'qwen', 'qwen3_coder', 'xml_tool_call',
  ])
  expect(getToolCallParser('missing')).toBeUndefined()
  expect(getToolCallParser('__proto__')).toBeUndefined()
})

test('model format detection preserves provider precedence', () => {
  for (const [model, fmt] of [
    ['nous/hermes-3-llama-3.1-8b', 'xml_tool_call'], ['meta/llama-3.1-70b', 'llama'], ['Qwen/Qwen3-Coder-32B', 'qwen3_coder'],
    ['Qwen/Qwen-2.5-72B', 'qwen'], ['mistralai/Mixtral-8x22B', 'mistral'], ['deepseek-v3.1-chat', 'deepseek_v3_1'],
    ['deepseek-v3-base', 'deepseek_v3'], ['Zhipu/glm-4.7-air', 'glm47'], ['Zhipu/glm-4.5', 'glm45'],
    ['moonshot/kimi-k2', 'kimi_k2'], ['longcat-32b', 'longcat'], ['random-model', undefined],
  ] as const) expect(detectToolCallFormat(model)).toBe(fmt)
})

test('tag parsers recognize provider variants and aliases', () => {
  const fixtures: ReadonlyArray<readonly [string, string, string, JsonObject]> = [
    ['xml_tool_call', '<tool_call>{"function":"ReadFile","input":{"path":"a.txt"}}</tool_call>', 'ReadFile', { path: 'a.txt' }],
    ['qwen', '<tool_call>{"name":"ListDir","arguments":{"path":"."}}</tool_call>', 'ListDir', { path: '.' }],
    ['qwen3_coder', '|<function_call_start|>{"name":"Run","parameters":{"command":"pwd"}}|<function_call_end|>', 'Run', { command: 'pwd' }],
    ['deepseek_v3_1', '<tool>{"name":"Search","arguments":{"query":"needle"}}</tool>', 'Search', { query: 'needle' }],
    ['glm45', '<tool_call>{"name":"Read","arguments":{}}</tool_call>', 'Read', {}],
    ['glm47', '<function_call>{"name":"Write","arguments":{"path":"note.txt"}}</function_call>', 'Write', { path: 'note.txt' }],
    ['kimi_k2', '<|tool_call|>{"name":"Edit","arguments":{"path":"a.ts"}}<|/tool_call|>', 'Edit', { path: 'a.ts' }],
    ['longcat', '<longcat:tool>{"name":"Echo","arguments":{"text":"hi"}}</longcat:tool>', 'Echo', { text: 'hi' }],
  ]
  for (const [fmt, text, name, args] of fixtures) expect(getToolCallParser(fmt)?.parse(text)).toEqual([{ name, arguments: args, rawId: '' }])
  const open = '<\uff5ctool\u2581call\u2581begin\uff5c>', close = '<\uff5ctool\u2581call\u2581end\uff5c>'
  expect(getToolCallParser('deepseek_v3')?.parse(`${open}{"name":"DeepSeek","arguments":{"value":1}}${close}`))
    .toEqual([{ name: 'DeepSeek', arguments: { value: 1 }, rawId: '' }])
})

test('JSON-aware tag scanning retains close-tag strings and only accepts completed blocks', () => {
  expect(parseToolCallBlocks('<tool_call>{"name":"Emit","arguments":{"text":"literal </tool_call> stays in JSON"}}</tool_call>', '<tool_call>', '</tool_call>'))
    .toEqual([{ name: 'Emit', arguments: { text: 'literal </tool_call> stays in JSON' }, rawId: '' }])
  expect(parseToolCallBlocks('<tool_call>{"name":"Open","arguments":{}}', '<tool_call>', '</tool_call>')).toEqual([])
  expect(parseToolCallBlocks('<tool_call>not-json</tool_call>', '<tool_call>', '</tool_call>')).toEqual([])
  expect(parseToolCallBlocks('<tool_call>{"name":"One","arguments":{}}</tool_call><tool_call>{"name":"Two","arguments":{"n":2}}</tool_call>', '<tool_call>', '</tool_call>'))
    .toEqual([{ name: 'One', arguments: {}, rawId: '' }, { name: 'Two', arguments: { n: 2 }, rawId: '' }])
  expect(parseToolCallBlocks('<tool_call>not-json'.repeat(100), '<tool_call>', '</tool_call>')).toEqual([])
  expect(parseToolCallBlocks('{"name":"NoTag"}', '', '</tool_call>')).toEqual([])
})

test('Llama handles both formats and Mistral preserves provider ids', () => {
  const llama = '<|python_tag|>{"name":"ReadFile","parameters":{"path":"README.md"}}</eom>'
    + '<|python_tag|>{"name":"ListDir","arguments":{"path":"src"}}<|eom_id|>'
    + '<function=Greet>{"name":"Ada","text":"literal </function> value"}</function>'
  expect(parseLlamaToolCalls(llama)).toEqual([
    { name: 'ListDir', arguments: { path: 'src' }, rawId: '' },
    { name: 'Greet', arguments: { name: 'Ada', text: 'literal </function> value' }, rawId: '' },
  ])
  expect(parseMistralToolCalls('[TOOL_CALLS][{"id":"provider-1","name":"ReadFile","arguments":{"path":"a.txt"}},{"name":"Skip","arguments":[]}]'))
    .toEqual([{ name: 'ReadFile', arguments: { path: 'a.txt' }, rawId: 'provider-1' }, { name: 'Skip', arguments: {}, rawId: '' }])
  expect(parseMistralToolCalls('nothing here')).toEqual([])
  expect(parseMistralToolCalls('[TOOL_CALLS][{"name":"unfinished"')).toEqual([])
})

test('model helper leaves unknown models inert and returns completed matching blocks', () => {
  expect(parseToolCallsForModel('unknown-model', '<tool_call>{"name":"Run","arguments":{}}</tool_call>')).toEqual([])
  expect(parseToolCallsForModel('Qwen/Qwen-2.5-72B', '<tool_call>{"name":"Run","arguments":{"command":"pwd"}}</tool_call>'))
    .toEqual([{ name: 'Run', arguments: { command: 'pwd' }, rawId: '' }])
})
