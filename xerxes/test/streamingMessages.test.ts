// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  messagesFromAnthropic, messagesFromOpenAi, messagesToAnthropic,
  messagesToAnthropicPayload, messagesToOpenAi, normalizeOpenAiToolArguments,
} from '../src/streaming/messages.js'

const READ_CALL = { id: 'call-1', type: 'function' as const, function: { name: 'ReadFile', arguments: { path: 'README.md' } } }
const PNG_DATA = 'data:image/png;base64,aGVsbG8='

test('OpenAI conversion preserves multimodal content, reasoning, and canonical tool links', () => {
  expect(messagesToOpenAi([
    { role: 'user', content: [{ type: 'text', text: 'Inspect this image.' }, { type: 'image_url', image_url: { url: PNG_DATA, detail: 'high' } }] },
    { role: 'assistant', content: '', thinking: 'I need the file first.', tool_calls: [READ_CALL] },
    { role: 'tool', tool_call_id: 'call-1', name: 'ReadFile', content: 'contents' },
  ], 'Follow the project instructions.')).toEqual([
    { role: 'system', content: 'Follow the project instructions.' },
    { role: 'user', content: [{ type: 'text', text: 'Inspect this image.' }, { type: 'image_url', image_url: { url: PNG_DATA, detail: 'high' } }] },
    { role: 'assistant', content: null, reasoning_content: 'I need the file first.', tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: '{"path":"README.md"}' } }] },
    { role: 'tool', tool_call_id: 'call-1', name: 'ReadFile', content: 'contents' },
  ])
})

test('OpenAI decoding normalizes tool arguments and keeps multimodal user content', () => {
  expect(messagesFromOpenAi([
    { role: 'system', content: 'system context' },
    { role: 'user', content: [{ type: 'text', text: 'look' }, { type: 'image_url', image_url: { url: 'https://example.test/image.png' } }] },
    { role: 'assistant', content: null, reasoning_content: 'Reason before calling.', tool_calls: [
      { id: 'call-json', type: 'function', function: { name: 'ReadFile', arguments: '{"path":"README.md"}' } },
      { id: 'call-empty', type: 'function', function: { name: 'NoArgs', arguments: null } },
    ] },
    { role: 'tool', tool_call_id: 'call-json', content: [{ type: 'text', text: 'done' }, { type: 'image_url', image_url: { url: 'https://example.test/out.png' } }] },
  ])).toEqual([
    { role: 'user', content: 'system context' },
    { role: 'user', content: [{ type: 'text', text: 'look' }, { type: 'image_url', image_url: { url: 'https://example.test/image.png' } }] },
    { role: 'assistant', content: '', thinking: 'Reason before calling.', tool_calls: [
      { id: 'call-json', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } },
      { id: 'call-empty', type: 'function', function: { name: 'NoArgs', arguments: {} } },
    ] },
    { role: 'tool', tool_call_id: 'call-json', content: 'done[Image: https://example.test/out.png]' },
  ])
  expect(messagesFromOpenAi([{ role: 'system', content: 'system context' }], { preserveSystemRole: true })).toEqual([{ role: 'system', content: 'system context' }])
  expect(normalizeOpenAiToolArguments(null)).toEqual({})
  expect(normalizeOpenAiToolArguments({ path: 'README.md' })).toEqual({ path: 'README.md' })
  expect(() => normalizeOpenAiToolArguments('[]')).toThrow('must decode to a JSON object')
  expect(() => normalizeOpenAiToolArguments('{')).toThrow('must be valid JSON')
})

test('Anthropic conversion groups tool results, replays signed thinking, and converts data images', () => {
  const messages = [
    { role: 'system' as const, content: 'System one.' },
    { role: 'user' as const, content: [{ type: 'text' as const, text: 'Inspect both.' }, { type: 'image_url' as const, image_url: { url: PNG_DATA } }, { type: 'image_url' as const, image_url: { url: 'https://example.test/remote.png' } }] },
    { role: 'assistant' as const, content: 'Calling tools.', thinking: 'Use the two tools.', thinking_signature: 'signature-1', tool_calls: [READ_CALL] },
    { role: 'tool' as const, tool_call_id: 'call-1', content: 'ok' },
    { role: 'tool' as const, tool_call_id: 'call-2', content: 'failed', is_error: true },
  ]
  const expected = [
    { role: 'user' as const, content: [{ type: 'text' as const, text: 'Inspect both.' }, { type: 'image' as const, source: { type: 'base64' as const, media_type: 'image/png', data: 'aGVsbG8=' } }, { type: 'text' as const, text: '[Image: https://example.test/remote.png]' }] },
    { role: 'assistant' as const, content: [{ type: 'thinking' as const, thinking: 'Use the two tools.', signature: 'signature-1' }, { type: 'text' as const, text: 'Calling tools.' }, { type: 'tool_use' as const, id: 'call-1', name: 'ReadFile', input: { path: 'README.md' } }] },
    { role: 'user' as const, content: [{ type: 'tool_result' as const, tool_use_id: 'call-1', content: 'ok' }, { type: 'tool_result' as const, tool_use_id: 'call-2', content: 'failed', is_error: true }] },
  ]
  expect(messagesToAnthropic(messages)).toEqual(expected)
  expect(messagesToAnthropicPayload(messages)).toEqual({ system: 'System one.', messages: expected })
  expect(messagesToAnthropic([{ role: 'assistant', content: 'No signature.', thinking: 'not replayable' }])).toEqual([{ role: 'assistant', content: [{ type: 'text', text: 'No signature.' }] }])
})

test('Anthropic decoding restores thinking, tool results, and multimodal data URLs', () => {
  expect(messagesFromAnthropic([
    { role: 'assistant', content: [{ type: 'thinking', thinking: 'Inspect first.', signature: 'signature-1' }, { type: 'text', text: 'Calling it.' }, { type: 'tool_use', id: 'call-1', name: 'ReadFile', input: { path: 'README.md' } }] },
    { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call-1', name: 'ReadFile', content: [{ type: 'text', text: 'permission denied' }, { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'aGVsbG8=' } }], is_error: true }] },
    { role: 'user', content: [{ type: 'text', text: 'Here is the screenshot.' }, { type: 'image', source: { type: 'base64', media_type: 'image/jpeg', data: 'aW1hZ2U=' } }] },
  ])).toEqual([
    { role: 'assistant', content: 'Calling it.', thinking: 'Inspect first.', thinking_signature: 'signature-1', tool_calls: [READ_CALL] },
    { role: 'tool', tool_call_id: 'call-1', name: 'ReadFile', content: `permission denied\n[Image: ${PNG_DATA}]`, is_error: true },
    { role: 'user', content: [{ type: 'text', text: 'Here is the screenshot.' }, { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,aW1hZ2U=' } }] },
  ])
})

test('Anthropic decoding concatenates multiple thinking blocks and keeps the last signature', () => {
  expect(messagesFromAnthropic([{
    role: 'assistant',
    content: [
      { type: 'thinking', thinking: 'First step.', signature: 'signature-1' },
      { type: 'text', text: 'Working.' },
      { type: 'thinking', thinking: 'Second step.', signature: 'signature-2' },
      { type: 'tool_use', id: 'call-1', name: 'ReadFile', input: { path: 'README.md' } },
    ],
  }])).toEqual([{ role: 'assistant', content: 'Working.', thinking: 'First step.\nSecond step.', thinking_signature: 'signature-2', tool_calls: [READ_CALL] }])
})

test('Anthropic conversion coalesces adjacent user messages left by an interrupted turn', () => {
  expect(messagesToAnthropic([{ role: 'user', content: 'first attempt' }, { role: 'user', content: 'second attempt' }, { role: 'assistant', content: 'answering both' }])).toEqual([
    { role: 'user', content: [{ type: 'text', text: 'first attempt' }, { type: 'text', text: 'second attempt' }] },
    { role: 'assistant', content: [{ type: 'text', text: 'answering both' }] },
  ])
  expect(messagesToAnthropic([{ role: 'user', content: 'only one' }])).toEqual([{ role: 'user', content: 'only one' }])
  expect(messagesToAnthropic([{ role: 'user', content: '' }, { role: 'user', content: [{ type: 'image_url', image_url: { url: PNG_DATA } }] }]))
    .toEqual([{ role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'aGVsbG8=' } }] }])
})
