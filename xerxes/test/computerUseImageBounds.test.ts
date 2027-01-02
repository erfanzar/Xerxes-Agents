// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { isScreenshotToolResult, omittedScreenshotMarker, supersedeScreenshotToolResults } from '../src/context/screenshotSuperseder.js'
import { ClientError, ConfigurationError } from '../src/core/errors.js'
import type { ToolExecutor } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { normalizeCaptureResult, type CaptureResult } from '../src/tools/computerUse/backend.js'
import { resolveComputerUseMaxEdge } from '../src/tools/computerUse/host.js'
import { formatCaptureResult } from '../src/tools/computerUse/tool.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'

const PNG_HEADER_B64 = 'iVBORw0KGgo='
const JPEG_HEADER_B64 = '/9j/4AAQSkZJRg=='

const screenshotPayload = (w: number, h: number, b64: string) => JSON.stringify({
  _multimodal: true, text_summary: `Screen capture: ${w}x${h}`,
  content: [{ type: 'text', text: `Screen capture: ${w}x${h}` }, { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${b64}` } }],
})

test('the capture size limit reads env before settings and fails typed on invalid values', () => {
  expect(resolveComputerUseMaxEdge({}, {})).toBe(1568)
  expect(resolveComputerUseMaxEdge({ computer_use_max_edge: 1024 }, {})).toBe(1024)
  expect(resolveComputerUseMaxEdge({ computer_use_max_edge: 1024 }, { XERXES_COMPUTER_USE_MAX_EDGE: '800' })).toBe(800)
  for (const bad of ['abc', '100', '9000']) expect(() => resolveComputerUseMaxEdge({}, { XERXES_COMPUTER_USE_MAX_EDGE: bad })).toThrow(ConfigurationError)
})

test('normalizeCaptureResult rejects oversized base64 with a typed error, never truncation', () => {
  const oversized: CaptureResult = { elements: [], height: 10, mode: 'vision', pngB64: 'A'.repeat(33 * 1024 * 1024), width: 10 }
  expect(() => normalizeCaptureResult(oversized)).toThrow(ClientError)
  expect(() => normalizeCaptureResult(oversized)).toThrow('invalid or oversized PNG base64 data')
})

test('normalizeCaptureResult sniffs real image bytes and rejects impostors', () => {
  const base = { elements: [], height: 10, mode: 'vision' as const, width: 10 }
  expect(normalizeCaptureResult({ ...base, pngB64: PNG_HEADER_B64 }).mediaType).toBe('image/png')
  expect(normalizeCaptureResult({ ...base, pngB64: JPEG_HEADER_B64 }).mediaType).toBe('image/jpeg')
  expect(normalizeCaptureResult({ ...base, mediaType: 'image/jpeg', pngB64: JPEG_HEADER_B64 }).mediaType).toBe('image/jpeg')
  expect(() => normalizeCaptureResult({ ...base, pngB64: Buffer.from('plain text, not an image').toString('base64') })).toThrow(ClientError)
  expect(() => normalizeCaptureResult({ ...base, mediaType: 'image/png', pngB64: JPEG_HEADER_B64 })).toThrow(ClientError)
  expect(() => normalizeCaptureResult({ ...base, mediaType: 'image/tiff', pngB64: PNG_HEADER_B64 })).toThrow(ClientError)
})

test('formatCaptureResult emits the declared media type and surfaces capture warnings', () => {
  const res = formatCaptureResult({ elements: [], height: 1018, mediaType: 'image/jpeg', mode: 'vision', pngB64: JPEG_HEADER_B64, pngBytesLength: 12, warning: 'screenshot could not be downscaled; full-size kept inline', width: 1568 })
  expect(JSON.stringify(res)).toContain('data:image/jpeg;base64,')
  if (!('_multimodal' in res)) throw new Error('expected a multimodal capture result')
  expect(res.text_summary).toContain('Warning: screenshot could not be downscaled')
})

test('supersedeScreenshotToolResults keeps only the latest capture when the budget is one image', () => {
  const first = screenshotPayload(1568, 1018, 'A'.repeat(400)); const second = screenshotPayload(800, 520, 'B'.repeat(200))
  const messages: ChatMessage[] = [
    { role: 'user', content: 'look at my screen' },
    { role: 'tool', content: first, name: 'computer_use', tool_call_id: 'call-1' },
    { role: 'tool', content: 'plain text result', name: 'ReadFile', tool_call_id: 'call-2' },
    { role: 'tool', content: second, name: 'computer_use', tool_call_id: 'call-3' },
  ]
  expect(isScreenshotToolResult(first)).toBe(true); expect(isScreenshotToolResult('plain text result')).toBe(false)
  expect(supersedeScreenshotToolResults(messages)).toBe(0)
  expect(supersedeScreenshotToolResults(messages, 1)).toBe(1)
  const [, sup, untouched, latest] = messages
  expect(sup?.role).toBe('tool'); if (sup?.role !== 'tool') throw new Error('unreachable')
  expect(sup.content).toBe('[screenshot omitted: 300 bytes, 1568x1018]')
  expect(sup.tool_call_id).toBe('call-1'); expect(sup.name).toBe('computer_use')
  expect(untouched?.content).toBe('plain text result'); expect(latest?.content).toBe(second)
  expect(supersedeScreenshotToolResults(messages, 1)).toBe(0); expect(latest?.content).toBe(second)
})

test('omittedScreenshotMarker degrades gracefully on unparseable payloads', () => {
  expect(omittedScreenshotMarker('{"_multimodal":true,')).toBe('[screenshot omitted: unknown bytes, unknown dimensions]')
  expect(omittedScreenshotMarker('[screenshot omitted: 1 bytes, 1x1]')).toBe('[screenshot omitted: 1 bytes, 1x1]')
})

test('streaming loop keeps only the latest capture when the context window is small', async () => {
  const state = createAgentState()
  const requests: CompletionRequest[] = []
  const llm: LlmClient = {
    async *stream(req): AsyncGenerator<LlmDelta> {
      requests.push(req)
      if (requests.length <= 2) { yield { toolCalls: [toolCall('computer_use', { action: 'capture' })], usage: { inputTokens: 5, outputTokens: 5 } }; return }
      yield { content: 'done', usage: { inputTokens: 5, outputTokens: 5 } }
    },
  }
  const toolExecutor: ToolExecutor = { async execute() { return screenshotPayload(1568, 1018, 'C'.repeat(800)) } }
  const COMPUTER_USE: ToolDefinition = { type: 'function', function: { name: 'computer_use', description: 'Desktop control.', parameters: { type: 'object', properties: { action: { type: 'string' } } } } }
  let confirmations = 0
  for await (const _ of runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, tools: [COMPUTER_USE], userMessage: 'watch the screen twice' }, {
    llm, toolExecutor, contextWindow: 16_000, permissionBroker: { request: async () => { confirmations++; return 'approve' } },
  })) { /* drain */ }
  expect(confirmations).toBe(2)

  const toolMsgs = state.messages.filter(m => m.role === 'tool')
  expect(toolMsgs).toHaveLength(2)
  const [sup, latest] = toolMsgs
  expect(sup?.content).toBe('[screenshot omitted: 600 bytes, 1568x1018]')
  expect(typeof latest?.content === 'string' && latest.content.startsWith('{"_multimodal":true')).toBe(true)
  expect(state.messages.filter(m => typeof m.content === 'string' && (m.content as string).startsWith('{"_multimodal":true'))).toHaveLength(1)
})
