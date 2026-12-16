// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { estimateContextTokens } from '../src/context/windowUsage.js'
import type { DaemonSession } from '../src/daemon/runtime.js'
import { sessionContextMessages, sessionContextTokens } from '../src/daemon/serverHelpers.js'
import { estimateTurnRoutingTokens } from '../src/daemon/turnRouting.js'

const model = 'qwen-local'
const schema = { type: 'function', function: { name: 'Lookup', description: 'Look up an entry. '.repeat(100), parameters: { type: 'object' } } }
const receipt = { loaded: true, loaded_tool: 'Lookup', name: 'Lookup' }
const hit = { ...receipt, description: schema.function.description, parameters: schema.function.parameters }
const result = { role: 'tool', name: 'ToolSearchTool', tool_call_id: 'a', content: JSON.stringify([hit]), added_tool_names: ['Lookup'] }
const scaffold = { systemPrompt: 'Use tools.', toolSchemas: [schema] }
function fixture(): DaemonSession {
  return {
    model, requestScaffold: scaffold, messages: [result], metadata: {}, extra: {}, planMode: false, lastActive: 0,
    activeTurnId: '', agentId: 'default', cancelRequested: false, cwd: '.', id: 'test', interactionMode: 'code',
    sessionKey: 'test', status: 'idle', thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0,
    turnCount: 0, workspace: '.',
  }
}

test('session, breakdown and routing price only the projected messages without touching replay', () => {
  const session = fixture()
  const expected = [{ ...result, content: JSON.stringify([receipt]) }]
  const messages = sessionContextMessages(session)
  expect(messages).toEqual(expected)
  const total = estimateContextTokens(expected, { model, ...scaffold })
  expect(sessionContextTokens(session, model)).toBe(total)
  expect(sessionContextTokens(session, model, messages)).toBe(total)
  expect(estimateTurnRoutingTokens(session, model, '')).toBe(total)
  expect(estimateTurnRoutingTokens(session, model, 'next')).toBe(estimateContextTokens([...expected, { role: 'user', content: 'next' }], { model, ...scaffold }))
  expect(total).toBeLessThan(estimateContextTokens(session.messages, { model, ...scaffold }))
  expect(session.messages[0]).toBe(result)
  expect(result.content).toBe(JSON.stringify([hit]))
})

test('missing or malformed scaffold and malformed messages remain unprojected', () => {
  const session = fixture()
  delete session.requestScaffold
  expect(sessionContextMessages(session)).toBe(session.messages)
  for (const bad of [{ function: schema.function }, { type: 'function', function: 1 }, { type: 'function', function: { ...schema.function, parameters: [] } }]) {
    session.requestScaffold = { toolSchemas: [bad] }
    expect(sessionContextMessages(session)).toBe(session.messages)
    expect(estimateTurnRoutingTokens(session, model, '')).toBe(estimateContextTokens(session.messages, { model, ...session.requestScaffold }))
  }
  session.requestScaffold = scaffold
  session.messages = [{ ...result, added_tool_names: [false] }, { ...result, content: [hit] }, { ...result, tool_call_id: 0 }]
  expect(sessionContextMessages(session)).toBe(session.messages)
  expect(estimateTurnRoutingTokens({ ...session, messages: ['ordinary', null] }, model, '')).toBe(estimateContextTokens([{ role: 'user', content: 'ordinary' }, { role: 'user', content: '' }], { model, ...scaffold }))
})

test('external ACP usage remains authoritative with no assumptions about its tool surface', () => {
  const session = fixture()
  session.metadata.acp_binding = {}
  session.extra.acp_context = { used: 12345 }
  expect(sessionContextTokens(session, model)).toBe(12345)
  expect(sessionContextMessages(session)).toBe(session.messages)
  expect(estimateTurnRoutingTokens(session, model, '')).toBe(estimateContextTokens(session.messages, { model, ...scaffold }))
})
