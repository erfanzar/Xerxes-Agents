// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  MAIN_QUERY_SOURCE, OpenAiCompatibleClient, QUERY_SOURCES, ResponsesApiClient,
  isHousekeepingQuerySource, isQuerySource, type CompletionRequest,
} from '../src/llms/client.js'

const TAGGED: CompletionRequest = { model: 'gpt-4o', messages: [{ role: 'user', content: 'hi' }], querySource: 'compaction' }

test('query sources classify every call and narrow untrusted values', () => {
  expect(isQuerySource('compaction')).toBe(true)
  expect(isQuerySource('MAIN')).toBe(false)
  expect(isQuerySource(undefined)).toBe(false)
  expect(isQuerySource({ toString: () => 'main' })).toBe(false)
  expect(isHousekeepingQuerySource(MAIN_QUERY_SOURCE)).toBe(false)
  const housekeeping = QUERY_SOURCES.filter(s => s !== MAIN_QUERY_SOURCE)
  expect(housekeeping.length).toBe(QUERY_SOURCES.length - 1)
  expect(housekeeping.every(isHousekeepingQuerySource)).toBe(true)
  for (const name of ['session_title', 'memory_extraction', 'tool_result_summary', 'speculation'] as const) expect(QUERY_SOURCES).toContain(name)
})

test('querySource stays local: chat-completions payloads never carry it on the wire', async () => {
  let sentBody: Record<string, unknown> | undefined
  const client = new OpenAiCompatibleClient({
    providerName: 'openai', apiKey: 'test-key', baseUrl: 'https://api.openai.com/v1',
    fetchImplementation: async (_i, init) => { sentBody = JSON.parse(String(init?.body)); return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] }) },
  })
  expect((await client.complete(TAGGED)).content).toBe('ok')
  expect(sentBody).not.toHaveProperty('querySource')
  expect(sentBody).not.toHaveProperty('query_source')
  expect(sentBody).toMatchObject({ model: 'gpt-4o', stream: false })
})

test('querySource stays local: Responses payloads never carry it on the wire', async () => {
  let sentBody: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai', apiKey: 'test-key', baseUrl: 'https://api.openai.com/v1',
    fetchImplementation: async (_i, init) => {
      sentBody = JSON.parse(String(init?.body))
      return Response.json({ output: [{ type: 'message', content: [{ type: 'output_text', text: 'ok' }] }], status: 'completed' })
    },
  })
  expect((await client.complete(TAGGED)).content).toBe('ok')
  expect(sentBody).not.toHaveProperty('querySource')
  expect(sentBody).not.toHaveProperty('query_source')
})
