// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { AnthropicOAuthSession } from '../src/auth/anthropicOAuth.js'
import { createLlmClient, type CompletionRequest, type FetchImplementation } from '../src/llms/client.js'
import { withEnv, withTempDir } from './support/tempWorkspace.js'

const req: CompletionRequest = { model: 'claude-sonnet-4-6', messages: [{ role: 'user', content: 'hello' }] }
const withAmbient = (run: (home: string) => Promise<void>) => withTempDir(home => withEnv(
  { XERXES_HOME: home, ANTHROPIC_API_KEY: 'fake-ambient-api-key', ANTHROPIC_AUTH_TOKEN: 'sk-ant-oat01-fake-ambient' },
  () => run(home),
))
const fakeTransport = (headers: Headers[]): FetchImplementation => async (_i, init) => {
  headers.push(new Headers(init?.headers))
  return Response.json({ content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } })
}

test('isolated Anthropic explicit keys win over ambient and injected OAuth', () => withAmbient(async home => {
  const headers: Headers[] = []
  const anthropicOAuthSession = new AnthropicOAuthSession({ xerxesHome: join(home, 'named'), environment: { ANTHROPIC_AUTH_TOKEN: 'sk-ant-oat01-fake-named' } })
  for (const keySource of ['override', 'option'] as const) {
    const client = createLlmClient(req.model, { provider: 'anthropic', ...(keySource === 'override' ? { api_key: 'fake-explicit-override' } : {}) }, {
      isolatedAuth: true, apiKey: 'fake-explicit-option', anthropicOAuthSession, fetchImplementation: fakeTransport(headers),
    })
    if (!client.complete) throw new Error('Anthropic native completion is unavailable')
    expect(await client.complete(req)).toMatchObject({ content: 'ok' })
  }
  expect(headers.map(h => h.get('x-api-key'))).toEqual(['fake-explicit-override', 'fake-explicit-option'])
  expect(headers.map(h => h.get('authorization'))).toEqual([null, null])
}))

test('isolated Anthropic missing keys never borrow ambient API keys or OAuth', () => withAmbient(async () => {
  const headers: Headers[] = []
  for (const apiKey of [undefined, '']) {
    await expect((async () => {
      const client = createLlmClient(req.model, { provider: 'anthropic', ...(apiKey === undefined ? {} : { api_key: apiKey }) }, {
        isolatedAuth: true, fetchImplementation: fakeTransport(headers),
      })
      if (!client.complete) throw new Error('Anthropic native completion is unavailable')
      return client.complete(req)
    })()).rejects.toThrow('API key not provided')
  }
  expect(headers).toHaveLength(0)
}))

test('isolated Anthropic keeps the injected named OAuth session', () => withAmbient(async home => {
  const headers: Headers[] = []
  const client = createLlmClient(req.model, { provider: 'anthropic', api_key: '' }, {
    isolatedAuth: true,
    anthropicOAuthSession: new AnthropicOAuthSession({ xerxesHome: join(home, 'named'), environment: { ANTHROPIC_AUTH_TOKEN: 'sk-ant-oat01-fake-named' } }),
    fetchImplementation: fakeTransport(headers),
  })
  if (!client.complete) throw new Error('Anthropic native completion is unavailable')
  expect(await client.complete(req)).toMatchObject({ content: 'ok' })
  expect(headers).toHaveLength(1)
  expect(headers[0]?.get('authorization')).toBe('Bearer sk-ant-oat01-fake-named')
  expect(headers[0]?.get('x-api-key')).toBeNull()
}))

test('isolated Anthropic missing named OAuth never falls back to ambient authentication', () => withAmbient(async home => {
  const headers: Headers[] = []
  const client = createLlmClient(req.model, { provider: 'anthropic', api_key: '' }, {
    isolatedAuth: true,
    anthropicOAuthSession: new AnthropicOAuthSession({ xerxesHome: join(home, 'named'), environment: {} }),
    fetchImplementation: fakeTransport(headers),
  })
  if (!client.complete) throw new Error('Anthropic native completion is unavailable')
  await expect(client.complete(req)).rejects.toThrow('No Anthropic subscription session')
  expect(headers).toHaveLength(0)
}))
