// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ConfigurationError } from '../src/core/errors.js'
import { createLlmClient, OpenAiCompatibleClient } from '../src/llms/client.js'
import { cloudflareWorkersAiBaseUrl, createCloudflareWorkersAiClient, resolveCloudflareWorkersAiConfig } from '../src/llms/cloudflareWorkersAi.js'
import { detectProvider } from '../src/llms/providerRegistry.js'
import { withEnv } from './support/tempWorkspace.js'

const ENV = { CLOUDFLARE_API_KEY: 'cf-key', CLOUDFLARE_ACCOUNT_ID: 'acct-123' }
const MODEL = 'cloudflare-workers-ai/@cf/meta/llama-3-8b-instruct'

test('config resolution names the missing variable instead of guessing', () => {
  expect(() => resolveCloudflareWorkersAiConfig({})).toThrow(/CLOUDFLARE_API_KEY and CLOUDFLARE_ACCOUNT_ID/)
  expect(() => resolveCloudflareWorkersAiConfig({ CLOUDFLARE_API_KEY: 'k' })).toThrow(/CLOUDFLARE_ACCOUNT_ID/)
  expect(() => resolveCloudflareWorkersAiConfig({ CLOUDFLARE_ACCOUNT_ID: 'a' })).toThrow(/CLOUDFLARE_API_KEY/)
  expect(resolveCloudflareWorkersAiConfig(ENV)).toEqual({ accountId: 'acct-123', apiKey: 'cf-key' })
  expect(resolveCloudflareWorkersAiConfig(ENV, { apiKey: 'override' }).apiKey).toBe('override')
})

test('the workers-ai base URL materializes the account id placeholder', () => {
  expect(cloudflareWorkersAiBaseUrl('acct-123')).toBe('https://api.cloudflare.com/client/v4/accounts/acct-123/ai/v1')
})

test('model routing sends @cf/ models and the workers-ai prefix to the provider', () => {
  expect(detectProvider(MODEL)).toBe('cloudflare-workers-ai')
  expect(detectProvider('workers-ai/@cf/meta/llama-3-8b-instruct')).toBe('cloudflare-workers-ai')
})

test('the built client speaks OpenAI completions on the account-scoped endpoint', async () => {
  const requests: { url: string; init?: RequestInit }[] = []
  const client = createCloudflareWorkersAiClient({
    env: ENV,
    fetchImplementation: async (input, init) => {
      requests.push({ url: String(input), ...(init === undefined ? {} : { init }) })
      return Response.json({ choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }] })
    },
  })
  expect(client).toBeInstanceOf(OpenAiCompatibleClient)
  expect(client.complete).toBeTypeOf('function')
  await client.complete!({ model: MODEL, messages: [{ role: 'user', content: 'hello' }] })
  expect(requests[0]?.url).toBe('https://api.cloudflare.com/client/v4/accounts/acct-123/ai/v1/chat/completions')
  expect((requests[0]?.init?.headers as Record<string, string>).Authorization).toBe('Bearer cf-key')
  const body = JSON.parse(String(requests[0]?.init?.body)) as Record<string, unknown>
  expect(body.model).toBe('@cf/meta/llama-3-8b-instruct')
  expect(body.stream).toBe(false)
})

test('createLlmClient routes the provider through the factory branch', () => withEnv(
  { CLOUDFLARE_API_KEY: 'factory-key', CLOUDFLARE_ACCOUNT_ID: 'factory-acct' },
  async () => {
    const requests: string[] = []
    const client = createLlmClient(MODEL, {}, {
      fetchImplementation: async input => { requests.push(String(input)); return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] }) },
    })
    expect(client).toBeInstanceOf(OpenAiCompatibleClient)
    expect(client.complete).toBeTypeOf('function')
    await client.complete!({ model: MODEL, messages: [{ role: 'user', content: 'hello' }] })
    expect(requests[0]).toContain('/accounts/factory-acct/ai/v1/chat/completions')
  },
))

test('missing ambient credentials surface an actionable configuration error', () => {
  expect(() => createCloudflareWorkersAiClient({ env: {} })).toThrow(ConfigurationError)
})
