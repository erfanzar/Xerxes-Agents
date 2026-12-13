// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'

import type { CopilotCredential, CopilotSession } from '../src/auth/copilotAuth.js'
import { AnthropicMessagesClient } from '../src/llms/anthropic.js'
import { AzureOpenAiClient } from '../src/llms/azureOpenAi.js'
import { createLlmClient, OpenAiCompatibleClient, ResponsesApiClient } from '../src/llms/client.js'
import { detectProvider, resolveProvider } from '../src/llms/providerRegistry.js'
import { clearModelsDev, seedModelsDev } from './fixtures/modelsDev.js'
import { withEnv } from './support/tempWorkspace.js'

afterEach(() => clearModelsDev())

const GATEWAYS = {
  opencode: {
    id: 'opencode', npm: '@ai-sdk/openai-compatible', api: 'https://opencode.ai/zen/v1',
    models: {
      'claude-haiku-4-5': { id: 'claude-haiku-4-5', provider: { npm: '@ai-sdk/anthropic', api: 'https://opencode.ai/zen' } },
      'gpt-5': { id: 'gpt-5', provider: { npm: '@ai-sdk/openai' } },
      'big-pickle': { id: 'big-pickle' },
    },
  },
  'cloudflare-ai-gateway': { id: 'cloudflare-ai-gateway', models: { 'gpt-4.1': { id: 'gpt-4.1', provider: { npm: '@ai-sdk/openai' } } } },
}
const stubCopilot = (cred: CopilotCredential) => ({ credential: async () => cred }) as unknown as CopilotSession
const emptyFetch = async () => new Response('{}')

test('provider routing recognizes copilot and azure prefixes and aliases', () => {
  expect(detectProvider('github-copilot/gpt-5.2')).toBe('github-copilot')
  expect(detectProvider('azure/gpt-4o')).toBe('azure')
  expect(resolveProvider('gpt-4o', { provider: 'copilot' })).toBe('github-copilot')
  expect(resolveProvider('gpt-4o', { provider: 'azure_openai' })).toBe('azure')
})

test('github-copilot factory injects session headers and the proxy-ep api host', async () => {
  const requests: { url: string; init?: RequestInit }[] = []
  const client = createLlmClient('github-copilot/gpt-5.2', {}, {
    copilotSession: stubCopilot({ access: 'jwt.proxy-ep=proxy.enterprise.example.com;', refresh: 'gho_test', expires: Math.floor(Date.now() / 1000) + 3_600 }),
    fetchImplementation: async (input, init) => {
      requests.push({ url: String(input), ...(init === undefined ? {} : { init }) })
      return Response.json({ choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }] })
    },
  })
  expect(client).toBeInstanceOf(OpenAiCompatibleClient)
  expect(client.complete).toBeTypeOf('function')
  await client.complete!({
    model: 'github-copilot/gpt-5.2',
    messages: [{ role: 'user', content: 'hello' }, { role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } }] }],
  })
  expect(requests[0]?.url).toBe('https://api.enterprise.example.com/chat/completions')
  const headers = requests[0]?.init?.headers as Record<string, string>
  expect(headers.Authorization).toBe('Bearer jwt.proxy-ep=proxy.enterprise.example.com;')
  expect(headers['Editor-Version']).toBe('vscode/1.107.0')
  expect(headers['Copilot-Integration-Id']).toBe('vscode-chat')
  expect(headers['X-Initiator']).toBe('user')
  expect(headers['Copilot-Vision-Request']).toBe('true')
})

test('github-copilot X-Initiator is agent when the last message is not from the user', async () => {
  const requests: { init?: RequestInit }[] = []
  const client = createLlmClient('github-copilot/gpt-5.2', {}, {
    copilotSession: stubCopilot({ access: 'token', refresh: 'gho_test', expires: Math.floor(Date.now() / 1000) + 3_600 }),
    fetchImplementation: async (_i, init) => { requests.push(init === undefined ? {} : { init }); return Response.json({ choices: [{ message: { content: 'hi' }, finish_reason: 'stop' }] }) },
  })
  expect(client.complete).toBeTypeOf('function')
  await client.complete!({
    model: 'github-copilot/gpt-5.2',
    messages: [{ role: 'user', content: 'hello' }, { role: 'assistant', content: 'working' }, { role: 'tool', tool_call_id: 't1', content: 'result' }],
  })
  const headers = requests[0]?.init?.headers as Record<string, string>
  expect(headers['X-Initiator']).toBe('agent')
  expect(headers['Copilot-Vision-Request']).toBeUndefined()
})

test('azure factory builds the deployment-scoped client from overrides', async () => {
  const requests: { url: string; init?: RequestInit }[] = []
  const client = createLlmClient('azure/gpt-4o', { api_key: 'azure-key', base_url: 'https://myresource.openai.azure.com/openai/v1' }, {
    fetchImplementation: async (input, init) => { requests.push({ url: String(input), ...(init === undefined ? {} : { init }) }); return Response.json({ status: 'completed', output: [] }) },
  })
  expect(client).toBeInstanceOf(AzureOpenAiClient)
  expect(client.complete).toBeTypeOf('function')
  await client.complete!({ model: 'azure/gpt-4o', messages: [{ role: 'user', content: 'hi' }] })
  expect(requests[0]?.url).toContain('myresource.openai.azure.com')
  expect(requests[0]?.url).toContain('responses')
  const headers = requests[0]?.init?.headers as Record<string, string>
  expect(headers['api-key']).toBe('azure-key')
  expect(headers.Authorization).toBeUndefined()
})

test('codex_transport override validates its value', () => {
  expect(() => createLlmClient('codex/gpt-5.3-codex', { codex_transport: 'carrier-pigeon' })).toThrow(/codex_transport/)
})

test('the pi-ai openai-compat providers register and route by prefix', () => {
  expect(detectProvider('groq/llama-3.3-70b-versatile')).toBe('groq')
  expect(detectProvider('xai/grok-4')).toBe('xai')
  expect(detectProvider('cerebras/llama-3.3-70b')).toBe('cerebras')
  expect(detectProvider('together/meta-llama/Llama-4')).toBe('together')
  expect(detectProvider('huggingface/Qwen/Qwen3')).toBe('huggingface')
  expect(resolveProvider('any/model', { provider: 'hf' })).toBe('huggingface')
  expect(resolveProvider('any/model', { provider: 'bigmodel' })).toBe('zai-coding-cn')
  expect(resolveProvider('any/model', { provider: 'vercel' })).toBe('vercel-ai-gateway')
})

test('multi-api gateways route per model by the catalog api field', () => {
  seedModelsDev(GATEWAYS)
  expect(createLlmClient('opencode/claude-haiku-4-5', { api_key: 'k' }, { fetchImplementation: emptyFetch })).toBeInstanceOf(AnthropicMessagesClient)
  expect(createLlmClient('opencode/gpt-5', { api_key: 'k' }, { fetchImplementation: emptyFetch })).toBeInstanceOf(ResponsesApiClient)
  expect(createLlmClient('opencode/big-pickle', { api_key: 'k' }, { fetchImplementation: emptyFetch })).toBeInstanceOf(OpenAiCompatibleClient)
})

test('anthropic-protocol providers build the messages client', () => {
  expect(createLlmClient('minimax-cn/MiniMax-M2.7', { api_key: 'k' }, { fetchImplementation: emptyFetch })).toBeInstanceOf(AnthropicMessagesClient)
  expect(createLlmClient('vercel-ai-gateway/alibaba/qwen-3-14b', { api_key: 'k' }, { fetchImplementation: emptyFetch })).toBeInstanceOf(AnthropicMessagesClient)
})

test('cloudflare-ai-gateway resolves its account-templated URL or fails loudly', () => withEnv(
  { CLOUDFLARE_ACCOUNT_ID: undefined, CLOUDFLARE_GATEWAY_ID: undefined },
  async () => {
    seedModelsDev(GATEWAYS)
    expect(() => createLlmClient('cloudflare-ai-gateway/gpt-4.1', { api_key: 'k' }, { fetchImplementation: emptyFetch })).toThrow(/CLOUDFLARE_ACCOUNT_ID/)
    process.env.CLOUDFLARE_ACCOUNT_ID = 'acct1'
    process.env.CLOUDFLARE_GATEWAY_ID = 'gw1'
    let seenUrl = ''
    const client = createLlmClient('cloudflare-ai-gateway/gpt-4.1', { api_key: 'k' }, {
      fetchImplementation: async input => { seenUrl = String(input); return Response.json({ status: 'completed', output: [] }) },
    })
    expect(client.complete).toBeTypeOf('function')
    await client.complete!({ model: 'cloudflare-ai-gateway/gpt-4.1', messages: [{ role: 'user', content: 'hi' }] })
    expect(seenUrl).toBe('https://gateway.ai.cloudflare.com/v1/acct1/gw1/openai/responses')
  },
))
