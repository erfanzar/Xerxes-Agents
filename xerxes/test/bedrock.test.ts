// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { BedrockRuntimeServiceException } from '@aws-sdk/client-bedrock-runtime'
import { describe, expect, test } from 'bun:test'

import {
  BedrockConverseClient,
  bedrockFinishReason,
  buildBedrockConverseInput,
  buildBedrockThinkingFields,
  formatBedrockError,
  normalizeBedrockToolCallId,
  resolveBedrockConfig,
  resolveBedrockModel,
  type BedrockConverseInput,
  type BedrockConverseTransport,
  type BedrockEnv,
  type BedrockResolvedConfig,
} from '../src/llms/bedrock.js'
import { createLlmClient, type CompletionRequest, type LlmDelta } from '../src/llms/client.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { seedModelsDev } from './fixtures/modelsDev.js'

const EMPTY_ENV: BedrockEnv = {}
seedModelsDev()

const SEARCH_TOOL: ToolDefinition = {
  type: 'function',
  function: { name: 'search', description: 'Search the web.', parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } },
}
const claudeRequest = (overrides: Partial<CompletionRequest> = {}): CompletionRequest => ({
  model: 'amazon-bedrock/anthropic.claude-opus-4-1-20250805-v1:0', messages: [{ role: 'user', content: 'hello' }], ...overrides,
})
const novaRequest = (overrides: Partial<CompletionRequest> = {}): CompletionRequest => ({
  model: 'amazon-bedrock/amazon.nova-lite-v1:0', messages: [{ role: 'user', content: 'hello' }], ...overrides,
})

const resolvedClaude = resolveBedrockModel(claudeRequest(), EMPTY_ENV)
const resolvedNova = resolveBedrockModel(novaRequest(), EMPTY_ENV)
const resolvedOpus46 = resolveBedrockModel({ ...claudeRequest(), model: 'amazon-bedrock/anthropic.claude-opus-4-6-v1' }, EMPTY_ENV)

const sdkException = (name: string, message: string, status: number) =>
  new BedrockRuntimeServiceException({ message, name, $fault: 'client', $metadata: { httpStatusCode: status } })

function scriptedTransport(events: readonly unknown[], sendError?: unknown): { transport: BedrockConverseTransport; inputs: BedrockConverseInput[] } {
  const inputs: BedrockConverseInput[] = []
  return {
    inputs,
    transport: {
      async send(input) {
        inputs.push(input)
        if (sendError !== undefined) throw sendError
        return { stream: (async function* () { for (const e of events) yield e })() }
      },
    },
  }
}
const collect = (stream: AsyncIterable<LlmDelta>) => Array.fromAsync(stream)

describe('resolveBedrockConfig', () => {
  const base = (env: BedrockEnv, modelId = 'anthropic.claude-opus-4-1-20250805-v1:0', bearerToken?: string) =>
    ({ baseUrl: 'https://bedrock-runtime.us-east-1.amazonaws.com' as string | undefined, bearerToken, env, modelId })

  test('pins the standard endpoint and defaults to us-east-1 with no ambient config', () => {
    const config = resolveBedrockConfig(base(EMPTY_ENV))
    expect(config.region).toBe('us-east-1')
    expect(config.endpoint).toBe('https://bedrock-runtime.us-east-1.amazonaws.com')
    expect(config.credentials).toBeUndefined()
    expect(config.token).toBeUndefined()
  })

  test('AWS_REGION routes the SDK and stops explicit endpoint pinning', () => {
    const config = resolveBedrockConfig(base({ AWS_REGION: 'eu-central-1' }))
    expect(config.region).toBe('eu-central-1')
    expect(config.endpoint).toBeUndefined()
  })

  test('an ARN model id takes its region from the ARN', () => {
    expect(resolveBedrockConfig({
      baseUrl: undefined, bearerToken: undefined, env: { AWS_REGION: 'eu-central-1' },
      modelId: 'arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-opus-4-6-v1',
    }).region).toBe('us-west-2')
  })

  test('AWS_PROFILE suppresses env credentials so the SDK chain owns resolution', () => {
    const config = resolveBedrockConfig(base({ AWS_PROFILE: 'prod', AWS_ACCESS_KEY_ID: 'AKIA-ENV', AWS_SECRET_ACCESS_KEY: 'secret' }))
    expect(config.profile).toBe('prod')
    expect(config.credentials).toBeUndefined()
  })

  test('env access keys become static credentials without a profile', () => {
    expect(resolveBedrockConfig(base({ AWS_ACCESS_KEY_ID: 'AKIA-ENV', AWS_SECRET_ACCESS_KEY: 'secret', AWS_SESSION_TOKEN: 'token-1' })).credentials)
      .toEqual({ accessKeyId: 'AKIA-ENV', secretAccessKey: 'secret', sessionToken: 'token-1' })
  })

  test('a bearer token switches to httpBearerAuth and outranks env keys', () => {
    const config = resolveBedrockConfig(base({ AWS_ACCESS_KEY_ID: 'AKIA-ENV', AWS_SECRET_ACCESS_KEY: 'secret' }, undefined, 'bedrock-api-key'))
    expect(config.token).toEqual({ token: 'bedrock-api-key' })
    expect(config.authSchemePreference).toEqual(['httpBearerAuth'])
    expect(config.credentials).toBeUndefined()
  })

  test('AWS_BEDROCK_SKIP_AUTH pins dummy credentials and drops the bearer scheme', () => {
    const config = resolveBedrockConfig(base({ AWS_BEDROCK_SKIP_AUTH: '1' }, undefined, 'bedrock-api-key'))
    expect(config.credentials).toEqual({ accessKeyId: 'dummy-access-key', secretAccessKey: 'dummy-secret-key' })
    expect(config.token).toBeUndefined()
  })

  test('a custom (non-standard) endpoint is always used explicitly', () => {
    const config = resolveBedrockConfig({
      baseUrl: 'https://bedrock.vpc.internal:8443', bearerToken: undefined, env: { AWS_REGION: 'us-east-2' }, modelId: 'anthropic.claude-opus-4-1-20250805-v1:0',
    })
    expect(config.endpoint).toBe('https://bedrock.vpc.internal:8443')
    expect(config.region).toBe('us-east-2')
  })
})

describe('buildBedrockConverseInput', () => {
  test('system blocks carry the cache point only for caching-capable models', () => {
    const messages = [{ role: 'system' as const, content: 'be terse' }, { role: 'user' as const, content: 'hello' }]
    const claude = buildBedrockConverseInput(claudeRequest({ messages }), { env: EMPTY_ENV, model: resolvedClaude }).system as Record<string, unknown>[]
    expect(claude).toHaveLength(2)
    expect(claude[0]).toEqual({ text: 'be terse' })
    expect(claude[1]?.cachePoint).toBeDefined()
    expect(buildBedrockConverseInput(novaRequest({ messages }), { env: EMPTY_ENV, model: resolvedNova }).system as Record<string, unknown>[]).toHaveLength(1)
  })

  test('PI_CACHE_RETENTION=long sets a one-hour TTL on cache points', () => {
    const system = buildBedrockConverseInput(
      claudeRequest({ messages: [{ role: 'system', content: 'be terse' }, { role: 'user', content: 'hello' }] }),
      { env: { PI_CACHE_RETENTION: 'long' }, model: resolvedClaude },
    ).system as Record<string, unknown>[]
    expect((system[1]?.cachePoint as Record<string, unknown>).ttl).toBe('1h')
  })

  test('tool config maps choices and omits entirely on none or no tools', () => {
    const autoConfig = buildBedrockConverseInput(claudeRequest({ tools: [SEARCH_TOOL], toolChoice: 'auto' }), { env: EMPTY_ENV, model: resolvedClaude }).toolConfig as Record<string, unknown>
    expect(autoConfig.toolChoice).toEqual({ auto: {} })
    expect(autoConfig.tools).toEqual([{ toolSpec: { name: 'search', description: 'Search the web.', inputSchema: { json: SEARCH_TOOL.function.parameters } } }])
    expect((buildBedrockConverseInput(claudeRequest({ tools: [SEARCH_TOOL], toolChoice: 'any' }), { env: EMPTY_ENV, model: resolvedClaude }).toolConfig as Record<string, unknown>).toolChoice).toEqual({ any: {} })
    expect(buildBedrockConverseInput(claudeRequest({ tools: [SEARCH_TOOL], toolChoice: 'none' }), { env: EMPTY_ENV, model: resolvedClaude }).toolConfig).toBeUndefined()
    expect(buildBedrockConverseInput(claudeRequest(), { env: EMPTY_ENV, model: resolvedClaude }).toolConfig).toBeUndefined()
  })

  test('tool call ids are normalized for Bedrock and results group into one user message', () => {
    const messages = buildBedrockConverseInput(claudeRequest({
      messages: [
        { role: 'user', content: 'search' },
        { role: 'assistant', content: '', tool_calls: [{ id: 'call|abc$1', type: 'function', function: { name: 'search', arguments: { query: 'x' } } }] },
        { role: 'tool', tool_call_id: 'call|abc$1', content: 'result one' },
        { role: 'tool', tool_call_id: 'call|abc$1', content: 'result two', is_error: true },
      ],
    }), { env: EMPTY_ENV, model: resolvedClaude }).messages as Record<string, unknown>[]
    expect(messages[1]?.role).toBe('assistant')
    expect(messages[1]?.content).toEqual([{ toolUse: { toolUseId: 'call_abc_1', name: 'search', input: { query: 'x' } } }])
    expect(messages[2]?.role).toBe('user')
    const blocks = messages[2]?.content as Record<string, unknown>[]
    expect(blocks).toHaveLength(3)
    expect(blocks[0]).toEqual({ toolResult: { toolUseId: 'call_abc_1', content: [{ text: 'result one' }], status: 'success' } })
    expect(blocks[1]).toEqual({ toolResult: { toolUseId: 'call_abc_1', content: [{ text: 'result two' }], status: 'error' } })
    expect(blocks[2]?.cachePoint).toBeDefined()
  })

  test('blank user text falls back to the Bedrock-required placeholder', () => {
    const messages = buildBedrockConverseInput(claudeRequest({ messages: [{ role: 'user', content: '   ' }] }), { env: EMPTY_ENV, model: resolvedClaude }).messages as Record<string, unknown>[]
    expect((messages[0]?.content as unknown[])[0]).toEqual({ text: '<empty>' })
  })

  test('one cache point on the last message, however many tool rounds', () => {
    const rounds = Array.from({ length: 5 }, (_, r) => [
      { role: 'assistant' as const, content: '', tool_calls: [{ id: `c${r}`, type: 'function' as const, function: { name: 'read', arguments: { round: r } } }] },
      { role: 'tool' as const, tool_call_id: `c${r}`, name: 'read', content: `result ${r}` },
    ]).flat()
    const input = buildBedrockConverseInput(claudeRequest({ messages: [{ role: 'system', content: 'Be Xerxes.' }, { role: 'user', content: 'go' }, ...rounds] }), { env: EMPTY_ENV, model: resolvedClaude })
    const count = (v: unknown) => JSON.stringify(v).split('"cachePoint"').length - 1
    expect(count(input.messages) + count(input.system)).toBeLessThanOrEqual(2)
    const messages = input.messages as { content: unknown[] }[]
    expect(JSON.stringify(messages.at(-1)!.content.at(-1))).toContain('cachePoint')
    expect(count(messages.slice(0, -1))).toBe(0)
  })

  test('budget-based Claude thinking expands the output ceiling and sets the beta', () => {
    const input = buildBedrockConverseInput(claudeRequest({ maxTokens: 4096, thinking: { effort: 'medium', budgetTokens: 8192 } }), { env: EMPTY_ENV, model: resolvedClaude })
    expect(input.inferenceConfig).toEqual({ maxTokens: 12_288 })
    expect(input.additionalModelRequestFields).toEqual({ thinking: { type: 'enabled', budget_tokens: 8192, display: 'summarized' }, anthropic_beta: ['interleaved-thinking-2025-05-14'] })
  })

  test('adaptive-thinking Claude models use output_config effort from the level map', () => {
    const input = buildBedrockConverseInput({ ...claudeRequest(), model: 'amazon-bedrock/anthropic.claude-opus-4-6-v1', thinking: { effort: 'max' } }, { env: EMPTY_ENV, model: resolvedOpus46 })
    expect(input.additionalModelRequestFields).toEqual({ thinking: { type: 'adaptive', display: 'summarized' }, output_config: { effort: 'max' } })
    expect(input.inferenceConfig).toEqual({ maxTokens: 128_000 })
  })

  test('GovCloud targets omit the thinking display field', () => {
    expect(buildBedrockThinkingFields({ adaptiveThinking: false, capabilities: resolvedClaude.capabilities, govCloud: true, thinking: { effort: 'medium', budgetTokens: 2048 } }))
      .toEqual({ thinking: { type: 'enabled', budget_tokens: 2048 }, anthropic_beta: ['interleaved-thinking-2025-05-14'] })
  })

  test('non-Claude models get no thinking fields and no default output cap', () => {
    const input = buildBedrockConverseInput(novaRequest({ thinking: { effort: 'high' } }), { env: EMPTY_ENV, model: resolvedNova })
    expect(input.additionalModelRequestFields).toBeUndefined()
    expect(input.inferenceConfig).toEqual({})
  })
})

describe('normalizeBedrockToolCallId', () => {
  test('strips unsupported characters and caps length at 64', () => {
    expect(normalizeBedrockToolCallId('call|abc$1')).toBe('call_abc_1')
    expect(normalizeBedrockToolCallId(`x${'y'.repeat(200)}`)).toHaveLength(64)
  })
})

describe('bedrockFinishReason', () => {
  test('maps Converse stop reasons onto the neutral vocabulary', () => {
    expect(bedrockFinishReason('end_turn')).toBe('stop')
    expect(bedrockFinishReason('stop_sequence')).toBe('stop')
    expect(bedrockFinishReason('max_tokens')).toBe('length')
    expect(bedrockFinishReason('model_context_window_exceeded')).toBe('length')
    expect(bedrockFinishReason('tool_use')).toBe('tool_calls')
    expect(() => bedrockFinishReason('guardrail_intervened')).toThrow(/guardrail_intervened/)
  })
})

describe('formatBedrockError', () => {
  test('prefixes SDK exceptions and hints at the data-retention docs', () => {
    const message = formatBedrockError(sdkException('ValidationException', "data retention mode 'default' is not available", 400))
    expect(message).toContain('Validation error:')
    expect(message).toContain('docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html')
    expect(formatBedrockError(new Error('plain'))).toBe('plain')
  })
})

describe('BedrockConverseClient streaming', () => {
  test('translates text, thinking, tool calls, usage, and the stop reason', async () => {
    const scripted = scriptedTransport([
      { messageStart: { role: 'assistant' } },
      { contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'he' } } },
      { contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'llo' } } },
      { contentBlockDelta: { contentBlockIndex: 1, delta: { reasoningContent: { reasoningText: { text: 'think', signature: 'sig-1' } } } } },
      { contentBlockStart: { contentBlockIndex: 2, start: { toolUse: { toolUseId: 'tu_1', name: 'search' } } } },
      { contentBlockDelta: { contentBlockIndex: 2, delta: { toolUse: { input: '{"query":' } } } },
      { contentBlockDelta: { contentBlockIndex: 2, delta: { toolUse: { input: '"bedrock"}' } } } },
      { contentBlockStop: { contentBlockIndex: 2 } },
      { messageStop: { stopReason: 'tool_use' } },
      { metadata: { usage: { inputTokens: 21, outputTokens: 7, cacheReadInputTokens: 5, cacheWriteInputTokens: 9, totalTokens: 42 } } },
    ])
    const deltas = await collect(new BedrockConverseClient({ env: EMPTY_ENV, createClient: () => scripted.transport }).stream(claudeRequest({
      tools: [SEARCH_TOOL], messages: [{ role: 'system', content: 'be terse' }, { role: 'user', content: 'hello' }],
    })))
    expect(deltas.some(d => d.content === 'he')).toBe(true)
    expect(deltas.some(d => d.content === 'llo')).toBe(true)
    expect(deltas.find(d => d.thinking === 'think')?.thinking).toBe('think')
    expect(deltas.find(d => d.thinkingSignature === 'sig-1')?.thinkingSignature).toBe('sig-1')
    expect(deltas.find(d => d.toolCalls !== undefined)?.toolCalls).toEqual([{ id: 'tu_1', type: 'function', function: { name: 'search', arguments: { query: 'bedrock' } } }])
    expect(deltas.find(d => d.finishReason !== undefined)?.finishReason).toBe('tool_calls')
    expect(deltas.find(d => d.usage !== undefined)?.usage).toEqual({ inputTokens: 21, outputTokens: 7, cacheReadTokens: 5, cacheCreationTokens: 9 })
    expect(Array.isArray(scripted.inputs[0]?.system)).toBe(true)
    expect(scripted.inputs[0]?.toolConfig).toBeDefined()
  })

  test('redacted reasoning arrives as a placeholder plus base64 signature', async () => {
    const payload = new Uint8Array([1, 2, 3])
    const scripted = scriptedTransport([
      { contentBlockDelta: { contentBlockIndex: 0, delta: { reasoningContent: { redactedContent: payload } } } },
      { messageStop: { stopReason: 'end_turn' } },
    ])
    const deltas = await collect(new BedrockConverseClient({ env: EMPTY_ENV, createClient: () => scripted.transport }).stream(novaRequest()))
    expect(deltas.find(d => d.thinking === '[Reasoning redacted]')?.thinkingSignature).toBe(Buffer.from(payload).toString('base64'))
  })

  test('a send failure becomes a prefixed ProviderError carrying the HTTP status', async () => {
    const scripted = scriptedTransport([], sdkException('ThrottlingException', 'rate exceeded', 429))
    await expect(new BedrockConverseClient({ env: EMPTY_ENV, createClient: () => scripted.transport }).stream(claudeRequest()).next()).rejects.toMatchObject({
      clientType: 'amazon-bedrock', message: expect.stringContaining('Throttling error: rate exceeded'), details: { status: 429 },
    })
  })

  test('a mid-stream throttling exception item rejects the stream', async () => {
    const scripted = scriptedTransport([
      { contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'partial' } } },
      { throttlingException: sdkException('ThrottlingException', 'slow down', 429) },
    ])
    await expect(collect(new BedrockConverseClient({ env: EMPTY_ENV, createClient: () => scripted.transport }).stream(claudeRequest()))).rejects.toMatchObject({
      message: expect.stringContaining('Throttling error: slow down'),
    })
  })

  test('a stream without a stop reason is an error, not a silent success', async () => {
    const scripted = scriptedTransport([{ contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'orphan' } } }])
    await expect(collect(new BedrockConverseClient({ env: EMPTY_ENV, createClient: () => scripted.transport }).stream(claudeRequest())))
      .rejects.toMatchObject({ name: 'StreamTruncatedError', message: expect.stringMatching(/without a stop reason/) })
  })

  test('the client resolves bearer-token auth from AWS_BEARER_TOKEN_BEDROCK', async () => {
    let seenConfig: BedrockResolvedConfig | undefined
    const transport: BedrockConverseTransport = { async send() { return { stream: (async function* () { yield { messageStop: { stopReason: 'end_turn' } } })() } } }
    await collect(new BedrockConverseClient({ env: { AWS_BEARER_TOKEN_BEDROCK: 'tok-1' }, createClient: c => { seenConfig = c; return transport } }).stream(claudeRequest()))
    expect(seenConfig?.token).toEqual({ token: 'tok-1' })
    expect(seenConfig?.authSchemePreference).toEqual(['httpBearerAuth'])
  })
})

describe('provider wiring', () => {
  test('bedrock routes through the dedicated client with explicit prefixes and aliases', () => {
    expect(createLlmClient('bedrock/anthropic.claude-opus-4-1-20250805-v1:0')).toBeInstanceOf(BedrockConverseClient)
    expect(createLlmClient('anthropic.claude-opus-4-1-20250805-v1:0', { provider: 'amazon_bedrock' })).toBeInstanceOf(BedrockConverseClient)
  })
})
