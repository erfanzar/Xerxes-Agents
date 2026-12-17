// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { messagesToAnthropic } from '../src/llms/anthropic.js'
import { buildBedrockMessages, resolveBedrockModel } from '../src/llms/bedrock.js'
import { OpenAiCompatibleClient, type CompletionRequest, type LlmDelta } from '../src/llms/client.js'
import { DaemonTranscriptStore } from '../src/session/daemonTranscript.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { parseThinkingBlocks, type ChatMessage } from '../src/types/messages.js'
import { seedModelsDev } from './fixtures/modelsDev.js'

seedModelsDev()

const BLOCKS = [{ thinking: 'first thought', signature: 'sig-1' }, { redacted: 'opaque-r' }, { thinking: 'second thought', signature: 'sig-2' }] as const
const MULTI: ChatMessage = {
  role: 'assistant', content: 'Reading.', thinking: 'first thoughtsecond thought', thinking_signature: 'sig-2', thinking_blocks: BLOCKS,
  tool_calls: [{ id: 'c1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'a' } } }],
}
const LEGACY: ChatMessage = { role: 'assistant', content: 'Done.', thinking: 'only thought', thinking_signature: 'sig-only' }

async function collect(stream: AsyncGenerator<StreamEvent>): Promise<StreamEvent[]> {
  const out: StreamEvent[] = []
  for await (const event of stream) out.push(event)
  return out
}

describe('thinking blocks', () => {
  test('the loop keeps each streamed block with its own signature, in order', async () => {
    const state = createAgentState()
    await collect(runTurn({ model: 'claude-fixture', permissionMode: 'accept-all', state, userMessage: 'go' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> {
        yield { thinking: 'first ' }; yield { thinking: 'thought' }; yield { thinkingSignature: 'sig-1' }
        yield { thinkingSignature: JSON.stringify({ type: 'redacted_thinking', data: 'opaque-r' }) }
        yield { thinking: 'second thought' }; yield { thinkingSignature: 'sig-2' }
        yield { content: 'Answer.' }
      } },
    }))
    const assistant = state.messages.find(m => m.role === 'assistant')
    expect(assistant).toMatchObject({ thinking: 'first thoughtsecond thought', thinking_signature: 'sig-2', thinking_blocks: BLOCKS })
  })

  test('a single-block round stays legacy-shaped (no thinking_blocks)', async () => {
    const state = createAgentState()
    await collect(runTurn({ model: 'claude-fixture', permissionMode: 'accept-all', state, userMessage: 'go' }, {
      llm: { async *stream(): AsyncGenerator<LlmDelta> { yield { thinking: 'only' }; yield { thinkingSignature: 's' }; yield { content: 'A.' } } },
    }))
    const assistant = state.messages.find(m => m.role === 'assistant')
    expect(assistant).toMatchObject({ thinking: 'only', thinking_signature: 's' })
    expect(assistant).not.toHaveProperty('thinking_blocks')
  })

  test('Anthropic replays 2 signed + 1 redacted block exactly; legacy unchanged; thinking off omits them', () => {
    const multi = messagesToAnthropic([{ role: 'user', content: 'go' }, MULTI], { thinkingEnabled: true }).messages[1]
    expect(multi?.content).toEqual([
      { type: 'thinking', thinking: 'first thought', signature: 'sig-1' },
      { type: 'redacted_thinking', data: 'opaque-r' },
      { type: 'thinking', thinking: 'second thought', signature: 'sig-2' },
      { type: 'text', text: 'Reading.' },
      { type: 'tool_use', id: 'c1', name: 'ReadFile', input: { path: 'a' } },
    ])
    expect(messagesToAnthropic([LEGACY], { thinkingEnabled: true }).messages[0]?.content)
      .toEqual([{ type: 'thinking', thinking: 'only thought', signature: 'sig-only' }, { type: 'text', text: 'Done.' }])
    expect(JSON.stringify(messagesToAnthropic([{ role: 'user', content: 'go' }, MULTI], { thinkingEnabled: false }))).not.toContain('thought')
  })

  test('Bedrock replays each block with its own signature; legacy unchanged', () => {
    const request: CompletionRequest = { model: 'amazon-bedrock/anthropic.claude-opus-4-1-20250805-v1:0', messages: [{ role: 'user', content: 'go' }, MULTI] }
    const content = buildBedrockMessages(request, resolveBedrockModel(request, {}), {})[1]?.content ?? []
    const reasoning = content.filter(b => 'reasoningContent' in b)
    expect(reasoning).toHaveLength(3)
    expect(reasoning[0]).toEqual({ reasoningContent: { reasoningText: { text: 'first thought', signature: 'sig-1' } } })
    expect(reasoning[1]).toEqual({ reasoningContent: { redactedContent: new Uint8Array(Buffer.from('opaque-r', 'base64')) } })
    expect(reasoning[2]).toEqual({ reasoningContent: { reasoningText: { text: 'second thought', signature: 'sig-2' } } })
    const legacyReq: CompletionRequest = { ...request, messages: [{ role: 'user', content: 'go' }, LEGACY] }
    expect(buildBedrockMessages(legacyReq, resolveBedrockModel(legacyReq, {}), {})[1]?.content)
      .toContainEqual({ reasoningContent: { reasoningText: { text: 'only thought', signature: 'sig-only' } } })
  })

  test('thinking_blocks round-trips through the transcript store', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'xerxes-thinking-blocks-'))
    const sessionId = 'abcdef0123456789abcdef0123456789'
    const store = new DaemonTranscriptStore({ currentProjectDirectory: process.cwd(), directory: join(directory, 'sessions') })
    try {
      await store.save({
        agentId: 'coder', cwd: process.cwd(), extra: {}, format: 'bun-v2', interactionMode: 'code', key: sessionId,
        messages: [{ role: 'user', content: 'go' }, { ...MULTI } as Record<string, unknown>], metadata: {}, pendingResumeReplays: [], planMode: false, schemaVersion: undefined, sessionId,
        thinkingContent: [], toolExecutions: [], totalApiCalls: 1, totalInputTokens: 1, totalOutputTokens: 1, turnCount: 1,
        updatedAt: new Date().toISOString(), usageComplete: true, workspace: '',
      })
      const loaded = await store.load(sessionId)
      const assistant = (loaded?.messages as Record<string, unknown>[] | undefined)?.find(m => m.role === 'assistant')
      expect(parseThinkingBlocks(assistant?.thinking_blocks)).toEqual([...BLOCKS])
    } finally { await rm(directory, { force: true, recursive: true }) }
  })

  test('a non-Anthropic request body never carries thinking_blocks', async () => {
    const bodies: string[] = []
    await new OpenAiCompatibleClient({ providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1', fetchImplementation: async (_u, init) => {
      bodies.push(String(init?.body)); return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] })
    } }).complete({ model: 'gpt-4o', messages: [{ role: 'user', content: 'go' }, MULTI, { role: 'tool', tool_call_id: 'c1', name: 'ReadFile', content: 'x' }] })
    expect(bodies).toHaveLength(1)
    expect(bodies[0]).not.toContain('thinking_blocks')
    expect(bodies[0]).not.toContain('sig-1')
  })
})
