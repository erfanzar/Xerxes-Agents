// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { withTempDir } from './support/tempWorkspace.js'
import { estimateContextTokens } from '../src/context/windowUsage.js'
import type { DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest } from '../src/llms/client.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const definition = (name: string, description = name): ToolDefinition => ({
  type: 'function', function: { name, description, parameters: { type: 'object', properties: {} } },
})
const search = definition('ToolSearchTool')
const target = definition('LoadedTool', 'details '.repeat(400))
const raw = JSON.stringify([{ ...target.function, loaded: true, loaded_tool: 'LoadedTool' }])
const call = (id: number) => ({ id: `search-${id}`, type: 'function' as const, function: { name: 'ToolSearchTool', arguments: {} } })
const model = 'test-model'

const sessionFor = (cwd: string): DaemonSession => ({
  id: 'test', sessionKey: 'test', workspace: cwd, cwd, agentId: 'default', interactionMode: 'code', model, activeTurnId: '',
  extra: {}, metadata: {}, status: 'working', cancelRequested: false, messages: [], planMode: false, lastActive: 0,
  thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0,
})

test('deferred runner records live schemas, estimates projected history and keeps raw search results', async () => {
  await withTempDir(async cwd => {
    const session = sessionFor(cwd)
    const registry = new ToolRegistry({ deferredToolLoading: true })
    registry.register(search, () => raw)
    registry.register(target, () => 'ok', 'default', { defer: true })
    const requests: CompletionRequest[] = []
    const scaffolds: unknown[] = []
    const runner = new AgentTurnRunner({
      model, toolRegistry: registry, toolExecutor: registry, permissionMode: 'accept-all',
      contextLimit: 128000, reduceContext: async () => { throw Error('unexpected compaction') },
      llm: { async *stream(request) {
        requests.push(request)
        scaffolds.push(session.requestScaffold?.toolSchemas)
        if (requests.length < 3) yield { toolCalls: [call(requests.length)] }
        else yield { content: 'done' }
      } },
    })
    let contextTokens: unknown
    for await (const event of runner.run(session, 'Find tools.', new AbortController().signal)) {
      if (event.type === 'status_update') contextTokens = (event.payload as Record<string, unknown>).context_tokens
    }
    expect(scaffolds).toEqual([[search], [search, target], [search, target]])
    requests.forEach((request, i) => expect(scaffolds[i]).toBe(request.tools))
    expect(scaffolds[2]).toBe(scaffolds[1])
    const last = requests[2]!
    expect(last.messages.at(-1)).toMatchObject({ role: 'tool', added_tool_names: ['LoadedTool'] })
    expect(String(last.messages.at(-1)?.content)).not.toContain('parameters')
    expect(JSON.stringify(session.messages)).toContain('details details')
    const history = last.messages.filter(m => m.role !== 'system')
    const expected = estimateContextTokens([...history, { role: 'assistant', content: 'done' }] as unknown as Record<string, unknown>[], {
      model, ...session.requestScaffold,
    })
    expect(contextTokens).toBe(expected)
  })
})

for (const ending of ['finishes', 'is stopped'] as const) {
  test(`a running turn exposes its live messages and drops them when it ${ending}`, () => withTempDir(async cwd => {
    const session = sessionFor(cwd), controller = new AbortController()
    session.messages = [{ role: 'user', content: 'earlier question' }, { role: 'assistant', content: 'earlier answer' }]
    const seen: { start: number; added: number; saved: number }[] = []
    const runner = new AgentTurnRunner({
      model, tools: [search], permissionMode: 'accept-all', toolExecutor: { execute: async () => 'found' },
      llm: { async *stream() {
        const live = session.liveContext
        if (live) seen.push({ start: live.startCount, added: live.messages.length - live.startCount, saved: session.messages.length })
        if (seen.length === 1) yield { toolCalls: [call(1)] }
        else if (ending === 'is stopped') { controller.abort(); controller.signal.throwIfAborted() }
        else yield { content: 'done' }
      } },
    })
    try { for await (const event of runner.run(session, 'continue', controller.signal)) void event } catch (error) { if (!controller.signal.aborted) throw error }
    // The prompt, then the prompt with the tool call and its result. The saved list has not moved yet.
    expect(seen).toEqual([{ start: 2, added: 1, saved: 2 }, { start: 2, added: 3, saved: 2 }])
    expect(session.liveContext).toBeUndefined()
  }))
}

for (const mode of ['no reducer', 'disabled', 'cooldown', 'retry'] as const) {
  test(`output room matches the actual prompt during ${mode}`, () => withTempDir(async cwd => {
    const session = sessionFor(cwd)
    const contextLimit = 64000
    const requests: CompletionRequest[] = []
    let reductions = 0
    const runner = new AgentTurnRunner({
      model, contextLimit, maxTokens: contextLimit, tools: [search], permissionMode: 'accept-all',
      toolExecutor: { execute: async () => 'extra history '.repeat(500) },
      replyBudgetFor: () => ({ maxReasoningTokens: 256, maxSeconds: 600 }),
      autoCompactThreshold: () => mode === 'disabled' ? 0 : mode === 'retry' ? 1 : 0.001,
      ...(mode === 'no reducer' ? {} : { reduceContext: async messages => {
        reductions++
        if (mode === 'retry') return { messages: [{ role: 'user' as const, content: 'short' }], tokensFreed: 1000 }
        return { messages, tokensFreed: 0, nothingToCompact: true }
      } }),
      llm: { async *stream(request) {
        requests.push(request)
        if (mode === 'retry' && requests.length === 1) yield { thinking: 'a'.repeat(5000) }
        else if (mode === 'retry' && requests.length === 2) throw Error('prompt is too long: 1001487 tokens > 1000000 maximum')
        else if (requests.length === (mode === 'retry' ? 3 : 1)) {
          // Feed a known 2x ratio for the successful request, not the failed prompt.
          const inputTokens = 2 * (contextLimit - request.maxTokens!)
          yield { toolCalls: [call(1)], usage: { inputTokens, outputTokens: 10 } }
        }
        else yield { content: 'done' }
      } },
    })
    for await (const event of runner.run(session, 'long prompt '.repeat(500), new AbortController().signal)) void event
    expect(reductions).toBe(mode === 'cooldown' || mode === 'retry' ? 1 : 0)
    expect(requests.length).toBe(mode === 'retry' ? 4 : 2)
    for (const request of requests) {
      const history = request.messages.filter(m => m.role !== 'system').map(m => ({ ...m }))
      const projected = estimateContextTokens(history, { model, ...session.requestScaffold })
      expect(request.maxTokens).toBe(contextLimit - projected * (request === requests.at(-1) ? 2 : 1))
    }
  }))
}

test('round tools precede preflight: ordered reuse, same-name replacement, plan exclusion and tool-free summary', async () => {
  const state = createAgentState()
  const delegate = definition('SpawnAgents')
  const replacement = definition('LoadedTool', 'replacement')
  const rounds = [[search, target], [search, target], [target, search], [replacement, search]]
  const preflight: unknown[] = []
  const sent: unknown[] = []
  let current: unknown
  let pending = true
  for await (const event of runTurn({
    state, model, userMessage: 'find tools', permissionMode: 'accept-all', maxToolTurns: 4,
    blockPlanDelegation: name => name === 'SpawnAgents',
  }, {
    refreshTools: () => [...(rounds[sent.length] ?? [search]), delegate],
    onRoundTools: tools => { current = tools },
    contextCompactionDue: messages => {
      preflight.push(current)
      if (preflight.length === 2) expect(String(messages.at(-1)?.content)).not.toContain('parameters')
      return false
    },
    reduceContext: async () => { throw Error('unexpected compaction') },
    toolExecutor: { execute: async () => raw },
    awaitAgentEvents: async () => { if (!pending) return []; pending = false; return ['agent completed'] },
    llm: { async *stream(request) {
      sent.push(request.tools)
      if (sent.length <= 4) yield { toolCalls: [call(sent.length)] }
      else yield { content: 'done' }
    } },
  })) void event
  expect(preflight).toEqual([...rounds, []])
  expect(sent).toEqual([...rounds, undefined])
  expect(sent[1]).toBe(sent[0])
  expect(sent[2]).not.toBe(sent[1])
  expect(sent[3]).not.toBe(sent[2])
})

test('same-session follow-ups reprice edits, shared arguments and replaced history from the sent messages', () => withTempDir(async cwd => {
  const session = sessionFor(cwd)
  const args = { query: 'before' }
  session.messages = [
    { role: 'user', content: 'original' },
    { role: 'assistant', content: '', tool_calls: [{ ...call(1), function: { name: 'ToolSearchTool', arguments: args } }] },
    { role: 'tool', content: '[]', name: 'ToolSearchTool', tool_call_id: 'search-1' },
  ]
  const requests: CompletionRequest[] = []
  const contextLimit = 64000
  const runner = new AgentTurnRunner({
    model, contextLimit, maxTokens: contextLimit,
    llm: { async *stream(request) { requests.push(request); yield { content: 'done' } } },
  })
  const followUp = async () => {
    const before = requests.length
    for await (const event of runner.run(session, 'continue', new AbortController().signal)) void event
    expect(requests.length).toBe(before + 1)
    const request = requests.at(-1)!
    const fresh = request.messages.filter(m => m.role !== 'system').map(m => ({ ...m }))
    expect(request.maxTokens).toBe(contextLimit - estimateContextTokens(fresh, { model, ...session.requestScaffold }))
  }
  await followUp()
  await followUp()
  session.messages[0] = { role: 'user', content: 'revised '.repeat(400) }
  args.query = '漢'.repeat(700)
  await followUp()
  expect(JSON.stringify(requests.at(-1)?.messages)).toContain(args.query)
  session.messages = [{ role: 'user', content: 'summary only' }]
  await followUp()
  expect(JSON.stringify(requests.at(-1)?.messages)).not.toContain('revised')
}))
