// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { loadBuiltinAgentDefinitions } from '../src/agents/definitions.js'
import { createCompactionAgent } from '../src/agents/compactionAgent.js'
import { SWE_WORKING_SET_CLOSE_TAG, SWE_WORKING_SET_OPEN_TAG } from '../src/context/sweWorkingSet.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { OpenAiCompatibleClient, type CompletionRequest, type LlmDelta } from '../src/llms/client.js'
import { clearReportedCapabilities, reportModelCapability } from '../src/llms/modelsDev.js'
import { resolveTurnThinking } from '../src/runtime/thinkingLevels.js'
import { MAX_OUTPUT_LIMIT_ESCALATIONS, runTurn } from '../src/streaming/loop.js'
import { permissionDisposition } from '../src/streaming/permissions.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { registerClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const TODO_WRITE_DEF: ToolDefinition = {
  type: 'function',
  function: { name: 'TodoWriteTool', description: 'Update todos', parameters: { type: 'object', properties: {} } },
}

const EXEC_CMD_DEF: ToolDefinition = {
  type: 'function',
  function: { name: 'exec_command', description: 'Run command', parameters: { type: 'object', properties: {} } },
}

const WRITE_FILE_DEF: ToolDefinition = {
  type: 'function',
  function: { name: 'WriteFile', description: 'Write file', parameters: { type: 'object', properties: {} } },
}

async function collect(stream: AsyncGenerator<StreamEvent>): Promise<StreamEvent[]> {
  const out: StreamEvent[] = []
  for await (const ev of stream) out.push(ev)
  return out
}

function call(name: string, args: JsonObject = {}, id = 'c1'): ToolCall {
  return { id, type: 'function', function: { name, arguments: args } }
}

describe('Harness runtime logic & lifecycle fixes', () => {
  test('nudges the model once when finishing a turn with an in_progress TodoWriteTool item', async () => {
    let rounds = 0
    const state = createAgentState()
    const events = await collect(runTurn({
      model: 'gpt-4o',
      permissionMode: 'accept-all',
      state,
      tools: [TODO_WRITE_DEF],
      userMessage: 'ship feature',
    }, {
      llm: {
        async *stream(): AsyncGenerator<LlmDelta> {
          rounds += 1
          if (rounds === 1) {
            yield { toolCalls: [call('TodoWriteTool', { todos: [{ content: 'Build widget', status: 'in_progress' }] }, 't1')] }
            return
          }
          if (rounds === 2) {
            yield { content: 'All done!' }
            return
          }
          if (rounds === 3) {
            yield { toolCalls: [call('TodoWriteTool', { todos: [{ content: 'Build widget', status: 'completed' }] }, 't2')] }
            return
          }
          yield { content: 'Marked Build widget completed.' }
        },
      },
      toolExecutor: {
        async execute(tc): Promise<string> {
          const items = (tc.function.arguments.todos as Array<{ content: string; status: string }>) ?? []
          return items.map((item, i) => `${i + 1}. [${item.status === 'completed' ? 'x' : '~'}] ${item.content}`).join('\n')
        },
      },
    }))

    expect(rounds).toBe(4)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
    expect(state.messages.some(m => typeof m.content === 'string' && m.content.includes('still has an in_progress step'))).toBe(true)
  })

  test('isolates TodoWriteTool state per session in ClaudeWorkflowTools', async () => {
    const registry = new ToolRegistry()
    registerClaudeWorkflowTools(registry, {})
    const resA = await registry.execute(call('TodoWriteTool', {
      todos: [{ content: 'Session A task', status: 'in_progress' }],
    }), { sessionId: 'session-a', metadata: {} })
    const resB = await registry.execute(call('TodoWriteTool', {
      todos: [{ content: 'Session B task', status: 'completed' }],
    }), { sessionId: 'session-b', metadata: {} })

    expect(resA).toContain('Session A task')
    expect(resA).not.toContain('Session B task')
    expect(resB).toContain('Session B task')
    expect(resB).not.toContain('Session A task')
  })

  test('stops repeated truncated tool calls with output_limit instead of looping forever', async () => {
    let rounds = 0
    const state = createAgentState()
    const events = await collect(runTurn({
      model: 'gpt-4o',
      maxTokens: 4096,
      permissionMode: 'accept-all',
      state,
      tools: [WRITE_FILE_DEF],
      userMessage: 'write huge file',
    }, {
      llm: {
        async *stream(): AsyncGenerator<LlmDelta> {
          rounds += 1
          yield {
            toolCalls: [call('WriteFile', { path: 'big.ts', content: 'x'.repeat(200) }, `trunc-${rounds}`)],
            finishReason: 'length',
          }
        },
      },
      toolExecutor: { async execute(): Promise<string> { return 'ok' } },
    }))

    expect(rounds).toBe(MAX_OUTPUT_LIMIT_ESCALATIONS)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'output_limit' })
  })

  test('stops repeated identical non-zero exec_command failures via identical-failed-tool guard', async () => {
    let rounds = 0
    const state = createAgentState()
    const events = await collect(runTurn({
      model: 'gpt-4o',
      permissionMode: 'accept-all',
      state,
      tools: [EXEC_CMD_DEF],
      userMessage: 'run failing test',
    }, {
      llm: {
        async *stream(): AsyncGenerator<LlmDelta> {
          rounds += 1
          yield { toolCalls: [call('exec_command', { cmd: 'false', args: [] }, `cmd-${rounds}`)] }
        },
      },
      toolExecutor: {
        async execute(): Promise<string> {
          return JSON.stringify({ exitCode: 1, stdout: '', stderr: 'failed', timedOut: false })
        },
      },
    }))

    expect(rounds).toBe(4)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'tool_budget_exhausted' })
  })

  test('planner.yaml exposes plan-exit/checklist tools and SetInteractionModeTool cannot bypass plan approval', () => {
    const defs = loadBuiltinAgentDefinitions()
    const planner = defs.get('planner')
    expect(planner).toBeDefined()
    for (const required of ['ExitPlanModeTool', 'AskUserQuestionTool', 'TodoWriteTool', 'ToolSearchTool', 'FileOutlineTool']) {
      expect(planner!.allowedTools).toContain(required)
      expect(planner!.excludeTools).not.toContain(required)
    }

    expect(permissionDisposition(call('SetInteractionModeTool', { mode: 'code' }), 'plan')).toBe('prompt')
    expect(permissionDisposition(call('SetInteractionModeTool', { mode: 'code' }), 'plan', undefined, undefined, { planAcceptAll: true })).toBe('prompt')
    expect(permissionDisposition(call('SetInteractionModeTool', { mode: 'plan' }), 'plan')).toBe('allow')
    expect(permissionDisposition(call('LSPTool', { action: 'references', file_path: 'a.ts' }), 'plan', undefined, undefined, { planAcceptAll: true })).toBe('allow')
    // Plan mode defaults to auto (not manual) for non-mutating planning tools even without planAcceptAll.
    for (const toolName of ['TodoWriteTool', 'SkillTool', 'WebScraper', 'lesson_record', 'get_goal', 'agent_memory_write', 'LSPTool']) {
      expect(permissionDisposition(call(toolName, {}), 'plan')).toBe('allow')
    }
    expect(permissionDisposition(call('exec_command', { cmd: 'ls', args: ['-la'] }), 'plan')).toBe('allow')
  })

  test('resolveTurnThinking avoids fabricating 10k budget for effort-only configs, preserves xhigh in ultra mode, and OpenAiCompatibleClient clamps stale efforts', async () => {
    const highOnly = resolveTurnThinking({ defaults: { effort: 'high' }, prompt: 'fix bug', ultraMode: false })
    expect(highOnly?.effort).toBe('high')
    expect(highOnly?.budgetTokens).toBeUndefined()

    const onToggle = resolveTurnThinking({ defaults: { effort: 'on' }, prompt: 'fix bug', ultraMode: false })
    expect(onToggle?.effort).toBe('on')
    expect(onToggle?.budgetTokens).toBeUndefined()

    const ultraXhigh = resolveTurnThinking({ defaults: { effort: 'xhigh' }, prompt: 'fix bug', ultraMode: true })
    expect(ultraXhigh?.effort).toBe('xhigh')

    clearReportedCapabilities()
    reportModelCapability('openai', 'o3', {
      reasoning: { supported: true, canDisable: false, efforts: ['low', 'medium', 'high'] },
    })
    let capturedBody: Record<string, unknown> = {}
    const client = new OpenAiCompatibleClient({
      apiKey: 'test-key',
      baseUrl: 'https://api.openai.com/v1',
      providerName: 'openai',
      fetchImplementation: async (_url, init) => {
        capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
        return new Response('data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n', {
          headers: { 'Content-Type': 'text/event-stream' },
        })
      },
    })
    const req: CompletionRequest = {
      model: 'o3',
      messages: [{ role: 'user', content: 'hi' }],
      maxTokens: 2048,
      thinking: { effort: 'xhigh', budgetTokens: 10_000 },
    }
    for await (const _ of client.stream(req)) void _
    expect(capturedBody.reasoning_effort).toBe('high')
    expect(capturedBody.max_completion_tokens).toBe(2048)
    expect(capturedBody).not.toHaveProperty('max_tokens')
    expect(capturedBody).not.toHaveProperty('thinking_budget')
    clearReportedCapabilities()
  })

  test('CompactionAgent preserves <swe-working-set> across an iterative summary refresh', async () => {
    const longCarried = 'Previous work summary. '.repeat(45)
    const prompts: string[] = []
    const agent = createCompactionAgent({
      model: 'gpt-4o',
      maxContextTokens: 8192,
      summaryMaxTokens: 120,
      completion: async req => {
        prompts.push(req.prompt)
        return 'Consolidated concise summary.'
      },
    })
    const messages = [
      {
        role: 'user',
        xerxes_compaction_summary: true,
        content: `[CONTEXT COMPACTION — REFERENCE ONLY]\n\n${longCarried}`,
      },
      {
        role: 'assistant',
        content: '',
        tool_calls: [{ id: 'w1', type: 'function', function: { name: 'WriteFile', arguments: JSON.stringify({ path: 'src/app.ts', content: 'export const x = 1\n' }) } }],
      },
      { role: 'tool', tool_call_id: 'w1', name: 'WriteFile', content: 'Wrote src/app.ts' },
      ...Array.from({ length: 14 }, (_, i) => ({
        role: i % 2 === 0 ? 'user' : 'assistant',
        content: `Step ${i}: ${'detail '.repeat(45)}`,
      })),
    ]
    const result = await agent.summarizeMessages(messages)
    // One refresh request carries the previous summary; the result is a single summary.
    expect(prompts).toHaveLength(1)
    expect(prompts[0]).toContain('EXISTING SUMMARY TO REFRESH')
    expect(prompts[0]).toContain('Previous work summary.')
    const summaryMsg = result.find(m => typeof m.content === 'string' && m.content.includes('Consolidated concise summary.'))
    expect(summaryMsg).toBeDefined()
    expect(String(summaryMsg!.content)).not.toContain('Previous work summary.')
    expect(String(summaryMsg!.content)).toContain(SWE_WORKING_SET_OPEN_TAG)
    expect(String(summaryMsg!.content)).toContain('src/app.ts')
  })
})
