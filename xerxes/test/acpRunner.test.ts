// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { AcpAgentRunner } from '../src/acp/runner.js'
import { AcpServer } from '../src/acp/server.js'
import type { SubagentTurnCoordinator } from '../src/daemon/subagentCoordinator.js'
import { createEscalationFactory } from '../src/daemon/turnEscalation.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import type { SpawnedAgentSnapshot } from '../src/operators/subagents.js'
import { RunSafety } from '../src/runtime/runSafety.js'
import { createOfficeZip } from '../src/skills/powerpoint/zip.js'
import type { JsonObject, ToolDefinition } from '../src/types/toolCalls.js'
import { deferred, withTempDir } from './support/tempWorkspace.js'

const WRITE_FILE: ToolDefinition = {
  type: 'function',
  function: { name: 'WriteFile', description: 'Write a file.', parameters: { type: 'object', required: ['path', 'content'] } },
}

const textClient = (content = 'Hello from ACP.', usage = { inputTokens: 3, outputTokens: 5 }): LlmClient => ({
  async *stream(): AsyncGenerator<LlmDelta> { yield { content, usage } },
})

const toolThenText = (
  call: { id: string; name: string; args: JsonObject; usage: { inputTokens: number; outputTokens: number } },
  done: { content: string; usage: { inputTokens: number; outputTokens: number } },
): LlmClient => ({
  async *stream(req: CompletionRequest): AsyncGenerator<LlmDelta> {
    yield req.messages.some(m => m.role === 'tool')
      ? done
      : { toolCalls: [{ id: call.id, type: 'function', function: { name: call.name, arguments: call.args } }], usage: call.usage }
  },
})

const writeThenText = () => toolThenText(
  { id: 'call-write', name: 'WriteFile', args: { path: 'note.txt', content: 'hello' }, usage: { inputTokens: 4, outputTokens: 1 } },
  { content: 'Write complete.', usage: { inputTokens: 7, outputTokens: 2 } },
)

function openAcp(opts: ConstructorParameters<typeof AcpAgentRunner>[0], cwd = '/workspace') {
  const runner = new AcpAgentRunner(opts)
  const server = new AcpServer({ runner })
  const sessionId = String(server.openSession(cwd).session_id)
  const session = server.sessions.get(sessionId)
  if (!session) throw new Error('expected ACP session')
  return { runner, server, sessionId, session }
}

const completedAgent = (sourceAgentId: string): SpawnedAgentSnapshot => ({
  agentId: 'reviewer', closed: false, createdAt: '2026-01-01T00:00:00.000Z', id: 'subagent-review',
  lastOutput: 'Independent review evidence', name: 'review-one', promptProfile: 'reviewer', queueSize: 0,
  sourceAgentId, status: 'completed', title: 'Independent review', updatedAt: '2026-01-01T00:00:01.000Z',
})

test('ACP agent runner maps the portable loop into persistent ACP session events', async () => {
  const { runner, sessionId, session } = openAcp({ llm: textClient(), model: 'gpt-4o' })
  const events: Record<string, unknown>[] = []
  const first = await runner.runPrompt({ session, text: 'first turn', emit: e => { events.push(e) } })
  const second = await runner.runPrompt({ session, text: 'second turn', emit: e => { events.push(e) } })

  expect(first).toEqual({ ok: true, cancelled: false, input_tokens: 3, output_tokens: 5, tool_calls_count: 0, model: 'gpt-4o' })
  expect(second).toEqual({ ok: true, cancelled: false, input_tokens: 3, output_tokens: 5, tool_calls_count: 0, model: 'gpt-4o' })
  expect(events.filter(e => e.kind === 'text_delta').map(e => e.text)).toEqual(['Hello from ACP.', 'Hello from ACP.'])
  expect(events.filter(e => e.kind === 'turn_end')).toHaveLength(2)
  expect(runner.stateFor(sessionId)?.messages.map(m => m.role)).toEqual(['user', 'assistant', 'user', 'assistant'])
})

test('ACP agent runner gives a session model override precedence over its fallback model', async () => {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = { async *stream(r) { requests.push(r); yield { content: 'Model selected.', usage: { inputTokens: 1, outputTokens: 1 } } } }
  const { runner, server, sessionId, session } = openAcp({ llm, model: 'fallback-model', topK: 64 })

  expect(server.setModel(sessionId, 'session-model')).toEqual({ ok: true })
  await runner.runPrompt({ session, text: 'use the selected model' })
  expect(requests).toHaveLength(1)
  expect(requests[0]?.model).toBe('session-model')
  expect(requests[0]?.topK).toBe(64)
})

test('ACP agent runner automatically joins detached subagents and asks the model to synthesize them', async () => {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = {
    async *stream(req) {
      requests.push(req)
      const ctx = req.messages.map(m => String(m.content)).join('\n')
      yield ctx.includes('[sub-agent events]')
        ? { content: 'Integrated delegated evidence.', usage: { inputTokens: 2, outputTokens: 2 } }
        : { content: 'Parent draft.', usage: { inputTokens: 1, outputTokens: 1 } }
    },
  }
  const beginCalls: string[] = []
  let closeCalls = 0
  let waitCalls = 0
  const coordinator: SubagentTurnCoordinator = {
    begin(sourceId) {
      beginCalls.push(sourceId)
      let delivered = false
      return {
        close: () => { closeCalls += 1 },
        waitForResults: async () => { waitCalls += 1; if (delivered) return []; delivered = true; return [completedAgent(sourceId)] },
      }
    },
    consume() {},
    track() {},
    trackedIds: () => [],
  }
  const { runner, sessionId, session } = openAcp({ llm, model: 'gpt-4o', subagentCoordinator: coordinator })
  const events: Record<string, unknown>[] = []
  const result = await runner.runPrompt({ session, text: 'delegate this work', emit: e => { events.push(e) } })

  expect(result).toMatchObject({ ok: true, cancelled: false, input_tokens: 3, output_tokens: 3 })
  expect(beginCalls).toEqual([sessionId])
  expect(waitCalls).toBe(2)
  expect(closeCalls).toBe(1)
  expect(requests).toHaveLength(2)
  expect(requests[1]?.messages).toEqual(expect.arrayContaining([
    expect.objectContaining({ role: 'user', content: expect.stringContaining('[sub-agent events]') }),
  ]))
  expect(requests[1]?.messages).toEqual(expect.arrayContaining([
    expect.objectContaining({ role: 'user', content: expect.stringContaining('Independent review evidence') }),
  ]))
  expect(events.filter(e => e.kind === 'text_delta').map(e => e.text)).toEqual(['Parent draft.', '\n\n', 'Integrated delegated evidence.'])
})

test('ACP agent runner waits for editor approval and feeds the decision back into tool execution', async () => {
  const registry = new ToolRegistry()
  registry.register(WRITE_FILE, inputs => `wrote ${inputs.path}`)
  const { runner, server, sessionId, session } = openAcp({
    llm: writeThenText(), model: 'gpt-4o', defaultPermissionMode: 'manual', tools: [WRITE_FILE], toolExecutor: registry,
  })
  const events: Record<string, unknown>[] = []
  const perm = deferred<Record<string, unknown>>()
  const turn = runner.runPrompt({
    session, text: 'write the note',
    emit: e => { events.push(e); if (e.kind === 'permission_request') perm.resolve(e) },
  })
  const permissionId = String((await perm.promise).permission_id)
  expect(server.pendingPermissions()).toMatchObject([{ id: permissionId, session_id: sessionId, tool_name: 'WriteFile' }])
  expect(server.respondPermission(permissionId, true)).toEqual({ ok: true })
  await expect(turn).resolves.toEqual({ ok: true, cancelled: false, input_tokens: 11, output_tokens: 3, tool_calls_count: 1, model: 'gpt-4o' })
  expect(events.map(e => e.kind)).toEqual([
    'usage_update', 'permission_request', 'tool_call_start', 'tool_call_end', 'text_delta', 'usage_update', 'turn_end',
  ])
  expect(runner.stateFor(sessionId)?.messages).toMatchObject([
    { role: 'user', content: 'write the note' },
    { role: 'assistant' },
    { role: 'tool', content: 'wrote note.txt', tool_call_id: 'call-write' },
    { role: 'assistant', content: 'Write complete.' },
  ])
  expect(runner.stateFor(sessionId)?.metadata.permission_mode).toBe('manual')
})

test('ACP cancellation aborts a pending approval without leaving the turn blocked', async () => {
  const registry = new ToolRegistry()
  registry.register(WRITE_FILE, inputs => `wrote ${inputs.path}`)
  const { runner, server, sessionId, session } = openAcp({
    llm: writeThenText(), model: 'gpt-4o', defaultPermissionMode: 'manual', tools: [WRITE_FILE], toolExecutor: registry,
  })
  const pending = deferred()
  const turn = runner.runPrompt({ session, text: 'write then cancel', emit: e => { if (e.kind === 'permission_request') pending.resolve() } })
  await pending.promise
  expect(server.cancel(sessionId)).toEqual({ ok: true })
  await expect(turn).resolves.toMatchObject({ ok: true, cancelled: true })
  expect(server.pendingPermissions()).toEqual([])
})

test('ACP prompt start honors a cancellation that arrived before the turn', async () => {
  const { runner, server, sessionId, session } = openAcp({ llm: textClient(), model: 'gpt-4o' })
  expect(server.cancel(sessionId)).toEqual({ ok: true })
  expect(session.cancelled).toBe(true)

  const rejected = await runner.runPrompt({ session, text: 'prompt after cancel' })
  expect(rejected).toMatchObject({ ok: false, cancelled: true })
  expect(session.cancelled).toBe(false)
  expect(runner.stateFor(sessionId)).toBeUndefined()

  const events: Record<string, unknown>[] = []
  const result = await runner.runPrompt({ session, text: 'prompt after cancel', emit: e => { events.push(e) } })
  expect(result).toEqual({ ok: true, cancelled: false, input_tokens: 3, output_tokens: 5, tool_calls_count: 0, model: 'gpt-4o' })
  expect(events.filter(e => e.kind === 'text_delta').map(e => e.text)).toEqual(['Hello from ACP.'])
  expect(runner.stateFor(sessionId)?.messages.map(m => m.role)).toEqual(['user', 'assistant'])
})

test('ACP agent runner surfaces and resolves tool-driven input requests', async () => {
  const askTool: ToolDefinition = { type: 'function', function: { name: 'AskForColor', description: 'Ask for a color.', parameters: { type: 'object' } } }
  const registry = new ToolRegistry()
  const { runner, server, sessionId, session } = openAcp({
    llm: toolThenText(
      { id: 'call-question', name: 'AskForColor', args: {}, usage: { inputTokens: 1, outputTokens: 1 } },
      { content: 'Thanks.', usage: { inputTokens: 2, outputTokens: 1 } },
    ),
    model: 'gpt-4o', defaultPermissionMode: 'accept-all', tools: [askTool], toolExecutor: registry,
  })
  registry.register(askTool, async (_inputs, ctx) => runner.askUserQuestion(ctx.sessionId ?? '', 'Pick a color?'))
  const question = deferred<Record<string, unknown>>()
  const turn = runner.runPrompt({ session, text: 'ask me', emit: e => { if (e.kind === 'input_request') question.resolve(e) } })
  const input = await question.promise
  expect(server.pendingQuestions()).toMatchObject([{ input_id: input.input_id, session_id: sessionId, question: 'Pick a color?' }])
  expect(server.respondQuestion(String(input.input_id), 'blue')).toEqual({ ok: true })
  await expect(turn).resolves.toMatchObject({ ok: true, cancelled: false })
})

test('an ACP prompt runs the cascade: a failed check is retried in the same prompt and reported as text', () => withTempDir(async root => {
  const floors: RunSafety[] = []
  try {
    const requests: CompletionRequest[] = []
    const llm: LlmClient = {
      async *stream(req) {
        requests.push(req)
        const last = req.messages.at(-1)
        if (last?.role === 'tool') { yield { content: 'Wrote out.xlsx.' }; return }
        const fix = String(last?.content ?? '').includes('failed these checks')
        yield { toolCalls: [{ id: `w${requests.length}`, type: 'function', function: { name: 'WriteFile', arguments: { file_path: 'out.xlsx', content: fix ? 'workbook' : 'a,b\n1,2\n' } } }] }
      },
    }
    const enc = (s: string) => new TextEncoder().encode(s)
    const toolExecutor = {
      async execute(call: { readonly function: { readonly arguments: Record<string, unknown> } }) {
        const target = join(root, String(call.function.arguments.file_path))
        if (call.function.arguments.content === 'workbook') {
          await Bun.write(target, createOfficeZip([
            { name: '[Content_Types].xml', data: enc('<Types/>') },
            { name: 'xl/workbook.xml', data: enc('<workbook/>') },
            { name: 'xl/worksheets/sheet1.xml', data: enc('<worksheet/>') },
          ]))
        } else {
          await writeFile(target, String(call.function.arguments.content))
        }
        return 'written'
      },
    }
    const escalate = createEscalationFactory<{ id: string; cwd: string }>({
      runtime: () => ({ escalation: { mode: 'on' } }), env: {}, boundaryMode: () => 'off', advisorAvailable: () => false,
    })
    const { runner, session } = openAcp({
      llm, model: 'gpt-4o', tools: [WRITE_FILE], toolExecutor,
      cascadeFor: sid => ({ hooks: { checks: () => 'warn', escalate: f => escalate({ id: sid, cwd: root }, f) } }),
      runSafetyFor: async (_sid, cwd) => { const floor = await RunSafety.start({ outputFolder: cwd }); floors.push(floor); return floor },
    }, root)
    const events: Record<string, unknown>[] = []
    const summary = await runner.runPrompt({ session, text: 'Make a workbook.', emit: e => { events.push(e) } })
    expect(summary.ok).toBe(true)
    expect(requests).toHaveLength(4)
    expect(JSON.stringify(events)).toContain('xlsx_is_text')
    expect(JSON.stringify(events)).toContain('retrying locally')
  } finally {
    await Promise.all(floors.map(f => f.dispose()))
  }
}))

test('an ACP session carries its own git state in its first message only', async () => {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = { async *stream(req: CompletionRequest): AsyncGenerator<LlmDelta> { requests.push({ ...req, messages: [...req.messages] }); yield { content: 'ok' } } }
  let changed = 31
  const { runner, session } = openAcp({ llm, model: 'gpt-4o', systemPrompt: 'Shared prompt.', gitInfoForCwd: async cwd => `Root: ${cwd}\n${changed} changed` })
  for (const text of ['First.', 'Second.']) {
    await runner.runPrompt({ session, text, emit: () => undefined })
    changed = 40
  }
  const users = requests[1]!.messages.filter(m => m.role === 'user').map(m => String(m.content))
  expect(users[0]).toContain('Root: /workspace\n31 changed'); expect(users[0]).toEndWith('\n\nFirst.')
  expect(users[1]).toBe('Second.')
  expect(requests[1]!.messages.slice(0, requests[0]!.messages.length)).toEqual([...requests[0]!.messages])
})
