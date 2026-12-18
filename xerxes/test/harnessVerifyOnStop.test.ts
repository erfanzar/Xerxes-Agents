// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import type { CompletionRequest, LlmDelta } from '../src/llms/client.js'
import { unverifiedCodeEdits } from '../src/runtime/objectiveGuard.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import type { PermissionMode } from '../src/streaming/permissions.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const def = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } })
const call = (name: string, id: string, args: JsonObject = {}): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })
const isNudge = (m: { content: unknown }): boolean => typeof m.content === 'string' && m.content.startsWith('[harness] You changed code this turn')

async function collect(stream: AsyncGenerator<StreamEvent>): Promise<StreamEvent[]> {
  const out: StreamEvent[] = []
  for await (const event of stream) out.push(event)
  return out
}

/** Scripted rounds: each entry is the tool calls for that round; after the script the model replies with text. */
async function run(script: readonly ToolCall[][], options: { verifyOnStop?: boolean; tools?: readonly string[]; permissionMode?: PermissionMode; finalReplies?: number } = {}) {
  const requests: CompletionRequest[] = []
  const state = createAgentState()
  const events = await collect(runTurn({
    model: 'gpt-4o', permissionMode: options.permissionMode ?? 'accept-all', state, userMessage: 'fix it',
    tools: (options.tools ?? ['WriteFile', 'exec_command', 'ReadFile']).map(def),
    ...(options.verifyOnStop === false ? {} : { verifyOnStop: true }),
  }, {
    llm: { async *stream(req): AsyncGenerator<LlmDelta> {
      requests.push(req)
      const calls = script[requests.length - 1]
      if (calls?.length) { yield { toolCalls: calls }; return }
      yield { content: `Done (${requests.length}).` }
    } },
    toolExecutor: { async execute(c) { return c.function.name === 'exec_command' ? JSON.stringify({ exitCode: 0, stdout: 'ok', stderr: '' }) : 'ok' } },
  }))
  return { requests, state, events, nudges: state.messages.filter(isNudge) }
}

describe('verify-on-stop', () => {
  test('fires once after an unverified code edit, listing the path, without spending the budget', async () => {
    const { requests, nudges, events } = await run([[call('WriteFile', 'w1', { file_path: 'src/a.ts', content: 'x' })]])
    expect(nudges).toHaveLength(1)
    expect(String(nudges[0]?.content)).toContain('src/a.ts')
    expect(requests).toHaveLength(3)
    expect(JSON.stringify(requests[2]?.messages)).toContain('no test, build, typecheck or lint command ran')
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })

  test('does not fire twice when the model stops again without verifying', async () => {
    // An empty script entry is a text-only stop. Edit, stop (nudged), edit again, stop again unverified.
    const { requests, nudges, events } = await run([
      [call('WriteFile', 'w1', { file_path: 'src/a.ts', content: 'x' })],
      [], // stop -> nudge
      [call('WriteFile', 'w2', { file_path: 'src/b.ts', content: 'y' })],
    ])
    expect(nudges).toHaveLength(1)
    // 1 edit, 1 stop (nudged), 1 edit, 1 final stop: the second unverified stop is not nudged again.
    expect(requests).toHaveLength(4)
    expect(events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })

  test('recognizes other shell executors as exec tools and their checks as verification', async () => {
    const edit = [call('WriteFile', 'w1', { file_path: 'src/a.ts', content: 'x' })]
    expect((await run([edit], { tools: ['WriteFile', 'Bash'] })).nudges).toHaveLength(1)
    expect((await run([edit], { tools: ['WriteFile', 'pty_write'] })).nudges).toHaveLength(1)
    const checked = await run([edit, [call('ExecuteShell', 's1', { command: 'cargo test' })]], { tools: ['WriteFile', 'ExecuteShell'] })
    expect(checked.nudges).toHaveLength(0)
    const pty = await run([edit, [call('pty_write', 'p1', { chars: 'bun test\n' })]], { tools: ['WriteFile', 'pty_write'] })
    expect(pty.nudges).toHaveLength(0)
  })

  test('skips docs-only edits', async () => {
    const { requests, nudges } = await run([[call('WriteFile', 'w1', { file_path: 'README.md', content: 'x' }), call('WriteFile', 'w2', { file_path: 'notes.txt', content: 'y' })]])
    expect(nudges).toHaveLength(0)
    expect(requests).toHaveLength(2)
  })

  test('skips when a verification command ran after the last edit', async () => {
    const { nudges } = await run([
      [call('WriteFile', 'w1', { file_path: 'src/a.ts', content: 'x' })],
      [call('exec_command', 'e1', { cmd: 'bun', args: ['test', 'test/a.test.ts'] })],
    ])
    expect(nudges).toHaveLength(0)
  })

  test('an edit after the verification is unverified again', async () => {
    const { nudges } = await run([
      [call('WriteFile', 'w1', { file_path: 'src/a.ts', content: 'x' })],
      [call('exec_command', 'e1', { cmd: 'tsc', args: ['--noEmit'] })],
      [call('WriteFile', 'w2', { file_path: 'src/b.ts', content: 'y' })],
    ])
    expect(nudges).toHaveLength(1)
    expect(String(nudges[0]?.content)).toContain('src/b.ts')
    expect(String(nudges[0]?.content)).not.toContain('src/a.ts')
  })

  test('skips when no exec tool is visible, in plan mode, and without the opt-in', async () => {
    const edit = [[call('WriteFile', 'w1', { file_path: 'src/a.ts', content: 'x' })]]
    expect((await run(edit, { tools: ['WriteFile'] })).nudges).toHaveLength(0)
    expect((await run(edit, { verifyOnStop: false })).nudges).toHaveLength(0)
    const plan = await run(edit, { permissionMode: 'plan' })
    expect(plan.nudges).toHaveLength(0)
  })

  test('a scratch file the model deleted afterwards does not trigger the nudge', async () => {
    const viaArgs = await run([[call('WriteFile', 'w1', { file_path: 'check.ts', content: 'x' })], [call('exec_command', 'rm1', { cmd: 'rm', args: ['check.ts'] })]])
    expect(viaArgs.nudges).toHaveLength(0)
    const viaLine = await run([[call('WriteFile', 'w1', { file_path: './check.ts', content: 'x' })], [call('exec_command', 'rm1', { cmd: 'rm check.ts' })]])
    expect(viaLine.nudges).toHaveLength(0)
    // A real source edit next to the deleted scratch file still asks for a check, naming only the source.
    const mixed = await run([[call('WriteFile', 'w1', { file_path: 'src/a.ts', content: 'x' }), call('WriteFile', 'w2', { file_path: 'check.ts', content: 'y' })], [call('exec_command', 'rm1', { cmd: 'rm', args: ['-f', 'check.ts'] })]])
    expect(mixed.nudges).toHaveLength(1)
    expect(String(mixed.nudges[0]?.content)).toContain('src/a.ts')
    expect(String(mixed.nudges[0]?.content)).not.toContain('check.ts')
  })

  test('the on-disk check drops edited files that no longer exist and keeps ones that do', () => {
    const exec = (file_path: string) => ({ name: 'WriteFile', inputs: { file_path }, permitted: true, result: 'ok' })
    const exists = (p: string) => p === '/ws/src/a.ts'
    expect(unverifiedCodeEdits([exec('/ws/gone.ts')], { exists })).toEqual([])
    expect(unverifiedCodeEdits([exec('gone.ts'), exec('src/a.ts')], { root: '/ws', exists })).toEqual(['src/a.ts'])
    // Without a root a relative path cannot be checked, so it is kept.
    expect(unverifiedCodeEdits([exec('gone.ts')], { exists })).toEqual(['gone.ts'])
  })

  test('unverifiedCodeEdits ignores failed edits and reads patch paths', () => {
    expect(unverifiedCodeEdits([{ name: 'WriteFile', inputs: { file_path: 'a.ts' }, permitted: true, result: 'Tool execution failed: nope' }])).toEqual([])
    expect(unverifiedCodeEdits([{ name: 'ApplyPatchTool', inputs: { patch: '*** Begin Patch\n*** Update File: src/x.ts\n@@\n-a\n+b\n*** End Patch' }, permitted: true, result: 'ok' }])).toEqual(['src/x.ts'])
    expect(unverifiedCodeEdits([{ name: 'ReadFile', inputs: { file_path: 'a.ts' }, permitted: true, result: 'ok' }])).toEqual([])
  })
})

test('completed background failure counts as an attempt, not a pass; deferred writes are not edits', () => {
  const write = { name: 'WriteFile', inputs: { file_path: 'app.ts' }, result: 'ok', permitted: true }
  const poll = { name: 'check_command', inputs: { proc_id: 'p' }, permitted: true, result: JSON.stringify({ command: ['bun', 'test'], running: false, exitCode: 1 }) }
  expect(unverifiedCodeEdits([write, poll])).toEqual([])
  expect(unverifiedCodeEdits([{ ...write, result: 'Not run. This action was proposed before the user decision.' }])).toEqual([])
})
