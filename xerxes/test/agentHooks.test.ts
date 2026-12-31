// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { agentMatcherAccepts, agentToolNames, patchedFiles } from '../src/extensions/agentHooks.js'
import { addHooks, listHookChoices, removeHook } from '../src/extensions/hookImport.js'
import { createHookEffects, HookRunner } from '../src/extensions/hooks.js'
import { loadShellHookConfigSync, parseShellHookConfig, registerShellHooks } from '../src/extensions/shellHooks.js'
import { inspectWorkspaceHooks, previewWorkspaceHooks, workspaceShellHooks } from '../src/extensions/workspaceHooks.js'
import type { CompletionRequest, LlmDelta } from '../src/llms/client.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn, type TurnRequest } from '../src/streaming/loop.js'
import type { ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

let root = ''
beforeEach(async () => { root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-agent-hooks-'))) })
afterEach(async () => { await rm(root, { recursive: true, force: true }) })

const nested = (command: string, matcher?: string, extra: Record<string, unknown> = {}) => [{ ...(matcher === undefined ? {} : { matcher }), hooks: [{ type: 'command', command, ...extra }] }]
const answer = (value: unknown): string => `printf '%s' '${JSON.stringify(value)}'`
const tool = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } })
const call = (id: string, name: string, args: Record<string, string | string[]>): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })

interface Run { events: StreamEvent[]; requests: CompletionRequest[]; ran: ToolCall[]; asked: string[] }
/** Each reply is either text or tool calls. The last one is repeated. */
async function turn(hooks: Record<string, unknown>, replies: readonly (string | ToolCall[])[], request: Partial<TurnRequest> = {}, result: (call: ToolCall) => string = () => 'done'): Promise<Run & { state: ReturnType<typeof createAgentState> }> {
  const hookRunner = new HookRunner(), state = createAgentState()
  registerShellHooks(hookRunner, parseShellHookConfig(hooks, 'test'), { cwd: root })
  const run: Run = { events: [], requests: [], ran: [], asked: [] }
  for await (const event of runTurn({ model: 'gpt-4o', permissionMode: 'accept-all', state, sessionId: 's1', tools: ['WriteFile', 'exec_command', 'ApplyPatchTool'].map(tool), userMessage: 'go', ...request }, {
    hookRunner,
    llm: { async *stream(req): AsyncGenerator<LlmDelta> {
      run.requests.push({ ...req, messages: structuredClone(req.messages) })
      const reply = replies[Math.min(run.requests.length, replies.length) - 1]!
      yield typeof reply === 'string' ? { content: reply, finishReason: 'stop' } : { toolCalls: reply, finishReason: 'tool_calls' }
    } },
    permissionBroker: { request: async req => { run.asked.push(req.description); return 'reject' } },
    toolExecutor: { execute: async c => { run.ran.push(c); return result(c) } },
  })) run.events.push(event)
  return { ...run, state }
}
const sent = (run: Run, index: number): string => JSON.stringify(run.requests[index]?.messages)
const log = async (): Promise<Record<string, unknown>[]> => (await readFile(join(root, 'log'), 'utf8')).trim().split('\n').map(line => JSON.parse(line) as Record<string, unknown>)
const RECORD = 'cat >> log; echo >> log'

describe('names and matchers', () => {
  test('a list of names must match whole names, other matchers are regular expressions', () => {
    expect(agentMatcherAccepts('Edit|Write', agentToolNames('WriteFile'))).toBe(true)
    expect(agentMatcherAccepts('Edit|Write', agentToolNames('FileEditTool'))).toBe(true)
    expect(agentMatcherAccepts('Edit', agentToolNames('NotebookEditTool'))).toBe(false)
    expect(agentMatcherAccepts('Notebook.*', agentToolNames('NotebookEditTool'))).toBe(true)
    expect(agentMatcherAccepts('WriteFile', agentToolNames('WriteFile'))).toBe(true)
    for (const all of [undefined, '', '*']) expect(agentMatcherAccepts(all, ['Anything'])).toBe(true)
    expect(agentMatcherAccepts('mcp__.*', agentToolNames('mcp__github__search'))).toBe(true)
  })

  test('a patch names every file it leaves behind', () => {
    expect(patchedFiles('*** Begin Patch\n*** Update File: a.ts\n*** Move to: b.ts\n*** Delete File: c.ts\n*** Add File: d e.ts\n')).toEqual(['a.ts', 'b.ts', 'd e.ts'])
    expect(patchedFiles('--- a/x.ts\n+++ b/x.ts\n--- a/y.ts\n+++ /dev/null\n')).toEqual(['x.ts'])
  })
})

describe('configuration', () => {
  test('one hook that cannot run does not switch the others off', async () => {
    await writeFile(join(root, 'hooks.json'), JSON.stringify({ hooks: {
      PostToolUse: [{ matcher: 'Edit|Write', hooks: [{ type: 'command', command: 'good', timeout: 5 }, { type: 'prompt', prompt: 'x' }, { type: 'command', command: 'slow', async: true }] }],
      Notification: nested('nope'), PreToolUse: nested('bad', '['), on_turn_end: [{ command: 'flat' }],
    } }))
    const loaded = loadShellHookConfigSync({ allowWorkspace: false, home: root })
    expect(loaded.hooks.after_tool_call).toEqual([
      { command: 'good', matcher: 'Edit|Write', event: 'PostToolUse', timeout_ms: 5000 },
      { command: 'slow', matcher: 'Edit|Write', event: 'PostToolUse', background: true },
    ])
    expect(loaded.hooks.on_turn_end).toEqual([{ command: 'flat' }])
    expect(loaded.errors.join('\n')).toMatch(/type 'prompt'[\s\S]*no 'Notification' event/)
    expect(loaded.errors.join('\n')).toContain('hooks.PreToolUse[0].hooks[0].matcher is not a valid regex')
  })

  test('project settings count only in a trusted project, and the same hook runs once', async () => {
    const home = join(root, 'home'), project = join(root, 'project')
    await mkdir(join(project, '.claude'), { recursive: true }); await mkdir(home)
    await writeFile(join(home, 'hooks.json'), JSON.stringify({ hooks: { Stop: nested('same') } }))
    await writeFile(join(project, '.claude', 'settings.json'), JSON.stringify({ hooks: { Stop: [...nested('same'), ...nested('other')] } }))
    const commands = (allowWorkspace: boolean) => loadShellHookConfigSync({ allowWorkspace, home, workspaceRoot: project }).hooks.on_stop?.map(hook => hook.command)
    expect(commands(false)).toEqual(['same'])
    expect(commands(true)).toEqual(['same', 'other'])
  })

  test('the preview knows both names, and reload reads the files again', async () => {
    await writeFile(join(root, 'hooks.json'), JSON.stringify({ hooks: { PostToolUse: nested('x', 'Edit|Write') } }))
    const runners = workspaceShellHooks({ home: root, allowWorkspace: false, reportError: () => undefined })
    const inspection = inspectWorkspaceHooks(runners(root))!
    expect(inspection.hooks[0]).toMatchObject({ event: 'after_tool_call', agentEvent: 'PostToolUse', blocking: false })
    expect(previewWorkspaceHooks(inspection, 'after_tool_call', 'WriteFile').matched).toBe(1)
    expect(previewWorkspaceHooks(inspection, 'after_tool_call', 'ReadFile').matched).toBe(0)
    await writeFile(join(root, 'hooks.json'), '{}')
    expect(inspectWorkspaceHooks(runners(root))!.hooks).toHaveLength(1)
    runners.reload()
    expect(inspectWorkspaceHooks(runners(root))!.hooks).toHaveLength(0)
  })
})

describe.skipIf(process.platform === 'win32')('in a turn', () => {
  test('feedback after an edit reaches the model in the next request', async () => {
    const hook = `cat >> log; echo >> log; ${answer({ hookSpecificOutput: { hookEventName: 'PostToolUse', additionalContext: 'Use a softer red.' } })}`
    const run = await turn({ PostToolUse: nested(hook, 'Edit|Write') }, [[call('1', 'WriteFile', { file_path: 'a.html', content: 'x' }), call('2', 'exec_command', { cmd: 'ls' })], 'ok'])
    expect(run.requests).toHaveLength(2)
    expect(sent(run, 0)).not.toContain('softer red')
    expect(sent(run, 1)).toContain('Use a softer red.')
    expect(await log()).toEqual([expect.objectContaining({
      hook_event_name: 'PostToolUse', session_id: 's1', cwd: root, permission_mode: 'bypassPermissions', tool_name: 'Write', tool_use_id: '1',
      tool_input: { file_path: join(root, 'a.html'), content: 'x' }, tool_response: { success: true, filePath: join(root, 'a.html'), result: 'done' },
    })])
  })

  test('a patch is one edit for each file', async () => {
    await turn({ PostToolUse: nested(RECORD, 'Edit') }, [[call('1', 'ApplyPatchTool', { patch: '*** Begin Patch\n*** Add File: a.ts\n+1\n*** Update File: b.ts\n*** End Patch' })], 'ok'])
    expect((await log()).map(row => (row.tool_input as { file_path: string }).file_path)).toEqual([join(root, 'a.ts'), join(root, 'b.ts')])
  })

  test('PreToolUse can refuse, and a check that breaks refuses too', async () => {
    for (const [command, reason] of [
      ['echo "No writes here" >&2; exit 2', 'No writes here'],
      [answer({ hookSpecificOutput: { permissionDecision: 'deny', permissionDecisionReason: 'Not today' } }), 'Not today'],
      ['exit 1', 'A hook that checks this tool failed'],
    ] as const) {
      const run = await turn({ PreToolUse: nested(command, 'Write') }, [[call('1', 'WriteFile', { file_path: 'a' })], 'ok'])
      expect(run.ran).toEqual([])
      expect(sent(run, 1)).toContain(reason)
    }
  })

  test('PreToolUse can ask the user and can change the input, but cannot allow what needs approval', async () => {
    const asks = await turn({ PreToolUse: nested(answer({ hookSpecificOutput: { permissionDecision: 'ask', permissionDecisionReason: 'Sure?' } })) }, [[call('1', 'WriteFile', { file_path: 'a' })], 'ok'])
    expect(asks.asked[0]).toStartWith('Sure?')
    expect(asks.ran).toEqual([])
    const allows = await turn({ PreToolUse: nested(answer({ hookSpecificOutput: { permissionDecision: 'allow' } })) }, [[call('1', 'WriteFile', { file_path: 'a' })], 'ok'], { permissionMode: 'manual' })
    expect(allows.asked).toHaveLength(1)
    expect(allows.ran).toEqual([])
    const changes = await turn({ PreToolUse: nested(answer({ hookSpecificOutput: { updatedInput: { command: 'ls -la', file_path: join(root, 'a') } } })) }, [[call('1', 'exec_command', { cmd: 'ls', args: ['x y'] })], 'ok'])
    expect(changes.ran[0]!.function.arguments).toMatchObject({ cmd: '/bin/sh', args: ['-c', 'ls -la'] })
  })

  test('commands arrive as one quoted line', async () => {
    await turn({ PreToolUse: nested(RECORD, 'Bash') }, [[call('1', 'exec_command', { cmd: 'git', args: ['commit', '-m', "it's done"] })], 'ok'])
    expect((await log())[0]).toMatchObject({ tool_name: 'Bash', tool_input: { command: "git commit -m 'it'\\''s done'" } })
  })

  test('Stop can send the agent back to work once', async () => {
    const hook = `input=$(cat); printf '%s\\n' "$input" >> log; case "$input" in *'"stop_hook_active":true'*) ;; *) ${answer({ decision: 'block', reason: 'Run the tests first.' })};; esac`
    const run = await turn({ Stop: nested(hook) }, ['Finished.', 'Tests pass.'])
    expect(run.requests).toHaveLength(2)
    expect(sent(run, 1)).toContain('Run the tests first.')
    expect((await log()).map(row => [row.stop_hook_active, row.last_assistant_message])).toEqual([[false, 'Finished.'], [true, 'Tests pass.']])
    expect(run.events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })

  test('a Stop hook that never gives in does not trap the agent', async () => {
    const run = await turn({ Stop: nested('echo again >&2; exit 2') }, ['Finished.'])
    expect(run.requests).toHaveLength(9)
    expect(run.events.at(-1)).toMatchObject({ type: 'turn_done', reason: 'completed' })
  })

  test('a prompt can get context or be blocked, and only prompts the user wrote count', async () => {
    const context = await turn({ UserPromptSubmit: nested('echo "It is Friday."') }, ['ok'], { userMessage: 'plan' })
    expect(sent(context, 0)).toContain('It is Friday.')
    const blocked = await turn({ UserPromptSubmit: nested('echo "Has a secret" >&2; exit 2') }, ['ok'], { userMessage: 'my key is 123' })
    expect(blocked.requests).toHaveLength(0)
    expect(blocked.events).toContainEqual({ type: 'text', text: 'Your message was blocked by a hook: Has a secret' })
    expect(blocked.state.messages.map(message => JSON.stringify(message.content)).join()).not.toContain('my key is 123')
    const scheduled = await turn({ UserPromptSubmit: nested('exit 2') }, ['ok'], { userOrigin: 'schedule' })
    expect(scheduled.requests).toHaveLength(1)
  })

  test('helper agents have their own events and share the tool hooks', async () => {
    const hooks = { UserPromptSubmit: nested(RECORD), Stop: nested(RECORD), SubagentStart: nested(RECORD), SubagentStop: nested(RECORD), PreToolUse: nested(RECORD) }
    await turn(hooks, [[call('1', 'WriteFile', { file_path: 'a' })], 'ok'], { subagent: true, agentId: 'reviewer' })
    expect((await log()).map(row => [row.hook_event_name, row.agent_type])).toEqual([['SubagentStart', 'reviewer'], ['PreToolUse', 'reviewer'], ['SubagentStop', 'reviewer']])
  })

  test('a failed tool runs the failure hooks only', async () => {
    const run = await turn({ PostToolUse: nested(RECORD), PostToolUseFailure: nested(RECORD) }, [[call('1', 'WriteFile', { file_path: 'a' })], 'ok'], {}, () => { throw new Error('disk full') })
    expect(await log()).toEqual([expect.objectContaining({ hook_event_name: 'PostToolUseFailure', error: 'disk full' })])
    expect(run.requests).toHaveLength(2)
  })

  test('a hook can end the turn, and a background hook is not waited for', async () => {
    const ends = await turn({ PostToolUse: nested(answer({ continue: false, stopReason: 'Budget used up' })) }, [[call('1', 'WriteFile', { file_path: 'a' })], 'ok'])
    expect(ends.requests).toHaveLength(1)
    expect(ends.events.some(event => event.type === 'text' && event.text.includes('Budget used up'))).toBe(true)
    const started = performance.now()
    await turn({ PostToolUse: nested('sleep 3', undefined, { async: true }) }, [[call('1', 'WriteFile', { file_path: 'a' })], 'ok'])
    expect(performance.now() - started).toBeLessThan(2000)
  })

  test('hooks in the Xerxes format still get their matcher and the tool name', async () => {
    await turn({ after_tool_call: [{ command: 'cat >> log; echo >> log', matcher: '^WriteFile$' }] }, [[call('1', 'WriteFile', { file_path: 'a' }), call('2', 'exec_command', { cmd: 'ls' })], 'ok'])
    const rows = await log()
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ hook_point: 'after_tool_call', name: 'WriteFile' })
    expect(rows[0]).not.toHaveProperty('effects')
  })

  test('what start hooks say goes to the first turn only', async () => {
    const runner = new HookRunner()
    registerShellHooks(runner, parseShellHookConfig({ SessionStart: nested('cat >> log; echo "Project uses Bun."', 'startup') }, 'test'), { cwd: root })
    runner.startSession('a', { cwd: root, resumed: false })
    expect((await runner.takeSessionStart('a'))?.context).toEqual(['Project uses Bun.'])
    expect(await runner.takeSessionStart('a')).toBeUndefined()
    runner.startSession('b', { cwd: root, resumed: true })
    expect((await runner.takeSessionStart('b'))?.context).toEqual([])
    expect(await log()).toEqual([{ session_id: 'a', cwd: root, hook_event_name: 'SessionStart', permission_mode: 'default', source: 'startup' }])
    expect(createHookEffects()).toEqual({ context: [], continueWith: [] })
  })
})

describe('adding hooks from Claude Code', () => {
  const setup = async () => {
    const claude = join(root, 'claude'), home = join(root, 'home')
    await mkdir(claude)
    const settings = { model: 'x', hooks: { PostToolUse: [{ matcher: 'Edit|Write', hooks: [{ type: 'command', command: 'check', timeout: 5 }, { type: 'http', url: 'x' }] }], Stop: nested('finish') } }
    await writeFile(join(claude, 'settings.json'), JSON.stringify(settings))
    return { home, environment: { CLAUDE_CONFIG_DIR: claude, XERXES_HOME: home } }
  }

  test('copies only the picked hook, once, and removes it again', async () => {
    const paths = await setup(), before = await listHookChoices(paths)
    expect(before.hooks.map(hook => [hook.event, hook.command, hook.added, Boolean(hook.problem)])).toEqual([['PostToolUse', 'check', false, false], ['PostToolUse', '', false, true], ['Stop', 'finish', false, false]])
    expect(existsSync(join(paths.home, 'hooks.json'))).toBe(false)
    const id = before.hooks[0]!.id
    await Promise.all([addHooks([id], paths), addHooks([id], paths)])
    expect(loadShellHookConfigSync({ allowWorkspace: false, home: paths.home }).hooks).toEqual({ after_tool_call: [{ command: 'check', matcher: 'Edit|Write', event: 'PostToolUse', timeout_ms: 5000 }] })
    expect((await listHookChoices(paths)).hooks.map(hook => hook.added)).toEqual([true, false, false])
    await removeHook(id, paths)
    expect(JSON.parse(await readFile(join(paths.home, 'hooks.json'), 'utf8'))).toEqual({ hooks: {} })
  })

  test('refuses hooks that cannot run, hooks that are gone and a broken file', async () => {
    const paths = await setup(), { hooks } = await listHookChoices(paths)
    await expect(addHooks([hooks[1]!.id], paths)).rejects.toThrow("type 'http'")
    await expect(addHooks(['0000'], paths)).rejects.toThrow('no longer')
    await expect(removeHook('0000', paths)).rejects.toThrow('not in Xerxes')
    await mkdir(paths.home); await writeFile(join(paths.home, 'hooks.json'), '{broken')
    await expect(addHooks([hooks[0]!.id], paths)).rejects.toThrow('Could not read')
    expect(await readFile(join(paths.home, 'hooks.json'), 'utf8')).toBe('{broken')
  })
})
