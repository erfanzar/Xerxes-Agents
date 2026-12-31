// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { join } from 'node:path'

import { ProfileStore, reportStoredServerFlags } from '../src/bridge/profiles.js'
import { hasSessionStart, toldDate, withSessionStart } from '../src/context/sessionStart.js'
import { modelCatalogFromResponse } from '../src/daemon/modelDiscovery.js'
import type { DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { OpenAiCompatibleClient } from '../src/llms/client.js'
import { completionsDeferredToolsMode } from '../src/llms/deferredTools.js'
import { clearReportedCapabilities, reportDynamicTools } from '../src/llms/modelsDev.js'
import { bootstrap, createSystemBootstrapHost } from '../src/runtime/bootstrap.js'
import { localDay } from '../src/runtime/leanPrompt.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { sseResponse } from './support/mockProvider.js'
import { withTempDir } from './support/tempWorkspace.js'

const LOCAL = 'http://127.0.0.1:4545/v1', MODEL = 'Inferrax/Muse-Test'
const tool = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: `${name} description`, parameters: { type: 'object', properties: { value: { type: 'string' } } } } })
const sessionFor = (cwd: string, id = 'chat', messages: DaemonSession['messages'] = []): DaemonSession => ({
  id, sessionKey: id, workspace: cwd, cwd, agentId: 'default', interactionMode: 'code', model: MODEL, activeTurnId: '',
  extra: {}, metadata: {}, status: 'working', cancelRequested: false, messages, planMode: false, lastActive: 0,
  thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0,
})
type Wire = { messages: Record<string, unknown>[]; tools?: unknown[] }
type Step = { name: string; args: Record<string, unknown> }[] | string

/** A runner whose requests go through the real OpenAI-compatible encoder; `steps` are the model's replies. */
function harness(steps: Step[], git = async () => 'Branch: main') {
  const sent: Wire[] = [], called: unknown[] = []
  const registry = new ToolRegistry({ deferredToolLoading: true })
  registry.register(tool('ToolSearchTool'), () => JSON.stringify([{ ...tool('ArtifactTool').function, loaded: true, loaded_tool: 'ArtifactTool' }]))
  registry.register(tool('ReadFile'), () => 'file text')
  registry.register(tool('ArtifactTool'), args => { called.push(args); return 'made' }, 'default', { defer: true })
  const host = { ...createSystemBootstrapHost(), projectWorkspace: async () => '', readText: async () => undefined }
  const llm = new OpenAiCompatibleClient({
    providerName: 'openai', apiKey: 'k', baseUrl: LOCAL,
    fetchImplementation: async (_url, init) => {
      sent.push(JSON.parse(String(init?.body)) as Wire)
      const step = steps.shift() ?? 'done'
      const delta = typeof step === 'string' ? { content: step }
        : { tool_calls: step.map((c, index) => ({ index, id: `call-${sent.length}-${index}`, type: 'function', function: { name: c.name, arguments: JSON.stringify(c.args) } })) }
      return sseResponse([`data: ${JSON.stringify({ choices: [{ delta, finish_reason: typeof step === 'string' ? 'stop' : 'tool_calls' }] })}\n\n`, 'data: [DONE]\n\n'])
    },
  })
  const runner = () => new AgentTurnRunner({
    model: MODEL, llm, providerOverrides: { provider: 'openai', base_url: LOCAL }, toolRegistry: registry, toolExecutor: registry, permissionMode: 'accept-all', promptProfileForSession: () => 'full',
    gitInfoForSession: git,
    bootstrapSystemPrompt: ({ session, model, tools, gitInfo }) => bootstrap({ host, cwd: session.cwd, model, tools: tools ?? [], subagents: [], gitInfo: gitInfo ?? 'Branch: later' }).then(r => r.systemPrompt),
  })
  const turn = async (r: AgentTurnRunner, session: DaemonSession, text: string) => { for await (const _ of r.run(session, text, new AbortController().signal)) { /* drain */ } }
  return { sent, called, runner, turn }
}
const system = (w: Wire) => w.messages[0]!.content as string
/** Every earlier message of `next` is byte-identical to `before`, in order. */
const expectPrefix = (next: Wire, before: Wire) => {
  expect(JSON.stringify(next.messages.slice(0, before.messages.length))).toBe(JSON.stringify(before.messages))
  expect(JSON.stringify(next.tools)).toBe(JSON.stringify(before.tools))
}

afterEach(() => clearReportedCapabilities())

test('loading a tool keeps the tool list and every earlier message identical, and the loaded tool can be called', () => withTempDir(async cwd => {
  reportDynamicTools(LOCAL, MODEL, true)
  const h = harness([
    [{ name: 'ToolSearchTool', args: { value: 'artifact' } }, { name: 'ReadFile', args: { value: 'a' } }],
    [{ name: 'ArtifactTool', args: { value: 'x' } }], 'done', 'again',
  ])
  const session = sessionFor(cwd), runner = h.runner()
  await h.turn(runner, session, 'Make an artifact.')
  await h.turn(runner, session, 'And again.')
  expect(h.sent).toHaveLength(4)
  for (let i = 1; i < h.sent.length; i += 1) expectPrefix(h.sent[i]!, h.sent[i - 1]!)
  expect(JSON.stringify(h.sent[0]!.tools)).not.toContain('ArtifactTool')
  // Both parallel results stay together; the announcement follows them, exactly once.
  const added = h.sent[1]!.messages.slice(h.sent[0]!.messages.length)
  expect(added.map(m => m.role)).toEqual(['assistant', 'tool', 'tool', 'system'])
  expect(added.at(-1)).toEqual({ role: 'system', tools: [tool('ArtifactTool')] })
  expect(h.sent[3]!.messages.filter(m => m.tools)).toHaveLength(1)
  expect(h.called).toEqual([{ value: 'x' }])
}))

test('a server that does not advertise support still gets the loaded tool in its tool list', () => withTempDir(async cwd => {
  reportDynamicTools('http://127.0.0.1:9999/v1', MODEL, true)
  const h = harness([[{ name: 'ToolSearchTool', args: { value: 'artifact' } }], 'done'])
  await h.turn(h.runner(), sessionFor(cwd), 'Make an artifact.')
  expect(JSON.stringify(h.sent[1]!.tools)).toContain('ArtifactTool')
  expect(h.sent[1]!.messages.some(m => m.tools)).toBe(false)
}))

test('chats with different git status share the system prompt and tools; each carries its own state in its first message', () => withTempDir(async cwd => {
  let changed = 31
  const h = harness(['one', 'two', 'three'], async () => `Branch: main\nStatus:\n${changed} changed: ${changed} modified`)
  const first = sessionFor(cwd, 'first')
  await h.turn(h.runner(), first, 'Hello.')
  changed = 40
  await h.turn(h.runner(), sessionFor(cwd, 'second'), 'Hello.')
  const [a, b] = h.sent as [Wire, Wire]
  expect(system(a)).toBe(system(b)); expect(JSON.stringify(a.tools)).toBe(JSON.stringify(b.tools))
  expect(system(a)).toContain('(git repository)')
  for (const volatile of ['31 changed', 'Branch:', localDay(new Date())]) expect(system(a)).not.toContain(volatile)
  expect(a.messages[1]!.content).toContain('31 changed'); expect(b.messages[1]!.content).toContain('40 changed')
  expect(a.messages[1]!.content).toContain(`- Date: ${localDay(new Date())}`)
  expect(first.messages.find(m => m.role === 'user')).toMatchObject({ text: 'Hello.' })
}))

test('resuming a chat in a new runtime resends its original snapshot and system prompt', () => withTempDir(async cwd => {
  let git = 'Branch: main\nStatus:\n31 changed', asked = 0
  const h = harness(['one', 'two', 'three'], async () => { asked += 1; return git })
  const session = sessionFor(cwd)
  await h.turn(h.runner(), session, 'Hello.')
  git = 'Branch: other\nStatus:\n40 changed'
  const saved = JSON.parse(JSON.stringify(session.messages)) as DaemonSession['messages']
  await h.turn(h.runner(), sessionFor(cwd, 'chat', saved), 'Go on.')
  expectPrefix(h.sent[1]!, h.sent[0]!)
  expect(asked).toBe(1)
  expect(h.sent[1]!.messages.at(-1)!.content).toBe('Go on.')
  // Once summarizing has removed the first message, the next one carries a fresh snapshot.
  await h.turn(h.runner(), sessionFor(cwd, 'chat', [{ role: 'user', content: 'Summary of the earlier conversation.' }]), 'Go on.')
  expect(h.sent[2]!.messages.at(-1)!.content).toContain('40 changed')
}))

test('a chat resumed on another day is told the new date once, without touching earlier messages', () => {
  const first: ChatMessage = { role: 'user', content: withSessionStart('Hi', [], '2026-01-01 Thursday', 'Branch: main') }
  expect(hasSessionStart([first])).toBe(true); expect(toldDate([first])).toBe('2026-01-01 Thursday')
  expect(withSessionStart('More', [first], '2026-01-01 Thursday')).toBe('More')
  const next = withSessionStart('More', [first], '2026-01-02 Friday', 'Branch: other')
  expect(next).toContain("Today's date is now 2026-01-02 Friday."); expect(next).not.toContain('Branch: other')
  expect(withSessionStart('More', [first, { role: 'user', content: next }], '2026-01-02 Friday')).toBe('More')
  // Only the harness's own leading block counts, not text a user typed or a tool returned.
  const typed = '# Session start\n- Date: 1999-01-01 Friday'
  expect(hasSessionStart([{ role: 'user', content: typed }, { role: 'tool', tool_call_id: 't', content: String(first.content) }])).toBe(false)
})

test("a model list's supports_dynamic_tools applies to that server only and survives a restart", () => withTempDir(async dir => {
  const catalog = modelCatalogFromResponse({ data: [{ id: MODEL, supports_dynamic_tools: true }, { id: 'plain' }] })
  expect(catalog.map(m => m.dynamicTools)).toEqual([true, undefined])
  const path = join(dir, 'profiles.json'), store = new ProfileStore(path)
  store.save({ name: 'lab', provider: 'openai', baseUrl: LOCAL, apiKey: 'k', model: MODEL })
  store.replaceModelCapabilities('lab', { [MODEL]: { dynamic_tools: true } })
  expect(completionsDeferredToolsMode('openai', MODEL, LOCAL)).toBeUndefined()
  reportStoredServerFlags(new ProfileStore(path).list())
  expect(completionsDeferredToolsMode('openai', MODEL, LOCAL)).toBe('kimi')
  expect(completionsDeferredToolsMode('openai', MODEL, 'https://api.openai.com/v1')).toBeUndefined()
  reportDynamicTools(LOCAL, MODEL, undefined)
  expect(completionsDeferredToolsMode('openai', MODEL, LOCAL)).toBeUndefined()
}))
