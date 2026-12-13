// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { DEFAULT_TOOL_CAPABILITIES, ToolRegistry, revealedToolNames } from '../src/executors/toolRegistry.js'
import { SkillRegistry } from '../src/extensions/skills.js'
import { UserPromptManager } from '../src/operators/userPrompt.js'
import { registerInteractionModeTool } from '../src/runtime/interactionModeTool.js'
import {
  CLAUDE_WORKFLOW_TOOL_CAPABILITIES, CLAUDE_WORKFLOW_TOOL_DEFINITIONS, registerClaudeWorkflowTools,
} from '../src/tools/claudeTools/workflow.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const def = (name: string): ToolDefinition => ({
  type: 'function', function: { name, description: `${name} test double`, parameters: { properties: {}, type: 'object' } },
})
const toolMsg = (content: string, isError = false): ChatMessage => ({
  role: 'tool', content, tool_call_id: 'call-1', name: 'ToolSearchTool', is_error: isError,
})
const names = (defs: readonly ToolDefinition[]): string[] => defs.map(d => d.function.name).sort()
const call = (name: string, args: JsonObject = {}): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })

test('agent-specific tool variants stay isolated from other agents and anonymous callers', async () => {
  const reg = new ToolRegistry()
  reg.register(def('shared'), () => 'default-handler')
  reg.register(def('variant'), () => 'agent-a-handler', 'agent-a')
  expect(reg.get('variant', 'agent-a')?.({}, { metadata: {} })).toBe('agent-a-handler')
  expect(reg.get('variant', 'agent-b')).toBeUndefined()
  expect(reg.get('variant')).toBeUndefined()
  expect(names(reg.definitions('agent-b'))).toEqual(['shared'])
  expect(names(reg.definitions())).toEqual(['shared'])
  await expect(reg.execute(call('variant'), { agentId: 'agent-b', metadata: {} })).rejects.toThrow('is not registered')
  reg.register(def('mixed'), () => 'mixed-default')
  reg.register(def('mixed'), () => 'mixed-a', 'agent-a')
  expect(reg.get('mixed', 'agent-a')?.({}, { metadata: {} })).toBe('mixed-a')
  expect(reg.get('mixed', 'agent-b')?.({}, { metadata: {} })).toBe('mixed-default')
  expect(reg.get('mixed')?.({}, { metadata: {} })).toBe('mixed-default')
  expect(await reg.execute(call('mixed'), { agentId: 'agent-b', metadata: {} })).toBe('mixed-default')
})

test('capabilities fail closed, follow agent-first lookup, and seed the always-loaded core by name', () => {
  const reg = new ToolRegistry()
  reg.register(def('undeclared'), () => 'x')
  reg.register(def('ReadFile'), () => 'x')
  reg.register(def('shell'), () => 'x', 'default', { destructive: true, openWorld: true })
  reg.register(def('shell'), () => 'x', 'agent-a', { concurrencySafe: true, defer: false, destructive: false, readOnly: true })
  expect(reg.capabilities('undeclared')).toEqual(DEFAULT_TOOL_CAPABILITIES)
  expect(reg.hasDeclaredCapabilities('undeclared')).toBe(false)
  expect(reg.capabilities('never-registered')).toEqual(DEFAULT_TOOL_CAPABILITIES)
  expect(reg.capabilities('ReadFile').defer).toBe(false)
  expect(reg.capabilities('undeclared').defer).toBe(true)
  expect(reg.hasDeclaredCapabilities('shell')).toBe(true)
  expect(reg.capabilities('shell')).toMatchObject({ destructive: true, readOnly: false })
  expect(reg.capabilities('shell', 'agent-a')).toMatchObject({ destructive: false, readOnly: true })
  expect(reg.capabilities('shell', 'agent-b').destructive).toBe(true)
  reg.replace(def('shell'), () => 'x', 'default', { destructive: false, readOnly: true })
  expect(reg.capabilities('shell')).toMatchObject({ destructive: false, readOnly: true })
  reg.replace(def('shell'), () => 'x')
  expect(reg.hasDeclaredCapabilities('shell')).toBe(false)
})

test('every tool registered by the Claude workflow module declares an explicit capability record', () => {
  const reg = new ToolRegistry()
  const registered = registerClaudeWorkflowTools(reg)
  for (const missing of ['AskUserQuestionTool', 'SkillTool', 'PlanTool']) expect(names(registered)).not.toContain(missing)
  for (const { function: { name } } of registered) {
    expect(CLAUDE_WORKFLOW_TOOL_CAPABILITIES[name]).toBeDefined()
    expect(reg.hasDeclaredCapabilities(name)).toBe(true)
  }
  expect(reg.hasDeclaredCapabilities('AskUserQuestionTool')).toBe(false)
  expect(reg.capabilities('TodoWriteTool').defer).toBe(false)
  expect(reg.capabilities('ToolSearchTool')).toMatchObject({ defer: false, readOnly: true })
  expect(reg.capabilities('ExitWorktreeTool').destructive).toBe(true)
})

test('Claude workflow registration preserves a host-owned interaction-mode handler', async () => {
  const reg = new ToolRegistry()
  let mode = 'plan'
  registerInteractionModeTool(reg, { setMode: r => ({ mode: (mode = r.mode), planMode: r.mode === 'plan' }) })
  const registered = names(registerClaudeWorkflowTools(reg))
  const res = JSON.parse(await reg.execute(
    { id: 'mode-code', type: 'function', function: { name: 'SetInteractionModeTool', arguments: { mode: 'code' } } },
    { metadata: {}, sessionId: 'main-session' },
  )) as { message: string; mode: string }
  for (const name of ['SetInteractionModeTool', 'ExitPlanModeTool', 'EnterPlanModeTool']) expect(registered).not.toContain(name)
  expect(mode).toBe('code')
  expect(res.message).toContain('Interaction mode is now code')
})

test('port-backed workflow tools are advertised exactly when their host port is attached', () => {
  const bare = names(registerClaudeWorkflowTools(new ToolRegistry()))
  for (const t of ['AskUserQuestionTool', 'PlanTool', 'SkillTool']) expect(bare).not.toContain(t)
  const full = new ToolRegistry()
  const fullNames = names(registerClaudeWorkflowTools(full, {
    planGenerator: { generate: async () => [] }, skillRegistry: new SkillRegistry(), userPromptManager: new UserPromptManager(),
  }))
  for (const t of ['AskUserQuestionTool', 'PlanTool', 'SkillTool']) {
    expect(fullNames).toContain(t)
    expect(full.get(t)).toBeDefined()
  }
  const partial = names(registerClaudeWorkflowTools(new ToolRegistry(), { planGenerator: { generate: async () => [] } }))
  expect(partial).toContain('PlanTool')
  expect(partial).not.toContain('AskUserQuestionTool')
  expect(partial).not.toContain('SkillTool')
})

test('deferred loading is opt-in and its live schema set is derived from the transcript', async () => {
  const eager = new ToolRegistry()
  registerClaudeWorkflowTools(eager)
  expect(names(eager.definitionsForTranscript([]))).toEqual(names(eager.definitions()))
  expect(eager.deferredToolLoading).toBe(false)
  const reg = new ToolRegistry({ deferredToolLoading: true })
  registerClaudeWorkflowTools(reg)
  expect(names(reg.definitionsForTranscript([]))).toEqual(['TodoWriteTool', 'ToolSearchTool'])
  expect(reg.deferredCatalog().map(e => e.name)).toContain('EnterWorktreeTool')
  expect(reg.deferredCatalog().every(e => e.description && !e.description.includes('\n'))).toBe(true)
  const result = await reg.execute({ id: 'call-1', type: 'function', function: { name: 'ToolSearchTool', arguments: { query: 'worktree' } } }, { metadata: {} })
  const matches = JSON.parse(result) as Array<{ loaded: boolean; name: string; parameters?: JsonObject }>
  expect(matches.map(m => m.name).sort()).toEqual(['EnterWorktreeTool', 'ExitWorktreeTool'])
  expect(matches[0]?.parameters).toEqual(CLAUDE_WORKFLOW_TOOL_DEFINITIONS.find(t => t.function.name === 'EnterWorktreeTool')?.function.parameters as JsonObject)
  expect(names(reg.definitionsForTranscript([toolMsg(result)]))).toEqual(['EnterWorktreeTool', 'ExitWorktreeTool', 'TodoWriteTool', 'ToolSearchTool'])
  expect(names(reg.definitionsForTranscript([]))).toEqual(['TodoWriteTool', 'ToolSearchTool'])
})

test('an unknown foreign tool name suggests the visible Xerxes tool that does the job, and runs nothing', async () => {
  let ran = false
  const reg = new ToolRegistry()
  for (const n of ['ReadFile', 'WebScraper', 'GrepTool', 'AgentTool', 'DuckDuckGoSearch']) reg.register(def(n), async () => { ran = true; return 'ok' })
  const msg = async (n: string) => { try { await reg.execute(call(n), { metadata: {} }); return 'no error' } catch (e) { return String((e as Error).message) } }
  for (const [alias, target] of [
    ['web_extract', 'WebScraper'], ['search_files', 'GrepTool'], ['delegate_task', 'AgentTool'],
    ['web_search', 'DuckDuckGoSearch'], ['read_file', 'ReadFile'],
  ] as const) expect(await msg(alias)).toContain(`did you mean "${target}"`)
  expect(await msg('execute_code')).not.toContain('did you mean')
  expect(ran).toBe(false)
})

test('LS and MultiEdit hint at visible directory and multi-hunk patch tools without executing them', async () => {
  const reg = new ToolRegistry()
  let runs = 0
  for (const [foreign, target] of [['LS', 'ListDir'], ['MultiEdit', 'ApplyPatchTool']] as const) {
    reg.register(def(target), () => String(++runs), 'coder')
    await expect(reg.execute(call(foreign), { agentId: 'coder', metadata: {} })).rejects.toThrow(`did you mean "${target}"`)
    await expect(reg.execute(call(foreign), { agentId: 'reader', metadata: {} })).rejects.toThrow(/is not registered$/)
  }
  expect(runs).toBe(0)
  reg.register(def('LS'), () => 'native listing', 'coder')
  expect(await reg.execute(call('LS'), { agentId: 'coder', metadata: {} })).toBe('native listing')
})

test('only successful tool results reveal schemas', () => {
  const payload = JSON.stringify([{ loaded: true, loaded_tool: 'PlanTool', name: 'PlanTool' }])
  expect([...revealedToolNames([toolMsg(payload)])]).toEqual(['PlanTool'])
  expect([...revealedToolNames([toolMsg(payload, true)])]).toEqual([])
  expect([...revealedToolNames([{ role: 'user', content: payload }])]).toEqual([])
})
